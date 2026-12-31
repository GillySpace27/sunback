"""The joined movie: the nine AIA channels side by side in one file (JOINED_MOVIE).

The handler runs offline against the in-memory S3. Alignment and the keys use a stand-in
ffmpeg; the pixel test needs a real one with libx264 and is skipped without it.
"""
import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from aws_lambda.video_builder.frame_queue import align_movies
from aws_lambda.video_builder.manifest import (
    AIA_IDS, CREDIT, IMMUTABLE, JOINED_COLS, JOINED_IDS, JOINED_KEY, JOINED_MANIFEST_KEY, JOINED_TILE)
from sunback.__tests__.lambda_harness import FakeS3, fake_ffmpeg, load_handler

THROUGH, LATER = "20261231T040251", "20261231T044251"      # two 20-minute steps apart
STILL = "1k/rhef_171_1k.png"
FFMPEG = shutil.which("ffmpeg")


def record(key=STILL):
    return {"Records": [{"eventTime": "2026-12-31T04:22:59Z", "s3": {"object": {"key": key}}}]}


class Context:
    def __init__(self, seconds):
        self.seconds = seconds

    def get_remaining_time_in_millis(self):
        return self.seconds * 1000


def seed(fake, stamps=None, age_s=1200, body=b"movie", prefix=""):
    """Nine built movies, and the new 171 still whose trigger is about to run."""
    for product in JOINED_IDS:
        stamp = (stamps or {}).get(product, THROUGH)
        data = body[product] if isinstance(body, dict) else body
        key = f"{prefix}video/rhef_{product}_1k.mp4"
        fake._store(key, data, {"through": stamp})
        fake.objects[key]["LastModified"] = datetime.now(timezone.utc) - timedelta(seconds=age_s)
        fake._store(f"{prefix}v/{product}/{stamp}.mp4", data)
    fake._store(prefix + STILL, b"png", {"obstime": "2026-12-31T04:22:59Z"})


@pytest.fixture
def lam(monkeypatch, tmp_path):
    def load(mode, ffmpeg=None):
        fake = FakeS3()
        handler = load_handler(monkeypatch, fake, ffmpeg or fake_ffmpeg(tmp_path), env={"JOINED_MOVIE": mode})
        if not ffmpeg:
            monkeypatch.setattr(handler, "_slots_in", lambda path: 288)
        return handler, fake, tmp_path
    return load


def written(fake):
    return [k for op, k in fake.calls if op in ("put_object", "copy_object", "upload_file")]


def joined(fake):
    return [k for k in fake.objects if "joined" in k]


def test_the_tiles_are_the_nine_aia_channels():
    assert sorted(JOINED_IDS) == sorted(AIA_IDS)


def test_align_equal_clocks():
    assert align_movies([(THROUGH, 288), (THROUGH, 288)]) == ([0, 0], 288)


def test_align_late_channel_ends_the_movie_early():
    # slot 0 of the later movie is the same moment as slot 2 of the earlier one
    assert align_movies([(THROUGH, 288), (LATER, 288)]) == ([2, 0], 286)


def test_align_short_movie_and_half_steps():
    assert align_movies([(THROUGH, 100), (THROUGH, 288)]) == ([0, 188], 100)
    assert align_movies([(THROUGH, 288), ("20261231T041000", 288)]) == ([0, 0], 288)   # 7 minutes: same slot
    assert align_movies([(THROUGH, 288), (LATER, 2)])[1] == 0


@pytest.mark.parametrize("mode", ["off", "", "yes"])
def test_off_by_default_writes_nothing_new(lam, mode):
    handler, fake, _ = lam(mode)
    seed(fake)
    handler.handler(record(), Context(300))
    assert not joined(fake)


def test_on_writes_the_movie_its_copy_and_the_manifest(lam):
    handler, fake, tmp_path = lam("on")
    seed(fake, {"94": LATER})
    assert handler.handler(record(), Context(300)) == {"processed": ["171"]}
    movie, copy = fake.objects[JOINED_KEY], fake.objects[f"v/joined/{THROUGH}.mp4"]
    assert movie["Metadata"] == {"through": THROUGH}          # the oldest of the nine
    assert (copy["CacheControl"], copy["ACL"], copy["ContentType"]) == (IMMUTABLE, "public-read", "video/mp4")
    doc = fake.json(JOINED_MANIFEST_KEY)
    assert doc == {"video": JOINED_KEY, "video_v": f"v/joined/{THROUGH}.mp4", "through": "2026-12-31T04:02:51Z",
                   "slots": 286, "fps": 18, "cadence_s": 1200, "ids": list(JOINED_IDS), "cols": JOINED_COLS,
                   "tile": JOINED_TILE, "bytes": len(b"fake mp4"), "credit": CREDIT}
    assert fake.objects[JOINED_MANIFEST_KEY]["CacheControl"] == "no-cache"
    graph = json.loads((tmp_path / "argv.json").read_text())
    graph = graph[graph.index("-filter_complex") + 1]
    assert "[0:v]trim=start_frame=2:end_frame=288" in graph and "[8:v]trim=start_frame=0:end_frame=286" in graph


def test_staging_reads_public_movies_and_writes_only_under_staging(lam):
    handler, fake, _ = lam("staging")
    seed(fake)
    handler.handler(record(), Context(300))
    assert sorted(joined(fake)) == [f"staging/{JOINED_MANIFEST_KEY}", f"staging/v/joined/{THROUGH}.mp4",
                                    f"staging/{JOINED_KEY}"]


def test_built_once_per_round(lam):
    handler, fake, _ = lam("on")
    seed(fake)
    handler.handler(record(), Context(300))
    fake.calls.clear()
    handler.handler(record(), Context(300))
    assert not [k for k in written(fake) if "joined" in k]
    # 171 has moved on, 94 has not: wait for the rest of the round
    seed(fake, {p: LATER for p in JOINED_IDS if p != "94"})
    fake.calls.clear()
    handler.handler(record(), Context(300))
    assert not [k for k in written(fake) if "joined" in k]


@pytest.mark.parametrize("why", ["just rebuilt", "too long ago", "little time left", "one missing", "another product"])
def test_when_it_waits(lam, why):
    handler, fake, _ = lam("on")
    seed(fake, age_s={"just rebuilt": 7300, "too long ago": 3700}.get(why, 1200))
    if why == "one missing":
        del fake.objects["video/rhef_94_1k.mp4"]
    key = "1k/rhef_193_1k.png" if why == "another product" else STILL
    fake._store(key, b"png", {"obstime": "2026-12-31T04:22:59Z"})
    handler.handler(record(key), Context(100 if why == "little time left" else 300))
    assert not joined(fake)


def test_a_failure_leaves_the_product_and_the_last_joined_movie_alone(lam, monkeypatch, capsys):
    handler, fake, _ = lam("on")
    seed(fake)
    fake._store(JOINED_KEY, b"last one", {"through": "20261231T020251"})

    def broken(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 1)
    monkeypatch.setattr(handler.subprocess, "run", broken)
    assert handler.handler(record(), Context(300)) == {"processed": ["171"]}
    assert fake.objects[JOINED_KEY]["Body"] == b"last one"
    assert "manifest/171.json" in fake.objects and JOINED_MANIFEST_KEY not in fake.objects
    assert "joined movie failed" in capsys.readouterr().out


def _has_x264():
    return bool(FFMPEG) and "libx264" in subprocess.run([FFMPEG, "-hide_banner", "-encoders"],
                                                        capture_output=True, text=True).stdout


@pytest.mark.skipif(not _has_x264(), reason="needs ffmpeg with libx264")
def test_every_tile_shows_the_same_moment(lam, tmp_path):
    """Real ffmpeg. Each channel's grey level counts time steps, so a wrong tile or slot shows."""
    slots, late = 24, {"304": 2, "94": 1}
    base = {p: 40 + 12 * i for i, p in enumerate(JOINED_IDS)}
    body, stamps = {}, {}
    t0 = datetime(2026, 12, 31, 4, 2, 51)
    for p in JOINED_IDS:
        shift = late.get(p, 0)
        stamps[p] = (t0 + timedelta(seconds=1200 * shift)).strftime("%Y%m%dT%H%M%S")
        # slot k of a movie that ends `shift` steps later is the moment k + shift
        frames = np.stack([np.full((128, 128), base[p] + 3 * (k + shift), np.uint8) for k in range(slots)])
        out = tmp_path / f"{p}.mp4"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "128x128", "-r", "18",
                        "-i", "-", "-vf", "scale=in_range=tv:out_range=tv", "-c:v", "libx264", "-preset", "ultrafast",
                        "-crf", "4", "-pix_fmt", "yuv420p", "-color_range", "tv", str(out)],
                       input=frames.tobytes(), check=True)
        body[p] = out.read_bytes()
    handler, fake, _ = lam("on", FFMPEG)
    seed(fake, stamps, body=body)
    handler.handler(record(), Context(300))
    doc = fake.json(JOINED_MANIFEST_KEY)
    n = slots - 2
    assert doc["slots"] == n
    (tmp_path / "joined.mp4").write_bytes(fake.objects[JOINED_KEY]["Body"])
    side = JOINED_TILE * JOINED_COLS
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(tmp_path / "joined.mp4"), "-vf", "extractplanes=y",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    film = np.frombuffer(raw, np.uint8).reshape(-1, side, side)
    assert len(film) == n
    for i, p in enumerate(doc["ids"]):
        y, x = (i // doc["cols"]) * JOINED_TILE, (i % doc["cols"]) * JOINED_TILE
        tile = film[:, y:y + JOINED_TILE, x:x + JOINED_TILE]
        level = tile[:, 200:300, 200:300].mean((1, 2))
        # slot k of the joined movie is the moment (slots - n + k), whichever channel it is
        assert np.allclose(level, [base[p] + 3 * (slots - n + k) for k in range(n)], atol=1.2), p
        assert tile[:, :20, :20].max() <= 20, f"{p}: the corner is not black"
