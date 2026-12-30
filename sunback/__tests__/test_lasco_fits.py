"""LASCO C2/C3 from FITS: header rules, geometry, background, the reader and the JPEG fallback. Offline.

The frames are made up (a smooth fan of light, one streamer, noise); the archive is a dict that
stands in for `lasco_fits._get`.
"""
import io
import time
import urllib.error
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest
from astropy.io import fits

from sunback.fetcher import lasco_fits
from sunback.processor import coronagraph as cg
from sunback.putter import lasco_stills, passthrough
from sunback.settings import NrtSettings

NOW = datetime(2026, 12, 29, 23, 30, tzinfo=timezone.utc)
C3 = cg.INSTRUMENTS["lasco_c3"]


def header(when=NOW, detector="C3", **changes):
    h = fits.Header()
    h.update({"NAXIS1": 1024, "NAXIS2": 1024, "DETECTOR": detector, "FILTER": "Clear" if detector == "C3" else "Orange",
              "POLAR": "Clear", "EXPTIME": 19.0, "OFFSET": 400.0, "DATE-OBS": f"{when:%Y/%m/%d}",
              "TIME-OBS": f"{when:%H:%M:%S}.123", "CRPIX1": 517.0, "CRPIX2": 532.0, "CROTA1": -177.0,
              "CDELT1": 56.0 if detector == "C3" else 11.9})
    h.update(changes)
    return h


def frame(when=NOW, detector="C3", streamer_deg=None, **changes):
    """A made-up frame: light falling with radius, plus an optional streamer at a detector angle."""
    h = header(when, detector, **changes)
    y, x = np.mgrid[1:1025, 1:1025].astype("float32")
    dx, dy = x - h["CRPIX1"], y - h["CRPIX2"]
    r = np.hypot(dx, dy) + 1
    rate = 3000 / np.sqrt(r) * (1 + 0.5 * np.cos(np.arctan2(dy, dx)) ** 2)
    if streamer_deg is not None:
        off = np.angle(np.exp(1j * (np.arctan2(dy, dx) - np.deg2rad(streamer_deg))))
        rate *= 1 + 0.2 * np.exp(-(off / 0.05) ** 2)
    data = rate * h["EXPTIME"] / 19 + h["OFFSET"]
    return data.astype("float32"), h


def as_bytes(data, h):
    buf = io.BytesIO()
    with fits.conf.set_temp("enable_record_valued_keyword_cards", False):
        fits.PrimaryHDU(data, h).writeto(buf)
    return buf.getvalue()


@pytest.fixture
def archive(monkeypatch):
    """url -> bytes, plus the img_hdr.txt of every folder; anything else is a 404."""
    files = {}

    def get(url, deadline):
        if time.monotonic() > deadline:
            raise lasco_fits.OutOfTime(url)
        if url not in files:
            raise urllib.error.HTTPError(url, 404, "no", None, None)
        return files[url]

    monkeypatch.setattr(lasco_fits, "_get", get)

    def add(n, data, h):
        when = cg.obs_time(h)
        folder = f"{lasco_fits.BASE}/{when:%y%m%d}/{h['DETECTOR'].lower()}/"
        files[f"{folder}{n:08d}.fts"] = as_bytes(data, h)
        line = (f"{n:08d}.fts    {when:%Y/%m/%d}  {when:%H:%M:%S}   {h['DETECTOR']}    {h['EXPTIME']:.1f}   "
                f"{h['NAXIS1']}   {h['NAXIS2']}     20      1  {h['FILTER']}  {h['POLAR']}   Normal  0.0000  4180\n")
        files[folder + "img_hdr.txt"] = files.get(folder + "img_hdr.txt", b"") + line.encode()
    return add


REAL_GET = lasco_fits._get  # before conftest.py's guard replaces it


@pytest.fixture
def real_get():
    return REAL_GET


def soon():
    return time.monotonic() + 60


# --- headers ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("changes, reason", [
    ({}, ""),
    ({"FILTER": "Orange"}, "filter"),
    ({"POLAR": "+60 Deg"}, "filter"),
    ({"NAXIS1": 512, "NAXIS2": 512}, "size"),
    ({"EXPTIME": 0.0}, "exposure"),
    ({"DETECTOR": "C2"}, "detector"),
    ({"CROTA1": 0.0, "CRPIX1": 512.5, "CRPIX2": 512.5}, "pointing"),
])
def test_only_full_total_brightness_frames_with_pointing_are_used(changes, reason):
    said = cg.why_unusable(header(**changes), C3)
    assert (said == "") if not reason else (reason in said)


def test_count_rate_removes_bias_and_exposure_and_marks_empty_pixels():
    rate = cg.count_rate(np.array([[400, 590, 0]]), {"OFFSET": 400, "EXPTIME": 19})
    assert rate[0, :2].tolist() == [0.0, 10.0] and np.isnan(rate[0, 2])


# --- geometry -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("roll", [0.0, 3.0, 90.0, -177.0])
def test_north_up_follows_the_fits_roll_convention(roll):
    """A star at a known sky offset, placed through astropy's own WCS, lands where north-up says."""
    from astropy.wcs import WCS
    h = header(CROTA1=roll)
    # HPLN, not LASCO's own SOLAR-X: astropy leaves CROTA out for axes it does not know as celestial.
    w = WCS(fits.Header({"NAXIS": 2, "CTYPE1": "HPLN-TAN", "CTYPE2": "HPLT-TAN", "CUNIT1": "arcsec",
                         "CUNIT2": "arcsec", "CRPIX1": 517.0, "CRPIX2": 532.0, "CDELT1": 56.0, "CDELT2": 56.0,
                         "CRVAL1": 0.0, "CRVAL2": 0.0, "CROTA2": roll}))
    sx, sy = 9000.0, 4000.0  # arcsec west and north
    px, py = w.wcs_world2pix([[sx / 3600, sy / 3600]], 0)[0]
    img = np.zeros((1024, 1024), "float32")
    cv2.circle(img, (int(round(px)), int(round(py))), 3, 1.0, -1)
    row, col = np.unravel_index(np.nanargmax(cv2.GaussianBlur(np.nan_to_num(cg.north_up(img, h)), (9, 9), 0)),
                                (1024, 1024))
    assert abs(col - (511.5 + sx / 56)) <= 2 and abs(row - (511.5 + sy / 56)) <= 2


def test_the_c3_arm_is_masked_on_its_own_side_only():
    h = header()
    keep = cg.field_mask(h, C3, 975.0)
    a = np.deg2rad(C3.pylon_deg)
    x, y = 516 + 300 * np.cos(a), 531 + 300 * np.sin(a)
    assert not keep[int(y), int(x)] and keep[int(2 * 531 - y), int(2 * 516 - x)]
    assert not keep[531, 516]  # the occulter


def test_roll_difference_wraps():
    assert cg.roll_difference(179, -179) == pytest.approx(2) and cg.roll_difference(3, -177) == pytest.approx(180)


# --- background ---------------------------------------------------------------------------------------

def test_background_is_the_lowest_daily_median():
    a = cg.median_frame([np.array([5.0, 9]), np.array([7.0, 9]), np.array([99.0, 9])])
    assert cg.build_background([a, np.array([8.0, np.nan])]).tolist() == [7.0, 9.0]
    with pytest.raises(ValueError):
        cg.build_background([])


def test_ratio_undoes_a_shadow_that_difference_leaves():
    light, shadow = np.array([12.0, 12.0]), np.array([1.0, 0.25])
    ratio = cg.remove_background(light * shadow, 10 * shadow, "ratio")
    diff = cg.remove_background(light * shadow, 10 * shadow, "difference")
    assert ratio[0] == pytest.approx(ratio[1]) and diff[0] > 3 * diff[1]


def test_a_day_with_nothing_usable_is_told_from_a_day_that_could_not_be_read(archive, monkeypatch):
    archive(1, *frame(NOW))
    archive(2, *frame(NOW - timedelta(days=1), CROTA1=3.0))     # the other side of a flip
    archive(3, *frame(NOW - timedelta(days=2), FILTER="Blue"))
    days = [NOW - timedelta(days=b) for b in range(3)]
    got = lasco_fits.day_medians("lasco_c3", days, -177.0, soon())
    assert got["20261229"].shape == (1024, 1024) and got["20261228"] is None and got["20261227"] is None
    assert lasco_fits.day_medians("lasco_c3", days, -177.0, time.monotonic() - 1) == {}


# --- the still ----------------------------------------------------------------------------------------

def test_render_brings_out_the_streamer_and_refuses_a_frame_with_holes():
    pytest.importorskip("sunkit_image")
    base, _ = frame()
    data, h = frame(streamer_deg=30.0)
    still = cg.render(data, h, "lasco_c3", cg.count_rate(base, h))
    a = np.deg2rad(30.0 - 177.0)  # detector angle to north-up angle
    at = lambda ang: still[int(511.5 - 300 * np.sin(ang)), int(511.5 + 300 * np.cos(ang))].astype(int).sum()  # noqa: E731
    assert still.shape == (1024, 1024, 3) and at(a) > at(a + 0.5) + 100
    data[100:400] = 0
    with pytest.raises(ValueError, match="missing"):
        cg.render(data, h, "lasco_c3", cg.count_rate(base, h))


# --- publishing and the fallback ----------------------------------------------------------------------

class Bucket:
    def __init__(self):
        self.meta, self.files = {}, {}

    def head_object(self, Bucket, Key):
        return {"Metadata": self.meta[Key]}

    def download_file(self, bucket, key, path):
        from botocore.exceptions import ClientError
        if key not in self.files:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        with open(path, "wb") as fh:
            fh.write(self.files[key])

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        with open(path, "rb") as fh:
            self.files[key] = fh.read()
        self.meta[key] = (ExtraArgs or {}).get("Metadata", {})


@pytest.fixture
def bucket(monkeypatch):
    import importlib
    b = Bucket()
    monkeypatch.setattr(importlib.import_module("sunback.putter.AwsPutter"), "_S3_CLIENT", b)
    monkeypatch.setattr(lasco_stills, "DAYS_PER_RUN", 14)
    monkeypatch.setattr(cg, "rhef_ranks", lambda image, *a, **k: np.clip(image, 0, 1))
    return b


ON = NrtSettings(prefix="staging/", lasco_fits=True)


def fill(archive, newest=NOW - timedelta(hours=1)):
    for i in range(5):
        archive(100 - i, *frame(newest - timedelta(days=i), streamer_deg=30.0 + 9 * i))


def test_a_still_is_published_under_the_prefix_with_its_own_time(archive, bucket, tmp_path):
    fill(archive)
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW) == ["lasco_c3"]  # no C2 in the archive
    assert sorted(bucket.files) == ["staging/1k/rhef_lasco_c3_1k.png", "staging/cal/lasco_c3_background.fits.gz",
                                    "staging/cal/lasco_c3_days.fits.gz",
                                    "staging/thumb/rhef_lasco_c3_thumb.png"]
    meta = bucket.meta["staging/1k/rhef_lasco_c3_1k.png"]
    assert meta["obs_end"] == "2026-12-29T22:30:00Z" and meta["src_etag"] == "00000100.fts"
    before = dict(bucket.files)
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW) == ["lasco_c3"]
    assert bucket.files == before  # an unchanged frame uploads nothing


def test_a_frame_with_holes_gives_way_to_the_one_before_it(archive, bucket, tmp_path):
    fill(archive)
    data, h = frame(NOW - timedelta(minutes=5))
    data[200:500] = 0
    archive(200, data, h)
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW) == ["lasco_c3"]
    assert bucket.meta["staging/1k/rhef_lasco_c3_1k.png"]["src_etag"] == "00000100.fts"


# --- the reader ---------------------------------------------------------------------------------------

REAL_INDEX = """23911417.fts    2026/12/29  23:12:33   C2    26.4   1024   1024     20      1  Orange  Clear   Normal       0.0000  4179
23911308.fts    2026/12/29  00:00:34   C2    25.5   1024   1024     20      1  Orange  Clear   Normal       0.0000  4179
a line that is not a frame
"""


def test_the_index_is_read_in_time_order():
    rows = lasco_fits.parse_index(REAL_INDEX, "x/")
    assert [r[0] for r in rows] == ["x/23911308.fts", "x/23911417.fts"]
    assert rows[1][1] == datetime(2026, 12, 29, 23, 12, 33, tzinfo=timezone.utc)
    assert lasco_fits.usable_rows("lasco_c2", rows) == rows and lasco_fits.usable_rows("lasco_c3", rows) == []


def test_a_dropped_connection_is_tried_again_and_a_404_is_not(monkeypatch, real_get):
    calls = []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise ConnectionResetError
        return b"ok"
    monkeypatch.setattr(lasco_fits.time, "sleep", lambda s: None)
    monkeypatch.setattr(lasco_fits, "_open", flaky)
    assert real_get("u", soon()) == b"ok" and len(calls) == 3

    def gone(url, timeout):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "no", None, None)
    monkeypatch.setattr(lasco_fits, "_open", gone)
    with pytest.raises(urllib.error.HTTPError):
        real_get("u", soon())
    assert len(calls) == 4


def test_a_dropout_keeps_the_fits_still_until_it_is_too_old(archive, bucket, tmp_path, monkeypatch):
    fill(archive)  # the frame is from an hour before NOW
    lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW)

    def down(url, deadline):
        raise ConnectionResetError
    monkeypatch.setattr(lasco_fits, "_get", down)
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW + timedelta(hours=4)) == ["lasco_c3"]
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW + timedelta(hours=6)) == []


def window(bucket, now=NOW, roll=-177.0, tmp=None):
    return lasco_stills.get_background(bucket, ON, "lasco_c3", roll, soon(), now, str(tmp))


def test_the_window_fills_over_runs_and_then_takes_one_new_day(archive, bucket, tmp_path, monkeypatch):
    fill(archive)
    monkeypatch.setattr(lasco_stills, "DAYS_PER_RUN", 2)
    monkeypatch.setattr(lasco_stills, "START_DAYS", 2)
    asked, real = [], lasco_fits.day_medians

    def counted(product_id, days, *a, **k):
        asked.append([f"{d:%m%d}" for d in days])
        return real(product_id, days, *a, **k)
    monkeypatch.setattr(lasco_fits, "day_medians", counted)
    with pytest.raises(ValueError, match="2 days in the background window"):
        window(bucket, tmp=tmp_path)
    first = window(bucket, tmp=tmp_path)
    assert asked == [["1228", "1227"], ["1226", "1225"]] and first.shape == (1024, 1024)
    for _ in range(6):  # the ten days the archive does not have are marked empty, once
        window(bucket, tmp=tmp_path)
    assert sum(asked, []) == sorted(set(sum(asked, [])), reverse=True) and len(sum(asked, [])) == 14
    asked.clear()
    archive(300, *frame(NOW + timedelta(minutes=20)))
    window(bucket, NOW + timedelta(days=1), tmp=tmp_path)
    assert asked == [["1229"]]


def test_an_empty_bucket_gets_a_still_on_its_first_run(archive, bucket, tmp_path, monkeypatch):
    fill(archive)
    monkeypatch.setattr(lasco_stills, "DAYS_PER_RUN", 2)
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW) == ["lasco_c3"]


def test_the_kept_background_is_the_made_one_to_half_a_step(archive, bucket, tmp_path):
    fill(archive)
    made, kept = window(bucket, tmp=tmp_path), window(bucket, tmp=tmp_path)
    assert np.nanmax(np.abs(made - kept)) <= lasco_stills.STEP * 0.51


def test_the_window_outlives_an_outage_but_not_a_flip_or_five_days(archive, bucket, tmp_path, monkeypatch):
    fill(archive)
    window(bucket, tmp=tmp_path)
    kept = dict(bucket.files)
    monkeypatch.setattr(lasco_fits, "day_medians", lambda *a, **k: {})
    assert window(bucket, NOW + timedelta(days=4), tmp=tmp_path).shape == (1024, 1024)
    for now, roll in ((NOW + timedelta(days=6), -177.0), (NOW, 3.0)):
        with pytest.raises(ValueError):
            window(bucket, now, roll, tmp_path)
    assert bucket.files == kept


def test_a_storage_error_does_not_start_the_window_again(archive, bucket, tmp_path, monkeypatch):
    fill(archive)
    window(bucket, tmp=tmp_path)
    kept = dict(bucket.files)
    monkeypatch.setattr(bucket, "download_file", lambda *a: (_ for _ in ()).throw(ConnectionError()))
    with pytest.raises(ConnectionError):
        window(bucket, tmp=tmp_path)
    assert bucket.files == kept


@pytest.mark.parametrize("case", ["old", "short window", "empty", "broken", "slow"])
def test_the_jpeg_takes_over_when_the_fits_cannot(case, archive, bucket, tmp_path, monkeypatch):
    if case == "old":
        fill(archive, NOW - timedelta(hours=7))
    elif case == "short window":
        archive(1, *frame(NOW - timedelta(hours=1)))
    elif case == "broken":
        monkeypatch.setattr(lasco_fits, "_get", lambda *a: b"not an index and not a FITS file")
    elif case == "slow":
        fill(archive)
        monkeypatch.setattr(lasco_stills, "TIME_LIMIT_S", -1)
    jpg = cv2.imencode(".jpg", np.full((64, 64, 3), 90, "uint8"))[1].tobytes()

    def fetch(url, path):
        with open(path, "wb") as fh:
            fh.write(jpg)
        return '"etag"', ""
    monkeypatch.setattr(passthrough, "_fetch", fetch)
    monkeypatch.setattr(lasco_stills, "datetime", type("D", (datetime,), {"now": classmethod(lambda c, tz=None: NOW)}))
    passthrough.publish_passthrough(str(tmp_path), ON)
    assert bucket.meta["staging/1k/rhef_lasco_c3_1k.png"]["src_url"] == passthrough.SOURCES["lasco_c3"]


def test_one_telescope_failing_is_tried_again_once_the_other_got_through(bucket, tmp_path, monkeypatch):
    calls = []

    def one(product_id, *a):
        calls.append(product_id)
        if down(calls):
            raise ConnectionResetError
        return True
    monkeypatch.setattr(lasco_stills, "publish_one", one)
    down = lambda c: len(c) == 1  # noqa: E731
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW) == ["lasco_c2", "lasco_c3"]
    assert calls == ["lasco_c2", "lasco_c3", "lasco_c2"]
    calls.clear()
    down = lambda c: True  # noqa: E731
    assert lasco_stills.publish_lasco_fits(str(tmp_path), ON, NOW) == [] and len(calls) == 2


def test_rhef_replaces_the_jpeg_unless_switched_off():
    assert NrtSettings().lasco_fits is NrtSettings.from_env({}).lasco_fits is True
    assert NrtSettings.from_env({"SUNBACK_PREFIX": "staging/"}).lasco_fits is True
    assert NrtSettings.from_env({"SUNBACK_LASCO_FITS": "1"}).lasco_fits is True
    assert NrtSettings.from_env({"SUNBACK_PREFIX": "staging/", "SUNBACK_LASCO_FITS": "0"}).lasco_fits is False


def test_nothing_is_fetched_while_off(monkeypatch, tmp_path):
    monkeypatch.setattr(lasco_fits, "_get", lambda *a: pytest.fail("fetched while off"))
    assert lasco_stills.publish_lasco_fits(str(tmp_path), NrtSettings(lasco_fits=False)) == []
