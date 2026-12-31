"""AWS Lambda: build the 4-day 1k timelapse video when a new 1k still lands.

Trigger: S3 ``ObjectCreated`` on prefix ``1k/`` suffix ``.png`` in the
``the-sun-now`` bucket (same region as this Lambda, so S3<->Lambda transfer is free).

Per invocation (one product):
  1. read the new 1k still's observation time (object metadata ``obstime``, else
     the event time) and copy it into the frame queue at frames/<prod>/<ts>_1k.png
  2. prune the queue by age (keep ~97h; robust to double-firing triggers)
  3. download the queue, ffmpeg -> video/rhef_<prod>_1k.mp4 at FPS
  4. upload the video and write manifest/<prod>.json
  5. rebuild manifest/index.json from every fragment
  6. (off unless JOINED_MOVIE is "staging" or "on") on one 171 trigger after the AIA movies were
     rebuilt, put the nine of them side by side in one movie (_build_joined)

Every video and still also gets an immutable copy under v/<prod>/<stamp>, named
by the newest frame it contains. Those never change once written, so a CDN can
hold them for a year and a reader can tell "new" from the name alone. The fixed
keys are still written exactly as before for the landing page and old clients.

Pure logic (queue/manifest/keys) is unit-tested in sunback/__tests__; this module
is the I/O shell and is verified by deploying against a staging prefix.
"""
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

from .frame_queue import (
    align_movies,
    build_grid_sequence,
    frame_key_for,
    select_stale_frames,
)
from .manifest import (
    IMMUTABLE,
    INDEX_EXTRA_KEYS,
    JOINED_COLS,
    JOINED_IDS,
    JOINED_KEY,
    JOINED_MANIFEST_KEY,
    JOINED_TILE,
    PASSTHROUGH,
    credit_for,
    source_for,
    AIA_IDS,
    INDEX_KEY,
    PRODUCTS,
    STAGING_PREFIX,
    STATUS_KEY,
    build_index,
    build_joined_manifest,
    build_manifest_fragment,
    build_status,
    compact_stamp,
    fits_key,
    joined_versioned_key,
    manifest_key,
    product_from_1k_key,
    raw1k_key,
    split_staging_prefix,
    versioned_still_key,
    versioned_video_key,
    video_key,
)

# --- Tunables (env-overridable) ---------------------------------------------
BUCKET = os.environ.get("SUN_BUCKET", "the-sun-now")
FPS = int(os.environ.get("VIDEO_FPS", "18"))
FRAME_WINDOW = int(os.environ.get("FRAME_WINDOW", "288"))  # 96h * 3/hr (grid slots)
GRID_CADENCE_S = int(os.environ.get("GRID_CADENCE_S", "1200"))  # 20 min grid
PRUNE_WINDOW_S = int(os.environ.get("PRUNE_WINDOW_S", str(97 * 3600)))  # keep ~97h
# Rebuild the (4-day) video at most this often per product. Frames are still
# appended + pruned on every trigger; only the expensive ffmpeg re-encode is
# throttled: a 4-day timelapse that is up to two hours stale still reads as current,
# and encode time grows with the window (a rebuild downloads and encodes every frame).
BUILD_THROTTLE_S = int(os.environ.get("BUILD_THROTTLE_S", "7200"))  # 2 h
FFMPEG = os.environ.get("FFMPEG_PATH", "/opt/bin/ffmpeg")  # from the ffmpeg layer
X264_PRESET = os.environ.get("X264_PRESET", "veryfast")  # was implicit 'medium'
# The joined movie of the nine AIA channels: "off" does nothing (the default), "staging" reads the
# public movies and writes only under staging/, "on" writes the public keys.
JOINED_MOVIE = os.environ.get("JOINED_MOVIE", "off")
JOINED_CRF = 30             # about 16 MB for 4 days (measured 2026-12-31)
JOINED_NEEDS_S = 240        # do not start with less of the invocation left than this
JOINED_TRY_FOR_S = 3600     # stop trying this long after 171 was rebuilt, so a failure costs 3 tries at most
# ----------------------------------------------------------------------------

s3 = boto3.client("s3")

_OBSTIME_FALLBACK_RE = re.compile(r"(\d{8}T\d{6})")


def _obstime_for(bucket, key, event_time):
    """(observation timestamp, user metadata) for the new still: metadata, else event time.

    SB-9: the reducer also sends obstime_source, obs_start, obs_end, tint_n,
    tint_m and, once RH-3 stamps exist, rhef_stamp.
    """
    head = s3.head_object(Bucket=bucket, Key=key)
    meta = head.get("Metadata", {})
    if "obstime" in meta:
        return meta["obstime"], meta
    # event_time like 2026-06-24T20:20:31.123Z -> compact
    return re.sub(r"[-:]", "", event_time).split(".")[0], meta


def _list_queue(product, key_prefix=""):
    prefix = f"{key_prefix}frames/{product}/"
    keys = []
    token = None
    while True:
        kw = {"Bucket": BUCKET, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in resp.get("Contents", [])]
        if not resp.get("IsTruncated"):
            break
        token = resp["NextContinuationToken"]
    return keys


_STAMP_RE = re.compile(r"[\x20-\x7e]{1,400}")


def _mp4_metadata_args(product, seq, n_frames, integration, stamp=None):
    """SB-9 ffmpeg -metadata arguments (decision A4).

    ``comment`` is the RH-3 stamp string, the human line, and only when the
    reducer sent one (one printable ASCII line). The JSON lives in the separate
    ``sunback_provenance`` tag. ``creation_time`` is the newest frame's time.
    SU-18: ``description`` is the credit line (spec/provenance.md, MP4).
    """
    info = {"product": product, "first": _iso(compact_stamp(seq[0])),
            "through": _iso(compact_stamp(seq[-1])), "slots": len(seq), "frames": n_frames,
            "fps": FPS, "cadence_s": GRID_CADENCE_S, "integration": integration or {},
            "source": source_for(product)}
    args = []
    if stamp and _STAMP_RE.fullmatch(stamp):
        args += ["-metadata", "comment=" + stamp]
    args += ["-metadata", "sunback_provenance=" + json.dumps(info, separators=(",", ":")),
             "-metadata", "creation_time=" + _iso(compact_stamp(seq[-1])),
             "-metadata", "description=" + credit_for(product)]
    return args


def _valid_stamp(stamp):
    """The stamp when it is one printable ASCII line (as the comment tag takes it), else None."""
    return stamp if stamp and _STAMP_RE.fullmatch(stamp) else None


def _build_video(product, frame_keys, workdir, integration=None, stamp=None):
    """Snap frames to a uniform 20-min grid (holding through gaps), then ffmpeg.

    Returns (mp4_path, n_unique_real_frames). The video has one slot per grid step
    so playback advances at a constant rate regardless of when the reducer ran.
    """
    seq = build_grid_sequence(frame_keys, cadence_s=GRID_CADENCE_S, max_slots=FRAME_WINDOW)
    if not seq:
        return None, 0
    # download each distinct real frame once; held slots reuse the same local file
    local_of = {}
    for key in dict.fromkeys(seq):
        local = os.path.join(workdir, key.replace("/", "_"))
        s3.download_file(BUCKET, key, local)
        local_of[key] = local
    list_path = os.path.join(workdir, "frames.txt")
    with open(list_path, "w") as fp:
        for key in seq:  # one line per grid slot (repeats = held frames)
            fp.write(f"file '{local_of[key]}'\n")
    out_path = os.path.join(workdir, f"{product}.mp4")
    subprocess.run(
        [
            FFMPEG, "-y", "-r", str(FPS), "-f", "concat", "-safe", "0",
            "-i", list_path, "-c:v", "libx264", "-preset", X264_PRESET,
            "-pix_fmt", "yuv420p",
            # Say what the colours are. Untagged H.264 leaves every player to
            # guess range and matrix, and WebKit's first render path and its
            # later one guess differently: the same clip looked right on first
            # play and oversaturated on every play after a src change
            # (Heliograph, 2026-09-12). Tagging removes the guess.
            "-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-color_range", "tv", "-colorspace", "bt709",
            # use_metadata_tags: without it the mov muxer drops tags it has no atom for
            # (the custom sunback_provenance tag); known tags are still written.
            "-movflags", "+faststart+use_metadata_tags",
            *_mp4_metadata_args(product, seq, len(local_of), integration, stamp), out_path,
        ],
        check=True,
        capture_output=True,
    )
    return out_path, len(local_of)


def _slots_in(path):
    """Slots in a movie, from the duration ffmpeg prints (one frame a slot, as readers count them)."""
    out = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if not m:
        raise RuntimeError(f"no duration in {os.path.basename(path)}")
    return round((int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])) * FPS)


def _joined_args(paths, first, n, out_path):
    """ffmpeg arguments: the same n slots of every movie, tiled, black outside each tile's circle.

    The circle takes out the clock and settings printed in the stills' corners. A key frame
    every second and no B-frames keep a scrubber quick.
    """
    t, cols = JOINED_TILE, JOINED_COLS
    side = f"{t * cols}x{t * -(-len(paths) // cols)}"
    tiles = "".join(f"[{i}:v]trim=start_frame={a}:end_frame={a + n},setpts=PTS-STARTPTS,scale={t}:{t}:flags=area[t{i}];"
                    for i, a in enumerate(first))
    layout = "|".join(f"{(i % cols) * t}_{(i // cols) * t}" for i in range(len(paths)))
    mask = (f"color=black:s={side}:r={FPS}:d={1 / FPS:.4f},format=yuva420p,"
            f"geq=lum=16:cb=128:cr=128:a='if(gt(hypot(mod(X,{t})-{t / 2 - .5},mod(Y,{t})-{t / 2 - .5}),{t / 2 - .5}),255,0)'")
    graph = (tiles + "".join(f"[t{i}]" for i in range(len(paths))) + f"xstack=inputs={len(paths)}:layout={layout}[x];"
             f"[x][{len(paths)}:v]overlay=eof_action=repeat:format=yuv420,"
             "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[v]")
    inputs = [arg for p in paths for arg in ("-i", p)]
    return [FFMPEG, "-y", *inputs, "-f", "lavfi", "-i", mask, "-filter_complex", graph, "-map", "[v]",
            "-frames:v", str(n), "-r", str(FPS), "-c:v", "libx264", "-preset", X264_PRESET, "-crf", str(JOINED_CRF),
            "-g", str(FPS), "-bf", "0", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
            "-movflags", "+faststart", "-metadata", "description=" + credit_for(JOINED_IDS[0]), out_path]


def _build_joined(prefix="", left_s=None):
    """Put the nine AIA movies side by side when all have moved on. Returns the new stamp, or None.

    Reads each movie's immutable copy, so a rebuild part way through changes nothing. The movie
    ends at the oldest of the nine newest frames; channels rebuilt at different moments are
    lined up by time, so a late channel makes the movie end earlier, never out of step.
    """
    if JOINED_MOVIE not in ("staging", "on"):
        return None
    out = STAGING_PREFIX if JOINED_MOVIE == "staging" else prefix
    stamps = [_last_build(p, prefix)[1] for p in JOINED_IDS]
    if not all(stamps):
        return None
    through = min(stamps)
    try:
        done = s3.head_object(Bucket=BUCKET, Key=out + JOINED_KEY).get("Metadata", {}).get("through", "")
    except ClientError:
        done = ""
    if through <= done:
        return None          # some channel is still to be rebuilt this round
    if left_s and left_s() < JOINED_NEEDS_S:
        print(f"joined movie: {left_s():.0f} s left, not started")
        return None
    with tempfile.TemporaryDirectory() as workdir:
        paths = []
        for product, stamp in zip(JOINED_IDS, stamps):
            paths.append(os.path.join(workdir, product + ".mp4"))
            s3.download_file(BUCKET, prefix + versioned_video_key(product, stamp), paths[-1])
        first, n = align_movies([(s, _slots_in(p)) for s, p in zip(stamps, paths)], GRID_CADENCE_S)
        if n < 2:
            print("joined movie: the nine movies share no stretch of time")
            return None
        path = os.path.join(workdir, "joined.mp4")
        subprocess.run(_joined_args(paths, first, n, path), check=True, capture_output=True,
                       timeout=max(1, left_s() - 20) if left_s else None)
        args = {"ACL": "public-read", "ContentType": "video/mp4", "ContentDisposition": "inline"}
        s3.upload_file(path, BUCKET, out + joined_versioned_key(through),
                       ExtraArgs={**args, "CacheControl": IMMUTABLE})
        s3.upload_file(path, BUCKET, out + JOINED_KEY, ExtraArgs={**args, "Metadata": {"through": through}})
        doc = build_joined_manifest(_iso(through), n, FPS, GRID_CADENCE_S, os.path.getsize(path))
    s3.put_object(Bucket=BUCKET, Key=out + JOINED_MANIFEST_KEY, Body=json.dumps(doc).encode("utf-8"),
                  ACL="public-read", ContentType="application/json", CacheControl="no-cache")
    return through


def _last_build(product, prefix=""):
    """(age in seconds, newest-frame stamp) of the current video, or (None, None).

    A video built before versioned keys carries no stamp; the caller treats that
    as due, so every product gains its versioned copy on its next trigger.
    """
    try:
        head = s3.head_object(Bucket=BUCKET, Key=prefix + video_key(product))
    except ClientError:
        return None, None
    age = (datetime.now(timezone.utc) - head["LastModified"]).total_seconds()
    return age, head.get("Metadata", {}).get("through")


def _raw_view(product, prefix=""):
    """SB-16: the raw view's key when the reducer has published one for this AIA single, else None."""
    if product not in AIA_IDS:
        return None
    try:
        s3.head_object(Bucket=BUCKET, Key=prefix + raw1k_key(product))
    except ClientError:
        return None
    return raw1k_key(product)


def _fits_download(product, prefix=""):
    """SB-17: (key, size in bytes) of the published FITS for this AIA single, else (None, None)."""
    if product not in AIA_IDS:
        return None, None
    try:
        head = s3.head_object(Bucket=BUCKET, Key=prefix + fits_key(product))
    except ClientError:
        return None, None
    size = head.get("ContentLength")
    return fits_key(product), (int(size) if isinstance(size, int) else None)


def _write_index(prefix=""):
    """Rebuild manifest/index.json from every product's fragment.

    ponytail: concurrent invocations each rewrite the whole index, so the last
    writer can miss another product's update from the same moment. The next
    trigger (20 min) repairs it and readers poll daily; upgrade to a conditional
    PUT (If-Match) if that ever stops being true.
    """
    fragments = []
    for p in PRODUCTS:
        try:
            body = s3.get_object(Bucket=BUCKET, Key=prefix + manifest_key(p["id"]))["Body"].read()
            fragments.append(json.loads(body))
        except (ClientError, ValueError):
            continue  # never built yet: absent from the index, not an error
    extras = {}
    for name, extra_key in INDEX_EXTRA_KEYS.items():
        try:
            extras[name] = json.loads(s3.get_object(Bucket=BUCKET, Key=prefix + extra_key)["Body"].read())
        except (ClientError, ValueError):
            continue  # not published yet: the field is simply absent
    now = datetime.now(timezone.utc)
    generated = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    s3.put_object(
        Bucket=BUCKET, Key=prefix + INDEX_KEY,
        Body=json.dumps(build_index(fragments, generated, extras)).encode("utf-8"),
        ACL="public-read", ContentType="application/json",
        CacheControl="public, max-age=300",
    )
    # SB-8: small public freshness summary; same last-writer-wins race as the
    # index, repaired by the next trigger.
    s3.put_object(
        Bucket=BUCKET, Key=prefix + STATUS_KEY,
        Body=json.dumps(build_status(fragments, generated, now)).encode("utf-8"),
        ACL="public-read", ContentType="application/json",
        CacheControl="public, max-age=60",
    )


def _process_one(product, trigger_key, obstime, prefix="", meta=None, left_s=None):
    # 1. add the new still to the queue (prefix is "" in production, "staging/" on a staging invoke)
    new_frame_key = prefix + frame_key_for(product, obstime)
    s3.copy_object(
        Bucket=BUCKET,
        CopySource={"Bucket": BUCKET, "Key": trigger_key},
        Key=new_frame_key,
        MetadataDirective="COPY",
    )

    # 2. prune by AGE (keep a fixed 96h+margin window, robust to double-firing)
    queue = _list_queue(product, prefix)
    # SB-8: staging frames are never pruned by code (delete nothing); a
    # Gilly-approved lifecycle rule on staging/ is the only cleanup path.
    stale = set(select_stale_frames(queue, PRUNE_WINDOW_S)) if not prefix else set()
    for key in stale:
        s3.delete_object(Bucket=BUCKET, Key=key)
    queue = [k for k in queue if k not in stale]
    if new_frame_key not in queue:
        queue.append(new_frame_key)

    # 2b. an immutable public copy of the still (server-side, no bytes through here)
    still_v = versioned_still_key(product, compact_stamp(new_frame_key))
    s3.copy_object(
        Bucket=BUCKET, CopySource={"Bucket": BUCKET, "Key": new_frame_key}, Key=prefix + still_v,
        MetadataDirective="REPLACE", ContentType="image/png", CacheControl=IMMUTABLE,
        ACL="public-read",
    )

    # 3. rebuild the video — but only if we haven't within BUILD_THROTTLE_S.
    #    The frame is already captured (step 1) and the queue is pruned (step 2),
    #    so skipping the encode loses nothing; the 4-day timelapse just refreshes
    #    every ~2h instead of every 20 min. The distinct-frame count is cheap to
    #    compute (no downloads) so the manifest stays accurate either way.
    seq = build_grid_sequence(queue, cadence_s=GRID_CADENCE_S, max_slots=FRAME_WINDOW)
    frame_count = len(set(seq))
    age, through = _last_build(product, prefix)
    if age is None or through is None or age >= BUILD_THROTTLE_S:
        with tempfile.TemporaryDirectory() as workdir:
            video_path, frame_count = _build_video(product, queue, workdir, _integration_for(product),
                                                   (meta or {}).get("rhef_stamp"))
            through = compact_stamp(seq[-1])
            args = {"ACL": "public-read", "ContentType": "video/mp4",
                    "ContentDisposition": "inline"}
            # Versioned first: if the fixed upload then fails, the fragment is not
            # rewritten and still names the previous versioned copy, which exists.
            s3.upload_file(video_path, BUCKET, prefix + versioned_video_key(product, through),
                           ExtraArgs={**args, "CacheControl": IMMUTABLE})
            s3.upload_file(video_path, BUCKET, prefix + video_key(product),
                           ExtraArgs={**args, "Metadata": {"through": through}})

    # 4b. write the manifest fragment (every trigger — keeps the card's
    #     "updated Xm ago" live even when the video encode was throttled)
    fits, fits_bytes = _fits_download(product, prefix)
    fragment = build_manifest_fragment(
        product,
        updated=_iso(obstime),
        frame_count=frame_count,
        integration=_integration_for(product),
        video_v=versioned_video_key(product, through),
        still_v=still_v,
        through=_iso(through),
        obs_start=(meta or {}).get("obs_start") or None,
        obs_end=(meta or {}).get("obs_end") or None,
        raw1k=_raw_view(product, prefix),
        rhef=_valid_stamp((meta or {}).get("rhef_stamp")),
        credit=credit_for(product),
        fits=fits,
        fits_bytes=fits_bytes,
    )
    s3.put_object(
        Bucket=BUCKET, Key=prefix + manifest_key(product),
        Body=json.dumps(fragment).encode("utf-8"),
        ACL="public-read", ContentType="application/json",
        CacheControl="no-cache",
    )
    _write_index(prefix)

    # 6. the joined movie. One product asks for it, so two invocations never build it at once, and
    #    only on a trigger that did not rebuild 171, so the encode has the whole invocation. It is
    #    an extra: a failure is logged and leaves the last joined movie and this product untouched.
    if product == "171" and age is not None and age < min(BUILD_THROTTLE_S, JOINED_TRY_FOR_S):
        try:
            _build_joined(prefix, left_s)
        except Exception as exc:
            print(f"joined movie failed: {exc!r}")
    return fragment


def _integration_for(product):
    """Pass-through stills are single agency frames, never integrated."""
    return {"frames": 1, "method": "none"} if product in PASSTHROUGH else _integration()


def _integration():
    return {
        "frames": int(os.environ.get("INTEGRATION_FRAMES", "5")),
        "method": os.environ.get("INTEGRATION_METHOD", "median"),
    }


def _iso(compact):
    """20260624T202000 -> 2026-06-24T20:20:00Z (best-effort; pass-through if already ISO)."""
    m = _OBSTIME_FALLBACK_RE.search(compact)
    if not m:
        return compact
    c = m.group(1)
    return f"{c[0:4]}-{c[4:6]}-{c[6:8]}T{c[9:11]}:{c[11:13]}:{c[13:15]}Z"


def handler(event, context):
    """Process every record; one failure no longer stops the rest (SB-8).

    After the loop, any failure is raised once so the invocation counts as an
    Error (alarm) and S3's async retry and on-failure destination see it.
    """
    results = []
    failed = []
    left_s = (lambda: context.get_remaining_time_in_millis() / 1000) if context else None
    for record in event.get("Records", []):
        key = record.get("s3", {}).get("object", {}).get("key", "")
        try:
            prefix, rel_key = split_staging_prefix(key)
            product = product_from_1k_key(rel_key)
            if product is None:
                continue  # not a 1k still we care about
            event_time = record.get("eventTime", "")
            obstime, meta = _obstime_for(BUCKET, key, event_time)
            results.append(_process_one(product, key, obstime, prefix, meta, left_s))
        except Exception as exc:  # isolate: log the key, keep going
            print(f"record failed: {key}: {exc!r}")
            failed.append(key)
    if failed:
        raise RuntimeError(f"{len(failed)} record(s) failed: {failed}")
    return {"processed": [r["id"] for r in results]}
