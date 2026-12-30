"""LASCO C2 and C3 stills from FITS with RHEF, in place of the mission's JPEGs (Gilly, 2026-12-30).

It writes the same keys as the JPEG route (``1k/rhef_lasco_c2_1k.png`` and so on) and returns the
ids it took care of; `passthrough.publish_passthrough` serves the mission's JPEG for every other
id, so a missing, old or broken FITS falls back by itself. ``SUNBACK_LASCO_FITS=0`` turns it off.

The background is the lowest daily median over two weeks. Each day's median is kept in the bucket
under ``cal/``, so NASA's archive is asked for a few frames of one new day, not for two weeks again.
"""
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MAX_AGE_H = 6.0             # chosen: an older newest frame hands the card back to the JPEG
WINDOW_DAYS = 14            # the archive keeps about this many
DAYS_PER_RUN = 2            # chosen: at most this many days are added to the window in one run
MIN_DAYS = 4                # chosen: fewer days in the window make no background, so no RHEF still
START_DAYS = 6              # chosen: asked for at once while the window is under MIN_DAYS, two to spare
START_EXTRA_S = 120.0       # chosen: added to that run's time limit
STALE_DAYS = 5              # chosen: with nothing newer than this in the window, no RHEF still
RESERVE_S = 30.0            # chosen: kept back from the window's reads to draw and upload the still
TIME_LIMIT_S = 120.0        # chosen, per telescope; the reducer's own limit is 20 minutes
STEP = 0.02                 # counts per second per stored unit: under the noise, and int16 packs small
MAX_LOOK = 6                # chosen: how many frames back to look past broken ones
# Judged by eye on real frames of 2026-12-29: a 4-day background cuts false dark lanes beside steady
# streamers, a 14-day one does not, and the ratio also clears the shadow either side of the C3 arm.
HOW = "ratio"
THUMB_PX = 512


def background_key(product_id):
    """The background in use. Not under 1k/, so the video Lambda never fires on it."""
    return f"cal/{product_id}_background.fits.gz"


def days_key(product_id):
    """The daily medians it is made from, one plane a day; read and written only when a day is added."""
    return f"cal/{product_id}_days.fits.gz"


def _load(client, settings, key, work_dir):
    """(array in counts per second, header) of a kept file, or (None, {}) when there is none.

    Any other trouble raises: taking it for "none" would start the window again over a good one.
    """
    from astropy.io import fits
    from botocore.exceptions import ClientError
    path = os.path.join(work_dir, "kept_" + os.path.basename(key))
    try:
        client.download_file(settings.bucket, settings.prefixed(key), path)
    except ClientError as exc:
        # S3 answers 403 for a missing key when the role may not list the bucket
        if exc.response.get("Error", {}).get("Code") in ("404", "403", "NoSuchKey"):
            return None, {}
        raise
    with fits.open(path) as hdul:
        raw = hdul[0].data
        return np.where(raw < 0, np.nan, raw * np.float32(STEP)).astype("float32"), hdul[0].header.copy()


def _keep(array, header, settings, key, work_dir):
    from astropy.io import fits

    from sunback.putter.AwsPutter import upload_public
    path = os.path.join(work_dir, os.path.basename(key))
    units = np.where(np.isfinite(array), np.clip(np.round(array / STEP), 0, 32767), -1).astype("int16")
    fits.PrimaryHDU(units, fits.Header(header)).writeto(path, overwrite=True)
    upload_public(path, key, "application/gzip", cache_control="no-cache", settings=settings)


def get_background(client, settings, product_id, roll, deadline, now, work_dir):
    """The background for this roll, after adding up to DAYS_PER_RUN days the window still lacks.

    The window is the WINDOW_DAYS complete UTC days before `now`. An empty one asks for START_DAYS at
    once, so the first run can draw a still; it fills over the next runs, then takes one new day a day. When NASA cannot be read, the window as it stands still serves.
    """
    from sunback.fetcher.lasco_fits import day_medians
    from sunback.processor.coronagraph import MAX_ROLL_DIFF_DEG, build_background, roll_difference

    window = [now - timedelta(days=b) for b in range(1, WINDOW_DAYS + 1)]
    names = [f"{d:%Y%m%d}" for d in window]
    array, head = _load(client, settings, background_key(product_id), work_dir)
    if array is None or roll_difference(float(head["ROLL"]), roll) > MAX_ROLL_DIFF_DEG:
        array, have, empty = None, [], []  # nothing kept, or SOHO has turned over since: start again
    else:
        have, empty = str(head["DAYS"]).split(), str(head["EMPTY"]).split()
    lacking = [d for d, n in zip(window, names) if n not in have and n not in empty]
    if len(have) < MIN_DAYS:
        lacking, deadline = lacking[:START_DAYS], deadline + START_EXTRA_S
    else:
        lacking = lacking[:DAYS_PER_RUN]
    added = day_medians(product_id, lacking, roll, deadline - RESERVE_S) if lacking else {}
    if added:
        planes = {}
        if have:
            cube, cube_head = _load(client, settings, days_key(product_id), work_dir)
            if cube is not None and str(cube_head["DAYS"]).split() == have:
                planes = dict(zip(have, cube))
        planes.update({n: m for n, m in added.items() if m is not None})
        planes = {n: planes[n] for n in sorted(planes) if n in names}
        empty = sorted({n for n in empty if n in names} | {n for n, m in added.items() if m is None})
        have = list(planes)
        if have:
            array = build_background(list(planes.values()))
            kept = [("ROLL", roll, "CROTA1 of the frames, deg"), ("DAYS", " ".join(have)),
                    ("EMPTY", " ".join(empty)), ("BUNIT", f"{STEP} DN/s", "-1 is no data")]
            _keep(np.stack(list(planes.values())), kept, settings, days_key(product_id), work_dir)
            _keep(array, kept, settings, background_key(product_id), work_dir)
    if len(have) < MIN_DAYS:
        raise ValueError(f"{len(have)} days in the background window so far, {MIN_DAYS} needed")
    if max(have) < min(names[:STALE_DAYS]):
        raise ValueError(f"no day newer than {max(have)} in the background window")
    return array


def _holding(product_id, settings, now):
    """True while the still on show came from FITS and is under MAX_AGE_H old.

    A dropped connection then leaves it up, so the card and its movie do not flip to the JPEG and back.
    """
    from sunback.putter.AwsPutter import get_s3_client
    from sunback.putter.serve_keys import s3_img_key
    try:
        meta = get_s3_client().head_object(Bucket=settings.bucket,
                                           Key=settings.prefixed(s3_img_key(product_id)))["Metadata"]
        if not meta.get("src_etag", "").endswith(".fts"):
            return False
        seen = datetime.strptime(meta["obs_end"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return (now - seen).total_seconds() <= MAX_AGE_H * 3600
    except Exception:
        return False


def publish_one(product_id, work_dir, settings, now, deadline):
    """True when the FITS route holds this card (published now, or already up to date)."""
    from sunback.fetcher.lasco_fits import newest_first, read_frame
    from sunback.processor import coronagraph
    from sunback.putter.AwsPutter import get_s3_client, upload_public
    from sunback.putter.passthrough import _stored_etag
    from sunback.putter.serve_keys import s3_img_key, s3_thumb_key

    client = get_s3_client()
    key = s3_img_key(product_id)
    on_show = _stored_etag(client, settings.bucket, settings.prefixed(key))
    background = None
    for url, when in newest_first(product_id, deadline, now)[:MAX_LOOK]:
        age_h = (now - when).total_seconds() / 3600
        if age_h > MAX_AGE_H:
            logger.warning(f"lasco: newest usable {product_id} FITS is {age_h:.1f} h old; using the JPEG")
            return False
        name = url.rsplit("/", 1)[-1]
        if name == on_show:
            logger.info(f"lasco: {product_id} unchanged ({name})")
            return True
        data, header = read_frame(url, deadline)
        reason = coronagraph.why_unusable(header, coronagraph.INSTRUMENTS[product_id])
        if reason:
            logger.info(f"lasco: skipping {name} ({reason})")
            continue
        if background is None:
            background = get_background(client, settings, product_id, float(header["CROTA1"]), deadline, now, work_dir)
        try:
            still = coronagraph.render(data, header, product_id, background, HOW)
        except ValueError as exc:  # blocks missing: try the frame before it
            logger.info(f"lasco: skipping {name} ({exc})")
            continue
        png = os.path.join(work_dir, f"{product_id}_fits_1k.png")
        thumb = os.path.join(work_dir, f"{product_id}_fits_thumb.png")
        cv2.imwrite(png, still)
        cv2.imwrite(thumb, cv2.resize(still, (THUMB_PX, THUMB_PX), interpolation=cv2.INTER_AREA))
        stamp = f"{when:%Y-%m-%dT%H:%M:%SZ}"
        meta = {"obstime": f"{now:%Y-%m-%dT%H:%M:%SZ}", "obs_start": stamp, "obs_end": stamp,
                "src_etag": name, "src_url": url}
        upload_public(thumb, s3_thumb_key(product_id), "image/png", settings=settings)
        upload_public(png, key, "image/png", metadata=meta, settings=settings)
        logger.info(f"lasco: {product_id} from {name}, {age_h:.1f} h old")
        return True
    logger.warning(f"lasco: no usable {product_id} FITS; using the JPEG")
    return False


def publish_lasco_fits(work_dir, settings, now=None):
    """Ids served from FITS this run. Never raises; anything not returned is the JPEG route's."""
    if not settings.lasco_fits:
        return []
    os.makedirs(work_dir, exist_ok=True)
    now = now or datetime.now(timezone.utc)

    def attempt(product_id):
        """publish_one's answer, or None when it failed."""
        began = time.monotonic()
        try:
            return publish_one(product_id, work_dir, settings, now, began + TIME_LIMIT_S)
        except Exception as exc:
            logger.warning(f"lasco: {product_id} from FITS failed ({type(exc).__name__}: {exc})")
        finally:
            logger.info(f"lasco: {product_id} took {time.monotonic() - began:.1f} s")

    got = {product_id: attempt(product_id) for product_id in ("lasco_c2", "lasco_c3")}
    failed = [product_id for product_id, ok in got.items() if ok is None]
    if len(failed) == 1:  # the other one got a connection open: use it (staging run of 2026-12-30)
        got[failed[0]] = attempt(failed[0])
    for product_id, ok in got.items():
        if ok is None:
            got[product_id] = _holding(product_id, settings, now)
            logger.warning(f"lasco: {product_id}: {'keeping the last FITS still' if got[product_id] else 'using the JPEG'}")
    return [product_id for product_id, ok in got.items() if ok]
