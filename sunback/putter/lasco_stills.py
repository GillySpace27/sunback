"""LASCO C2 and C3 stills from FITS with RHEF, in place of the mission's JPEGs (draft, off by default).

Runs only when ``NrtSettings.lasco_fits`` is on: always under a staging prefix, in production only
with ``SUNBACK_LASCO_FITS=1``. It writes the same keys as the JPEG route (``1k/rhef_lasco_c2_1k.png``
and so on) and returns the ids it took care of; `passthrough.publish_passthrough` serves the JPEG
for every other id, so a missing, old or broken FITS falls back by itself.

The background is rebuilt at most once a day and kept in the bucket under ``cal/``.
"""
import logging
import os
import time
from datetime import datetime, timezone

import cv2

logger = logging.getLogger(__name__)

MAX_AGE_H = 6.0             # chosen: an older newest frame hands the card back to the JPEG
BACKGROUND_AGE_H = 24.0     # chosen: rebuild daily
STALE_AGE_H = 72.0          # chosen: how old a stored background may get while the rebuild keeps failing
MIN_DAYS = 4                # chosen: fewer days in the window make no background, so no RHEF still
RESERVE_S = 20.0            # chosen: kept back from a background rebuild to draw and upload the still
TIME_LIMIT_S = 240.0        # per telescope; the reducer's own limit is 20 minutes
MAX_LOOK = 6                # chosen: how many frames back to look past broken ones
# Judged by eye on real frames of 2026-12-29: a 4-day background cuts false dark lanes beside steady
# streamers, a 14-day one does not, and the ratio also clears the shadow either side of the C3 arm.
HOW = "ratio"
THUMB_PX = 512


def background_key(product_id):
    """Not under 1k/, so the video Lambda never fires on it."""
    return f"cal/{product_id}_background.fits.gz"


def _stored_background(client, settings, product_id, work_dir):
    """(array, header) kept by an earlier run, or None."""
    from astropy.io import fits
    path = os.path.join(work_dir, f"{product_id}_background_stored.fits.gz")
    try:
        client.download_file(settings.bucket, settings.prefixed(background_key(product_id)), path)
        with fits.open(path) as hdul:
            return hdul[0].data.astype("float32"), hdul[0].header.copy()
    except Exception as exc:
        logger.info(f"lasco: no stored {product_id} background ({type(exc).__name__})")
        return None


def _good_for(header, roll, now, hours):
    from sunback.processor.coronagraph import MAX_ROLL_DIFF_DEG, roll_difference
    built = datetime.fromisoformat(header["BUILT"]).replace(tzinfo=timezone.utc)
    return ((now - built).total_seconds() < hours * 3600
            and roll_difference(float(header["ROLL"]), roll) <= MAX_ROLL_DIFF_DEG)


def get_background(client, settings, product_id, roll, deadline, now, work_dir):
    """The stored background when it is under a day old and at this roll, else a new one (stored).

    When the archive is too slow for a rebuild, a stored one up to STALE_AGE_H old still serves.
    """
    from astropy.io import fits

    from sunback.fetcher.lasco_fits import background_rates
    from sunback.processor.coronagraph import build_background
    from sunback.putter.AwsPutter import upload_public

    stored = _stored_background(client, settings, product_id, work_dir)
    if stored and _good_for(stored[1], roll, now, BACKGROUND_AGE_H):
        return stored[0]
    try:
        rates = background_rates(product_id, roll, deadline - RESERVE_S, now)
        if len(rates) < MIN_DAYS:
            raise ValueError(f"only {len(rates)} days at this roll, {MIN_DAYS} needed for a background")
    except Exception as exc:
        if stored and _good_for(stored[1], roll, now, STALE_AGE_H):
            logger.warning(f"lasco: keeping the stored {product_id} background ({type(exc).__name__}: {exc})")
            return stored[0]
        raise
    array = build_background(rates)
    header = fits.Header([("BUILT", f"{now:%Y-%m-%dT%H:%M:%S}", "UTC"), ("ROLL", roll, "CROTA1 of the frames, deg"),
                          ("NDAYS", len(rates)), ("NFRAMES", sum(map(len, rates.values()))),
                          ("BUNIT", "DN/s"), ("METHOD", "minimum of daily medians")])
    path = os.path.join(work_dir, f"{product_id}_background.fits.gz")
    fits.PrimaryHDU(array.astype("float32"), header).writeto(path, overwrite=True)
    upload_public(path, background_key(product_id), "application/gzip", cache_control="no-cache", settings=settings)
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
    done = []
    if not settings.lasco_fits:
        return done
    os.makedirs(work_dir, exist_ok=True)
    now = now or datetime.now(timezone.utc)
    for product_id in ("lasco_c2", "lasco_c3"):
        began = time.monotonic()
        try:
            if publish_one(product_id, work_dir, settings, now, began + TIME_LIMIT_S):
                done.append(product_id)
        except Exception as exc:
            held = _holding(product_id, settings, now)
            logger.warning(f"lasco: {product_id} from FITS failed, {'keeping the last one' if held else 'using the JPEG'}"
                           f" ({type(exc).__name__}: {exc})")
            if held:
                done.append(product_id)
        logger.info(f"lasco: {product_id} took {time.monotonic() - began:.1f} s")
    return done
