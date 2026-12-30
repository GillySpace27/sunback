"""Agency-rendered NRT stills served as they come (Phase 1 of the NRT coronagraph scope, 2026-12-15).

Each source below is a "latest" JPEG that its mission team renders and refreshes.
No RHEF or any other filter is applied to them, and the credit line in manifest.py
PASSTHROUGH names the source. LASCO C2 and C3 are drawn from FITS with RHEF first
(lasco_stills.py); their JPEG here is the backup for when that cannot be done. Each run downloads every
source, and uploads 1k/rhef_<id>_1k.png (the Lambda trigger) and the thumb only
when the source's ETag differs from the one stored on the current 1k still, so
an unchanged source never adds a duplicate frame to the 4-day queue.

`obstime` is the upload time, as for the AIA stills (CONTRACT.md); the source's
own Last-Modified goes under `src_modified`. Never raises: a source failing must
not stop a reducer run.
"""
import logging
import os
import urllib.request
from datetime import datetime, timezone

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SOURCES = {
    "lasco_c2": "https://soho.nascom.nasa.gov/data/realtime/c2/1024/latest.jpg",
    "lasco_c3": "https://soho.nascom.nasa.gov/data/realtime/c3/1024/latest.jpg",
    "ccor1": "https://services.swpc.noaa.gov/images/animations/ccor1/latest.jpg",
    "hmi_ic": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMIIC.jpg",
    "hmi_b": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMIB.jpg",
}
SIDE = 1024
THUMB_PX = 512


def square(img, side=SIDE):
    """Pad to a centred black square (CCOR-1 is 1024x960), then resize to side x side."""
    h, w = img.shape[:2]
    n = max(h, w)
    out = np.zeros((n, n) + img.shape[2:], dtype=img.dtype)
    y, x = (n - h) // 2, (n - w) // 2
    out[y:y + h, x:x + w] = img
    return out if n == side else cv2.resize(out, (side, side), interpolation=cv2.INTER_AREA)


def _fetch(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "sunback-nrt"})
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as fh:
        fh.write(r.read())
        return r.headers.get("ETag", ""), r.headers.get("Last-Modified", "")


def _stored_etag(client, bucket, key):
    try:
        return client.head_object(Bucket=bucket, Key=key).get("Metadata", {}).get("src_etag", "")
    except Exception:
        return ""  # no still yet


def publish_passthrough(work_dir, settings=None):
    """Upload every changed pass-through still. Returns the 1k keys written."""
    written = []
    try:
        from sunback.putter.AwsPutter import get_s3_client, upload_public
        from sunback.putter.lasco_stills import publish_lasco_fits
        from sunback.putter.serve_keys import s3_img_key, s3_thumb_key
        from sunback.settings import NrtSettings

        settings = settings if settings is not None else NrtSettings.from_env()
        os.makedirs(work_dir, exist_ok=True)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        from_fits = publish_lasco_fits(work_dir, settings)  # RHEF; the JPEG below is their backup
        for product_id, url in SOURCES.items():
            if product_id in from_fits:
                continue
            try:
                jpg = os.path.join(work_dir, f"{product_id}.jpg")
                etag, modified = _fetch(url, jpg)
                key = s3_img_key(product_id)
                if etag and etag == _stored_etag(get_s3_client(), settings.bucket, settings.prefixed(key)):
                    logger.info(f"passthrough: {product_id} unchanged ({etag})")
                    continue
                img = cv2.imread(jpg, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("not a decodable image")
                png = os.path.join(work_dir, f"{product_id}_1k.png")
                thumb = os.path.join(work_dir, f"{product_id}_thumb.png")
                cv2.imwrite(png, square(img))
                cv2.imwrite(thumb, square(img, THUMB_PX))
                meta = {"obstime": now, "src_etag": etag, "src_modified": modified, "src_url": url}
                upload_public(thumb, s3_thumb_key(product_id), "image/png", settings=settings)
                written.append(upload_public(png, key, "image/png", metadata=meta, settings=settings))
            except Exception as exc:  # one source failing never stops the others
                logger.warning(f"passthrough: {product_id} failed ({type(exc).__name__}: {exc})")
    except Exception as exc:
        logger.warning(f"passthrough: skipped ({type(exc).__name__}: {exc})")
    return written


if __name__ == "__main__":
    a = square(np.ones((960, 1024, 3), np.uint8))
    assert a.shape == (1024, 1024, 3) and a[0, 0, 0] == 0 and a[512, 512, 0] == 1
    assert square(np.ones((1024, 1024), np.uint8), 512).shape == (512, 512)
    print("ok")
