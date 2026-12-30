"""Recent SOHO/LASCO level 0.5 FITS from NASA's SDAC (draft, off by default).

Layout: ``level_05/YYMMDD/c2/NNNNNNNN.fts``, a rolling window of about two weeks, one folder per UTC
day. Each folder has ``img_hdr.txt``, one line per frame with its time, exposure, size, filter and
polarizer, so frames are chosen without opening them.

The server is slow and drops connections: on 2026-12-30 a 13 KB file took 11 to 19 s and a 2 MB
frame 4 to 11 s (measured), and after about 160 frames in 20 minutes it refused every connection.
So ask it for little: files come a few at a time, a failed request is tried again after a pause,
no day is read twice (lasco_stills.py keeps each day's median) and every call takes a deadline.
"""
import io
import logging
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from sunback.processor.coronagraph import (
    INSTRUMENTS, MAX_ROLL_DIFF_DEG, count_rate, median_frame, roll_difference, why_unusable)

logger = logging.getLogger(__name__)

BASE = "https://umbra.nascom.nasa.gov/pub/lasco/lastimage/level_05"
WAITS_S = (2, 5, 10, 20)    # chosen: pauses between tries of one file
TOGETHER = 3                # chosen: requests in flight at once; more made the server drop connections


class OutOfTime(Exception):
    """The deadline passed; the caller falls back."""


def _open(url, timeout):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sunback-nrt"}),
                                timeout=timeout) as r:
        return r.read()


def _get(url, deadline):
    """The file's bytes. A dropped connection or a 5xx is tried again; a 404 is final."""
    for wait in (*WAITS_S, None):
        left = deadline - time.monotonic()
        if left <= 0:
            raise OutOfTime(url)
        try:
            return _open(url, min(60, left))
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or wait is None:
                raise
        except OSError:  # URLError, a reset connection and a timeout are all OSErrors
            if wait is None:
                raise
        time.sleep(min(wait, max(0, deadline - time.monotonic())))


def _get_all(urls, deadline):
    """{url: bytes, or the exception} for many files, TOGETHER at a time."""
    def one(url):
        try:
            return _get(url, deadline)
        except Exception as exc:
            return exc
    with ThreadPoolExecutor(TOGETHER) as pool:
        return dict(zip(urls, pool.map(one, urls)))


def parse_index(text, folder):
    """[(url, observation time, {FILTER, POLAR, NAXIS1, NAXIS2, EXPTIME, DETECTOR})], oldest first."""
    out = []
    for line in text.splitlines():
        t = line.split()
        if len(t) < 11 or not t[0].endswith(".fts"):
            continue
        try:
            when = datetime.strptime(f"{t[1]} {t[2]}", "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc)
            row = {"DETECTOR": t[3], "EXPTIME": float(t[4]), "NAXIS1": int(t[5]), "NAXIS2": int(t[6]),
                   "FILTER": t[9], "POLAR": t[10]}
        except ValueError:
            continue
        out.append((folder + t[0], when, row))
    return sorted(out, key=lambda f: f[1])


def list_days(product_id, days, deadline, base=BASE):
    """{day: frames of that day}; a day the archive does not have is left out."""
    detector = INSTRUMENTS[product_id].detector.lower()
    folders = {f"{base}/{day:%y%m%d}/{detector}/img_hdr.txt": day for day in days}
    out = {}
    for url, got in _get_all(list(folders), deadline).items():
        if isinstance(got, urllib.error.HTTPError) and got.code == 404:
            continue
        if isinstance(got, Exception):
            raise got
        out[folders[url]] = parse_index(got.decode("utf-8", "replace"), url.rsplit("/", 1)[0] + "/")
    return out


def usable_rows(product_id, frames):
    """The full-frame total-brightness ones, by the index alone (pointing is only in the header)."""
    inst = INSTRUMENTS[product_id]
    return [f for f in frames if not why_unusable(f[2], inst)]


def parse_frame(raw):
    """(data, header) of one file's bytes."""
    from astropy.io import fits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # old LASCO cards that newer astropy complains about
        with fits.open(io.BytesIO(raw)) as hdul:
            hdu = hdul[0] if hdul[0].data is not None else hdul[1]
            return hdu.data.astype("float32"), hdu.header.copy()


def read_frame(url, deadline):
    return parse_frame(_get(url, deadline))


def newest_first(product_id, deadline, now=None, base=BASE):
    """[(url, observation time)] of usable frames of today and yesterday (UTC), newest first."""
    now = now or datetime.now(timezone.utc)
    days = list_days(product_id, [now, now - timedelta(days=1)], deadline, base)
    rows = [f for frames in days.values() for f in usable_rows(product_id, frames)]
    return [(url, when) for url, when, _ in sorted(rows, key=lambda f: f[1], reverse=True)]


def day_medians(product_id, days, roll, deadline, per_day=3, base=BASE):
    """{day as YYYYMMDD: median count rate}, or None for a day that was read and has nothing usable.

    A day that could not be read, wholly or in part, is left out, to be tried again another time.
    Frames whose roll is more than MAX_ROLL_DIFF_DEG from `roll` do not count.
    """
    inst = INSTRUMENTS[product_id]
    out = {}
    for day in days:
        try:
            frames = list_days(product_id, [day], deadline, base).get(day, [])
            rows = usable_rows(product_id, frames)
            step = max(1, len(rows) // per_day)
            got = _get_all([row[0] for row in rows[step // 2::step][:per_day]], deadline)
            rates = []
            for raw in got.values():
                if isinstance(raw, Exception):
                    raise raw
                data, header = parse_frame(raw)
                if (not why_unusable(header, inst)
                        and roll_difference(float(header["CROTA1"]), roll) <= MAX_ROLL_DIFF_DEG):
                    rates.append(count_rate(data, header))
        except Exception as exc:
            logger.info(f"lasco: {product_id} {day:%Y%m%d} not read ({type(exc).__name__})")
            continue
        out[f"{day:%Y%m%d}"] = median_frame(rates) if rates else None
    return out
