"""Recent SOHO/LASCO level 0.5 FITS from NASA's SDAC (draft, off by default).

Layout: ``level_05/YYMMDD/c2/NNNNNNNN.fts``, a rolling window of about two weeks. File names are
sequence numbers, so within a day they sort by time. Headers are read by asking for the first few
kilobytes, so a rejected frame never costs its two megabytes. Every call takes a deadline: a slow
server must not hold up a reducer run.
"""
import io
import re
import time
import urllib.error
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone

from sunback.processor.coronagraph import INSTRUMENTS, MAX_ROLL_DIFF_DEG, count_rate, roll_difference, why_unusable

BASE = "https://umbra.nascom.nasa.gov/pub/lasco/lastimage/level_05"
HEADER_BYTES = 14400        # five FITS blocks, 180 cards
_FILE_RE = re.compile(r'href="(\d+\.fts)"')


class OutOfTime(Exception):
    """The deadline passed; the caller falls back."""


def _get(url, deadline, first_bytes=None):
    left = deadline - time.monotonic()
    if left <= 0:
        raise OutOfTime(url)
    headers = {"User-Agent": "sunback-nrt"}
    if first_bytes:
        headers["Range"] = f"bytes=0-{first_bytes - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=min(30, left)) as r:
        return r.read(first_bytes) if first_bytes else r.read()


def list_day(detector, day, deadline, base=BASE):
    """URLs of one UTC day, oldest first; [] when the archive has no such day."""
    folder = f"{base}/{day:%y%m%d}/{detector.lower()}/"
    try:
        html = _get(folder, deadline).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    return [folder + name for name in sorted(set(_FILE_RE.findall(html)))]


def read_header(url, deadline):
    from astropy.io import fits
    head = _get(url, deadline, HEADER_BYTES)
    end = next((i for i in range(0, len(head), 80) if head[i:i + 80].rstrip() == b"END"), None)
    if end is None:
        raise ValueError(f"no END card in the first {HEADER_BYTES} bytes of {url}")
    return fits.Header.fromstring(head[:end + 80].decode("latin-1"))


def read_frame(url, deadline):
    """(data, header) of one file."""
    from astropy.io import fits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # old LASCO cards that newer astropy complains about
        with fits.open(io.BytesIO(_get(url, deadline))) as hdul:
            hdu = hdul[0] if hdul[0].data is not None else hdul[1]
            return hdu.data.astype("float32"), hdu.header.copy()


def usable_newest_first(product_id, deadline, now=None, days=2, base=BASE):
    """Yield (url, header) of usable frames, newest first."""
    inst = INSTRUMENTS[product_id]
    now = now or datetime.now(timezone.utc)
    for back in range(days):
        for url in reversed(list_day(inst.detector, now - timedelta(days=back), deadline, base)):
            header = read_header(url, deadline)
            if not why_unusable(header, inst):
                yield url, header


def background_rates(product_id, roll, deadline, now=None, days=14, per_day=6, base=BASE):
    """{day: [count rates]} sampled evenly over the window, all within MAX_ROLL_DIFF_DEG of `roll`."""
    inst = INSTRUMENTS[product_id]
    now = now or datetime.now(timezone.utc)
    out = {}
    for back in range(days):
        day = now - timedelta(days=back)
        urls = list_day(inst.detector, day, deadline, base)
        for url in urls[::max(1, len(urls) // per_day)][:per_day]:
            data, header = read_frame(url, deadline)
            if why_unusable(header, inst) or roll_difference(float(header["CROTA1"]), roll) > MAX_ROLL_DIFF_DEG:
                continue
            out.setdefault(f"{day:%Y%m%d}", []).append(count_rate(data, header))
    return out
