"""Recent SOHO/LASCO level 0.5 FITS from NASA's SDAC (draft, off by default).

Layout: ``level_05/YYMMDD/c2/NNNNNNNN.fts``, a rolling window of about two weeks, one folder per UTC
day. Each folder has ``img_hdr.txt``, one line per frame with its time, exposure, size, filter and
polarizer, so frames are chosen without opening them.

The server is slow and drops connections: on 2026-12-30 a 13 KB file took 11 to 19 s and a 2 MB
frame 4 to 11 s (measured). So files are fetched a few at a time, a failed request is tried again,
and every call takes a deadline: a slow server must not hold up a reducer run.
"""
import io
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from sunback.processor.coronagraph import INSTRUMENTS, MAX_ROLL_DIFF_DEG, count_rate, roll_difference, why_unusable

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


def list_days(product_id, days, deadline, base=BASE, skip_failed=False):
    """{day: frames of that day}; a day the archive does not have is left out.

    With `skip_failed`, so is a day whose index could not be read.
    """
    detector = INSTRUMENTS[product_id].detector.lower()
    folders = {f"{base}/{day:%y%m%d}/{detector}/img_hdr.txt": day for day in days}
    out = {}
    for url, got in _get_all(list(folders), deadline).items():
        if isinstance(got, urllib.error.HTTPError) and got.code == 404:
            continue
        if isinstance(got, Exception):
            if skip_failed:
                continue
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


def background_rates(product_id, roll, deadline, now=None, days=14, per_day=3, base=BASE):
    """{day: [count rates]} sampled evenly over the window, all within MAX_ROLL_DIFF_DEG of `roll`.

    One frame of every day is asked for before a second of any, so when time runs out the frames in
    hand still span the window. Frames that did not arrive are skipped; the caller checks the days.
    """
    inst = INSTRUMENTS[product_id]
    now = now or datetime.now(timezone.utc)
    listed = list_days(product_id, [now - timedelta(days=b) for b in range(days)], deadline, base,
                       skip_failed=True)
    picks = []
    for day, frames in listed.items():
        rows = usable_rows(product_id, frames)
        step = max(1, len(rows) // per_day)
        picks += [(nth, f"{day:%Y%m%d}", row[0]) for nth, row in enumerate(rows[step // 2::step][:per_day])]
    picked = {url: day for _, day, url in sorted(picks, key=lambda p: p[0])}
    out = {}
    for url, got in _get_all(list(picked), deadline).items():
        if isinstance(got, Exception):
            continue
        data, header = parse_frame(got)
        if why_unusable(header, inst) or roll_difference(float(header["CROTA1"]), roll) > MAX_ROLL_DIFF_DEG:
            continue
        out.setdefault(picked[url], []).append(count_rate(data, header))
    return out
