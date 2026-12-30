#!/usr/bin/env python3
"""Compare LASCO C2/C3 RHEF stills from FITS with the JPEG stills on show, and measure the feed.

    python devtools/scripts/lasco_side_by_side.py --out DIR [--at-c2 2026-12-29T23:12] [--at-c3 ...]

Reads public files only and writes to DIR only: never the bucket. For each telescope it saves the
JPEG still now on show, the frame nearest ``--at`` (default: the newest) drawn three ways (no
background, difference, ratio), the background, that FITS file, and ``report.json``: how old the
newest frame is, how many arrived and were usable over ``--days``, the gaps, missing blocks, the
download size and the time each step took. Read the JPEG's own time off its lower left corner.
It asks NASA's slow server for about 65 files, so run it seldom.
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sunback.fetcher import lasco_fits as feed  # noqa: E402
from sunback.processor import coronagraph as cg  # noqa: E402

STILL = "https://the-sun-now.s3.us-east-2.amazonaws.com/1k/rhef_{}_1k.png"


def one(product_id, out, at, days, now, base):
    end = time.monotonic() + 1200
    t0 = time.monotonic()
    listed = feed.list_days(product_id, [now - timedelta(days=b) for b in range(days)], end, base)
    t1 = time.monotonic()
    seen = [f for frames in listed.values() for f in frames]
    inst = cg.INSTRUMENTS[product_id]
    good = sorted(((when, url) for url, when, row in seen if not cg.why_unusable(row, inst)))
    if not good:
        return {"error": "no usable frame", "listed": len(seen)}
    times = [when for when, _ in good]
    gaps = [(b - a).total_seconds() / 60 for a, b in zip(times, times[1:])]
    reasons = {}
    for _, _, row in seen:
        why = cg.why_unusable(row, inst)
        if why:
            reasons[why] = reasons.get(why, 0) + 1
    url = min(good, key=lambda g: abs((g[0] - (at or now)).total_seconds()))[1]
    raw = feed._get(url, end)
    (out / f"{product_id}_{url.rsplit('/', 1)[-1]}").write_bytes(raw)
    data, h = feed.parse_frame(raw)
    t2 = time.monotonic()
    window = [now - timedelta(days=b) for b in range(1, 15)]
    medians = {d: m for d, m in feed.day_medians(product_id, window, float(h["CROTA1"]), end, base=base).items()
               if m is not None}
    background = cg.build_background(list(medians.values()))
    np.savez_compressed(out / f"{product_id}_background.npz", background=background.astype("float32"))
    t3 = time.monotonic()
    for name, bkg, how in (("none", None, ""), ("difference", background, "difference"), ("ratio", background, "ratio")):
        cv2.imwrite(str(out / f"{product_id}_rhef_{name}.png"), cg.render(data, h, product_id, bkg, how or "ratio"))
    t4 = time.monotonic()
    keep = cg.field_mask(h, cg.INSTRUMENTS[product_id], cg.solar_radius_arcsec(cg.obs_time(h)))
    return {
        "looked_at": now.isoformat(), "newest": times[-1].isoformat(),
        "newest_age_h": round((now - times[-1]).total_seconds() / 3600, 2),
        "days": days, "listed": len(seen), "usable": len(good), "skipped": reasons,
        "gap_min": {"median": round(float(np.median(gaps)), 1), "p95": round(float(np.percentile(gaps, 95)), 1),
                    "max": round(max(gaps), 1)} if gaps else None,
        "compared": url, "compared_time": cg.obs_time(h).isoformat(), "roll": float(h["CROTA1"]),
        "exptime": float(h["EXPTIME"]), "bytes": len(raw),
        "missing_share": round(cg.missing_share(cg.count_rate(data, h), keep), 5),
        "background_days": sorted(medians),
        "seconds": {"index": round(t1 - t0, 1), "one_frame": round(t2 - t1, 1), "background": round(t3 - t2, 1),
                    "three_renders": round(t4 - t3, 1)},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--at-c2")
    ap.add_argument("--at-c3")
    ap.add_argument("--base", default=feed.BASE)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    now, report = datetime.now(timezone.utc), {}
    for product_id, at in (("lasco_c2", a.at_c2), ("lasco_c3", a.at_c3)):
        at = datetime.fromisoformat(at).replace(tzinfo=timezone.utc) if at else None
        try:
            with urllib.request.urlopen(STILL.format(product_id), timeout=60) as r:
                (out / f"{product_id}_jpeg_still.png").write_bytes(r.read())
            report[product_id] = one(product_id, out, at, a.days, now, a.base)
        except Exception as exc:
            report[product_id] = {"error": f"{type(exc).__name__}: {exc}"}
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return int(any("error" in r for r in report.values()))


if __name__ == "__main__":
    sys.exit(main())
