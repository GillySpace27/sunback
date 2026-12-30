#!/usr/bin/env python3
"""Compare LASCO C2/C3 RHEF stills from FITS with the JPEG stills on show, and measure the feed.

    python devtools/scripts/lasco_side_by_side.py --out DIR [--at-c2 2026-12-29T23:12] [--at-c3 ...]

Reads public files only and writes to DIR only: never the bucket. For each telescope it saves the
JPEG still now on show, the frame nearest ``--at`` (default: the newest) drawn three ways (no
background, difference, ratio), the background, that FITS file, and ``report.json``: how old the
newest frame is, how many arrived and were usable over ``--days``, the gaps, missing blocks, the
download size and the time each step took. Read the JPEG's own time off its lower left corner.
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


def survey(product_id, days, deadline, now, base):
    """[(url, header, reason)] for every frame of the last `days` UTC days, oldest first."""
    inst = cg.INSTRUMENTS[product_id]
    out = []
    for back in reversed(range(days)):
        for url in feed.list_day(inst.detector, now - timedelta(days=back), deadline, base):
            try:
                h = feed.read_header(url, deadline)
                out.append((url, h, cg.why_unusable(h, inst)))
            except feed.OutOfTime:
                raise
            except Exception as exc:
                out.append((url, None, f"unreadable ({type(exc).__name__})"))
    return out


def one(product_id, out, at, days, now, base):
    end = time.monotonic() + 1200
    t0 = time.monotonic()
    seen = survey(product_id, days, end, now, base)
    t1 = time.monotonic()
    good = [(u, h) for u, h, why in seen if not why]
    if not good:
        return {"error": "no usable frame", "listed": len(seen)}
    times = sorted(cg.obs_time(h) for _, h in good)
    gaps = [(b - a).total_seconds() / 60 for a, b in zip(times, times[1:])]
    reasons = {}
    for _, _, why in seen:
        if why:
            reasons[why] = reasons.get(why, 0) + 1
    url, h = min(good, key=lambda g: abs((cg.obs_time(g[1]) - (at or now)).total_seconds()))
    raw = feed._get(url, end)
    (out / f"{product_id}_{url.rsplit('/', 1)[-1]}").write_bytes(raw)
    data, h = feed.read_frame(url, end)
    t2 = time.monotonic()
    rates = feed.background_rates(product_id, float(h["CROTA1"]), end, now, base=base)
    background = cg.build_background(rates)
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
        "background": {"days": len(rates), "frames": sum(map(len, rates.values()))},
        "seconds": {"headers": round(t1 - t0, 1), "one_frame": round(t2 - t1, 1), "background": round(t3 - t2, 1),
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
