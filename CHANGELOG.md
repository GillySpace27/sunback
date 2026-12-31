# Changelog

Versions are bare tags (`0.6.17.3`), not `v*`. The entries below 0.6.17.4 were
reconstructed by SB-12 from git tags, tag commit subjects and PyPI upload dates
(read 2026-10-02); nothing earlier than 0.6.17.1 is described.

## Unreleased

- Video builder: can put the nine AIA movies side by side in one movie
  (`video/aia_joined_512.mp4`, `manifest/joined.json`) for the sun pizza on gilly.space. Off
  until Gilly sets `JOINED_MOVIE` on the live Lambda (aws_lambda/video_builder/README.md).
- LASCO C2 and C3 stills come from level 0.5 FITS with RHEF (`sunback/putter/lasco_stills.py`)
  in place of the mission's JPEG, which stays as the backup (Gilly's decision, 2026-12-30).
  The background is the lowest daily median over 14 days. Tried in the staging run of
  2026-12-30 (52714595752) before going live. `SUNBACK_LASCO_FITS=0` goes back to the JPEG.
  The source line in the manifest changes only when Gilly deploys the Lambda.
- Video builder: the timelapse window goes from 48 hours to 4 days (`FRAME_WINDOW` 288,
  `PRUNE_WINDOW_S` 349200, Lambda timeout 300 s). It takes effect only when Gilly updates
  the live Lambda configuration (aws_lambda/video_builder/README.md).
- Runner: in run mode (the wallpaper client, `sunback-serve`) a failed batch now waits
  30 seconds and is retried, up to 10 retries in a row, then the last error is re-raised
  and the process exits with it (Gilly's decision on Q14, 2026-10-02). Debug mode, which
  the GitHub reducer uses, still raises on the first failure.
- Packaging: `pyproject.toml` is the only metadata source; `sunback.__version__`
  comes from the installed distribution; the wheel holds only `sunback/` (88
  files instead of 207 on the builds of 2026-10-02); Python 3.11 or newer; `numpy`
  and `tqdm` declared; the IDL colour table ships inside the package. (SB-12)

## 0.6.17.3 (tagged 2026-07-09, on PyPI 2026-07-10)

- DesktopPutter: set the wallpaper through the native NSWorkspace API (fixes the
  no-op for background LaunchAgents). The good client release.

## 0.6.17.2 (tagged 2026-07-09, on PyPI 2026-07-10)

- DesktopPutter: retry and verify the macOS wallpaper set (fixes a silent no-op on
  macOS 14 and newer). Superseded by 0.6.17.3.

## 0.6.17.1 (tagged 2026-07-09, on PyPI 2026-07-10)

- Fetchers: point the scraper at the new `1k/` S3 prefix. Superseded by 0.6.17.3.

## Older tags

- `v1.0.0`: annotated 2025-01-31 ("Release v1.0.0") on commit 3b6473e of
  2025-01-27. Not on PyPI. What it means relative to 0.6.x is Gilly's to say.
- `v0.2.0`: on commit ae038be of 2025-01-23. Not on PyPI.
- Tags `0.0.1` to `0.0.106` (2019-2020) and `0.1.0` to `0.1.4` (not every number) exist on GitHub.
- PyPI also carries 0.1.3 to 0.6.17 (2021-01-28 to 2025-01-14); those versions after
  0.1.4 have no matching tag in this repository.
