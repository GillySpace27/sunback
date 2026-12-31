# Public contract of the `the-sun-now` bucket

Everything below is read by something outside this repository: the landing page
at gilly.space/sun.html, Heliogram (0.6 and older read the fixed keys, 0.7 and
later read the index and the versioned keys), the R2 mirror at
imagery.myheliograph.com, the `sunback-run` wallpaper client (retired 2026-10-15,
but installs of PyPI releases up to 0.6.17.3 still read `1k/`) and the hourly gate
in `.github/workflows/GitCloudRunHourly.yml`. Base URL:
`https://the-sun-now.s3.us-east-2.amazonaws.com/`.

**Rule: additive only.** A new key or field is added beside the old ones, with
its row here, in the same commit that writes it (for a fragment or index field,
also in `FRAGMENT_OPTIONAL` or `INDEX_OPTIONAL` in `manifest.py`;
`sunback/__tests__/test_manifest_contract.py` fails otherwise). Removing or
renaming a key or field needs Gilly's yes and a Heliogram release that no longer
reads it, first. Deprecated keys keep their last copy in the bucket.

Check the live bucket with `python devtools/scripts/smoke_public.py` (read-only
GET and HEAD requests).

## Product ids

`manifest.PRODUCTS` is the one product list. `serve_keys.SERVED_CHANNELS`, the
wave lists in `NRTFitsFetcher.py` and the `PRODUCTS` array in `web/sun.html` are
copies bound to it by `sunback/__tests__/test_product_catalog.py`. Ids are
strings without leading zeros.

| Id | Label | Kind |
|---|---|---|
| `rainbow` | Rainbow (RHEF composite) | composite of 171, 193, 211 |
| `171` | AIA 171 Å | AIA single channel |
| `193` | AIA 193 Å | AIA single channel |
| `211` | AIA 211 Å | AIA single channel |
| `304` | AIA 304 Å | AIA single channel |
| `335` | AIA 335 Å | AIA single channel |
| `94` | AIA 94 Å | AIA single channel |
| `131` | AIA 131 Å | AIA single channel |
| `1600` | AIA 1600 Å (UV) | AIA single channel |
| `1700` | AIA 1700 Å (UV) | AIA single channel |
| `composite_uv` | Composite (1700/1600/304) | composite |
| `dem` | Temperature map (DEM) | isothermal temperature map |
| `lasco_c2` | LASCO C2 coronagraph | SOHO/LASCO level 0.5 FITS with RHEF; the quick-look JPEG as backup |
| `lasco_c3` | LASCO C3 coronagraph | SOHO/LASCO level 0.5 FITS with RHEF; the quick-look JPEG as backup |
| `ccor1` | CCOR-1 coronagraph | pass-through (NOAA SWPC quick-look JPEG) |
| `hmi_ic` | HMI continuum | pass-through (NASA/SDO latest JPEG) |
| `hmi_b` | HMI magnetogram | pass-through (NASA/SDO latest JPEG) |

`manifest.AIA_IDS` lists the nine single-channel ids. Every AIA-derived image is
RHEF processed: a visualization, not a calibrated radiance. So are `lasco_c2` and
`lasco_c3`, drawn from one frame over a background (`sunback/putter/lasco_stills.py`),
solar north up; when no FITS under 6 hours old can be used they are the mission's
JPEG for that run. A still from FITS has a `src_etag` ending in `.fts` and its
exposure time in `obs_start` and `obs_end` (user metadata). The other ids in
`manifest.PASSTHROUGH` (`sunback/putter/passthrough.py`) are the mission teams' own
quick-look JPEGs, unfiltered. All of `PASSTHROUGH` is unintegrated: the fragments
carry `integration` `{"frames": 1, "method": "none"}` and their own `credit`.

## Fixed keys (rewritten in place)

| Key | Written by | Content-Type | Cache-Control | Notes | Read by |
|---|---|---|---|---|---|
| `1k/rhef_<id>_1k.png` | reducer (`AwsPutter`) | `image/png` | none | user metadata `obstime` (ISO UTC); its upload fires the Lambda | Heliogram 0.6 and older, `sunback-run` (lists `1k/`), the Lambda |
| `thumb/rhef_<id>_thumb.png` | reducer | `image/png` | none | 512 x 512 | landing page |
| `video/rhef_<id>_1k.mp4` | Lambda | `video/mp4` | none | 4-day timelapse; user metadata `through` (compact stamp of the newest frame) | landing page, Heliogram 0.6 and older |
| `video/rhef_tscan.mp4` | reducer | `video/mp4` | none | DEM temperature scan, not a timelapse | landing page (`dem` card) |
| `manifest/<id>.json` | Lambda | `application/json` | `no-cache` | one fragment, schema below | landing page, Heliogram fallback |
| `video/aia_joined_512.mp4` | Lambda, only while `JOINED_MOVIE` is `on` | `video/mp4` | none | the nine AIA singles side by side; user metadata `through`. See "The joined movie" | none yet (gilly.space sun pizza, draft) |
| `manifest/joined.json` | Lambda, with the joined movie | `application/json` | `no-cache` | schema under "The joined movie" | none yet (gilly.space sun pizza, draft) |
| `manifest/index.json` | Lambda | `application/json` | `public, max-age=300` | every fragment, schema below | Heliogram 0.7+, R2 mirror |
| `image_times.txt` | reducer | `text/plain` | none | `T_REC` of the integrated frame, UTC without a zone suffix | landing page, hourly gate |
| `image_times_readable.txt` | reducer | `text/plain` | none | no known reader, kept on purpose: still uploaded (decision Q25, Gilly, 2026-10-02; see below) | none known |
| `raw/rhef_<id>_raw_1k.png` | reducer (`raw_view.publish_raw_views`, after the runner) | `image/png` | `no-cache` | SB-16, AIA singles only (no raw view for composites): the integrated frame before any filter, log10 between the 1st and 99.5th percentile, AIA colour table, same pixels and orientation as the 1k still. A visualization, not a calibrated radiance. Not under `1k/` | gilly.space swipe (Website handoff) |
| `lab/filter_<name>_171.png` | `run_filter_lab.py`, at most once a day from the reducer workflow | `image/png` | `no-cache` | SB-16 Filter Lab tiles, `<name>` one of `rhef`, `upsilon`, `nrgf`, `fnrgf`, `msgn`, `wow`; a filter that fails has no tile | gilly.space lab (Website handoff) |
| `lab/filter_lab.json` | `run_filter_lab.py` | `application/json` | `no-cache` | `{"generated", "source", "sunkit_image_version", "display", "note", "tiles": [{"name", "key", "function", "params"}], "skipped": [{"name", "error"}]}` | gilly.space lab, the workflow's once-a-day gate |
| `fits/aia_<id>_latest.fits.gz` | reducer (`fits_handoff.publish_integrated_fits`, after the runner) | `application/gzip` | `no-cache` | SB-17, AIA singles only: gzipped FITS, empty primary plus the integrated frame (before any filter) with its full header (`T_REC`, `TINT_*`, WCS). Latest only, rewritten in place each run; no versioned copy. Not under `1k/` | gilly.space Download FITS and Open in HelioFITS Studio buttons (Website handoff) |
| `cal/<id>_background.fits.gz`, `cal/<id>_days.fits.gz` | reducer (`lasco_stills`), about once a day | `application/gzip` | `no-cache` | `lasco_c2` and `lasco_c3` only: the lowest daily median over up to 14 days, and the daily medians it comes from (one plane a day, named in `DAYS`). int16 in the unit `BUNIT` gives, -1 for no data, detector orientation. The reducer's own working files. Not under `1k/` | the reducer |
| `overlay/grid_1k.png` | reducer (`grid_overlay.publish_grid_overlay`, after the runner) | `image/png` | `no-cache` | SB-15: transparent RGBA, the same pixel size as the 1k stills; Stonyhurst grid every 15 degrees and the limb, drawn from the integrated 171 FITS's WCS. Lines up with the AIA singles whose geometry matches 171 (the reducer logs any wave that does not). Not under `1k/`, so it never fires the Lambda | gilly.space Grid toggle (Website handoff, not built yet) |
| `manifest/overlay.json` | reducer, with the overlay | `application/json` | `no-cache` | `{"key": "overlay/grid_1k.png", "updated": ISO UTC upload time, "source_id": "171"}`; the Lambda copies it into the index as `overlay_grid` | the Lambda (`INDEX_EXTRA_KEYS`) |

**Movie length.** A movie is a grid of 20-minute slots, one video frame each at 18 fps,
ending at `through`: at most `FRAME_WINDOW` slots (288, 4 days; 144, 48 h, before the
window change). It is shorter while the queue fills. The window is configuration, not
a field: a reader takes the slot count from the clip (duration x 18) and never assumes
it, as Heliogram's `SolarTime.slots(duration:)` does.

## Versioned keys (written once, never rewritten)

| Key | Written by | Cache-Control | Read by |
|---|---|---|---|
| `v/<id>/<stamp>.mp4` | Lambda | `public, max-age=31536000, immutable` | Heliogram 0.7+, R2 mirror |
| `v/<id>/<stamp>.png` | Lambda | `public, max-age=31536000, immutable` | Heliogram 0.7+, R2 mirror |
| `v/joined/<stamp>.mp4` | Lambda, only while `JOINED_MOVIE` is `on` | `public, max-age=31536000, immutable` | none yet (gilly.space sun pizza, draft) |

`<stamp>` is `YYYYMMDDTHHMMSS` (UTC) of the newest frame the object contains.
Per Heliogram's `infra/IMAGERY.md`, a lifecycle rule removes `v/` objects after
7 days; the index always names a current one. The rule lives in AWS, not in this
repository (SB-7 records it).

## Not part of the contract

- `frames/<id>/<YYYYMMDDTHHMMSS>_1k.png`: the Lambda's 4-day queue, pruned after
  about 97 h. No reader may depend on it.
- `staging/...`: a manual staging run (SB-5) writes the same key names under
  this prefix. Nothing reads it.
  A staging run is `gh workflow run GitCloudRunHourly.yml --ref <branch> -f prefix=staging/`
  (the `prefix` input exists since SB-prefix, 2026-10-02; an empty prefix is production).
  Earlier task text for SB-8, SB-11 and SB-12 assumed this input already existed; it did
  not. The S3 trigger matches `1k/` only, so a staging run writes no staging manifest.

## Manifest fragment (`manifest/<id>.json`)

Built by `build_manifest_fragment`, checked by `validate_fragment`
(`manifest.py`). Unknown keys are errors.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | product id from the table above |
| `label` | string | yes | display label |
| `thumb` | string | yes | key of the 512 x 512 thumbnail |
| `img1k` | string | yes | key of the 1k still |
| `video` | string | yes | key of the fixed 4-day video |
| `updated` | string | yes | ISO UTC (`YYYY-MM-DDTHH:MM:SSZ`) observation time of the newest still |
| `frame_count` | integer | yes | distinct frames in the video (at most its slot count) |
| `integration` | object | yes | `frames` (integer) and `method` (string), from the Lambda environment |
| `video_v` | string | no | key of the immutable copy of the current video |
| `still_v` | string | no | key of the immutable copy of the newest still |
| `through` | string | no | ISO UTC time of the newest frame in the video; trails `updated` by up to the encode throttle |
| `raw1k` | string | no | SB-16, AIA singles only: key of the log-stretched view of the same integrated frame (`raw/rhef_<id>_raw_1k.png`); present when the Lambda found that key at the time it wrote the fragment. The reducer writes it after the stills, so for a few minutes it can be one run older than `img1k` |
| `rhef` | string | no | SU-18 (`heliosoftware/spec/provenance.md`): the RHEF stamp line of the newest still, byte for byte as the reducer sent it in the still's `rhef_stamp` metadata; absent when there is none or it is not one printable ASCII line |
| `credit` | string | no | SU-18: the credit line, `Imagery courtesy of NASA/SDO and the AIA science team.` (spec `attribution.json` `credit`); written by the Lambda on every fragment from SU-18 on |
| `fits` | string | no | SB-17, AIA singles only: key of the integrated synoptic FITS behind the still (`fits/aia_<id>_latest.fits.gz`); present when the Lambda found that key |
| `fits_bytes` | integer | no | SB-17: size in bytes of that file (HEAD `ContentLength`), for the download label; present with `fits` |
| `hdr_video` | string | no | **reserved**, no writer yet (SB-23 writes it): key of the HDR video. The name is fixed by decision A1 (Gilly, 2026-10-02); the key layout is not decided, so the schema checks only that it is a string |

## Index (`manifest/index.json`)

| Field | Type | Meaning |
|---|---|---|
| `generated` | string | ISO UTC time the index was rebuilt |
| `products` | array | the fragments, in `PRODUCTS` order; a product not built yet is absent |
| `overlay_grid` | object, optional | SB-15: the body of `manifest/overlay.json` (`key`, `updated`, `source_id`); absent until the reducer has published an overlay and a Lambda with this field is deployed |

`INDEX_OPTIONAL` in `manifest.py` lists added top-level fields.

## The joined movie (`manifest/joined.json`)

One movie holding the nine AIA singles in a grid, so a page can show several channels of the
same moment from one video (16 MB instead of 410 MB for the nine, measured 2026-12-31). It is not a
product: it has no still, no card and no entry in the index or `status.json`. A reader takes
everything below from the file and assumes none of it.

| Field | Type | Meaning |
|---|---|---|
| `video`, `video_v` | string | the fixed key and the immutable copy |
| `through` | string | ISO UTC time of the last slot: the oldest of the nine movies' newest frames |
| `slots`, `fps`, `cadence_s` | integer | video frames, frames a second, seconds between slots. Slot `k` is `(slots - 1 - k) * cadence_s` before `through`, to within half a step |
| `ids` | array of strings | the product id of each tile, left to right, then down |
| `cols`, `tile` | integer | tiles in a row, and a tile's width and height in pixels |
| `bytes` | integer | size of the movie |
| `credit` | string | the credit line |

Each tile is the 1k movie at half size. Outside the circle that touches the tile's edges it is
black, which also removes the clock printed in the stills' corners.

## Kept: `image_times_readable.txt`

A hand-built list of the capture time in several time zones. No consumer was
found: the landing page reads `image_times.txt` only, and a grep of the Website,
Heliogram and My Heliograph repositories found no reader (2026-10-01). The
reducer writes it while `SUNBACK_WRITE_READABLE_TIMES` is on (`NrtSettings`);
the last copy stays in the bucket when writing stops. **Decision (Gilly, 2026-10-02, Q25): keep
uploading it.** The default stays on and the key stays; nothing is deprecated.

## status.json (SB-8)

| Key | Writer | Cache-Control | Body |
|---|---|---|---|
| `status.json` | `sun-video-builder`, `handler._write_index`, on every trigger, beside `manifest/index.json` | `public, max-age=60` | `{"generated": "YYYY-MM-DDTHH:MM:SSZ", "products": [{"id": str, "updated": str, "age_s": int}], "worst_age_s": int or null}`; products in `PRODUCTS` order; a product without a fragment or with an unparseable `updated` is absent; `worst_age_s` is null only when no product could be read |

- `manifest/index.json` top-level fields other than `generated` and `products` come only from `INDEX_EXTRA_KEYS` in `manifest.py` (`overlay_grid` from SB-15; SB-18 adds its reel).
- A manual invoke whose trigger key starts with `staging/` reads and writes only under `staging/`; frames there are never pruned by code.
- Additive only: `status.json` and its fields are never renamed or removed.

## Provenance (SB-9)

| Where | Name | Type | Writer | Meaning |
|---|---|---|---|---|
| fragment `manifest/<id>.json` | `obs_start` | ISO str, optional | Lambda, from the still's S3 metadata | oldest frame of the newest still's integration window (composites: oldest of any input) |
| fragment `manifest/<id>.json` | `obs_end` | ISO str, optional | Lambda | newest frame of that window. The frame key's time and `updated` are the upload time (`obstime`), so `obs_end` is older than the key by the JSOC and integration latency |
| S3 metadata on `1k/rhef_<id>_1k.png` | `obstime` (existing, unchanged), plus new keys `obs_start`, `obs_end`, `tint_n`, `tint_m`; `rhef_stamp` once the reducer sends the RH-3 stamp | str | reducer `AwsPutter.do_upload` | `obstime` stays the upload time, as before SB-9. The observation time is carried in `obs_end` (header `T_REC` of the newest frame), `obs_start` the oldest frame of the window. The four new keys are omitted when no header time could be read |
| `meta/rhef_<id>.json` | schema.org `ImageObject` | JSON | reducer, every run, `Cache-Control: no-cache` | provenance sidecar; field names of the Solar Archive provenance JSON |
| PNG tEXt in `1k/rhef_<id>_1k.png` | `obs_start`, `obs_end`, `n_frames`, `method`, `sunkit_image_version`, `sunback_version` | text | reducer | the same window inside the file |
| MP4 tags in `video/rhef_<id>_1k.mp4`, `v/<id>/<through>.mp4` | `comment` (the RH-3 stamp string, only when the still's metadata carries `rhef_stamp`), `sunback_provenance` (compact JSON: `product`, `first`, `through`, `slots`, `frames`, `fps`, `cadence_s`, `integration`, `source`), `creation_time` (= `through`), `description` (the credit line, SU-18) | text | Lambda | the JSON never goes in `comment` (decision A4, 2026-10-02) |

**Decision (Gilly, 2026-10-02): keep.** The S3 `obstime` key and the manifest `updated` stay
the upload time long-term. The observation window is published separately, in `obs_start` and
`obs_end` (fragment, S3 metadata, PNG tEXt, sidecar). `obstime` keys the Lambda's frame
(`frames/<id>/<stamp>_1k.png`, `v/<id>/<stamp>.png`) and the fragment's `updated`, and the
freshness thresholds (40 min / 2 h for the alarm, 60 / 180 min for the public badge) are measured
on that upload time. Switching it to the header time would make public ages include JSOC latency,
and repeated observation times could overwrite an immutable `v/<id>/<stamp>.png` key.

Additive only: none of these is ever renamed or removed. The MP4 custom tag needs
`-movflags +faststart+use_metadata_tags` in `_build_video`.

## Contract versions, schema and fixtures

Contract version 1 is the key layout, the fragment and index fields and the cache headers described above, as captured in `fixtures/contract-v1/` (see its `README.md` for the capture date and URL).

**Schema.** `schema/manifest-fragment.schema.json` and `schema/index.schema.json` describe `manifest/<id>.json` and `manifest/index.json`; `schema/validate.py` is a standard-library validator (`validate(instance, schema) -> list[str]`; `type`, `required`, `properties`, `items`, `pattern`, `enum`). Unknown keys are allowed by the schema (`additionalProperties: true`): readers must ignore keys they do not know. The schema, `FRAGMENT_REQUIRED` and `FRAGMENT_OPTIONAL` in `manifest.py` and the tables above change together, in one commit (`sunback/__tests__/test_manifest.py::test_schema_agrees_with_manifest_constants` fails otherwise).

**Fixtures.** `fixtures/contract-v1/` holds `index.json`, `fragment-171.json`, `fragment-rainbow.json`, `image_times.txt`, `README.md` and `SHA256SUMS`. A fixture version is kept forever. A change to a required key, to a key's meaning or to a key name writes `fixtures/contract-v2/` beside it with `python3 -m aws_lambda.video_builder.fixtures.capture_contract capture --version 2`, and the consumers add tests for v2 next to the v1 tests. A new optional key is a new schema property and a new fixture version too. The tool refuses to overwrite a version and refuses to write a fixture that does not match the schema.

**Where v1 came from.** `fixtures/contract-v1/README.md` says how it was made. Written 2026-10-02 without a live read, it was built offline (`capture --version 1 --offline`) from `manifest.py` with fixed times and is marked NOT captured from the live bucket: it pins the format the producer code writes. A capture of the live bucket (`capture --version 2`, read-only GET requests) is a separate, later step; if it validates and differs, the consumers move their pins together.

**Reserved names (decisions by Gilly, 2026-10-02).** The HDR video field is `hdr_video` everywhere (A1): an optional string in the fragment, in the schema and in `FRAGMENT_OPTIONAL`, not written yet. The PUNCH product id is `punch` (A7), not `punch_cam`: the schema's `id` pattern accepts it, but `PRODUCTS` does not list it until its producer lands, and the first fixture that lists it is `contract-v2`.

**Readers pinned to v1** (each holds a byte-identical copy, checked with `capture_contract same`):

| Reader | Copy | Test |
|---|---|---|
| this repository | `fixtures/contract-v1/` | `sunback/__tests__/test_manifest.py::test_fragment_matches_schema`, `::test_index_matches_schema`, `sunback/__tests__/test_contract_fixture.py` |
| gilly.space | `tools/tests/fixtures/contract-v1/` in the Website repository | `node tools/check_sun_contract.mjs` |
| Heliogram and its R2 mirror | `infra/contract/contract-v1/` in the Heliogram repository | `node infra/mirror/test.mjs` (case 7) and `--selftest` (`selftest: contract-v1 ok`) |

**The promise to installed software.** The fixed keys keep working for gilly.space/sun.html and for Heliograph 0.6 and older; `v/<id>/<stamp>.*` plus `manifest/index.json` serve Heliograph/Heliogram 0.7 and later and the R2 mirror. Neither set is removed or renamed.

**Freshness limits** (SU-2's probe, not in this repository yet, is planned to read these; today `devtools/scripts/check_freshness.py --threshold` reads `image_times.txt`): `image_times.txt` is fresh when its time is under 3600 s old; the R2 copy of the index is fresh when its `generated` is under 28800 s old. The pages additionally ignore an index whose `generated` is more than 6 hours old and read the per-product fragments instead.
