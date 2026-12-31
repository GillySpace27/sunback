"""Per-product manifest fragments.

One fragment per product (``manifest/<id>.json``), so the up to 12 concurrent
Lambda invocations of one reducer run (one per ``1k/`` still) never write the
same fragment. ``manifest/index.json`` is the one shared object: every
invocation rebuilds it from all fragments (``handler._write_index``) and the
next trigger repairs a lost write. The landing page fetches the fragments (ids
are fixed); Heliogram 0.7+ and the R2 mirror read the index. The public schema
is written down in CONTRACT.md beside this file.

Product ids and S3 key conventions are the single source of truth shared by the
reducer (which writes ``1k/`` + ``thumb/``) and the Lambda (which writes ``video/``
and the fragment).
"""
import re

_1K_KEY_RE = re.compile(r"^1k/rhef_([A-Za-z0-9_]+)_1k\.png$")

PRODUCTS = [
    {"id": "rainbow", "label": "Rainbow (RHEF composite)"},
    {"id": "171", "label": "AIA 171 Å"},
    {"id": "193", "label": "AIA 193 Å"},
    {"id": "211", "label": "AIA 211 Å"},
    {"id": "304", "label": "AIA 304 Å"},
    {"id": "335", "label": "AIA 335 Å"},
    {"id": "94", "label": "AIA 94 Å"},
    {"id": "131", "label": "AIA 131 Å"},
    {"id": "1600", "label": "AIA 1600 Å (UV)"},
    {"id": "1700", "label": "AIA 1700 Å (UV)"},
    {"id": "composite_uv", "label": "Composite (1700/1600/304)"},
    {"id": "dem", "label": "Temperature map (DEM)"},
    # NRT Phase 1 (2026-12-15): stills served as their teams render them, except that LASCO is drawn
    # from FITS with RHEF (sunback/putter/lasco_stills.py), its JPEG being the backup.
    {"id": "lasco_c2", "label": "LASCO C2 coronagraph"},
    {"id": "lasco_c3", "label": "LASCO C3 coronagraph"},
    {"id": "ccor1", "label": "CCOR-1 coronagraph"},
    {"id": "hmi_ic", "label": "HMI continuum"},
    {"id": "hmi_b", "label": "HMI magnetogram"},
]

_LABELS = {p["id"]: p["label"] for p in PRODUCTS}

# The nine AIA channels served as single-wavelength cards (SB-6); the other ids
# in PRODUCTS are composites or derived products. Bound to
# serve_keys.SERVED_CHANNELS by sunback/__tests__/test_product_catalog.py.
AIA_IDS = ("171", "193", "211", "304", "335", "94", "131", "1600", "1700")


# The joined movie: the nine AIA singles side by side in one file, three tiles a row, from the
# cooler to the hotter channels (CHANNEL_ORDER in gilly.space's assets/sun.js). One video keeps
# every channel on the same moment and is far smaller than nine. A reader takes the order, the
# tile size and the slot count from manifest/joined.json, never from here.
JOINED_IDS = ("1700", "304", "1600", "131", "171", "193", "211", "335", "94")
JOINED_COLS = 3
JOINED_TILE = 512
JOINED_KEY = f"video/aia_joined_{JOINED_TILE}.mp4"
JOINED_MANIFEST_KEY = "manifest/joined.json"


def joined_versioned_key(through):
    return f"v/joined/{through}.mp4"


def build_joined_manifest(through, slots, fps, cadence_s, size_bytes):
    """manifest/joined.json. ``through`` is the ISO time of the last slot; slot k is
    (slots - 1 - k) * cadence_s before it, to within half a step."""
    return {"video": JOINED_KEY, "video_v": joined_versioned_key(compact_stamp(through)),
            "through": through, "slots": slots, "fps": fps, "cadence_s": cadence_s,
            "ids": list(JOINED_IDS), "cols": JOINED_COLS, "tile": JOINED_TILE,
            "bytes": size_bytes, "credit": CREDIT}


def img1k_key(product_id):
    return f"1k/rhef_{product_id}_1k.png"


def thumb_key(product_id):
    return f"thumb/rhef_{product_id}_thumb.png"


def video_key(product_id):
    return f"video/rhef_{product_id}_1k.mp4"


def manifest_key(product_id):
    return f"manifest/{product_id}.json"


# SU-18: the credit line of heliosoftware/spec/attribution.json ("credit"), the same words as
# CREDIT in sunback/putter/AwsPutter.py (bound by sunback/__tests__/test_provenance_keys.py).
CREDIT = "Imagery courtesy of NASA/SDO and the AIA science team."

# Products of sunback/putter/passthrough.py: no integration, their own credit and source lines, and
# no RHEF except on LASCO. Every other product takes CREDIT and AIA_SOURCE.
_LASCO = ("Imagery courtesy of the SOHO/LASCO consortium. SOHO is a project of international "
          "cooperation between ESA and NASA.", "SOHO/LASCO level 0.5 FITS via NASA SDAC; RHEF (Gilly and Cranmer 2025). When "
          "that is not available, the SOHO/LASCO realtime quick-look JPEG, unfiltered")
PASSTHROUGH = {
    "lasco_c2": _LASCO,
    "lasco_c3": _LASCO,
    "ccor1": ("Imagery courtesy of NOAA SWPC (GOES-19 CCOR-1).",
              "NOAA SWPC CCOR-1 quick-look JPEG, unfiltered"),
    "hmi_ic": ("Imagery courtesy of NASA/SDO and the HMI science team.",
               "NASA/SDO/HMI latest 1024 JPEG, unfiltered"),
    "hmi_b": ("Imagery courtesy of NASA/SDO and the HMI science team.",
              "NASA/SDO/HMI latest 1024 JPEG, unfiltered"),
}
AIA_SOURCE = "NASA/SDO/AIA synoptic NRT via JSOC; RHEF (Gilly and Cranmer 2025)"


def credit_for(product_id):
    return PASSTHROUGH.get(product_id, (CREDIT,))[0]


def source_for(product_id):
    return PASSTHROUGH.get(product_id, (None, AIA_SOURCE))[1]


def fits_key(product_id):
    """SB-17: integrated synoptic FITS of an AIA single, written by the reducer (serve_keys.s3_fits_key)."""
    return f"fits/aia_{product_id}_latest.fits.gz"


def raw1k_key(product_id):
    """SB-16: log-stretched view of an AIA single, written by the reducer (serve_keys.s3_raw_key)."""
    return f"raw/rhef_{product_id}_raw_1k.png"


# Versioned copies live under v/ and are never rewritten once written, so
# anything in front of the bucket may cache them for a year. The fixed keys
# above keep their meaning for the landing page and for older Heliograph builds.
INDEX_KEY = "manifest/index.json"
IMMUTABLE = "public, max-age=31536000, immutable"
_STAMP_RE = re.compile(r"(\d{8}T\d{6})")


def compact_stamp(text):
    """The YYYYMMDDTHHMMSS stamp inside a frame key or an ISO timestamp."""
    m = _STAMP_RE.search(re.sub(r"[-:]", "", text))
    if not m:
        raise ValueError(f"no timestamp in {text!r}")
    return m.group(1)


def versioned_video_key(product_id, through):
    """``through`` is the compact stamp of the newest frame in the video."""
    return f"v/{product_id}/{through}.mp4"


def versioned_still_key(product_id, stamp):
    return f"v/{product_id}/{stamp}.png"


def product_from_1k_key(key):
    """Extract the product id from a triggering ``1k/`` key, or None if not one."""
    m = _1K_KEY_RE.match(key)
    return m.group(1) if m else None


def build_manifest_fragment(product_id, updated, frame_count, integration,
                            video_v=None, still_v=None, through=None,
                            obs_start=None, obs_end=None, raw1k=None, rhef=None, credit=None,
                            fits=None, fits_bytes=None):
    """Build the JSON fragment for one product. Raises KeyError on unknown id.

    ``video_v``/``still_v`` name the immutable copies and ``through`` is the time
    of the newest frame in the video, which can trail ``updated`` by up to the
    encode throttle. They appear only when known, so a reader that predates them
    sees exactly the fragment it always did.
    """
    label = _LABELS[product_id]
    frag = {
        "id": product_id,
        "label": label,
        "thumb": thumb_key(product_id),
        "img1k": img1k_key(product_id),
        "video": video_key(product_id),
        "updated": updated,
        "frame_count": frame_count,
        "integration": integration,
    }
    # SB-9: obs_start/obs_end are the newest still's observation window (ISO),
    # present only when the reducer read them from the FITS header.
    # SB-16: raw1k names the log-stretched view, present only when the Lambda found it.
    # SU-18 (spec/provenance.md): rhef is the RHEF stamp line, credit the credit line.
    for key, value in (("video_v", video_v), ("still_v", still_v), ("through", through),
                       ("obs_start", obs_start), ("obs_end", obs_end), ("raw1k", raw1k),
                       ("rhef", rhef), ("credit", credit),
                       ("fits", fits), ("fits_bytes", fits_bytes)):
        if value is not None:
            frag[key] = value
    return frag


def build_index(fragments, generated, extras=None):
    """Every product's fragment in one document, in PRODUCTS order.

    A reader then learns whether anything moved with one request instead of
    twelve. Unknown ids are dropped rather than trusted; products that have not
    built yet are simply absent.

    ``extras`` (SB-8) adds top-level fields, one per INDEX_EXTRA_KEYS entry the
    handler could read; it may never replace ``generated`` or ``products``.
    """
    by_id = {f.get("id"): f for f in fragments}
    doc = {"generated": generated,
           "products": [by_id[p["id"]] for p in PRODUCTS if p["id"] in by_id]}
    for name, value in (extras or {}).items():
        if name in doc:
            raise ValueError(f"index extra {name!r} would replace a core field")
        doc[name] = value
    return doc


# Public schema (SB-6). CONTRACT.md beside this file documents every field below,
# and sunback/__tests__/test_manifest_contract.py binds code, fixtures and doc.
# Additive only: a new field goes into FRAGMENT_OPTIONAL (or INDEX_OPTIONAL) and
# into CONTRACT.md in the same commit. Removing or renaming a field needs Gilly
# and a Heliogram release first.
FRAGMENT_REQUIRED: dict[str, type] = {
    "id": str, "label": str, "thumb": str, "img1k": str, "video": str,
    "updated": str, "frame_count": int, "integration": dict,
}
# hdr_video is reserved by decision A1 (Gilly, 2026-10-02): the one name of the HDR video field. Nothing
# writes it yet (SB-23 will); it is listed so the schema, validate_fragment and CONTRACT.md agree on the name.
FRAGMENT_OPTIONAL: dict[str, type] = {"video_v": str, "still_v": str, "through": str,
                                      "obs_start": str, "obs_end": str, "hdr_video": str,
                                      "raw1k": str, "rhef": str, "credit": str,
                                      "fits": str, "fits_bytes": int}
# overlay_grid (SB-15): the body of manifest/overlay.json, folded in through INDEX_EXTRA_KEYS.
INDEX_OPTIONAL: dict[str, type] = {"overlay_grid": dict}
_INTEGRATION_FIELDS = {"frames": int, "method": str}


def _type_problem(name, value, expected):
    if expected is int and isinstance(value, bool):
        return f"{name}: expected int, got bool"
    if not isinstance(value, expected):
        return f"{name}: expected {expected.__name__}, got {type(value).__name__}"
    return None


def validate_fragment(frag):
    """Problems with one manifest fragment, one sentence each; [] means valid.

    Unknown keys are problems, so no field reaches readers without a row in
    CONTRACT.md. Stdlib only: the Lambda zip and the smoke check both use it.
    """
    if not isinstance(frag, dict):
        return [f"fragment: expected dict, got {type(frag).__name__}"]
    problems = [f"missing required key {name!r}" for name in FRAGMENT_REQUIRED if name not in frag]
    for name, value in frag.items():
        expected = FRAGMENT_REQUIRED.get(name) or FRAGMENT_OPTIONAL.get(name)
        if expected is None:
            problems.append(f"unknown key {name!r}")
            continue
        problem = _type_problem(name, value, expected)
        if problem:
            problems.append(problem)
    if isinstance(frag.get("id"), str) and frag["id"] not in _LABELS:
        problems.append(f"id: unknown product id {frag['id']!r}")
    integration = frag.get("integration")
    if isinstance(integration, dict):
        for name, expected in _INTEGRATION_FIELDS.items():
            if name not in integration:
                problems.append(f"integration: missing {name!r}")
                continue
            problem = _type_problem(f"integration.{name}", integration[name], expected)
            if problem:
                problems.append(problem)
    return problems


# --- SB-8: health and staging ---------------------------------------------------
# status.json is a small public summary the Lambda rewrites beside
# manifest/index.json: how old each product's newest still is. Additive key.
STATUS_KEY = "status.json"

# Top-level index field name -> S3 key whose JSON body becomes its value.
# SB-15 adds overlay_grid; SB-18 will add its reel.
INDEX_EXTRA_KEYS = {"overlay_grid": "manifest/overlay.json"}

# A manual staging invoke uses keys under this prefix; the handler then reads
# and writes only under it. The S3 trigger matches 1k/ only, so staging keys
# never fire the Lambda on their own.
STAGING_PREFIX = "staging/"


def split_staging_prefix(key):
    """("staging/", rest) for a staging key, else ("", key)."""
    if key.startswith(STAGING_PREFIX):
        return STAGING_PREFIX, key[len(STAGING_PREFIX):]
    return "", key


def _parse_iso_z(text):
    from datetime import datetime, timezone
    return datetime.strptime(compact_stamp(text), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def build_status(fragments, generated, now):
    """Freshness summary for status.json, in PRODUCTS order.

    ``now`` is an aware datetime. A fragment with an unknown id or an
    unparseable ``updated`` is left out (never guessed). ``worst_age_s`` is the
    largest age, or None when no product could be read.
    """
    by_id = {f.get("id"): f for f in fragments}
    products = []
    for entry in PRODUCTS:
        frag = by_id.get(entry["id"])
        if frag is None:
            continue
        try:
            updated_at = _parse_iso_z(str(frag.get("updated", "")))
        except ValueError:
            continue
        age_s = max(0, int((now - updated_at).total_seconds()))
        products.append({"id": entry["id"], "updated": frag["updated"], "age_s": age_s})
    worst = max((p["age_s"] for p in products), default=None)
    return {"generated": generated, "products": products, "worst_age_s": worst}
