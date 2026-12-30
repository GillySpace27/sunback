"""White-light coronagraph FITS to a RHEF still: SOHO/LASCO C2 and C3 (draft, off by default).

Steps for one frame, all in memory: check the header (`why_unusable`), take the bias off and
divide by the exposure (`count_rate`), subtract a background taken at the same roll
(`build_background`), blank the occulter, the C3 pylon, the field edge and missing blocks, turn
solar north up, then rank each ring with RHEF and colour it.

RHEF ranks brightness within each ring, so the still is a visualization, not calibrated
brightness. Nothing here touches the network or the bucket. Another coronagraph (CCOR-1, PUNCH)
needs an `Instrument` entry and a reader that returns the same (data, header) pair.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np

# SOHO sits near L1, about 1 percent closer to the Sun than Earth (assumed constant; the true
# ratio moves by a few tenths of a percent, under half a pixel at the C2 occulter edge).
SOHO_DISTANCE_RATIO = 0.99
MAX_ROLL_DIFF_DEG = 5.0     # chosen: background and frame must share SOHO's roll, never straddle a flip
MAX_MISSING = 0.02          # chosen: largest share of empty pixels allowed inside the drawn field
SIDE = 1024


@dataclass(frozen=True)
class Instrument:
    """What one telescope needs. Radii are in solar radii and are display choices, not specs."""
    detector: str
    filter: str
    polar: str
    inner: float              # first radius drawn; just outside the occulter's bright fringe
    outer: float              # last radius drawn; about the circle that fits the square frame
    pylon_deg: float | None   # detector-frame angle of the occulter arm, from +x towards +y
    pylon_half_px: float      # half width blanked, in full-frame pixels


# Inner radii match the discs drawn on the mission's own JPEGs (2.3 and 3.95, measured on the stills
# of 2026-12-29). The C3 arm's angle and width were measured on one real frame, 32829445.fts of
# 2025-08-14, where it is darkest at -132 to -133 degrees and passes under 30 percent of the light
# within about 45 pixels of its middle.
INSTRUMENTS = {
    "lasco_c2": Instrument("C2", "ORANGE", "CLEAR", 2.3, 6.3, None, 0.0),
    "lasco_c3": Instrument("C3", "CLEAR", "CLEAR", 4.0, 29.5, -132.5, 45.0),
}


def obs_time(header):
    """Frame start as an aware UTC datetime (DATE-OBS uses slashes, TIME-OBS is separate)."""
    day = str(header["DATE-OBS"]).strip().replace("/", "-")[:10]
    clock = str(header["TIME-OBS"]).strip()[:8]
    return datetime.strptime(f"{day}T{clock}", "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def is_placeholder_pointing(header):
    """True when NRL never filled the pointing in: roll exactly 0 and centre at the array centre.

    Seen in real C2 headers of 2025-08-21 to 2025-08-31 (HelioFITS Studio, LascoPointing.java);
    taken at face value those frames come out about 180 degrees off.
    """
    if "CROTA1" not in header:  # a row of the archive's index, which never carries pointing
        return False
    return (float(header["CROTA1"]) == 0
            and float(header.get("CRPIX1", 0)) == (header["NAXIS1"] + 1) / 2
            and float(header.get("CRPIX2", 0)) == (header["NAXIS2"] + 1) / 2)


def why_unusable(header, inst):
    """'' for a full-frame total-brightness frame with pointing, else the reason to skip it.

    The daily colour and polarizer sequence lands in the same folders as the synoptic frames.
    `header` may be a row of the archive's index: everything but the pointing is checked then.
    """
    def text(key):
        return str(header.get(key, "")).strip().upper()

    if text("DETECTOR") != inst.detector:
        return f"detector {text('DETECTOR')!r}"
    if (text("FILTER"), text("POLAR")) != (inst.filter, inst.polar):
        return f"filter {text('FILTER')}/{text('POLAR')}"
    if (header.get("NAXIS1"), header.get("NAXIS2")) != (1024, 1024):
        return f"size {header.get('NAXIS1')}x{header.get('NAXIS2')}"
    if float(header.get("EXPTIME", 0) or 0) <= 0:
        return "no exposure time"
    if is_placeholder_pointing(header):
        return "no pointing in the header"
    return ""


def count_rate(data, header):
    """Level 0.5 counts to counts per second above the bias; empty (untransmitted) pixels are NaN."""
    raw = np.asarray(data, dtype=np.float32)
    rate = (raw - float(header.get("OFFSET", 0))) / float(header["EXPTIME"])
    rate[raw <= 0] = np.nan
    return rate


def solar_radius_arcsec(when):
    """The Sun's angular radius from SOHO."""
    from sunpy.coordinates import sun
    return float(sun.angular_radius(when.replace(tzinfo=None)).to_value("arcsec")) / SOHO_DISTANCE_RATIO


def _scale(header):
    return float(header["CDELT1"])


def radius_map(header, rsun_arcsec):
    """Distance of every pixel from Sun centre, in solar radii (detector orientation)."""
    y, x = np.mgrid[1:header["NAXIS2"] + 1, 1:header["NAXIS1"] + 1].astype(np.float32)
    r_px = np.hypot(x - float(header["CRPIX1"]), y - float(header["CRPIX2"]))
    return r_px * _scale(header) / rsun_arcsec


def field_mask(header, inst, rsun_arcsec):
    """True where the corona is drawn: outside the occulter, off the pylon, inside the field."""
    r = radius_map(header, rsun_arcsec)
    keep = (r >= inst.inner) & (r <= inst.outer)
    full = 1024 / header["NAXIS1"]  # pixel constants are for the full frame
    y, x = np.mgrid[1:header["NAXIS2"] + 1, 1:header["NAXIS1"] + 1].astype(np.float32)
    if inst.pylon_deg is not None:
        a = np.deg2rad(inst.pylon_deg)
        dx, dy = x - float(header["CRPIX1"]), y - float(header["CRPIX2"])
        along, across = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        keep &= ~((along > 0) & (np.abs(across) * full < inst.pylon_half_px))
    return keep


def missing_share(rate, keep):
    """Share of the drawn field with no data (blocks SOHO never sent)."""
    return float(np.mean(~np.isfinite(rate[keep])))


def roll_difference(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def median_frame(rates):
    """Pixel by pixel median of one day's count-rate frames; a pixel empty in all of them stays NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(rates), axis=0)


def build_background(day_medians):
    """Lowest daily median of each pixel: NRL's monthly-minimum recipe over a shorter window.

    All at one roll. A streamer that stays put for the whole window is part of the background and
    is removed with it.
    """
    if not len(day_medians):
        raise ValueError("no days for a background")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmin(np.stack(day_medians), axis=0)


def remove_background(rate, background, how="ratio"):
    """Take the steady light out of a frame.

    "difference" is the usual subtraction. "ratio" (frame over background, minus 1) also divides
    out whatever dims both alike, such as the shadow either side of the C3 arm.
    """
    if how == "difference":
        return rate - background
    if how == "ratio":
        return np.where(background > 0, rate / np.where(background > 0, background, 1) - 1, np.nan)
    raise ValueError(f"unknown background method {how!r}")


def north_up(image, header, side=SIDE, nearest=False):
    """Turn solar north up with Sun centre in the middle; row 0 is south, as in FITS.

    The FITS convention (sunpy's too): sky offsets are the pixel offsets turned by +CROTA. On
    33899936.fts (2026-12-29, CROTA 173.0) all eight catalogue stars tried that fall in the field
    land on their computed places this way, and neither -CROTA nor a plain half turn matches.
    """
    a = np.deg2rad(float(header["CROTA1"]))
    zoom = side / header["NAXIS1"]
    c, s = np.cos(a) / zoom, np.sin(a) / zoom
    mid = (side - 1) / 2
    cx, cy = float(header["CRPIX1"]) - 1, float(header["CRPIX2"]) - 1
    # For each output pixel, the detector pixel it comes from (WARP_INVERSE_MAP).
    m = np.array([[c, s, cx - c * mid - s * mid], [-s, c, cy + s * mid - c * mid]])
    flags = (cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(image.astype(np.float32), m, (side, side), flags=flags, borderValue=float("nan"))


def rhef_ranks(image, scale_arcsec, rsun_arcsec, when, upsilon=0.35):
    """RHEF (the fastRHEF build of sunkit-image) on a north-up frame; NaN pixels are not ranked."""
    import astropy.units as u
    import sunpy.map
    from sunkit_image import radial
    from sunpy.coordinates import sun

    side = image.shape[0]
    mid = (side + 1) / 2
    dsun = sun.earth_distance(when.replace(tzinfo=None)).to_value("m") * SOHO_DISTANCE_RATIO
    smap = sunpy.map.Map(image, {
        "ctype1": "HPLN-TAN", "ctype2": "HPLT-TAN", "cunit1": "arcsec", "cunit2": "arcsec",
        "crpix1": mid, "crpix2": mid, "crval1": 0.0, "crval2": 0.0,
        "cdelt1": scale_arcsec, "cdelt2": scale_arcsec, "date-obs": when.strftime("%Y-%m-%dT%H:%M:%S"),
        "rsun_obs": rsun_arcsec, "dsun_obs": dsun, "hgln_obs": 0.0, "hglt_obs": 0.0,
    })
    step = scale_arcsec / rsun_arcsec
    edges = np.arange(0, np.sqrt(2) * mid * step + step, step)
    return radial.rhef(smap, radial_bin_edges=np.stack([edges[:-1], edges[1:]]) * u.R_sun,
                       upsilon=upsilon, method="scipy").data


def _colours(product_id):
    """256 x 3 uint8 RGB, the tables of the mission's own stills (IDL 3 and IDL 1)."""
    i = np.arange(256)
    if product_id == "lasco_c2":
        from sunback.science.color_tables import idl_3
        return np.asarray(idl_3[:, :3]).astype(np.uint8)
    return np.stack([np.interp(i, [192, 255], [0, 255]), np.interp(i, [96, 253], [0, 255]),
                     np.interp(i, [0, 188], [0, 255])], axis=1).astype(np.uint8)


def draw(unit, product_id, scale_arcsec, rsun_arcsec, when):
    """0..1 ranks (row 0 south) to a BGR still, with the solar limb and the frame's time."""
    lut = _colours(product_id)
    index = np.nan_to_num(np.clip(unit, 0, 1) * 255, nan=0).astype(np.uint8)
    rgb = lut[np.flipud(index)]
    rgb[~np.isfinite(np.flipud(unit))] = lut[40]
    out = np.ascontiguousarray(rgb[:, :, ::-1])
    side = out.shape[0]
    cv2.circle(out, (side // 2, side // 2), int(round(rsun_arcsec / scale_arcsec)), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, when.strftime("%Y/%m/%d %H:%M"), (12, side - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render(data, header, product_id, background=None, how="ratio", side=SIDE, upsilon=0.35):
    """One level 0.5 frame to a BGR still. Raises ValueError when too much of the field is empty."""
    inst = INSTRUMENTS[product_id]
    when = obs_time(header)
    rsun = solar_radius_arcsec(when)
    rate = count_rate(data, header)
    keep = field_mask(header, inst, rsun)
    gone = missing_share(rate, keep)
    if gone > MAX_MISSING:
        raise ValueError(f"{gone:.1%} of the field is missing")
    if background is not None:
        rate = remove_background(rate, background, how)
    rate[~keep] = np.nan
    turned = north_up(rate, header, side)
    scale = _scale(header) * header["NAXIS1"] / side
    return draw(rhef_ranks(turned, scale, rsun, when, upsilon), product_id, scale, rsun, when)
