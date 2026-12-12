# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""The recipe: what the model is shown, its size limit, and the names of a take's files.

From the settings that removed a person from a live crowd over 321 frames (cvtLTXInpaintTest/
ltx_inpaint_test.py, single stage, 832x512): the mask grown 6 pixels and 2 frames, then 6 more pixels under
the green. Those last 6 are HOLE_MARGIN: the matte stops inside what the model painted, so a soft edge
on it never reaches the model's own border.

A scene-linear picture goes to the model as ACEScct and comes back in its own space (hdr.py).

The picture that comes back is the model's, as it is. No blend, color, noise reduction or grain here:
those are separate tools in the comp. The model is passed in, so this can be tested without one.
"""

from __future__ import annotations

import os
import re

import numpy as np

from ltxag_worker import padding

from . import hdr

GREEN = np.array([0x66, 0xFF, 0x00], dtype=np.float32) / 255.0  # LTX's own inpaint workflow uses it
HOLE_MARGIN = 6  # must match kHoleMargin in ofx/src/job_size.h
MAX_MPX_FRAMES = 170.0  # must match job_size.h: above this Metal refuses the VAE's tensors, whatever the memory
STEPS = 8


# --------------------------------------------------------------------- size
def load_of(width: int, height: int, frames: int) -> float:
    """Megapixel-frames at the model's own size."""
    return padding.padded_size(width) * padding.padded_size(height) * padding.padded_frame_count(frames) / 1e6


def expected_seconds(load: float, linear: bool = False) -> float:
    """About 8.5 minutes for 137 megapixel-frames on an M5 Max, model loading included. Scene-linear pictures are
    decoded at float32 in smaller tiles, which is slower."""
    return 60.0 + (4.8 if linear else 3.3) * load


# --------------------------------------------------------------------- mask
def grow(mask: np.ndarray, pixels: int, frames: int = 0) -> np.ndarray:
    """(N,H,W) of 0 and 1, grown by whole pixels (a square, as LTX's workflow does) and whole frames."""
    from scipy import ndimage

    out = mask.astype(np.uint8)
    for axis, size in ((0, frames), (1, pixels), (2, pixels)):
        if size > 0:
            out = ndimage.maximum_filter1d(out, 2 * size + 1, axis=axis, mode="constant", cval=0)
    return out.astype(np.float32)


def green_composite(picture: np.ndarray, hole: np.ndarray) -> np.ndarray:
    m = hole[..., None]
    return picture * (1.0 - m) + GREEN * m


# --------------------------------------------------------------------- work size (cvt1.15)
HALF = "half"
FULL = "full"


def work_side(side: int, size: str) -> int:
    """As workSide in job_size.h."""
    return (side + 1) // 2 if size == HALF else side


def halve(picture: np.ndarray) -> np.ndarray:
    """(N,H,W,C) to half size by the mean of each 2x2 block; an odd side repeats its last row or column first."""
    n, h, w = picture.shape[:3]
    p = np.pad(picture, ((0, 0), (0, h % 2), (0, w % 2)) + ((0, 0),) * (picture.ndim - 3), mode="edge")
    return p.reshape(n, p.shape[1] // 2, 2, p.shape[2] // 2, 2, *p.shape[3:]).mean(axis=(2, 4), dtype=np.float32)


def halve_mask(mask: np.ndarray) -> np.ndarray:
    """(N,H,W) to half size, where any masked pixel of a 2x2 block masks it, so nothing to fill is lost."""
    n, h, w = mask.shape
    p = np.pad(mask, ((0, 0), (0, h % 2), (0, w % 2)), mode="edge")
    return p.reshape(n, p.shape[1] // 2, 2, p.shape[2] // 2, 2).max(axis=(2, 4)).astype(np.float32)


def enlarge(picture: np.ndarray, h: int, w: int) -> np.ndarray:
    """(N,h2,w2,3) in 0-1 back up to (N,h,w,3): cubic, kept in 0-1."""
    from scipy import ndimage

    n, h2, w2 = picture.shape[:3]
    out = np.empty((n, h, w, picture.shape[3]), np.float32)
    for i in range(n):
        out[i] = ndimage.zoom(picture[i], (h / h2, w / w2, 1), order=3, mode="nearest", grid_mode=True)
    return np.clip(out, 0.0, 1.0, out=out)


# --------------------------------------------------------------------- color match (cvt1.17)
# The model redraws the whole crop, the real picture around the hole too. Its color there, against the plate, is its
# error: measured 2026-12-12 on an ACEScg outpaint, R x1.33, G x1.09, B x0.84 (+0.027 red in ACEScct, half a stop).
# The model works in ACEScct, where an offset is a gain in linear, so a gain per channel undoes it (seam closed to
# within 4% on that frame). The files stay the model's; the gains go to a Color Gain tool in the comp.
MATCH_CLEAR = 8  # pixels past the green hole (HOLE_MARGIN) that are not compared: the model blends into its edge
MATCH_SHARE = 0.02  # the least share of the crop, over the range, to measure on
MATCH_RANGE = (0.25, 4.0)  # gains outside this mean something else went wrong: left at 1


def color_match(read_picture, fill: np.ndarray, matte: np.ndarray) -> tuple[float, float, float] | None:  # noqa: ANN001
    """Gains (R, G, B) that bring the fill to the plate, from the real picture around the hole: sum of the plate over
    sum of the fill, on pixels between 0.001 and 16 in both. read_picture(i) gives frame i of the plate's crop, so the
    range is never in memory at once. None when there is too little to measure or the gains are out of range."""
    n, h, w = matte.shape
    plate_sum, fill_sum, used = np.zeros(3), np.zeros(3), 0
    for i in range(n):
        real = grow(matte[i:i + 1] > 0.5, HOLE_MARGIN + MATCH_CLEAR)[0] < 0.5
        p = np.asarray(read_picture(i), np.float32)[..., :3]
        f = np.asarray(fill[i], np.float32)[..., :3]
        ok = real & (p.min(-1) > 1e-3) & (f.min(-1) > 1e-3) & (p.max(-1) < 16) & (f.max(-1) < 16)
        plate_sum += p[ok].sum(0, dtype=np.float64)
        fill_sum += f[ok].sum(0, dtype=np.float64)
        used += int(ok.sum())
    if used < MATCH_SHARE * n * h * w or not (fill_sum > 0).all():
        return None
    gains = plate_sum / fill_sum
    if not ((gains > MATCH_RANGE[0]) & (gains < MATCH_RANGE[1])).all():
        return None
    return tuple(round(float(g), 4) for g in gains)


# --------------------------------------------------------------------- outpaint (cvt1.15)
OUTPAINT_SHARE = 0.95  # as Nano Banana's CANVAS_SHARE: this share of the masked pixels black is an outpaint
BLACK = 0.002


def is_outpaint(picture: np.ndarray, mask: np.ndarray, every: int = 0) -> bool:
    """True when nearly all the masked pixels are black, as the Outpaint Canvas leaves the area to fill: a new edge,
    not something removed. Looked at on up to 8 frames over the range, or every `every`th frame."""
    step = every or max(1, len(mask) // 8)
    m = mask[::step] > 0.5
    if not m.any():
        return False
    black = np.max(np.abs(picture[::step][..., :3]), axis=-1) <= BLACK
    return float(black[m].mean()) >= OUTPAINT_SHARE


# --------------------------------------------------------------------- the job
def make_fill(picture: np.ndarray, matte: np.ndarray, seed: int, model, space: str = hdr.AS_IS,  # noqa: ANN001
              size: str = FULL) -> np.ndarray:
    """(N,H,W,3) picture and (N,H,W) grown mask -> the model's picture, same size
    and same color space. model(reference, seed) takes and returns (N,H,W,3) in 0-1 at a size the model accepts.
    size HALF (cvt1.15): the model works at half the size and its picture is scaled back up."""
    n, h, w = matte.shape
    if picture.shape != (n, h, w, 3):
        raise ValueError(f"picture is {picture.shape}, mask is {matte.shape}")
    if not matte.any():
        raise ValueError("the mask is empty over the whole range: white marks what to fill")
    load = load_of(work_side(w, size), work_side(h, size), n)
    if load > MAX_MPX_FRAMES:
        raise ValueError(f"{w}x{h} over {n} frames is {load:.0f} megapixel-frames; the limit is {MAX_MPX_FRAMES:.0f}")
    # The model takes 0-1. What lies outside that is lost in the fill only, never in the plate.
    clean = hdr.for_model(picture, space)
    hole = grow(matte, HOLE_MARGIN)
    if size == HALF:
        clean, hole = halve(clean), halve_mask(hole)
    reference = green_composite(clean, hole)
    del clean
    rh, rw = reference.shape[1:3]
    padded, (top, left) = padding.pad_spatial(reference)
    padded = padding.pad_temporal(padded)
    made = model(padded, seed)
    if made.shape != padded.shape:
        raise RuntimeError(f"the model made {made.shape}, expected {padded.shape}")
    made = made[:n, top:top + rh, left:left + rw]
    if size == HALF:
        made = enlarge(np.asarray(made, np.float32), h, w)
    return hdr.from_model(made, space)


def looks_linear(picture: np.ndarray) -> bool:
    """A picture with a real share of values well above 1 is scene-linear or HDR, not Rec.709."""
    return bool(np.mean(np.nan_to_num(picture[:: max(1, len(picture) // 8)]) > 1.05) > 0.002)


# --------------------------------------------------------------------- names
def safe(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_.]", "_", text)).strip("_.")


def take_name(prefix: str, comp: str) -> str:
    """The prefix goes before the clip's (or comp's) name."""
    return "_".join(p for p in (safe(prefix), safe(comp)) if p) or "shot"


INPAINT = "LTXInpaint"
OUTPAINT = "LTXOutpaint"  # cvt1.15: a take that adds a new edge


def next_version(folders: list[str], name: str, kind: str = INPAINT) -> int:
    """Versions carry on from what is already there, so an earlier take is never replaced."""
    pattern = re.compile(re.escape(f"{name}_{kind}_v") + r"(\d+)(\.part)?$")
    best = 0
    for folder in folders:
        try:
            for entry in os.listdir(folder):
                found = pattern.match(entry)
                if found:
                    best = max(best, int(found.group(1)))
        except OSError:
            pass
    return best + 1


def take_folder(name: str, version: int, kind: str = INPAINT) -> str:
    return f"{name}_{kind}_v{version:03d}"


def frame_file(folder: str, part: str, frame: int, last: int = 0) -> str:
    """<take>/<take>_fill.1001.exr. Four digits, or more for every file if the last frame needs them, so they sort
    (cvt1.09; it was five)."""
    digits = max(4, len(str(max(frame, last))))
    return os.path.join(folder, f"{os.path.basename(folder)}_{part}.{frame:0{digits}d}.exr")
