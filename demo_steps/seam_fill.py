"""Minimal mode, step 6-8 replacement: a thin seam band behind depth edges.

SHARP stays untouched. Where a depth edge will open up along the path, a band of `width` px on the
near side of the edge gets a second layer at the neighbouring background depth (smoothed), coloured
by LaMa on that band only. At 0 deg these points sit behind SHARP's foreground and are hidden.
"""

from __future__ import annotations

import numpy as np

from .geometry import dilate, local_min_max, shift_bool
from .rubber_sheet import parallax_px


def box_mean(values: np.ndarray, valid: np.ndarray, radius: int) -> np.ndarray:
    """Mean of `values` over valid pixels in a (2r+1)^2 window (nan where no valid pixel)."""
    v = np.where(valid, values, 0.0).astype(np.float64)
    c = valid.astype(np.float64)

    def box(a):
        for ax in (0, 1):
            p = np.pad(a, [(radius + 1, radius) if i == ax else (0, 0) for i in range(2)])
            cs = np.cumsum(p, axis=ax)
            hi = [slice(None)] * 2
            lo = [slice(None)] * 2
            n = a.shape[ax]
            hi[ax] = slice(2 * radius + 1, 2 * radius + 1 + n)
            lo[ax] = slice(0, n)
            a = cs[tuple(hi)] - cs[tuple(lo)]
        return a

    s, k = box(v), box(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k > 0, s / np.maximum(k, 1e-12), np.nan)


def grow_fill(values: np.ndarray, known: np.ndarray, target: np.ndarray, steps: int) -> np.ndarray:
    """Spread known values into target ring by ring (mean of known 8-neighbours)."""
    v = np.where(known, values, 0.0).astype(np.float64)
    k = known.copy()
    for _ in range(steps):
        todo = target & ~k
        if not todo.any():
            break
        s = np.zeros_like(v)
        c = np.zeros_like(v)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    s += shift_bool(v, dy, dx)
                    c += shift_bool(k.astype(np.float64), dy, dx)
        new = todo & (c > 0)
        v[new] = s[new] / c[new]
        k = k | new
    return np.where(k, v, np.nan)


def seam_band(
    depth: np.ndarray,
    f_px: float,
    baseline: float,
    min_shift_px: float = 1.0,
    window: int = 3,
    min_px: int = 10,
    max_px: int = 20,
    smooth_px: int = 7,
    depth_bias: float = 0.02,
    rel_margin: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Returns (band, background_depth (nan outside band), width_px)."""
    shape = depth.shape
    lo, hi = local_min_max(depth, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        disc = np.isfinite(lo) & np.isfinite(hi) & (parallax_px(lo, hi, f_px, baseline) > min_shift_px)
    if not disc.any():
        return np.zeros(shape, bool), np.full(shape, np.nan), 0
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = float(np.nanmax(parallax_px(lo[disc], hi[disc], f_px, baseline)))
    width = int(np.clip(np.ceil(shift) + 2, min_px, max_px))
    close, far = local_min_max(depth, width)
    finite = np.isfinite(depth)
    with np.errstate(invalid="ignore", divide="ignore"):
        near = finite & np.isfinite(far) & (depth < far * (1.0 - rel_margin)) & (parallax_px(depth, far, f_px, baseline) > min_shift_px)
    zone = dilate(disc, width)
    band = near & zone
    # background side of the same edges: clearly farther than the nearest thing within reach
    # (pixels deep inside the foreground are neither near-side band nor background)
    with np.errstate(invalid="ignore"):
        ref = zone & finite & ~near & (depth > close * (1.0 + rel_margin))
    bg = grow_fill(depth, ref, band, steps=2 * width + 2)
    bg = box_mean(bg, band & np.isfinite(bg), smooth_px) if smooth_px > 0 else bg
    band &= np.isfinite(bg)
    bg = np.where(band, bg * (1.0 + depth_bias), np.nan)
    return band, bg, width
