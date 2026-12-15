"""Step 5: cut the rubber sheet.

SHARP stretches Gaussians across depth discontinuities, joining foreground and background.
Where the parallax between neighbouring depths exceeds `min_shift_px` along the camera path,
Gaussians lying between the near and far side are snapped (along their ray) to the near side
and their size is capped, so the real hole opens up and can be filled later.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import local_min_max, project, zbuffer_depth


def parallax_px(z_near: float | np.ndarray, z_far: float | np.ndarray, f_px: float, baseline: float):
    """Relative image motion between two depths for a camera translation of `baseline`."""
    return f_px * baseline * np.abs(1.0 / np.asarray(z_near) - 1.0 / np.asarray(z_far))


def orbit_baseline(pivot: np.ndarray, max_deg: float) -> float:
    """Camera-centre travel at the end of a +-max_deg arc around `pivot` (source camera at origin)."""
    return 2.0 * float(np.linalg.norm(pivot)) * math.sin(math.radians(max_deg) / 2.0)


def cut_rubber_sheet(
    xyz: np.ndarray,
    scales: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    baseline: float,
    window: int = 3,
    min_shift_px: float = 1.0,
    cap_px: float = 2.0,
    rel_margin: float = 0.05,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (new_xyz, new_scales, cut_ids). `eligible` (N,) bool limits which points may move."""
    xyz = np.asarray(xyz, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    f = float(K[0, 0])
    depth = zbuffer_depth(xyz, K, width, height)
    lo, hi = local_min_max(depth, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        disc = np.isfinite(lo) & np.isfinite(hi) & (parallax_px(lo, hi, f, baseline) > min_shift_px)

    uv, z = project(xyz, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inb = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if eligible is not None:
        inb &= eligible
    ids = np.nonzero(inb)[0]
    uu, vv, zz = u[ids], v[ids], z[ids]
    at_edge = disc[vv, uu]
    zlo, zhi = lo[vv, uu], hi[vv, uu]
    not_far_side = zz < zhi * (1.0 - rel_margin)
    bridge = at_edge & (zz > zlo * (1.0 + rel_margin)) & not_far_side
    near_side = at_edge & not_far_side  # near-side + bridges get their size capped

    new_xyz, new_scales = xyz.copy(), scales.copy()
    b_ids = ids[bridge]
    ratio = zlo[bridge] / zz[bridge]
    new_xyz[b_ids] *= ratio[:, None]
    new_scales[b_ids] *= ratio[:, None]

    c_ids = ids[near_side]
    limit = cap_px * new_xyz[c_ids, 2] / f
    smax = new_scales[c_ids].max(axis=1)
    shrink = np.minimum(1.0, limit / np.maximum(smax, 1e-12))
    new_scales[c_ids] *= shrink[:, None]
    changed = np.union1d(b_ids, c_ids[shrink < 1.0])
    return new_xyz, new_scales, changed
