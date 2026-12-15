"""SHARP Gaussians that turn into dotted streaks when the camera moves (v6, laptop v5 run).

Two kinds, both removed only where the 0-deg view cannot change:
- edge streaks: Gaussians at a depth jump whose centre sits in the gap between the near and far
  surface, or whose depth extent spans the gap. They stay hidden behind the near surface at 0 deg
  and show up as dotted lines once the camera moves. Removed only where SHARP's other Gaussians in
  front of them are opaque at 0 deg (the same gate as the seam points).
- off-frame splats: Gaussians whose whole 2D footprint lies outside the source image. They cannot
  show at 0 deg and draw sparse dots over the outpainted margin at +-12 deg.
"""

from __future__ import annotations

import numpy as np

from .geometry import local_min_max, project
from .seam_fill import front_alpha, grow_fill

GSPLAT_AA = 0.3  # px^2 that gsplat adds to every projected covariance


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(N,4) wxyz quaternions -> (N,3,3) rotation matrices (normalised first)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def covariance(scales: np.ndarray, quats: np.ndarray) -> np.ndarray:
    R = quat_to_rot(quats)
    return np.einsum("nij,nj,nkj->nik", R, np.asarray(scales, dtype=np.float64) ** 2, R)


def projected_sigma_px(means: np.ndarray, scales: np.ndarray, quats: np.ndarray, f_px: float, aa: float = 0.0) -> np.ndarray:
    """Largest 1-sigma radius of each Gaussian's 2D footprint in the source view (EWA projection)."""
    m = np.asarray(means, dtype=np.float64)
    z = np.maximum(m[:, 2], 1e-6)
    cov = covariance(scales, quats)
    j0 = np.stack([f_px / z, np.zeros_like(z), -f_px * m[:, 0] / z**2], 1)
    j1 = np.stack([np.zeros_like(z), f_px / z, -f_px * m[:, 1] / z**2], 1)
    c00 = np.einsum("ni,nij,nj->n", j0, cov, j0) + aa
    c11 = np.einsum("ni,nij,nj->n", j1, cov, j1) + aa
    c01 = np.einsum("ni,nij,nj->n", j0, cov, j1)
    lam = 0.5 * (c00 + c11) + np.sqrt(0.25 * (c00 - c11) ** 2 + c01**2)
    return np.sqrt(np.maximum(lam, 0.0))


def depth_extent(scales: np.ndarray, quats: np.ndarray) -> np.ndarray:
    """3-sigma half extent of each Gaussian along the camera z axis."""
    return 3.0 * np.sqrt(np.maximum(covariance(scales, quats)[:, 2, 2], 0.0))


def offframe(means, scales, quats, K, width: int, height: int) -> np.ndarray:
    """Gaussians in front of the camera whose 3-sigma footprint (with gsplat's AA) misses the image."""
    uv, z = project(means, K)
    r = 3.0 * projected_sigma_px(means, scales, quats, float(K[0, 0]), aa=GSPLAT_AA)
    u, v = uv[:, 0], uv[:, 1]
    out = (u + r < -0.5) | (u - r > width - 0.5) | (v + r < -0.5) | (v - r > height - 0.5)
    return (z > 1e-6) & out


def straddles(means, scales, quats, K, width: int, height: int, near: np.ndarray, far: np.ndarray, gap_rel: float = 0.03) -> np.ndarray:
    """Gaussians at a depth jump that sit in the gap between the near and far surface or span it."""
    uv, z = project(means, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inside = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    n = np.full(len(z), np.nan)
    f = np.full(len(z), np.nan)
    n[inside], f[inside] = near[v[inside], u[inside]], far[v[inside], u[inside]]
    with np.errstate(invalid="ignore"):
        ok = inside & np.isfinite(n) & np.isfinite(f) & (f > n * (1.0 + 2.0 * gap_rel))
        lo, hi = n * (1.0 + gap_rel), f * (1.0 - gap_rel)
        ext = depth_extent(scales, quats)
        in_gap = (z > lo) & (z < hi)
        spans = (z - ext < lo) & (z + ext > hi)
    return ok & (in_gap | spans)


def hidden_at_zero(means, scales, quats, opacities, K, width: int, height: int, cand: np.ndarray, min_alpha: float, max_radius: int = 6):
    """Which candidates sit behind opaque non-candidate Gaussians over their whole 0-deg footprint.

    Alpha in front of each candidate counts only non-candidates (all candidates may go) and only
    centre splats (underestimates alpha, so it errs towards keeping a Gaussian).
    """
    idx = np.flatnonzero(cand)
    ok = np.zeros(len(means), bool)
    if not len(idx):
        return ok
    uv, z = project(means[idx], K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inside = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    r = np.ceil(3.0 * projected_sigma_px(means[idx], scales[idx], quats[idx], float(K[0, 0]), aa=GSPLAT_AA)).astype(np.int64)
    inside &= r <= max_radius
    if not inside.any():
        return ok
    zmin = np.full(height * width, np.inf)
    np.minimum.at(zmin, v[inside] * width + u[inside], z[inside] * (1.0 - 1e-3))
    zmin = zmin.reshape(height, width)
    has = np.isfinite(zmin)
    from .geometry import dilate

    around = dilate(has, max_radius)
    lim = grow_fill(np.where(has, zmin, 0.0), has, around, steps=max_radius + 1)
    keep = ~cand
    alpha = front_alpha(means[keep], opacities[keep], K, width, height, lim)
    masked = np.where(np.isfinite(lim), alpha, np.inf)
    for rad in np.unique(r[inside]):
        a_min, _ = local_min_max(masked, max(int(rad), 1))
        sel = inside & (r == rad)
        ok[idx[sel]] = a_min[v[sel], u[sel]] >= min_alpha
    return ok


def find_streaks(means, scales, quats, opacities, K, width, height, eligible, near=None, far=None, gap_rel=0.03, min_alpha=0.998,
                 max_radius=6, off_frame=True):
    """Returns (remove mask, report). eligible: SHARP's own Gaussians."""
    eligible = np.asarray(eligible, bool)
    rep = dict(n_edge_candidates=0, n_edge_removed=0, n_edge_blocked_0deg=0, n_offframe_removed=0)
    remove = np.zeros(len(means), bool)
    if off_frame:
        off = eligible & offframe(means, scales, quats, K, width, height)
        remove |= off
        rep["n_offframe_removed"] = int(off.sum())
    if near is not None and far is not None:
        cand = eligible & ~remove & straddles(means, scales, quats, K, width, height, near, far, gap_rel)
        hid = hidden_at_zero(means, scales, quats, opacities, K, width, height, cand, min_alpha, max_radius)
        remove |= cand & hid
        rep.update(n_edge_candidates=int(cand.sum()), n_edge_removed=int((cand & hid).sum()), n_edge_blocked_0deg=int((cand & ~hid).sum()))
    rep["n_removed"] = int(remove.sum())
    return remove, rep
