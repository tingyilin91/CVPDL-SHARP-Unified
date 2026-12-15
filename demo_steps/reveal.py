"""Step 6: predict what the camera path reveals.

- outpaint margins: how far beyond each frame edge the novel views see (from parallax)
- back-layer reveal: which source pixels of the "object removed" background layer become
  visible somewhere along the path (renders the real scene, so diagonal and vertical
  reveals are caught too, not just horizontal jumps)
"""

from __future__ import annotations

import numpy as np

from .geometry import dilate, local_min_max, pixel_grid, pixel_rays, project, unproject, zbuffer_depth
from .rubber_sheet import parallax_px


def _border_pixels(width: int, height: int) -> np.ndarray:
    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    return np.concatenate(
        [
            np.stack([u, np.zeros_like(u)], 1),
            np.stack([u, np.full_like(u, height - 1)], 1),
            np.stack([np.zeros_like(v), v], 1),
            np.stack([np.full_like(v, width - 1), v], 1),
        ]
    )


def outpaint_margins(
    K: np.ndarray, width: int, height: int, poses_w2c: list[np.ndarray], border_depth: float, pad: int = 0
) -> dict[str, int]:
    """Pixels needed beyond each source edge so every novel view's frame is covered.

    Each novel border ray is intersected with the fronto-parallel plane z = border_depth
    (source frame) and projected back into the source image.
    """
    need = dict(left=0.0, right=0.0, top=0.0, bottom=0.0)
    border = _border_pixels(width, height)
    rays_cam = pixel_rays(border, K)
    for w2c in poses_w2c:
        R, t = w2c[:3, :3], w2c[:3, 3]
        c = -R.T @ t
        dirs = rays_cam @ R  # world directions (R^T r)
        ok = np.abs(dirs[:, 2]) > 1e-9
        s = (border_depth - c[2]) / np.where(ok, dirs[:, 2], 1.0)
        pts = c + dirs * s[:, None]
        uv, _ = project(pts[ok & (s > 0)], K)
        need["left"] = max(need["left"], -uv[:, 0].min())
        need["right"] = max(need["right"], uv[:, 0].max() - (width - 1))
        need["top"] = max(need["top"], -uv[:, 1].min())
        need["bottom"] = max(need["bottom"], uv[:, 1].max() - (height - 1))
    return {k: int(np.ceil(max(0.0, val) - 1e-9)) + (pad if val > 1e-9 else 0) for k, val in need.items()}


def back_layer_reveal(
    front_xyz: np.ndarray,
    front_radius_px: np.ndarray | None,
    back_depth: np.ndarray,
    candidate_mask: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    poses_w2c: list[np.ndarray],
    rel_eps: float = 0.02,
) -> np.ndarray:
    """Source-pixel mask of back-layer points (candidates at `back_depth`) that some pose sees.

    A back point is seen when it lands inside the novel frame and nothing in the current scene
    is nearer there (by more than rel_eps), including where the scene has a hole.
    """
    vs, us = np.nonzero(candidate_mask & np.isfinite(back_depth))
    revealed = np.zeros((height, width), dtype=bool)
    if len(us) == 0:
        return revealed
    uv_src = np.stack([us, vs], 1).astype(np.float64)
    back_xyz = unproject(uv_src, back_depth[vs, us], K)
    for w2c in poses_w2c:
        front = zbuffer_depth(front_xyz, K, width, height, w2c=w2c, radius_px=front_radius_px)
        uv, z = project(back_xyz, K, w2c)
        u = np.round(uv[:, 0]).astype(np.int64)
        v = np.round(uv[:, 1]).astype(np.int64)
        inb = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        seen = np.zeros(len(z), dtype=bool)
        seen[inb] = z[inb] <= front[v[inb], u[inb]] * (1.0 + rel_eps)
        revealed[vs[seen], us[seen]] = True
    return revealed


def footprint_radius_px(xyz: np.ndarray, scales: np.ndarray, f_px: float) -> np.ndarray:
    """Projected radius of each Gaussian in the source view (for z-buffer splatting)."""
    return f_px * np.asarray(scales).max(axis=1) / np.maximum(np.asarray(xyz)[:, 2], 1e-6)


def depth_edge_band(
    depth: np.ndarray,
    f_px: float,
    baseline: float,
    min_shift_px: float = 1.0,
    window: int = 3,
    max_px: int = 48,
    rel_margin: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Near-side pixels of every depth discontinuity that the path can uncover, with the far depth behind them.

    SHARP_DEMO step 6 finds every hole the path opens, not only behind parsed objects. A pixel is in
    the band when it lies within the path's largest parallax of a discontinuity and something nearby
    is farther by more than `min_shift_px` of parallax. Returns (band, back_depth (nan outside), radius).
    """
    lo, hi = local_min_max(depth, window)
    with np.errstate(invalid="ignore", divide="ignore"):
        disc = np.isfinite(lo) & np.isfinite(hi) & (parallax_px(lo, hi, f_px, baseline) > min_shift_px)
    if not disc.any():
        return np.zeros(depth.shape, bool), np.full(depth.shape, np.nan), 0
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = parallax_px(lo[disc], hi[disc], f_px, baseline)
    radius = int(min(max_px, np.ceil(np.nanmax(shift)) + 2))
    _, far = local_min_max(depth, radius)
    with np.errstate(invalid="ignore", divide="ignore"):
        near = (
            np.isfinite(depth)
            & np.isfinite(far)
            & (depth < far * (1.0 - rel_margin))
            & (parallax_px(depth, far, f_px, baseline) > min_shift_px)
        )
    band = near & dilate(disc, radius)
    back = np.where(band, far, np.nan)
    return band, back, radius
