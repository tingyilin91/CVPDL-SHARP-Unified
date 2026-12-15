"""Projection helpers (numpy). Camera convention matches the repo: OpenCV, source camera at origin."""

from __future__ import annotations

import numpy as np


def intrinsics(f_px: float, width: int, height: int) -> np.ndarray:
    """3x3 pinhole K with the repo's principal point convention ((W-1)/2, (H-1)/2)."""
    return np.array(
        [[f_px, 0.0, (width - 1) / 2.0], [0.0, f_px, (height - 1) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def project(xyz: np.ndarray, K: np.ndarray, w2c: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Project world points. Returns (uv (N,2) float, z (N,) camera depth)."""
    p = np.asarray(xyz, dtype=np.float64)
    if w2c is not None:
        p = p @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    zs = np.where(np.abs(z) < 1e-12, 1e-12, z)
    u = K[0, 0] * p[:, 0] / zs + K[0, 2]
    v = K[1, 1] * p[:, 1] / zs + K[1, 2]
    return np.stack([u, v], axis=1), z


def pixel_rays(uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unit-z rays (x/z, y/z, 1) through pixel coordinates."""
    uv = np.asarray(uv, dtype=np.float64)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], axis=1)


def unproject(uv: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixel + z-depth -> source-camera 3D points."""
    return pixel_rays(uv, K) * np.asarray(depth, dtype=np.float64)[:, None]


def pixel_grid(height: int, width: int) -> np.ndarray:
    """(H*W, 2) pixel centres in row-major order."""
    v, u = np.mgrid[0:height, 0:width]
    return np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64)


def zbuffer_depth(
    xyz: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    w2c: np.ndarray | None = None,
    radius_px: np.ndarray | None = None,
    return_index: bool = False,
):
    """Nearest-depth map from point centres (inf where empty).

    radius_px (N,) optionally splats each point as a square of that integer radius (clipped to 3).
    With return_index, also returns the winning point index per pixel (-1 where empty).
    """
    uv, z = project(xyz, K, w2c)
    ok = z > 1e-6
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    ids = np.arange(len(z))
    r = np.zeros(len(z), dtype=np.int64) if radius_px is None else np.clip(np.round(radius_px), 0, 3).astype(np.int64)

    pix_list, pid_list = [], []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            sel = ok & (r >= max(abs(dx), abs(dy)))
            if not sel.any():
                continue
            uu, vv = u[sel] + dx, v[sel] + dy
            inb = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            pix_list.append(vv[inb] * width + uu[inb])
            pid_list.append(ids[sel][inb])

    depth = np.full(height * width, np.inf)
    index = np.full(height * width, -1, dtype=np.int64)
    if pix_list:
        pix = np.concatenate(pix_list)
        pid = np.concatenate(pid_list)
        np.minimum.at(depth, pix, z[pid])
        if return_index:
            win = z[pid] <= depth[pix]
            index[pix[win]] = pid[win]
    depth = depth.reshape(height, width)
    if return_index:
        return depth, index.reshape(height, width)
    return depth


def shift_bool(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a 2D array without wrap-around (zeros / False fill)."""
    out = np.zeros_like(mask)
    h, w = mask.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = mask[ys, xs]
    return out


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square binary dilation by `radius` px (numpy only)."""
    m = mask.astype(bool)
    if radius <= 0:
        return m.copy()
    out = m.copy()
    for _ in range(radius):  # separable: grow by 1 px in 8-neighbourhood per pass
        grown = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    grown |= shift_bool(out, dy, dx)
        out = grown
    return out


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return ~dilate(~mask.astype(bool), radius)


def _sliding(a: np.ndarray, radius: int, axis: int, fn, fill: float) -> np.ndarray:
    pad = [(0, 0), (0, 0)]
    pad[axis] = (radius, radius)
    p = np.pad(a, pad, constant_values=fill)
    n = a.shape[axis]
    out = np.full(a.shape, fill)
    for k in range(2 * radius + 1):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(k, k + n)
        out = fn(out, p[tuple(sl)])
    return out


def local_min_max(depth: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Square-window min and max of a float map, ignoring inf (empty) pixels.

    Separable (rows then columns), so cost grows with the radius, not its square.
    """
    finite = np.isfinite(depth)
    lo = np.where(finite, depth, np.inf)
    hi = np.where(finite, depth, -np.inf)
    lo = _sliding(_sliding(lo, radius, 1, np.minimum, np.inf), radius, 0, np.minimum, np.inf)
    hi = _sliding(_sliding(hi, radius, 1, np.maximum, -np.inf), radius, 0, np.maximum, -np.inf)
    return lo, hi


def mask_boundary_points(mask: np.ndarray) -> np.ndarray:
    """(N,2) uv of mask pixels that touch a non-mask 4-neighbour."""
    m = mask.astype(bool)
    inner = m & shift_bool(m, 1, 0) & shift_bool(m, -1, 0) & shift_bool(m, 0, 1) & shift_bool(m, 0, -1)
    v, u = np.nonzero(m & ~inner)
    return np.stack([u, v], axis=1).astype(np.float64)


def front_surface_ids(xyz: np.ndarray, K: np.ndarray, width: int, height: int, mask: np.ndarray, tol: float = 0.06) -> np.ndarray:
    """Indices of points that project inside `mask` and lie within `tol` (relative) of the per-pixel front depth."""
    depth = zbuffer_depth(xyz, K, width, height)
    uv, z = project(xyz, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inb = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    ids = np.nonzero(inb)[0]
    uu, vv = u[ids], v[ids]
    keep = mask[vv, uu] & (z[ids] <= depth[vv, uu] * (1.0 + tol))
    return ids[keep]
