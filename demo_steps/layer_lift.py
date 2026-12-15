"""Step 8: lift revealed / generated pixels into Gaussians.

Generated content takes the depth of the surface behind it and is never nearer than that
surface; each pixel becomes one Gaussian sized to its pixel footprint, merged directly with
SHARP's points (no second SHARP pass, no second scale/focal alignment).
"""

from __future__ import annotations

import numpy as np

from .geometry import pixel_grid, pixel_rays, unproject
from .shape_depth import fit_plane_ransac


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _interp_lines(depth: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation across each row between the nearest known pixels on both sides."""
    out = np.full(depth.shape, np.nan)
    known = ~hole & np.isfinite(depth)
    idx = np.arange(depth.shape[1])
    for r in range(depth.shape[0]):
        k = np.nonzero(known[r])[0]
        h = np.nonzero(hole[r])[0]
        if len(k) < 2 or len(h) == 0:
            continue
        inside = (h > k[0]) & (h < k[-1])  # both sides exist
        hh = h[inside]
        out[r, hh] = np.interp(idx[hh], k, depth[r, k])
    return out, known


def _nearest_fill(values: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """Fill `miss` pixels from known ones: nearest along the row, then along the column for empty rows. O(HW)."""
    v = np.where(miss | ~np.isfinite(values), np.nan, values).astype(np.float64)
    known = ~np.isnan(v)
    idx = np.arange(v.shape[1])
    for r in range(v.shape[0]):
        k = np.nonzero(known[r])[0]
        if len(k):
            row = v[r]
            near = k[np.clip(np.searchsorted(k, idx), 0, len(k) - 1)]
            near_l = k[np.clip(np.searchsorted(k, idx) - 1, 0, len(k) - 1)]
            pick = np.where(np.abs(near - idx) <= np.abs(near_l - idx), near, near_l)
            v[r] = np.where(np.isnan(row), row[pick], row)
    col_known = ~np.isnan(v)
    if (~col_known).any():
        jdx = np.arange(v.shape[0])
        for c in range(v.shape[1]):
            k = np.nonzero(col_known[:, c])[0]
            if len(k):
                v[:, c] = np.interp(jdx, k, v[k, c])
    if np.isnan(v).any():
        v[np.isnan(v)] = np.nanmedian(values[np.isfinite(values)]) if np.isfinite(values).any() else 1.0
    return v[miss]


def fill_back_depth(depth: np.ndarray, hole: np.ndarray, rel_eps: float = 0.0) -> np.ndarray:
    """Depth of the surface *behind* `hole` (e.g. an object mask), from the surrounding background.

    Row and column interpolations are averaged; a pixel only one of them reaches takes that one,
    pixels neither reaches take the nearest finite fill. The result is never nearer than the
    current (foreground) depth there, times (1 + rel_eps).
    """
    hole = hole.astype(bool)
    rows, _ = _interp_lines(depth, hole)
    cols, _ = _interp_lines(depth.T, hole.T)
    cols = cols.T
    stack = np.stack([rows, cols])
    cnt = np.isfinite(stack).sum(0)
    fill = np.where(cnt > 0, np.nansum(stack, axis=0) / np.maximum(cnt, 1), np.nan)
    out = depth.astype(np.float64).copy()
    got = hole & np.isfinite(fill)
    out[got] = fill[got]
    miss = hole & ~got
    if miss.any():
        out[miss] = _nearest_fill(out, miss)
    fg = np.where(np.isfinite(depth), depth, 0.0)
    out[hole] = np.maximum(out[hole], fg[hole] * (1.0 + rel_eps))
    return out


def enforce_behind(gen_depth: np.ndarray, behind_depth: np.ndarray) -> np.ndarray:
    """Generated content is never nearer than the surface behind it."""
    return np.maximum(gen_depth, behind_depth)


def lift_pixels(
    rgb_u8: np.ndarray, depth: np.ndarray, mask: np.ndarray, K: np.ndarray, scale_mult: float = 0.6, opacity: float = 0.95
) -> dict[str, np.ndarray]:
    """One isotropic Gaussian per masked pixel on that pixel's ray (colours in linear RGB, quats wxyz)."""
    vs, us = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    uv = np.stack([us, vs], 1).astype(np.float64)
    z = depth[vs, us].astype(np.float64)
    means = unproject(uv, z, K)
    s = scale_mult * z / float(K[0, 0])
    n = len(z)
    quats = np.zeros((n, 4))
    quats[:, 0] = 1.0
    return dict(
        means=means,
        scales=np.repeat(s[:, None], 3, axis=1),
        quats=quats,
        colors=srgb_to_linear(rgb_u8[vs, us].astype(np.float64) / 255.0),
        opacities=np.full(n, opacity),
        uv=uv,
    )


def _side_of(canvas_shape, margins, height, width):
    """Label each canvas pixel by the source side it extends ('in' for inside)."""
    hc, wc = canvas_shape
    v, u = np.mgrid[0:hc, 0:wc]
    su = u - margins["left"]
    sv = v - margins["top"]
    over = np.stack([-su, su - (width - 1), -sv, sv - (height - 1)])  # left,right,top,bottom
    side = np.argmax(over, axis=0)
    inside = (over <= 0).all(axis=0)
    return np.where(inside, -1, side), su, sv


def extrapolate_canvas_depth(
    depth: np.ndarray,
    margins: dict[str, int],
    K: np.ndarray,
    band: int = 8,
    prior_inv_depth: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Depth for an outpaint canvas: source depth inside, extrapolated outside.

    Outside pixels use (a) the Depth-Anything-style prior if given, affinely aligned in inverse
    depth to SHARP on each edge band, or else (b) a RANSAC plane fitted to that edge band.
    Falls back to the nearest edge depth. Returns (canvas_depth, canvas_K).
    """
    h, w = depth.shape
    L, R, T, B = (int(margins.get(k, 0)) for k in ("left", "right", "top", "bottom"))
    hc, wc = h + T + B, w + L + R
    Kc = K.copy()
    Kc[0, 2] += L
    Kc[1, 2] += T
    canvas = np.full((hc, wc), np.nan)
    canvas[T : T + h, L : L + w] = depth
    side, su, sv = _side_of((hc, wc), dict(left=L, top=T), h, w)
    bands = [
        (slice(None), slice(0, band)),
        (slice(None), slice(w - band, w)),
        (slice(0, band), slice(None)),
        (slice(h - band, h), slice(None)),
    ]
    grid = pixel_grid(h, w).reshape(h, w, 2)
    for s, (rs, cs) in enumerate(bands):
        sel = side == s
        if not sel.any():
            continue
        bz = depth[rs, cs]
        buv = grid[rs, cs]
        ok = np.isfinite(bz) & (bz > 0)
        vals = None
        if prior_inv_depth is not None:
            pr = prior_inv_depth[T : T + h, L : L + w][rs, cs]
            okp = ok & np.isfinite(pr)
            if okp.sum() >= 8:
                A = np.stack([pr[okp], np.ones(okp.sum())], 1)
                a, b = np.linalg.lstsq(A, 1.0 / bz[okp], rcond=None)[0]
                inv = a * prior_inv_depth[sel] + b
                vals = np.where(inv > 1e-9, 1.0 / np.maximum(inv, 1e-9), np.nan)
        if vals is None and ok.sum() >= 8:
            pts = unproject(buv[ok], bz[ok], K)
            try:
                n, d, _ = fit_plane_ransac(pts, thresh=0.01 * float(np.median(bz[ok])), iters=200, seed=seed)
                cv_, cu_ = np.nonzero(sel)
                rays = pixel_rays(np.stack([cu_, cv_], 1).astype(np.float64), Kc)
                with np.errstate(divide="ignore", invalid="ignore"):
                    zz = -d / (rays @ n)
                vals = np.where(np.isfinite(zz) & (zz > 0), zz, np.nan)
            except ValueError:
                vals = None
        if vals is not None:
            canvas[sel] = vals
    # fallback: nearest edge depth (clamped source coordinates)
    bad = np.isnan(canvas)
    if bad.any():
        cu = np.clip(su[bad], 0, w - 1)
        cv = np.clip(sv[bad], 0, h - 1)
        canvas[bad] = depth[cv, cu]
    # guard against plane fold-over: outside pixels stay at least half as deep as the nearest edge pixel
    out = side >= 0
    cu = np.clip(su[out], 0, w - 1)
    cv = np.clip(sv[out], 0, h - 1)
    canvas[out] = np.maximum(canvas[out], 0.5 * depth[cv, cu])
    return canvas, Kc
