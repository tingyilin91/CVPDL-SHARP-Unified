"""Total opacity of a Gaussian scene from a posed camera (v7), in numpy.

gsplat's alpha = 1 - prod(1 - a_i) does not depend on the blending order, so it can be summed
point by point: EWA-projected 2D Gaussians, gsplat's 0.3 px^2 anti-alias blur, 3-sigma cut-off.
Used to find where the final scene leaves holes on the orbit, so seam points go only there.
"""

from __future__ import annotations

import numpy as np

from .geometry import dilate
from .streaks import GSPLAT_AA, covariance


def alpha_map(
    means, scales, quats, opacities, K, width: int, height: int, w2c=None, max_r: int = 8, aa: float = GSPLAT_AA,
    alpha_cap: float = 0.999, only=None,
) -> np.ndarray:
    """(H, W) accumulated alpha. only: optional (H, W) bool, pixels that matter (others come out 0)."""
    m = np.asarray(means, dtype=np.float64)
    cov = covariance(scales, quats)
    if w2c is not None:
        R = np.asarray(w2c, dtype=np.float64)[:3, :3]
        m = m @ R.T + np.asarray(w2c, dtype=np.float64)[:3, 3]
        cov = np.einsum("ij,njk,lk->nil", R, cov, R)
    o = np.clip(np.asarray(opacities, dtype=np.float64), 0.0, 1.0)
    ok = m[:, 2] > 1e-6
    z = np.where(ok, m[:, 2], 1.0)
    f, fy = float(K[0, 0]), float(K[1, 1])
    u = f * m[:, 0] / z + K[0, 2]
    v = fy * m[:, 1] / z + K[1, 2]
    j00, j02 = f / z, -f * m[:, 0] / z**2
    j11, j12 = fy / z, -fy * m[:, 1] / z**2
    a = j00 * j00 * cov[:, 0, 0] + 2 * j00 * j02 * cov[:, 0, 2] + j02 * j02 * cov[:, 2, 2] + aa
    c = j11 * j11 * cov[:, 1, 1] + 2 * j11 * j12 * cov[:, 1, 2] + j12 * j12 * cov[:, 2, 2] + aa
    b = j00 * j11 * cov[:, 0, 1] + j00 * j12 * cov[:, 0, 2] + j02 * j11 * cov[:, 2, 1] + j02 * j12 * cov[:, 2, 2]
    det = np.maximum(a * c - b * b, 1e-12)
    ia, ib, ic = c / det, -b / det, a / det
    lam = 0.5 * (a + c) + np.sqrt(0.25 * (a - c) ** 2 + b * b)
    r = np.minimum(np.ceil(3.0 * np.sqrt(lam)), max_r).astype(np.int64)
    ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    ok &= (ui + r + 1 >= 0) & (ui - r - 1 < width) & (vi + r + 1 >= 0) & (vi - r - 1 < height) & (o > 0)
    if only is not None:
        near = dilate(np.asarray(only, bool), max_r + 2)
        inside = ok & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        keep_pt = np.zeros(len(ok), bool)
        keep_pt[inside] = near[vi[inside], ui[inside]]
        ok &= keep_pt | ~inside  # points centred outside the frame are kept (cheap: few)
    log_t = np.zeros(height * width)
    for rad in np.unique(r[ok]):
        s = np.flatnonzero(ok & (r == rad))
        for dy in range(-rad - 1, rad + 2):
            py = vi[s] + dy
            for dx in range(-rad - 1, rad + 2):
                px = ui[s] + dx
                inb = (px >= 0) & (px < width) & (py >= 0) & (py < height)
                if not inb.any():
                    continue
                ss, pxs, pys = s[inb], px[inb], py[inb]
                ddx, ddy = pxs - u[ss], pys - v[ss]
                q = ia[ss] * ddx * ddx + 2 * ib[ss] * ddx * ddy + ic[ss] * ddy * ddy
                hit = q <= 9.0
                if not hit.any():
                    continue
                al = np.minimum(o[ss[hit]] * np.exp(-0.5 * q[hit]), alpha_cap)
                np.add.at(log_t, pys[hit] * width + pxs[hit], np.log1p(-al))
    out = 1.0 - np.exp(log_t).reshape(height, width)
    if only is not None:
        out = np.where(only, out, 0.0)
    return out
