"""Coverage of the rendered novel views (diagnostic).

The z-buffer hole maps splat each point as a small square and report almost no holes even when
gsplat renders streaks, so the pipeline also renders gsplat alpha at the end poses and summarises
it here (numpy only, testable on CPU).
"""

from __future__ import annotations

import numpy as np


def coverage_report(alpha_maps: dict[str, np.ndarray], thresh: float = 0.5) -> tuple[dict, dict]:
    """alpha_maps: name -> (H, W) accumulated alpha in [0, 1].

    Returns (report, images): per name the count and fraction of pixels with alpha < thresh, and the
    alpha map as uint8 (black = nothing rendered there).
    """
    rep, imgs = {}, {}
    for name, a in alpha_maps.items():
        a = np.clip(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0), 0.0, 1.0)
        low = a < thresh
        rep[name] = dict(low_alpha_px=int(low.sum()), low_alpha_frac=float(low.mean()), mean_alpha=float(a.mean()))
        imgs[name] = np.round(a * 255).astype(np.uint8)
    return rep, imgs


def zero_view_diff(img_sharp: np.ndarray, img_ours: np.ndarray) -> dict:
    """How much the source view changed (should be ~0: SHARP's own points are untouched)."""
    a = np.asarray(img_sharp, dtype=np.float64)
    b = np.asarray(img_ours, dtype=np.float64)
    d = np.abs(a - b)
    per_px = d.max(axis=-1) if d.ndim == 3 else d
    return dict(mean_abs=float(d.mean()), max_abs=float(d.max()), changed_px=int((per_px > 0).sum()))
