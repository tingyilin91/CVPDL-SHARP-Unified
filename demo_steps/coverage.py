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


def zero_view_regions(img_sharp, img_ours, seam_mask=None, border_px: int = 4, seam_pad: int = 4) -> dict:
    """Where the 0-deg changes are: frame border (outpaint spill), around the seam band, or elsewhere."""
    from .geometry import dilate

    d = np.abs(np.asarray(img_sharp, np.int16) - np.asarray(img_ours, np.int16))
    changed = (d.max(axis=-1) if d.ndim == 3 else d) > 0
    h, w = changed.shape
    border = np.ones((h, w), bool)
    border[border_px : h - border_px, border_px : w - border_px] = False
    seam = dilate(np.asarray(seam_mask, bool), seam_pad) if seam_mask is not None else np.zeros((h, w), bool)
    seam &= ~border
    return dict(
        changed_px_border=int((changed & border).sum()),
        changed_px_seam=int((changed & seam).sum()),
        changed_px_other=int((changed & ~border & ~seam).sum()),
    )


def band_metrics(rgb_u8: np.ndarray, alpha: np.ndarray, region: np.ndarray, thresh: float = 0.5) -> dict:
    """Streak proxy without ground truth, inside `region` of a rendered view.

    low_alpha: px with alpha < thresh (holes). hf: mean |4-neighbour Laplacian| of the grey image
    (0-255): dotted streaks raise it, a smooth generated background lowers it.
    """
    g = np.asarray(rgb_u8, dtype=np.float64).mean(axis=-1)
    p = np.pad(g, 1, mode="edge")
    lap = np.abs(4 * g - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])
    r = np.asarray(region, bool)
    if not r.any():
        return dict(low_alpha=0, hf=0.0)
    return dict(low_alpha=int((np.asarray(alpha)[r] < thresh).sum()), hf=round(float(lap[r].mean()), 2))


def border_width(margins: dict) -> int:
    """Frame-border strip used by the metrics: widest outpaint margin + 8 px, at most 120."""
    return min(max([int(v) for v in (margins or {}).values()] + [0]) + 8, 120)


def hole_location(alphas: dict, margins: dict, deg: float, height: int, width: int, thresh: float = 0.5) -> dict:
    """Where the seam's border holes are (v7). alphas[variant][yaw key] -> alpha map.

    closed_by_seam: holes of B_only (streaks removed, no seam) that A_B (with the full seam) covers,
    split by frame side; opened_by_streak_removal: holes of B_only that no_seam (all SHARP kept) did not
    have; final_vs_A_B: holes the final scene has and A_B does not.
    """
    b = border_width(margins)
    side = np.full((height, width), "interior", dtype=object)
    side[:b, :] = "top"
    side[-b:, :] = "bottom"
    side[:, :b] = "left"
    side[:, -b:] = "right"
    out = {}
    for yaw in (-deg, deg):
        k = f"{yaw:+.0f}"
        h = {n: np.asarray(a[k]) < thresh for n, a in alphas.items() if k in a}
        row = {}
        if "B_only" in h and "A_B" in h:
            c = h["B_only"] & ~h["A_B"]
            row["closed_by_seam"] = int(c.sum())
            row["closed_by_seam_side"] = {s: int((c & (side == s)).sum()) for s in ("left", "right", "top", "bottom", "interior")}
        if "B_only" in h and "no_seam" in h:
            row["opened_by_streak_removal"] = int((h["B_only"] & ~h["no_seam"]).sum())
        if "final" in h and "A_B" in h:
            row["final_vs_A_B"] = int((h["final"] & ~h["A_B"]).sum())
        out[k] = row
    return out


def variant_metrics(methods: dict, render, edges: np.ndarray | None, width_px: int, margins: dict, deg: float, height: int, width: int,
                    alphas_out: dict | None = None) -> dict:
    """Per variant (the first is the reference, SHARP): low alpha at +-deg, 0-deg change against the
    reference, and band_metrics near the depth edges (edges dilated by 2 x band width, frame strip
    excluded) and in the frame-border strip (widest outpaint margin + 8 px, at most 120). render(g, yaw) -> (rgb_u8, alpha)."""
    from .geometry import dilate

    edge_region = dilate(edges, 2 * max(int(width_px), 1)) if edges is not None and edges.any() else np.zeros((height, width), bool)
    b = border_width(margins)
    border = np.zeros((height, width), bool)
    border[:, :b] = True
    border[:, -b:] = True
    border[:b, :] = True
    border[-b:, :] = True
    ref0, res = None, {}
    for name, g in methods.items():
        rgb0, _ = render(g, 0.0)
        ref0 = rgb0 if ref0 is None else ref0
        zv = zero_view_diff(ref0, rgb0)
        row = dict(low_alpha={}, zero_view=dict(changed_px=zv["changed_px"], max_abs=zv["max_abs"]), edge={}, border={})
        for yaw in (-deg, deg):
            k = f"{yaw:+.0f}"
            rgb, a = render(g, yaw)
            row["low_alpha"][k] = int((np.asarray(a) < 0.5).sum())
            if alphas_out is not None:
                alphas_out.setdefault(name, {})[k] = np.asarray(a)
            row["edge"][k] = band_metrics(rgb, a, edge_region & ~border)
            row["border"][k] = band_metrics(rgb, a, border)
        res[name] = row
    return res
