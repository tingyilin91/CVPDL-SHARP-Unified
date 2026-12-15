"""Minimal mode, step 6-8 replacement: a thin seam band behind depth edges.

SHARP stays untouched. Where a depth edge will open up along the path, a band of `width` px on the
near side of the edge gets a second layer at the neighbouring background depth (smoothed), coloured
by LaMa on that band only. At 0 deg these points sit behind SHARP's foreground and are hidden.
"""

from __future__ import annotations

import numpy as np

from .geometry import dilate, local_min_max, project, shift_bool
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


def median_filter(depth: np.ndarray, radius: int = 2) -> np.ndarray:
    """(2r+1)^2 median ignoring non-finite pixels (removes single splats peeking through from behind)."""
    if radius <= 0:
        return depth.copy()
    h, w = depth.shape
    p = np.pad(np.where(np.isfinite(depth), depth, np.nan), radius, constant_values=np.nan)
    stack = np.stack([p[dy : dy + h, dx : dx + w] for dy in range(2 * radius + 1) for dx in range(2 * radius + 1)])
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.nanmedian(stack, axis=0)
    return np.where(np.isfinite(out), out, np.inf)


def depth_jumps(
    depth: np.ndarray,
    f_px: float,
    baseline: float,
    min_shift_px: float = 1.0,
    radius: int = 1,
    jump_ratio: float = 1.1,
    curv_ratio: float = 0.04,
    support_radius: int = 4,
    min_support: int = 15,
) -> np.ndarray:
    """Real depth discontinuities only (expects a denoised depth, see median_filter).

    A pixel is an edge when the (2r+1)^2 window spans a relative depth jump > jump_ratio, the jump
    moves by > min_shift_px along the path, and inverse depth bends there. Planes (also steep ones,
    like a table seen at a grazing angle) have inverse depth affine in the image, so their second
    difference is ~0 and they are never edges. Edges are lines: a candidate needs at least
    min_support candidates in its (2*support_radius+1)^2 window, which drops isolated noise blobs.
    """
    finite = np.isfinite(depth) & (depth > 0)
    lo, hi = local_min_max(np.where(finite, depth, np.inf), radius)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        jump = np.isfinite(lo) & np.isfinite(hi) & (hi > lo * jump_ratio) & (parallax_px(lo, hi, f_px, baseline) > min_shift_px)
        inv = np.where(finite, 1.0 / np.where(finite, depth, 1.0), np.nan)
    d2 = np.zeros_like(inv)
    d2x = np.abs(inv[:, 2:] - 2 * inv[:, 1:-1] + inv[:, :-2])
    d2y = np.abs(inv[2:] - 2 * inv[1:-1] + inv[:-2])
    d2[:, 1:-1] = np.fmax(d2[:, 1:-1], np.nan_to_num(d2x, nan=0.0))
    d2[1:-1] = np.fmax(d2[1:-1], np.nan_to_num(d2y, nan=0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        curv = np.where(finite, d2 / np.where(finite, inv, 1.0), 0.0)
    _, curv_near = local_min_max(curv, radius)
    cand = jump & (curv_near > curv_ratio)
    if support_radius > 0 and cand.any():
        count = box_mean(cand.astype(np.float64), np.ones_like(cand), support_radius) * (2 * support_radius + 1) ** 2
        cand &= count >= min_support
    return cand


def band_warning(band: np.ndarray, max_frac: float) -> str | None:
    """Message when the seam band covers more of the image than a thin band should."""
    frac = float(band.mean()) if band.size else 0.0
    if frac <= max_frac:
        return None
    return f"seam band covers {frac:.0%} of the image (limit {max_frac:.0%}): depth edges are probably misdetected"


def front_alpha(
    means: np.ndarray, opacities: np.ndarray, K: np.ndarray, width: int, height: int, depth_limit: np.ndarray
) -> np.ndarray:
    """Accumulated 0-deg opacity of the points in front of depth_limit, per pixel (centre splat only).

    Ignoring the splat footprint underestimates alpha, so a threshold on it errs towards skipping.
    """
    uv, z = project(means, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    ok = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[ok], v[ok], z[ok]
    o = np.clip(np.asarray(opacities, dtype=np.float64)[ok], 0.0, 1.0 - 1e-12)
    lim = depth_limit[v, u]
    front = ~np.isnan(lim) & (z < lim)  # inf = no limit, nan = not asked
    log_t = np.zeros(height * width)
    np.add.at(log_t, v[front] * width + u[front], np.log1p(-o[front]))
    return 1.0 - np.exp(log_t).reshape(height, width)


def seam_band(
    depth: np.ndarray,
    f_px: float,
    baseline: float,
    min_shift_px: float = 1.0,
    jump_radius: int = 1,
    min_px: int = 10,
    max_px: int = 20,
    smooth_px: int = 7,
    depth_bias: float = 0.02,
    jump_ratio: float = 1.1,
    curv_ratio: float = 0.04,
    denoise_px: int = 2,
    return_info: bool = False,
    ref_extra_px: int = 0,
):
    """Returns (band, background_depth (nan outside band), width_px = widest band[, info: edges and the far-side pixels]).

    The band is the near side of real depth jumps, at most as wide as that edge's own parallax
    (+2 px, clipped to [min_px, max_px]). Which side is near is decided per edge: depth below the
    geometric mean of the two sides. Detection runs on a median-filtered depth.
    """
    shape = depth.shape
    dm = median_filter(depth, denoise_px)
    disc = depth_jumps(dm, f_px, baseline, min_shift_px, jump_radius, jump_ratio, curv_ratio)
    if not disc.any():
        out = (np.zeros(shape, bool), np.full(shape, np.nan), 0)
        empty = np.full(shape, np.nan)
        return out + (dict(edges=disc, ref=np.zeros(shape, bool), near=empty, far=empty.copy()),) if return_info else out
    lo, hi = local_min_max(dm, jump_radius)
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = np.where(disc, parallax_px(lo, hi, f_px, baseline), 0.0)
    w_edge = np.clip(np.ceil(np.nan_to_num(shift)) + 2, min_px, max_px)
    width = int(w_edge[disc].max())
    zone = np.zeros(shape, bool)
    zone_ref = np.zeros(shape, bool)  # the far side may reach further, so colours can be taken away from the edge
    for w in sorted({int(x) for x in np.unique(w_edge[disc])}):  # each edge reaches only as far as it opens
        zone |= dilate(disc & (w_edge == w), max(w - jump_radius, 1))  # edge pixels already sit jump_radius off
        zone_ref |= dilate(disc & (w_edge == w), max(w - jump_radius, 1) + max(int(ref_extra_px), 0))
    with np.errstate(invalid="ignore"):
        mid = grow_fill(np.sqrt(lo * hi), disc, zone_ref, steps=width + int(ref_extra_px) + 1)  # each edge's own split depth
        finite = np.isfinite(dm) & np.isfinite(mid)
        band = zone & finite & (dm < mid)
        ref = zone_ref & finite & (dm >= mid) & ~(depth < mid)  # far side in the raw depth too (the median rounds corners)
    bg = grow_fill(dm, ref, band, steps=2 * width + 2)
    bg = box_mean(bg, band & np.isfinite(bg), smooth_px) if smooth_px > 0 else bg
    band &= np.isfinite(bg)
    bg = np.where(band, bg * (1.0 + depth_bias), np.nan)
    if not return_info:
        return band, bg, width
    steps = width + int(ref_extra_px) + 1
    with np.errstate(invalid="ignore"):  # each edge's near and far surface depth, spread over its zone
        near = grow_fill(np.where(disc, lo, 0.0), disc & np.isfinite(lo), zone_ref, steps)
        far = grow_fill(np.where(disc, hi, 0.0), disc & np.isfinite(hi), zone_ref, steps)
    return band, bg, width, dict(edges=disc, ref=ref, near=near, far=far)


def colour_reference(ref: np.ndarray, edges: np.ndarray, object_mask: np.ndarray | None, backoff_px: int, mask_px: int) -> np.ndarray:
    """Far-side pixels that are safe to take colours from.

    SHARP's depth edge and the object's colour edge need not line up: when the depth jump sits a few px
    inside the object's outline, the first "far" pixels still show the object (ghost colours). So step
    backoff_px away from the depth edge, and stay mask_px outside the parsed object masks.
    """
    out = ref & ~dilate(edges, backoff_px) if backoff_px > 0 and edges.any() else ref.copy()
    if object_mask is not None and object_mask.any():
        out &= ~(dilate(object_mask, mask_px) if mask_px > 0 else object_mask)
    return out


def background_colour_fill(
    rgb_u8: np.ndarray, band: np.ndarray, ref: np.ndarray, steps: int, through: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Colour the band from the far (background) side only: ring-by-ring spread of the ref pixels' colours.

    LaMa on a thin band on the object's own surface sees mostly the object and paints it back (ghost);
    the band's points sit at background depth, so they must carry background colour.
    The colours spread through `through` (the raw band before any filtering, plus the gap left by the
    reference backoff), so pixels the 0-deg alpha filter kept deep inside the object are still reached.
    Returns (image, coloured): band pixels the spread never reached are NOT coloured (the caller drops
    them) - falling back to the original colour is exactly the object colour, i.e. the ghost.
    """
    out = rgb_u8.copy()
    known = ref & ~band
    target = (band if through is None else (through | band)) & ~known
    coloured = band.copy()
    for c in range(3):
        g = grow_fill(rgb_u8[..., c].astype(np.float64), known, target, steps)
        ok = band & np.isfinite(g)
        coloured &= ok
        out[..., c] = np.where(ok, np.clip(np.round(np.nan_to_num(g)), 0, 255), rgb_u8[..., c]).astype(np.uint8)
    return out, coloured


def colour_check(rgb_u8: np.ndarray, filled_u8: np.ndarray, band: np.ndarray, ref: np.ndarray, radius: int) -> dict:
    """Mean RGB distance (0-255) of the seam colours to the nearby background and to the object they cover."""
    if not band.any():
        return dict(seam_mean_rgb=None, d_to_bg=None, d_to_fg=None)
    bgm = np.stack([box_mean(rgb_u8[..., c].astype(np.float64), ref & ~band, radius) for c in range(3)], -1)
    f = filled_u8[band].astype(np.float64)
    ok = np.isfinite(bgm[band]).all(axis=1)
    d_bg = float(np.linalg.norm(f[ok] - bgm[band][ok], axis=1).mean()) if ok.any() else None
    d_fg = float(np.linalg.norm(f - rgb_u8[band].astype(np.float64), axis=1).mean())
    return dict(seam_mean_rgb=[round(x, 1) for x in f.mean(axis=0)], d_to_bg=None if d_bg is None else round(d_bg, 1), d_to_fg=round(d_fg, 1))


def outpaint_edge_guard(
    uv_frame: np.ndarray, scales: np.ndarray, z: np.ndarray, f_px: float, alpha0: np.ndarray, min_alpha: float,
    opacity: float = 0.95, aa_var: float = 0.3, guard: bool = True,
):
    """Keep margin splats from spilling into the frame at 0 deg where SHARP's edge is not opaque.

    A splat d px outside the frame adds opacity*exp(-d^2 / (2 (s^2 + aa_var))) at the nearest frame pixel
    (aa_var: gsplat's 0.3 px^2 anti-alias blur). Next to soft SHARP pixels, splats whose spill can reach
    0.5/255 are shrunk, or dropped when even a point would spill. Returns (keep, new_scales, estimate).
    """
    h, w = alpha0.shape
    u, v = uv_frame[:, 0], uv_frame[:, 1]
    dx = np.maximum.reduce([-u, u - (w - 1), np.zeros_like(u)])
    dy = np.maximum.reduce([-v, v - (h - 1), np.zeros_like(v)])
    d2 = dx**2 + dy**2
    uc = np.clip(np.round(u), 0, w - 1).astype(np.int64)
    vc = np.clip(np.round(v), 0, h - 1).astype(np.int64)
    a_min, _ = local_min_max(alpha0, 1)
    soft = 1.0 - a_min[vc, uc]
    s_px = scales[:, 0] * f_px / np.maximum(z, 1e-9)
    limit = 2.0 * np.log(255.0 * opacity / 0.5)
    keep = np.ones(len(u), bool)
    s_new = s_px.copy()
    if guard:
        var_max = d2 / limit - aa_var
        hit = (soft > 1.0 - min_alpha) & (opacity * np.exp(-0.5 * d2 / (s_px**2 + aa_var)) * soft * 255.0 >= 0.5)
        keep = ~(hit & (var_max <= 0))
        cap = hit & keep
        s_new[cap] = np.minimum(s_px[cap], np.sqrt(var_max[cap]))
    spill = opacity * np.exp(-0.5 * d2 / (s_new**2 + aa_var)) * soft * 255.0
    leak = np.zeros((h, w))
    np.maximum.at(leak, (vc[keep], uc[keep]), spill[keep])
    est = dict(leak_px=int((leak >= 0.5).sum()), max_leak_u8=round(float(leak.max()), 2), n_dropped=int((~keep).sum()),
               n_shrunk=int(((s_new < s_px) & keep).sum()))
    new_scales = scales * (s_new / np.maximum(s_px, 1e-12))[:, None]
    return keep, new_scales, est
