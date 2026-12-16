"""Steps 3-8 on plain numpy arrays (no GPU, no SHARP import) so the whole flow is testable.

`layered_pipeline.py` converts SHARP's Gaussians3D to/from these arrays.
"""

from __future__ import annotations

import time
import logging
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from . import TAG_FAR_FIELD, TAG_G0, TAG_GENERATED
from .camera_path import gravity_or_default, orbit_poses, orbit_w2c
from .canvas_inpaint import CanvasCompleter, make_outpaint_canvas
from .geometry import dilate, front_surface_ids, intrinsics, local_min_max, mask_boundary_points, project, zbuffer_depth
from .layer_lift import extrapolate_canvas_depth, fill_back_depth, lift_pixels
from .reveal import back_layer_reveal, depth_edge_band, footprint_radius_px, outpaint_margins
from .rubber_sheet import cut_rubber_sheet, orbit_baseline
from .scene_parse import SceneLayout
from .streaks import find_streaks
from .seam_fill import background_colour_fill, band_warning, box_mean, colour_check, colour_reference, front_alpha, grow_fill, outpaint_edge_guard, seam_band
from .shape_depth import (
    choose_normal,
    disc_normal_candidates,
    ellipse_conic,
    fit_ellipse,
    fit_plane_ransac,
    plane_offset_for_normal,
    push_to_far,
    snap_to_plane_along_rays,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class LayeredConfig:
    shape_depth: bool = True
    far_field: bool = True
    far_factor: float = 8.0  # far depth = far_factor * 95th-percentile depth of the rest
    max_rel_change: float = 0.3  # per-point depth change allowed when snapping to a shape
    front_tol: float = 0.06
    orbit_deg: float = 12.0
    orbit_samples: int = 6
    cut_rubber_sheet: bool = True
    rubber_window: int = 3
    rubber_cap_px: float = 2.0
    min_shift_px: float = 1.0
    back_layer: bool = True
    outpaint: bool = True
    outpaint_pad: int = 8
    outpaint_depth_pct: float = 95.0  # far edge content needs the widest margin; the median left gaps at the frame edge
    obj_dilate: int = 4
    seeds: tuple[int, ...] = (0, 1)
    gen_color_fix: bool = True
    gen_scale_mult: float = 0.6
    dedup_ratio: float = 0.03  # of median scene depth (James's 3% dedup)
    # SHARP_DEMO merges generated pixels directly. Deduping them against SHARP's points removed the
    # band a moving camera uncovers first (laptop run: 5577 of 9569 back-layer pixels), so it is off
    # by default and kept only as an ablation switch.
    dedup_generated: bool = False
    edge_band: bool = True  # also fill disocclusions at depth edges outside "object" masks
    edge_band_max_px: int = 48
    diag_holes: bool = True  # hole maps at the end poses (cheap z-buffer, not gsplat)
    # Layer B (object removed): "flux" or "lama". FLUX Fill at full strength ignores the LaMa base and
    # painted a new object of the mask's shape on the laptop run; LaMa only removes.
    remove_with: str = "flux"
    # Lift every pixel of the B mask (as SHARP_DEMO does), not only the pixels the 6-pose reveal check
    # sampled; the sampled set came out as a grid and rendered as stripes.
    lift_whole_mask: bool = True
    # Minimal mode ("SHARP untouched, fill only what it lacks"): thin seam band behind depth edges
    seam_fill: bool = False
    seam_min_px: int = 10
    seam_max_px: int = 20
    seam_smooth_px: int = 7
    seam_depth_bias: float = 0.02  # seam points sit slightly behind the background they continue
    seam_jump_radius: int = 1  # edges: relative depth jump inside a (2r+1)^2 window ...
    seam_jump_ratio: float = 1.1  # ... larger than this ratio
    seam_curv_ratio: float = 0.04  # ... where inverse depth bends (planes and slopes never qualify)
    seam_denoise_px: int = 2  # 5x5 median before edge detection (single splats peeking through)
    seam_color: str = "background"  # "background": spread far-side colours into the band; "remover": LaMa/FLUX on the band
    seam_max_frac: float = 0.30  # close-up photos have many real edges (cup photo: 21% with clean edges)  # warn when the band covers more of the image than this
    seam_min_alpha: float = 0.998  # seam points only where SHARP is this opaque at 0 deg (no show-through)
    seam_alpha_radius: int = 3  # ... over this neighbourhood (a 1.5x splat spills ~3 px)
    seam_ref_backoff_px: int = 6  # take seam colours this far past the depth edge (depth and colour edges can be 3-5 px apart)
    seam_ref_mask_px: int = 6  # ... and this far outside the parsed object masks (< 0: ignore the masks)
    seam_scale_mult: float | None = None  # seam point size in px (sigma); None: gen_scale_mult
    seam_scale_match: bool = False  # ... and never larger than the neighbouring SHARP background splats
    seam_scale_floor: float = 0.5  # ... nor smaller than this (px), so the band has no pinholes
    # v6: remove SHARP Gaussians that turn into dotted streaks off the source view (0 deg unchanged)
    streak_remove: bool = False
    streak_gap_rel: float = 0.03
    compare_variants: bool = False  # pipeline renders no seam / A (generated seam) / A+B (streaks removed)
    # v7: keep a seam point only where the scene without seam points leaves a hole on the orbit
    # (laptop v6: the full seam closed 113 border px at +12 deg but drew dark blobs over the corks)
    seam_target: bool = False
    seam_target_alpha: float = 0.5  # hole = accumulated alpha below this (as the coverage metric)
    seam_target_dilate_px: int = 1  # ... grown by this much (gsplat samples pixel centres half a pixel off)
    outpaint_edge_guard: bool = False  # shrink/drop margin splats that would show through soft SHARP edges at 0 deg
    outpaint_depth_bias: float = 0.0
    outpaint_smooth_px: int = 0  # box-smooth the outpaint depth (inverse depth) so the margin does not crack


@dataclass
class SceneArrays:
    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    colors: np.ndarray  # linear RGB
    opacities: np.ndarray
    f_px: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return intrinsics(self.f_px, self.width, self.height)


@dataclass
class LayeredResult:
    scene: SceneArrays
    tags: np.ndarray
    report: dict
    images: dict = field(default_factory=dict)  # debug images / masks
    keep: np.ndarray | None = None  # False: SHARP Gaussians removed as streaks (kept in `scene` for the variants)
    groups: np.ndarray | None = None  # 0 SHARP, 1 seam, 2 outpaint, 3 other generated
    final_keep: np.ndarray | None = None  # what the final scene renders (v7: seam points only in holes)


def _pixel_map(xyz: np.ndarray, K: np.ndarray, width: int, height: int) -> np.ndarray:
    """Source-view pixels hit by these points (diagnostic image)."""
    out = np.zeros((height, width), dtype=bool)
    if len(xyz) == 0:
        return out
    uv, z = project(xyz, K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    ok = (z > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    out[v[ok], u[ok]] = True
    return out


DedupFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]  # (existing, cand, min_dist) -> keep mask
PriorFn = Callable[[np.ndarray], np.ndarray]  # rgb canvas -> relative inverse depth (same HxW)


def grid_dedup(existing: np.ndarray, cand: np.ndarray, min_dist: float) -> np.ndarray:
    """Approximate dedup without scipy: drop candidates sharing a min_dist voxel (or neighbour) with existing points."""
    if min_dist <= 0 or len(existing) == 0 or len(cand) == 0:
        return np.ones(len(cand), dtype=bool)
    cell = min_dist
    e = np.floor(existing / cell).astype(np.int64)
    c = np.floor(cand / cell).astype(np.int64)
    off = e.min(0) - 2
    e -= off
    c -= off
    span = int(max(e.max(), c.max(initial=0))) + 3

    def key(a):
        return (a[:, 0] * span + a[:, 1]) * span + a[:, 2]

    ek = np.unique(key(e))
    hit = np.zeros(len(cand), dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                hit |= np.isin(key(c + np.array([dx, dy, dz])), ek)
    return ~hit


def _fix_shapes(scene: SceneArrays, layout: SceneLayout, masks: list[np.ndarray], gravity: np.ndarray, tags: np.ndarray, cfg: LayeredConfig, rep: dict):
    K, W, H = scene.K, scene.width, scene.height
    rep["shape_fix"] = []
    for it, m in zip(layout.items, masks):
        if it.kind == "far":
            continue
        ids = front_surface_ids(scene.means, K, W, H, m, tol=cfg.front_tol)
        ids = ids[tags[ids] == TAG_G0]
        if len(ids) < 50:
            continue
        pts = scene.means[ids]
        entry = dict(label=it.label, shape=it.shape, n=int(len(ids)))
        if it.shape == "disc":
            outline = mask_boundary_points(m)
            if len(outline) < 12:
                continue
            cands = disc_normal_candidates(ellipse_conic(fit_ellipse(outline)), K)
            g = gravity / np.linalg.norm(gravity)
            n = min(cands, key=lambda c: abs(c @ g)) if it.upright else max(cands, key=lambda c: abs(c @ g))
            d = plane_offset_for_normal(pts, n)
            new, scl, ratio = snap_to_plane_along_rays(pts, scene.scales[ids], n, d, cfg.max_rel_change)
            scene.means[ids], scene.scales[ids] = new, scl
            entry.update(method="ellipse", moved=int((ratio != 1.0).sum()))
        elif it.shape in ("plane", "box") or it.kind == "surface":
            thresh = 0.02 * float(np.median(pts[:, 2]))
            remaining = np.arange(len(ids))
            moved = 0
            for _ in range(3 if it.shape == "box" else 1):  # a box shows up to 3 faces
                if len(remaining) < 50:
                    break
                try:
                    n, d, inl = fit_plane_ransac(pts[remaining], thresh=thresh, iters=200, seed=0, min_inlier_frac=0.2)
                except ValueError:
                    break
                band = remaining[np.abs(pts[remaining] @ n + d) < 3 * thresh]
                sel = ids[band]
                new, scl, ratio = snap_to_plane_along_rays(scene.means[sel], scene.scales[sel], n, d, cfg.max_rel_change)
                scene.means[sel], scene.scales[sel] = new, scl
                moved += int((ratio != 1.0).sum())
                remaining = remaining[~inl]
            entry.update(method="ransac_plane", moved=moved)
        else:
            entry.update(method="none")
        rep["shape_fix"].append(entry)


def _far_field(scene: SceneArrays, layout: SceneLayout, masks: list[np.ndarray], tags: np.ndarray, rep: dict, cfg: LayeredConfig) -> float | None:
    far = np.zeros((scene.height, scene.width), dtype=bool)
    for it, m in zip(layout.items, masks):
        if it.kind == "far":
            far |= m
    if not far.any():
        return None
    uv, z = project(scene.means, scene.K)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    inb = (z > 1e-6) & (u >= 0) & (u < scene.width) & (v >= 0) & (v < scene.height)
    ids = np.nonzero(inb)[0]
    sel = ids[far[v[ids], u[ids]] & (tags[ids] == TAG_G0)]
    rest = np.setdiff1d(np.nonzero(z > 1e-6)[0], sel)
    if len(sel) == 0 or len(rest) == 0:
        return None
    far_depth = cfg.far_factor * float(np.percentile(z[rest], 95))
    scene.means[sel], scene.scales[sel] = push_to_far(scene.means[sel], scene.scales[sel], far_depth)
    tags[sel] = TAG_FAR_FIELD
    rep["far_field"] = dict(n=int(len(sel)), depth=far_depth)
    return far_depth


def _append(scene: SceneArrays, tags: np.ndarray, g: dict, tag: np.ndarray | int):
    scene.means = np.r_[scene.means, g["means"]]
    scene.scales = np.r_[scene.scales, g["scales"]]
    scene.quats = np.r_[scene.quats, g["quats"]]
    scene.colors = np.r_[scene.colors, g["colors"]]
    scene.opacities = np.r_[scene.opacities, g["opacities"]]
    t = np.full(len(g["means"]), tag, dtype=np.int64) if np.isscalar(tag) else np.asarray(tag, dtype=np.int64)
    return np.r_[tags, t]


def _subset(g: dict, keep: np.ndarray) -> dict:
    return {k: v[keep] for k, v in g.items()}


def run_layered_core(
    scene: SceneArrays,
    rgb_u8: np.ndarray,
    layout: SceneLayout,
    masks: list[np.ndarray],
    completer: CanvasCompleter | None,
    pivot: np.ndarray,
    gravity: np.ndarray | None = None,
    cfg: LayeredConfig | None = None,
    tags: np.ndarray | None = None,
    prior_fn: PriorFn | None = None,
    dedup_fn: DedupFn | None = None,
    remover: CanvasCompleter | None = None,
) -> LayeredResult:
    cfg = cfg or LayeredConfig()
    dedup_fn = dedup_fn or grid_dedup
    t0 = time.time()
    W, H, K = scene.width, scene.height, scene.K
    tags = np.zeros(len(scene.means), dtype=np.int64) if tags is None else np.asarray(tags, dtype=np.int64).copy()
    g = gravity_or_default(gravity)
    rep: dict = dict(config=asdict(cfg), gravity=g.tolist(), pivot=np.asarray(pivot).tolist(), warnings=[])
    images: dict = {}

    # Step 3: shape-based depth fix + far-field layer
    far_depth = _far_field(scene, layout, masks, tags, rep, cfg) if cfg.far_field else None
    if cfg.shape_depth:
        _fix_shapes(scene, layout, masks, g, tags, cfg, rep)

    # Step 4: camera path
    poses = [w for _, w in orbit_poses(pivot, g, cfg.orbit_deg, cfg.orbit_samples)]
    rep["orbit_yaws"] = [y for y, _ in orbit_poses(pivot, g, cfg.orbit_deg, cfg.orbit_samples)]

    # Step 5: cut rubber sheet (never on the far field or Stage-1 foreground)
    if cfg.cut_rubber_sheet:
        base = orbit_baseline(np.asarray(pivot), cfg.orbit_deg)
        new_m, new_s, cut = cut_rubber_sheet(
            scene.means, scene.scales, K, W, H, base, cfg.rubber_window, cfg.min_shift_px, cfg.rubber_cap_px, eligible=tags == TAG_G0
        )
        scene.means, scene.scales = new_m, new_s
        rep["rubber_sheet"] = dict(baseline=base, n_cut=int(len(cut)))
        images["rubber_cut"] = _pixel_map(scene.means[cut], K, W, H)

    # Step 6: what the path reveals
    near = tags != TAG_FAR_FIELD
    depth_front = zbuffer_depth(scene.means[near], K, W, H)
    depth_full = fill_back_depth(depth_front, ~np.isfinite(depth_front))
    obj = np.zeros((H, W), dtype=bool)
    for it, m in zip(layout.items, masks):
        if it.kind == "object":
            obj |= m
    obj_raw = obj.copy()
    obj = dilate(obj, cfg.obj_dilate) if obj.any() else obj
    back_depth = fill_back_depth(depth_full, obj, rel_eps=0.02) if obj.any() else depth_full.copy()
    band = np.zeros((H, W), dtype=bool)
    if cfg.back_layer and cfg.edge_band:
        base_b = orbit_baseline(np.asarray(pivot), cfg.orbit_deg)
        band, band_back, band_r = depth_edge_band(
            depth_front, scene.f_px, base_b, cfg.min_shift_px, cfg.rubber_window, cfg.edge_band_max_px
        )
        band &= ~obj
        back_depth = np.where(band, band_back, back_depth)
        rep["edge_band"] = dict(radius_px=band_r, band_px=int(band.sum()))
    cand = obj | band
    radius = footprint_radius_px(scene.means, scene.scales, scene.f_px)
    revealed = np.zeros((H, W), dtype=bool)
    if cfg.back_layer and cand.any():
        revealed = back_layer_reveal(scene.means, radius, back_depth, cand, K, W, H, poses)
    if "edge_band" in rep:
        rep["edge_band"]["revealed_px"] = int((revealed & band).sum())
    images.update(edge_band=band)
    margins = dict(left=0, right=0, top=0, bottom=0)
    if cfg.outpaint:
        edge = np.r_[depth_full[:, :4].ravel(), depth_full[:, -4:].ravel(), depth_full[:4].ravel(), depth_full[-4:].ravel()]
        edge = edge[np.isfinite(edge)]
        margins = outpaint_margins(K, W, H, poses, float(np.percentile(edge, cfg.outpaint_depth_pct)), pad=cfg.outpaint_pad)
    seam = np.zeros((H, W), dtype=bool)
    drop = np.zeros(len(scene.means), bool)
    if cfg.streak_remove and not cfg.seam_fill:  # no depth edges without the seam band: off-frame splats only
        drop, rep["streaks"] = find_streaks(scene.means, scene.scales, scene.quats, scene.opacities, K, W, H, tags == TAG_G0,
                                            min_alpha=cfg.seam_min_alpha)
    if cfg.seam_fill:
        seam, seam_bg, seam_w, seam_info = seam_band(
            depth_full, scene.f_px, orbit_baseline(np.asarray(pivot), cfg.orbit_deg), min_shift_px=cfg.min_shift_px,
            jump_radius=cfg.seam_jump_radius, min_px=cfg.seam_min_px, max_px=cfg.seam_max_px, smooth_px=cfg.seam_smooth_px,
            depth_bias=cfg.seam_depth_bias, jump_ratio=cfg.seam_jump_ratio, curv_ratio=cfg.seam_curv_ratio,
            denoise_px=cfg.seam_denoise_px, return_info=True,
            ref_extra_px=cfg.seam_ref_backoff_px + max(cfg.seam_ref_mask_px, 0) + 4,
        )
        images["seam_edges"] = seam_info["edges"]
        images["seam_depth_mm"] = np.clip(np.nan_to_num(depth_full * 1000.0, posinf=0.0), 0, 65535).astype(np.uint16)
        rep["seam"] = dict(width_px=seam_w, band_px=int(seam.sum()), band_frac=round(float(seam.mean()), 4))
        warn = band_warning(seam, cfg.seam_max_frac)
        if warn:
            rep["warnings"].append(warn)
            LOGGER.warning(warn)
        images["seam_band_raw"] = seam.copy()
        if cfg.streak_remove:
            drop, rep["streaks"] = find_streaks(
                scene.means, scene.scales, scene.quats, scene.opacities, K, W, H, tags == TAG_G0,
                near=seam_info["near"], far=seam_info["far"], gap_rel=cfg.streak_gap_rel, min_alpha=cfg.seam_min_alpha,
            )
        est = dict(leak_px=0, max_leak_u8=0.0)
        if seam.any():
            # keep seam points only where SHARP's own splats in front of them are opaque at 0 deg
            r = cfg.seam_alpha_radius
            around = dilate(seam, r)
            lim = grow_fill(seam_bg, seam, around, steps=r + 1)
            alpha = front_alpha(scene.means[~drop], scene.opacities[~drop], K, W, H, lim)  # without the removed streaks
            a_min, _ = local_min_max(np.where(around & np.isfinite(lim), alpha, np.inf), r)
            seam &= a_min >= cfg.seam_min_alpha
            leak = np.where(seam, (1.0 - np.clip(a_min, 0.0, 1.0)) * 0.95 * 255.0, 0.0)  # lift opacity 0.95
            est = dict(leak_px=int((leak >= 0.5).sum()), max_leak_u8=round(float(leak.max()), 2))
            seam_bg = np.where(seam, seam_bg, np.nan)
        rep["seam"].update(kept_px=int(seam.sum()), zero_view_est=est)
        images["seam_band"] = seam
    rep.update(revealed_px=int(revealed.sum()), object_px=int(obj.sum()), margins=margins)
    images.update(object_mask=obj, revealed_mask=revealed)

    # Steps 7-8: generate background, lift with back-layer depth, merge
    med_depth = float(np.median(scene.means[near, 2][scene.means[near, 2] > 0]))
    min_dist = cfg.dedup_ratio * med_depth
    prompt = layout.background or "the background scene, photorealistic, matching lighting"
    edges = "; ".join(f"{k}: {v}" for k, v in layout.edges.items() if v)
    prompt_a = prompt + (f". Beyond the frame: {edges}" if edges else "")
    n_before = len(scene.means)
    alive = ~drop
    b_by = remover if remover is not None else completer
    if completer is not None:
        need_b = (revealed.any() or (seam.any() and cfg.seam_color != "background")) and remover is None
        wanted = ([prompt] if need_b else []) + ([prompt_a] if any(margins.values()) else [])
        if wanted:
            completer.prepare(list(dict.fromkeys(wanted)))
    if b_by is not None and revealed.any():
        mask_b = obj | dilate(revealed & band, 2)  # objects removed + the uncovered strip behind other edges
        images["inpaint_B_mask"] = mask_b
        img_b, info_b = b_by.complete(rgb_u8, mask_b, prompt)
        info_b = dict(info_b, removed_with="remover" if remover is not None else "flux")
        images["inpaint_B_object_removed"] = img_b
        lift_b = mask_b if cfg.lift_whole_mask else revealed
        gb = lift_pixels(img_b, back_depth, lift_b, K, scale_mult=cfg.gen_scale_mult)
        keep = dedup_fn(scene.means, gb["means"], min_dist) if cfg.dedup_generated else np.ones(len(gb["means"]), bool)
        tags = _append(scene, tags, _subset(gb, keep), TAG_GENERATED)
        rep.setdefault("_groups", []).append((3, int(keep.sum())))
        rep["layer_B"] = dict(info_b, n_lifted=int(keep.sum()), n_dedup_dropped=int((~keep).sum()))
    if seam.any() and (cfg.seam_color in ("background", "generated") or b_by is not None):
        cref = seam_info["ref"]
        if cfg.seam_color in ("background", "generated"):
            cref = colour_reference(
                seam_info["ref"], seam_info["edges"], obj_raw if cfg.seam_ref_mask_px >= 0 else None,
                cfg.seam_ref_backoff_px, max(cfg.seam_ref_mask_px, 0),
            )
        if cfg.seam_color == "generated" and remover is not None:
            # a generated background: LaMa with the objects (and the band) masked, so it never paints them back
            mask_g = dilate(images["seam_band_raw"], 2)
            if obj_raw.any() and cfg.seam_ref_mask_px >= 0:
                mask_g |= dilate(obj_raw, max(cfg.seam_ref_mask_px, 0))
            img_s, info_s = remover.complete(rgb_u8, mask_g, prompt)
            info_s = dict(info_s, coloured_from="generated", generated_mask_px=int(mask_g.sum()), colour_ref_px=int(cref.sum()))
            images["seam_generated_mask"] = mask_g
        elif cfg.seam_color in ("background", "generated"):
            gap = cfg.seam_ref_backoff_px + max(cfg.seam_ref_mask_px, 0) + 4 + seam_w  # as far as the reference reaches
            # spread through the raw band (before the 0-deg alpha filter) and the gap left by backoff / masks
            img_s, coloured = background_colour_fill(
                rgb_u8, seam, cref, steps=3 * seam_w + gap + 2, through=dilate(images["seam_band_raw"], gap)
            )
            info_s = dict(coloured_from="background", ref_px=int(seam_info["ref"].sum()), colour_ref_px=int(cref.sum()),
                          n_unreached=int((seam & ~coloured).sum()))
            images["seam_colour_ref"] = cref
            seam = seam & coloured  # never fall back to the original colour (= the object, i.e. the ghost)
            seam_bg = np.where(seam, seam_bg, np.nan)
        else:
            img_s, info_s = b_by.complete(rgb_u8, seam, prompt)
            info_s = dict(info_s, coloured_from="remover" if remover is not None else "flux")
        rep["seam"]["color_check"] = colour_check(
            rgb_u8, img_s, seam, cref, seam_w + cfg.seam_ref_backoff_px + max(cfg.seam_ref_mask_px, 0)
        )
        images["inpaint_seam"] = img_s
        mult = cfg.gen_scale_mult if cfg.seam_scale_mult is None else cfg.seam_scale_mult
        gs = lift_pixels(img_s, seam_bg, seam, K, scale_mult=1.0)
        if cfg.seam_scale_match:  # no bigger than SHARP's own background splats next to the band
            nb = _neighbour_sigma_px(scene, alive[:n_before], seam_info["ref"], seam, K, W, H, steps=3 * seam_w + 2)
            uv_s = gs["uv"].astype(np.int64)
            m_px = np.clip(np.nan_to_num(nb[uv_s[:, 1], uv_s[:, 0]], nan=mult), cfg.seam_scale_floor, max(mult, cfg.seam_scale_floor))
            rep["seam"]["scale_px"] = dict(median=round(float(np.median(m_px)), 3), max=round(float(m_px.max()), 3)) if len(m_px) else None
        else:
            m_px = np.full(len(gs["means"]), mult)
        gs["scales"] = gs["scales"] * m_px[:, None]
        keep = dedup_fn(scene.means, gs["means"], min_dist) if cfg.dedup_generated else np.ones(len(gs["means"]), bool)
        tags = _append(scene, tags, _subset(gs, keep), TAG_GENERATED)
        rep.setdefault("_groups", []).append((1, int(keep.sum())))
        rep["seam"].update(info_s, n_lifted=int(keep.sum()), n_dedup_dropped=int((~keep).sum()))
    if completer is not None and any(margins.values()):
        canvas, cmask = make_outpaint_canvas(rgb_u8, margins)
        img_a, info_a = completer.complete(canvas, cmask, prompt_a)
        images["inpaint_A_outpaint"] = img_a
        prior = prior_fn(img_a) if prior_fn is not None else None
        depth_all = zbuffer_depth(scene.means[: n_before], K, W, H)  # includes the far field
        depth_all = fill_back_depth(depth_all, ~np.isfinite(depth_all))
        cdepth, Kc = extrapolate_canvas_depth(depth_all, margins, K, prior_inv_depth=prior)
        if cfg.outpaint_smooth_px > 0:
            inv = np.where(np.isfinite(cdepth) & (cdepth > 0), 1.0 / np.maximum(cdepth, 1e-9), np.nan)
            sm = box_mean(inv, cmask & np.isfinite(inv), cfg.outpaint_smooth_px)
            cdepth = np.where(cmask & np.isfinite(sm) & (sm > 0), 1.0 / np.maximum(sm, 1e-9), cdepth)
        if cfg.outpaint_depth_bias > 0:  # generated margin sits just behind SHARP's edge, never on top of it
            cdepth = np.where(cmask, cdepth * (1.0 + cfg.outpaint_depth_bias), cdepth)
        ga = lift_pixels(img_a, cdepth, cmask, Kc, scale_mult=cfg.gen_scale_mult)
        a0 = front_alpha(scene.means[:n_before][alive], scene.opacities[:n_before][alive], K, W, H, np.full((H, W), np.inf))
        uv_f = ga["uv"] - np.array([margins["left"], margins["top"]], dtype=np.float64)
        g_keep, g_scales, est_a = outpaint_edge_guard(
            uv_f, ga["scales"], ga["means"][:, 2], float(K[0, 0]), a0, cfg.seam_min_alpha, guard=cfg.outpaint_edge_guard
        )
        ga["scales"] = g_scales
        ga = _subset(ga, g_keep)
        keep = dedup_fn(scene.means, ga["means"], min_dist) if cfg.dedup_generated else np.ones(len(ga["means"]), bool)
        ga = _subset(ga, keep)
        tag_a = np.where((far_depth is not None) & (ga["means"][:, 2] >= 0.9 * (far_depth or np.inf)), TAG_FAR_FIELD, TAG_GENERATED)
        tags = _append(scene, tags, ga, tag_a)
        rep.setdefault("_groups", []).append((2, len(ga["means"])))
        rep["layer_A"] = dict(info_a, n_lifted=int(keep.sum()), n_dedup_dropped=int((~keep).sum()), canvas_hw=list(canvas.shape[:2]))
        rep["layer_A"]["zero_view_est"] = est_a
        ring = np.ones((H, W), bool)
        ring[2:-2, 2:-2] = False
        rep["layer_A"]["border_soft_px"] = int((ring & (a0 < cfg.seam_min_alpha)).sum())
    rep["n_added"] = int(len(scene.means) - n_before)
    if cfg.diag_holes:
        r_all = footprint_radius_px(scene.means, scene.scales, scene.f_px)
        rep["holes_px"] = {}
        for yaw in (-cfg.orbit_deg, cfg.orbit_deg):
            d = zbuffer_depth(scene.means, K, W, H, w2c=orbit_w2c(pivot, g, yaw), radius_px=r_all)
            name = f"{yaw:+.0f}"
            images[f"holes_yaw{name}"] = ~np.isfinite(d)
            rep["holes_px"][name] = int((~np.isfinite(d)).sum())
    rep["seconds"] = round(time.time() - t0, 2)
    groups = np.zeros(len(scene.means), np.int8)
    at = n_before
    for gid, n in rep.pop("_groups", []):
        groups[at : at + n] = gid
        at += n
    keep_all = np.ones(len(scene.means), bool)
    keep_all[:n_before] = alive
    if cfg.streak_remove:
        images["streaks_removed"] = _pixel_map(scene.means[:n_before][~alive], K, W, H)
    final_keep = keep_all.copy()
    if cfg.seam_target and (groups == 1).any():
        t1 = time.time()
        sid = np.flatnonzero(groups == 1)
        sel, rep["seam_target"] = seam_in_holes(
            scene, keep_all & (groups != 1), sid, K, W, H, poses, rep["orbit_yaws"], cfg.seam_target_alpha, cfg.seam_target_dilate_px
        )
        final_keep[sid[~sel]] = False
        rep["seam_target"]["seconds"] = round(time.time() - t1, 2)
        images["seam_targeted"] = _pixel_map(scene.means[sid[sel]], K, W, H)
    return LayeredResult(scene=scene, tags=tags, report=rep, images=images, keep=keep_all, groups=groups, final_keep=final_keep)


def seam_in_holes(scene: SceneArrays, base: np.ndarray, seam_idx: np.ndarray, K, W: int, H: int, poses, yaws,
                  alpha_thresh: float = 0.5, dilate_px: int = 1) -> tuple[np.ndarray, dict]:
    """Which seam points land in a hole (alpha < alpha_thresh) of the `base` scene at any orbit pose."""
    from .alpha_render import alpha_map

    sel = np.zeros(len(seam_idx), bool)
    rep = dict(n_seam=int(len(seam_idx)), hole_px={})
    sm, ss, sq = scene.means[base], scene.scales[base], scene.quats[base]
    so = scene.opacities[base]
    for yaw, w2c in zip(yaws, poses):
        uv, z = project(scene.means[seam_idx], K, w2c)
        u, v = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
        inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inside.any():
            rep["hole_px"][f"{yaw:+.0f}"] = 0
            continue
        at = np.zeros((H, W), bool)
        at[v[inside], u[inside]] = True
        only = dilate(at, max(dilate_px, 0) + 1)
        a = alpha_map(sm, ss, sq, so, K, W, H, w2c=w2c, only=only)
        holes = only & (a < alpha_thresh)
        rep["hole_px"][f"{yaw:+.0f}"] = int(holes.sum())
        hd = dilate(holes, dilate_px) if dilate_px > 0 else holes
        sel[inside] |= hd[v[inside], u[inside]]
    rep["n_kept"] = int(sel.sum())
    return sel, rep


def variant_keep(groups: np.ndarray, keep: np.ndarray, final_keep: np.ndarray | None = None) -> dict:
    """Which Gaussians each comparison variant renders.

    no_seam: outpaint only (all SHARP); A_only: + generated seam; A_B: + streak removal;
    B_only: streak removal, no seam; final (v7, with final_keep): B_only + the seam points that land in holes.
    """
    keep = np.asarray(keep, bool)
    out = {"no_seam": groups != 1, "A_only": np.ones(len(groups), bool), "A_B": keep.copy()}
    if final_keep is not None:
        out["B_only"] = keep & (groups != 1)
        out["final"] = np.asarray(final_keep, bool).copy()
    return out


def _neighbour_sigma_px(scene: SceneArrays, alive: np.ndarray, ref: np.ndarray, band: np.ndarray, K, W: int, H: int, steps: int) -> np.ndarray:
    """1-sigma footprint (px) of SHARP's own splats on the far side of each edge, spread into the band."""
    n0 = len(alive)
    m, s, q = scene.means[:n0][alive], scene.scales[:n0][alive], scene.quats[:n0][alive]
    uv, z = project(m, K)
    u, v = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
    ok = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ok[ok] &= ref[v[ok], u[ok]]
    sig = float(K[0, 0]) * s[ok].max(axis=1) / z[ok]  # same on-axis measure as the seam points' own size
    tot = np.zeros(H * W)
    cnt = np.zeros(H * W)
    np.add.at(tot, v[ok] * W + u[ok], sig)
    np.add.at(cnt, v[ok] * W + u[ok], 1.0)
    has = (cnt > 0).reshape(H, W)
    mean = np.where(has, tot.reshape(H, W) / np.maximum(cnt.reshape(H, W), 1), 0.0)
    return grow_fill(mean, has, band & ~has, steps)
