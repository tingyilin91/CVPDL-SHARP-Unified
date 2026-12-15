"""`--bg-mode layered`: the SHARP_DEMO steps 2-8 on SHARP's Gaussians3D.

Stage 0 (SHARP) and optional Stage 1 (Zero123++ object back completion) run before this.
Generated points are tagged 3, far-field points 4 (0=G0, 1=FG, 2=recursive BG).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import TAG_G0
from .canvas_inpaint import CanvasCompleter
from .config import DemoModelConfig  # noqa: F401  (re-exported)
from .core import LayeredConfig, SceneArrays, run_layered_core
from .layer_lift import srgb_to_linear
from .models import (
    DepthAnythingPrior,
    FluxCanvasBackend,
    GeoCalibEstimator,
    QwenLayoutParser,
    Sam2Segmenter,
    make_prefill,
    rembg_layout,
)
from .scene_parse import SceneLayout, layout_from_json, layout_to_json, parse_layout_json, sanity_check, union_mask
from .vram import GpuSlot, MemoryLog, torch_memory

LOGGER = logging.getLogger(__name__)


def parse_scene(
    rgb_u8: np.ndarray,
    out_dir: Path,
    mcfg: DemoModelConfig,
    object_mask: np.ndarray | None = None,
    reparse: bool = False,
    slot: GpuSlot | None = None,
    memlog: MemoryLog | None = None,
):
    """Step 2 with a cache: out_dir/scene_layout.json + scene_masks.npz (hand-editable)."""
    slot = slot or GpuSlot()
    memlog = memlog or MemoryLog(None)
    lay_p, mask_p = out_dir / "scene_layout.json", out_dir / "scene_masks.npz"
    if lay_p.exists() and mask_p.exists() and not reparse:
        layout = layout_from_json(lay_p.read_text(encoding="utf-8"))
        npz = np.load(mask_p)
        masks = [npz[f"m{i}"] for i in range(len(layout.items))]
        LOGGER.info("[Step 2] 使用快取的場景標註: %s", lay_p)
        return layout, masks
    out_dir.mkdir(parents=True, exist_ok=True)
    if mcfg.parse == "vlm":
        parser = slot.acquire("qwen", QwenLayoutParser(mcfg.vlm_model, quant=mcfg.vlm_quant, thinking=mcfg.vlm_thinking))
        with memlog.step("step2_qwen"):
            raw = parser.describe(rgb_u8)
        slot.release()
        (out_dir / "vlm_reply.txt").write_text(raw, encoding="utf-8")  # kept even if parsing fails
        h, w = rgb_u8.shape[:2]
        layout = parse_layout_json(raw, w, h)
        seg = slot.acquire("sam2", Sam2Segmenter(mcfg.sam_model))
        with memlog.step("step2_sam"):
            masks = seg.segment(rgb_u8, [it.box for it in layout.items]) if layout.items else []
        slot.release()
    else:
        layout, masks = rembg_layout(rgb_u8, object_mask)
    layout, masks = sanity_check(layout, masks)
    lay_p.write_text(layout_to_json(layout), encoding="utf-8")
    np.savez_compressed(mask_p, **{f"m{i}": m for i, m in enumerate(masks)})
    return layout, masks


def _to_arrays(g, f_px: float, width: int, height: int, color_space: str) -> SceneArrays:
    from cvpdl_utils import linear_to_srgb, squeeze_gs  # noqa: F401  (repo helper)

    m, s, q, c, o = (t.detach().float().cpu().numpy().astype(np.float64) for t in squeeze_gs(g))
    if color_space != "linearRGB":
        c = srgb_to_linear(c)
    return SceneArrays(m, s, q, c, o, float(f_px), int(width), int(height))


def _from_arrays(template, sc: SceneArrays, color_space: str, device):
    from cvpdl_utils import linear_to_srgb, rebuild_gs

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a)).float().to(device)

    colors = t(sc.colors)
    if color_space != "linearRGB":
        colors = linear_to_srgb(colors)
    return rebuild_gs(template, t(sc.means), t(sc.scales), t(sc.quats), colors, t(sc.opacities))


def run_layered_completion(
    g_in,
    meta,
    rgb0: np.ndarray,
    output_dir: Path,
    cfg: LayeredConfig,
    mcfg: DemoModelConfig,
    base_tags: torch.Tensor | None = None,
    object_mask_np: np.ndarray | None = None,
    pivot_override: torch.Tensor | None = None,
    reparse: bool = False,
    variants_out: dict | None = None,
):
    """Returns (g_final, tags (torch long), pivot (torch), report).

    With cfg.compare_variants and a dict as variants_out, also fills it with the comparison variants
    (name -> Gaussians3D): no_seam, A_only, A_B. g_final is A_B (streaks removed when cfg.streak_remove).
    """
    from run_multiview_pipeline import _estimate_scene_pivot
    from cvpdl_utils import deduplicate_points

    import cv2

    device = g_in.mean_vectors.device
    output_dir.mkdir(parents=True, exist_ok=True)
    W, H = meta.resolution_px
    f_px = float(meta.focal_length_px)
    if rgb0.shape[:2] != (H, W):
        rgb0 = cv2.resize(rgb0, (W, H), interpolation=cv2.INTER_AREA)
    t0 = time.time()
    slot, memlog = GpuSlot(), MemoryLog(torch_memory())
    LOGGER.info("[VRAM] layered 開始時剩餘 %s GB", None if memlog.free_gb() is None else round(memlog.free_gb(), 2))

    # Step 2
    layout, masks = parse_scene(rgb0, output_dir, mcfg, object_mask=object_mask_np, reparse=reparse, slot=slot, memlog=memlog)
    LOGGER.info("[Step 2] %d 個標籤: %s", len(layout.items), [(i.label, i.kind, i.shape) for i in layout.items])

    # Gravity (extras)
    gravity = None
    if mcfg.gravity == "geocalib":
        est = slot.acquire("geocalib", GeoCalibEstimator())
        with memlog.step("geocalib"):
            gravity, f_geo = est.estimate(rgb0)
        slot.release()
        LOGGER.info("[GeoCalib] gravity=%s f=%s (EXIF/meta f=%.1f)", gravity, f_geo, f_px)

    # Step 4 pivot: on the subject
    obj = union_mask(masks, layout, "object", (H, W))
    if pivot_override is not None:
        pivot = pivot_override.to(device).float()
    else:
        pivot = _estimate_scene_pivot(g_in, f_px, W, H, object_mask_np=obj if obj.any() else None)

    sc = _to_arrays(g_in, f_px, W, H, meta.color_space)
    tags = np.zeros(len(sc.means), dtype=np.int64) if base_tags is None else base_tags.detach().cpu().numpy().astype(np.int64)

    flux = FluxCanvasBackend(
        mcfg.flux_model, mcfg.flux_steps, mcfg.flux_guidance, max_side=mcfg.flux_max_side, quant=mcfg.flux_quant, gguf_repo=mcfg.flux_gguf_repo
    )

    class _FluxOnSlot:
        """FLUX through the slot (nothing else on the GPU), peak memory logged per generation."""

        def prepare(self, prompts):
            slot.release()  # T5 runs on the CPU; free the GPU before the transformer loads
            flux.prepare(prompts)

        def __call__(self, rgb, mask, prompt, seed):
            slot.acquire("flux", flux)
            with memlog.step("step7_flux"):
                return flux(rgb, mask, prompt, seed)

    completer = CanvasCompleter(backend=_FluxOnSlot(), seeds=cfg.seeds, prefill=make_prefill(mcfg.prefill), color_fix=cfg.gen_color_fix)
    remover = None
    needs_remover = cfg.back_layer or (cfg.seam_fill and cfg.seam_color != "background")
    if cfg.remove_with == "lama" and needs_remover:  # minimal mode colours its seam without a model
        lama_fill = make_prefill("lama")  # falls back to OpenCV Telea (with a warning) if LaMa is not installed

        def _lama(rgb, mask, prompt, seed):
            slot.release()  # LaMa loads and frees itself; keep nothing else on the GPU meanwhile
            with memlog.step("step7_lama_remove"):
                return lama_fill(rgb, mask)

        remover = CanvasCompleter(backend=_lama, seeds=(0,), prefill=None, color_fix=cfg.gen_color_fix)
    prior_fn = None
    if mcfg.depth_prior:
        prior = DepthAnythingPrior(mcfg.depth_prior_model)

        def prior_fn(img):
            slot.acquire("depth_anything", prior)
            with memlog.step("depth_prior"):
                return prior(img)

    def dedup_fn(existing, cand, min_dist):
        keep = deduplicate_points(torch.from_numpy(existing).float(), torch.from_numpy(cand).float(), min_dist)
        return keep.cpu().numpy()

    n0 = len(sc.means)
    sharp_ref = (sc.means.copy(), sc.scales.copy(), sc.quats.copy(), sc.colors.copy(), sc.opacities.copy())
    try:
        res = run_layered_core(
            sc, rgb0, layout, masks, completer, pivot.detach().cpu().numpy().astype(np.float64), gravity, cfg, tags, prior_fn=prior_fn, dedup_fn=dedup_fn,
            remover=remover,
        )
    finally:
        slot.release()
        (output_dir / "vram_report.json").write_text(
            json.dumps(dict(peak_gb=memlog.as_dict(), failed_step=memlog.failed, flux=flux.choice, gpu_events=slot.events), indent=2),
            encoding="utf-8",
        )

    for name, img in res.images.items():
        arr = img.astype(np.uint8) * 255 if img.dtype == bool else img
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{name}.png"), arr)

    out_arrays = (res.scene.means, res.scene.scales, res.scene.quats, res.scene.colors, res.scene.opacities)
    if all(np.array_equal(a[:n0], b) for a, b in zip(out_arrays, sharp_ref)):
        # SHARP's own Gaussians untouched (minimal mode): keep its tensors bit-exact, append the new ones
        from cvpdl_utils import concat_gaussians, squeeze_gs

        new = SceneArrays(*(a[n0:] for a in out_arrays), res.scene.f_px, res.scene.width, res.scene.height)
        g_new = _from_arrays(g_in, new, meta.color_space, device)
        m, s_, q, c, o = squeeze_gs(g_new)
        g_final = concat_gaussians(g_in, m, s_, q, c, o)
    else:
        g_final = _from_arrays(g_in, res.scene, meta.color_space, device)
    tags_out = res.tags
    final = res.final_keep if res.final_keep is not None else res.keep
    removes = final is not None and not final.all()
    wants_variants = cfg.compare_variants and variants_out is not None and res.groups is not None
    if removes or wants_variants:
        from cvpdl_utils import subset_gs

        from .core import variant_keep

        g_all = g_final
        if wants_variants:
            for name, k in variant_keep(res.groups, res.keep, res.final_keep if cfg.seam_target else None).items():
                variants_out[name] = subset_gs(g_all, torch.from_numpy(k).to(device))
        if removes:  # streak Gaussians removed (v6), seam points only in holes (v7)
            g_final = subset_gs(g_all, torch.from_numpy(final).to(device))
            tags_out = res.tags[final]
    report = dict(res.report, layout=json.loads(layout_to_json(layout)), seconds_total=round(time.time() - t0, 2))
    report["vram"] = dict(peak_gb=memlog.as_dict(), flux=flux.choice, gpu_events=slot.events)
    report["tag_counts"] = {int(k): int(v) for k, v in zip(*np.unique(tags_out, return_counts=True))}
    (output_dir / "layered_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return g_final, torch.from_numpy(tags_out).to(device), pivot, report
