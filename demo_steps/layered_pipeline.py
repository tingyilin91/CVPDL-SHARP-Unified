"""`--bg-mode layered`: the SHARP_DEMO steps 2-8 on SHARP's Gaussians3D.

Stage 0 (SHARP) and optional Stage 1 (Zero123++ object back completion) run before this.
Generated points are tagged 3, far-field points 4 (0=G0, 1=FG, 2=recursive BG).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import TAG_G0
from .canvas_inpaint import CanvasCompleter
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

LOGGER = logging.getLogger(__name__)


@dataclass
class DemoModelConfig:
    parse: str = "vlm"  # vlm | rembg
    vlm_model: str = "Qwen/Qwen3.5-4B"
    sam_model: str = "facebook/sam2.1-hiera-large"
    flux_model: str = "black-forest-labs/FLUX.1-Fill-dev"
    flux_steps: int = 28
    flux_guidance: float = 30.0
    prefill: str = "lama"  # lama | telea
    gravity: str = "geocalib"  # geocalib | camera
    depth_prior: bool = True
    depth_prior_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    extra: dict = field(default_factory=dict)


def parse_scene(rgb_u8: np.ndarray, out_dir: Path, mcfg: DemoModelConfig, object_mask: np.ndarray | None = None, reparse: bool = False):
    """Step 2 with a cache: out_dir/scene_layout.json + scene_masks.npz (hand-editable)."""
    lay_p, mask_p = out_dir / "scene_layout.json", out_dir / "scene_masks.npz"
    if lay_p.exists() and mask_p.exists() and not reparse:
        layout = layout_from_json(lay_p.read_text(encoding="utf-8"))
        npz = np.load(mask_p)
        masks = [npz[f"m{i}"] for i in range(len(layout.items))]
        LOGGER.info("[Step 2] 使用快取的場景標註: %s", lay_p)
        return layout, masks
    if mcfg.parse == "vlm":
        parser = QwenLayoutParser(mcfg.vlm_model)
        raw = parser.describe(rgb_u8)
        parser.unload()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vlm_reply.txt").write_text(raw, encoding="utf-8")  # kept even if parsing fails
        layout = parse_layout_json(raw, rgb_u8.shape[1], rgb_u8.shape[0])
        seg = Sam2Segmenter(mcfg.sam_model)
        masks = seg.segment(rgb_u8, [it.box for it in layout.items]) if layout.items else []
        seg.unload()
    else:
        layout, masks = rembg_layout(rgb_u8, object_mask)
    layout, masks = sanity_check(layout, masks)
    out_dir.mkdir(parents=True, exist_ok=True)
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
):
    """Returns (g_final, tags (torch long), pivot (torch), report)."""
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

    # Step 2
    layout, masks = parse_scene(rgb0, output_dir, mcfg, object_mask=object_mask_np, reparse=reparse)
    LOGGER.info("[Step 2] %d 個標籤: %s", len(layout.items), [(i.label, i.kind, i.shape) for i in layout.items])

    # Gravity (extras)
    gravity = None
    if mcfg.gravity == "geocalib":
        est = GeoCalibEstimator()
        gravity, f_geo = est.estimate(rgb0)
        est.unload()
        LOGGER.info("[GeoCalib] gravity=%s f=%s (EXIF/meta f=%.1f)", gravity, f_geo, f_px)

    # Step 4 pivot: on the subject
    obj = union_mask(masks, layout, "object", (H, W))
    if pivot_override is not None:
        pivot = pivot_override.to(device).float()
    else:
        pivot = _estimate_scene_pivot(g_in, f_px, W, H, object_mask_np=obj if obj.any() else None)

    sc = _to_arrays(g_in, f_px, W, H, meta.color_space)
    tags = np.zeros(len(sc.means), dtype=np.int64) if base_tags is None else base_tags.detach().cpu().numpy().astype(np.int64)

    flux = FluxCanvasBackend(mcfg.flux_model, mcfg.flux_steps, mcfg.flux_guidance)
    completer = CanvasCompleter(backend=flux, seeds=cfg.seeds, prefill=make_prefill(mcfg.prefill), color_fix=cfg.gen_color_fix)
    prior = DepthAnythingPrior(mcfg.depth_prior_model) if mcfg.depth_prior else None

    def dedup_fn(existing, cand, min_dist):
        keep = deduplicate_points(torch.from_numpy(existing).float(), torch.from_numpy(cand).float(), min_dist)
        return keep.cpu().numpy()

    res = run_layered_core(
        sc, rgb0, layout, masks, completer, pivot.detach().cpu().numpy().astype(np.float64), gravity, cfg, tags, prior_fn=prior, dedup_fn=dedup_fn
    )
    flux.unload()
    if prior is not None:
        prior.unload()

    for name, img in res.images.items():
        arr = img.astype(np.uint8) * 255 if img.dtype == bool else img
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / f"{name}.png"), arr)

    g_final = _from_arrays(g_in, res.scene, meta.color_space, device)
    report = dict(res.report, layout=json.loads(layout_to_json(layout)), seconds_total=round(time.time() - t0, 2))
    report["tag_counts"] = {int(k): int(v) for k, v in zip(*np.unique(res.tags, return_counts=True))}
    (output_dir / "layered_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return g_final, torch.from_numpy(res.tags).to(device), pivot, report
