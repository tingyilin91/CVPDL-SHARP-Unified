"""Unified Foreground-Background Decoupled Generative Completion for Apple SHARP.

Combines:
  Stage 0: Apple SHARP single-image 3DGS baseline G0 (fp16)
  Stage 1: Foreground Object 360° Side Completion (sharp-side-completion: Zero123++ + 6-view SHARP + Joint ICP + 3% dedup)
  Stage 2: Background Disocclusion & Streaky Repair (CVPDL: iterative remaining-hole mask + 2D Inpainting + Recursive SHARP)
  Stage 3: Unified Tag-Aware Joint gsplat Refinement (protects G0 front surface & Stage-1 FG; locks Frame-0 anchor)

Why FG -> BG decoupled order works so well:
  - Stage 1 fills the foreground object's unseen sides & back (60°–120° self-occlusion).
  - Stage 2 then renders G_fg: the foreground object is ALREADY solid, so remaining masks
    are almost purely background disocclusion (table/wall/floor), making even fast local
    inpainting (e.g. LaMa) much cleaner and fully automatic!
  - Point tags (0=G0, 1=FG, 2=BG) ensure Stage 2 never prunes or erodes Stage-1 FG points.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import click
import cv2
import numpy as np
import torch

from sharp.cli.predict import predict_image
from sharp.utils import io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply, save_ply

from compare_plys_wildrgbd import _render_multi_orbit_mp4
from cvpdl_utils import squeeze_gs
from fg_side_completion import ForegroundCompletionResult, run_foreground_side_completion
from run_multiview_pipeline import _estimate_scene_pivot, _load_sharp_predictor, run_multiview_pipeline
from demo_steps.cli import apply_preset, build_configs, demo_options, pop_demo_kwargs
from demo_steps.core import LayeredConfig
from demo_steps.layered_pipeline import DemoModelConfig, run_layered_completion

LOGGER = logging.getLogger(__name__)



@torch.no_grad()
def _gsplat_coverage(methods: dict, meta, pivot: torch.Tensor, layered_report: dict, out_dir: Path, variants: dict | None = None) -> dict:
    """gsplat alpha at the two ends of the planned path (black = nothing rendered).

    The z-buffer hole maps in layered_report miss thin or sparse coverage that gsplat shows as streaks.
    Writes coverage_{method}_yaw{+-deg}.png and coverage_gsplat.json.
    """
    from sharp.utils import gsplat

    from cvpdl_utils import build_intrinsics
    from demo_steps.camera_path import video_w2c
    from demo_steps.coverage import coverage_report, zero_view_diff, zero_view_regions

    device = pivot.device
    (w, h) = meta.resolution_px
    intr = build_intrinsics(float(meta.focal_length_px), w, h, device)
    renderer = gsplat.GSplatRenderer(color_space=meta.color_space)
    deg = float(layered_report.get("config", {}).get("orbit_deg", 12.0))
    piv = pivot.detach().cpu().numpy().astype(np.float64)
    grav = np.asarray(layered_report.get("gravity", [0.0, 1.0, 0.0]), dtype=np.float64)
    result = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    zero_view = {}
    for name, g in methods.items():
        w2c0 = torch.as_tensor(video_w2c(piv, grav, 0.0), dtype=torch.float32, device=device)
        out0 = renderer(g, extrinsics=w2c0[None], intrinsics=intr[None], image_width=w, image_height=h)
        zero_view[name] = (out0.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
        alphas = {}
        for yaw in (-deg, deg):
            w2c = torch.as_tensor(video_w2c(piv, grav, yaw), dtype=torch.float32, device=device)
            out = renderer(g, extrinsics=w2c[None], intrinsics=intr[None], image_width=w, image_height=h)
            alphas[f"{yaw:+.0f}"] = out.alpha[0].squeeze().float().cpu().numpy()
        rep, imgs = coverage_report(alphas)
        for k, img in imgs.items():
            cv2.imwrite(str(out_dir / f"coverage_{name}_yaw{k}.png"), img)
        result[name] = rep
    names = list(methods)
    if len(names) >= 2:
        # 0° check: the source view should not change when SHARP's own Gaussians are untouched
        d = zero_view_diff(zero_view[names[0]], zero_view[names[1]])
        seam_png = out_dir / "seam_band.png"
        seam_mask = cv2.imread(str(seam_png), cv2.IMREAD_GRAYSCALE) > 127 if seam_png.exists() else None
        d.update(zero_view_regions(zero_view[names[0]], zero_view[names[1]], seam_mask))
        result["zero_view_diff"] = dict(d, compared=f"{names[0]} vs {names[1]}")
        diff = np.abs(zero_view[names[0]].astype(np.int16) - zero_view[names[1]].astype(np.int16)).max(axis=-1)
        cv2.imwrite(str(out_dir / "zero_view_diff.png"), np.clip(diff * 10, 0, 255).astype(np.uint8))
        LOGGER.info("0° 與 SHARP 的差異：%s", result["zero_view_diff"])
    if variants:
        result["variants"] = _variant_metrics(
            {"SHARP": methods[names[0]], **variants}, renderer, intr, w, h, piv, grav, deg, layered_report, out_dir, device
        )
        result["hole_location"] = result["variants"].pop("_hole_location")
    (out_dir / "coverage_gsplat.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    LOGGER.info(
        "gsplat 覆蓋率（alpha<0.5 的像素）：%s",
        {m: {k: v["low_alpha_px"] for k, v in r.items()} for m, r in result.items() if m in methods},
    )
    return result

@torch.no_grad()
def _variant_metrics(methods: dict, renderer, intr, w: int, h: int, piv, grav, deg: float, layered_report: dict, out_dir: Path, device) -> dict:
    """gsplat renders for demo_steps.coverage.variant_metrics (numpy, tested on CPU)."""
    from demo_steps.camera_path import video_w2c
    from demo_steps.coverage import variant_metrics

    def render(g, yaw):
        w2c = torch.as_tensor(video_w2c(piv, grav, yaw), dtype=torch.float32, device=device)
        out = renderer(g, extrinsics=w2c[None], intrinsics=intr[None], image_width=w, image_height=h)
        rgb = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
        return rgb, out.alpha[0].squeeze().float().cpu().numpy()

    from demo_steps.coverage import hole_location

    edges_png = out_dir / "seam_edges.png"
    edges = cv2.imread(str(edges_png), cv2.IMREAD_GRAYSCALE) > 127 if edges_png.exists() else None
    alphas: dict = {}
    res = variant_metrics(methods, render, edges, int((layered_report.get("seam") or {}).get("width_px") or 10),
                          layered_report.get("margins") or {}, deg, h, w, alphas_out=alphas)
    loc = hole_location(alphas, layered_report.get("margins") or {}, deg, h, w)
    for k in loc:  # white: holes the full seam closed; red: holes the final scene still has and A+B does not
        if "B_only" in alphas and "A_B" in alphas:
            img = np.zeros((h, w, 3), np.uint8)
            img[(alphas["B_only"][k] < 0.5) & ~(alphas["A_B"][k] < 0.5)] = 255
            if "final" in alphas:
                img[(alphas["final"][k] < 0.5) & ~(alphas["A_B"][k] < 0.5)] = (0, 0, 255)
            cv2.imwrite(str(out_dir / f"holes_closed_by_seam_yaw{k}.png"), img)
    return dict(res, _hole_location=loc)


@dataclass
class UnifiedPipelineResult:
    g0: Gaussians3D
    g_fg: Gaussians3D | None
    g_final: Gaussians3D
    meta: SceneMetaData
    fg_result: ForegroundCompletionResult | None
    pivot: torch.Tensor
    report: dict


def run_unified_pipeline(
    g0: Gaussians3D,
    meta: SceneMetaData,
    rgb0: np.ndarray,
    output_dir: Path,
    sharp_net: torch.nn.Module,
    sharp_predictor: torch.nn.Module,
    stem: str = "scene",
    enable_fg: bool = True,
    enable_bg: bool = True,
    object_mask_np: np.ndarray | None = None,
    input_elev: float | None = None,
    zp_steps: int = 36,
    zp_seed: int = 0,
    regenerate_fg: bool = False,
    inpaint_backend: str = "lama",
    manual_inpaint_dir: Path | None = None,
    inpaint_prompt: str | None = None,
    inpaint_neg_prompt: str | None = None,
    inpaint_steps: int | None = None,
    inpaint_guidance: float | None = None,
    gemini_model: str = "gemini-2.5-flash-image",
    gemini_api_key: str | None = None,
    view_mode: str = "orbit",
    max_disparity: float = 0.25,
    orbit_yaws: list[float] | None = None,
    orbit_pitch: float = 0.0,
    sort_by_angle: bool = True,
    tau_alpha: float = 0.90,
    ratio_thresh: float = 15.0,
    min_mask_ratio: float = 0.002,
    iterative: bool = True,
    steps: int = 150,
    front_dedup_ratio: float = 0.03,
    refine_fg_colors: bool = False,
    render_orbit_compare: bool = True,
    demo_yaw_range: float = 60.0,
    bg_mode: str = "recursive",
    layered_cfg: LayeredConfig | None = None,
    model_cfg: DemoModelConfig | None = None,
    reparse: bool = False,
) -> UnifiedPipelineResult:
    """Execute Stage 1 (FG) -> Stage 2 (BG) -> Stage 3 (Joint gsplat) on `g0`."""
    device = g0.mean_vectors.device
    output_dir.mkdir(parents=True, exist_ok=True)
    (W, H) = meta.resolution_px
    f0 = float(meta.focal_length_px)

    t_all = time.time()
    timings: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Stage 1: Foreground Object 360° Side Completion (sharp-side-completion)
    # ------------------------------------------------------------------
    fg_res: ForegroundCompletionResult | None = None
    g_stage1 = g0
    base_tags = torch.zeros(int(squeeze_gs(g0)[0].shape[0]), dtype=torch.long, device=device)
    active_obj_mask = object_mask_np
    pivot_override = None

    if enable_fg:
        LOGGER.info("========== [Stage 1] Foreground 360° Side Completion (Zero123++) ==========")
        fg_res = run_foreground_side_completion(
            g0=g0,
            rgb0=rgb0,
            f0=f0,
            sharp_net=sharp_net,
            sharp_predictor=sharp_predictor,
            out_dir=output_dir / "stage1_fg",
            object_mask_np=object_mask_np,
            input_elev=input_elev,
            zp_steps=zp_steps,
            seed=zp_seed,
            dedup_ratio=front_dedup_ratio,
            regenerate=regenerate_fg,
        )
        g_stage1 = fg_res.g_fg
        base_tags = fg_res.point_tags
        active_obj_mask = fg_res.mask0
        pivot_override = fg_res.c0
        timings["stage1_fg"] = fg_res.timings.get("stage1_total", 0.0)
    else:
        LOGGER.info("[Stage 1] 已跳過（--no-fg）")

    # ------------------------------------------------------------------
    # Stage 2 & 3: Background Disocclusion Repair + Unified Joint gsplat Refinement
    # ------------------------------------------------------------------
    bg_report = None
    layered_report = None
    g_final = g_stage1
    variants: dict = {}  # minimal mode: no_seam / A_only / A_B, rendered side by side

    if enable_bg and bg_mode == "layered":
        LOGGER.info("========== [Stage 2 layered] SHARP_DEMO steps 2-8 (parse, shape depth, ±%.0f° path, rubber sheet, reveal, FLUX canvas, back-layer lift) ==========",
                    (layered_cfg or LayeredConfig()).orbit_deg)
        t_bg = time.time()
        if (model_cfg or DemoModelConfig()).offload_sharp and sharp_net is not None:
            sharp_net.to("cpu")  # layered steps never call SHARP again; give the GPU to Qwen/SAM/FLUX
            torch.cuda.empty_cache()
            LOGGER.info("[VRAM] SHARP 已移到 CPU，剩餘顯存 %.2f GB", torch.cuda.mem_get_info()[0] / 2**30)
        g_final, _tags, pivot_l, layered_report = run_layered_completion(
            g_in=g_stage1,
            meta=meta,
            rgb0=rgb0,
            output_dir=output_dir / "stage2_layered",
            cfg=layered_cfg or LayeredConfig(),
            mcfg=model_cfg or DemoModelConfig(),
            base_tags=base_tags,
            object_mask_np=active_obj_mask,
            pivot_override=pivot_override,
            reparse=reparse,
            variants_out=variants,
        )
        if (model_cfg or DemoModelConfig()).offload_sharp and sharp_net is not None:
            sharp_net.to(g0.mean_vectors.device)  # back for the next image (eval loops over scenes)
        if pivot_override is None:
            pivot_override = pivot_l
        timings["stage2_layered"] = round(time.time() - t_bg, 2)
        LOGGER.info("[Stage 2 layered] 不跑 Stage 3 gsplat 微調（demo 直接合併）；新增 %d 顆 Gaussian", layered_report["n_added"])
    elif enable_bg:
        LOGGER.info("========== [Stage 2 & 3] Background Disocclusion (CVPDL) + Joint gsplat ==========")
        t_bg = time.time()
        g_final, bg_report = run_multiview_pipeline(
            orig_gs_gpu=g_stage1,
            orig_meta=meta,
            output_dir=output_dir / "stage2_bg",
            sharp_ckpt=None,
            inpaint_backend=inpaint_backend,
            manual_inpaint_dir=manual_inpaint_dir,
            inpaint_prompt=inpaint_prompt,
            inpaint_neg_prompt=inpaint_neg_prompt,
            inpaint_steps=inpaint_steps,
            inpaint_guidance=inpaint_guidance,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            view_mode=view_mode,
            max_disparity=max_disparity,
            orbit_yaws=orbit_yaws or [-30.0, 30.0, -60.0, 60.0],
            orbit_pitch=orbit_pitch,
            sort_by_angle=sort_by_angle,
            poses_json=None,
            object_mask_np=active_obj_mask,
            tau_alpha=tau_alpha,
            ratio_thresh=ratio_thresh,
            min_mask_ratio=min_mask_ratio,
            iterative=iterative,
            steps=steps,
            prune_mode="frustum",
            unfreeze_mask_opacity=True,
            front_dedup_ratio=front_dedup_ratio,
            protect_front_surface=True,
            protect_front_opacity=True,
            base_point_tags=base_tags,
            pivot_override=pivot_override,
            refine_fg_colors=refine_fg_colors,
            render_video=False,
            stem=f"{stem}_unified",
            sharp_net_and_wrapper=(sharp_net, sharp_predictor),
        )
        timings["stage2_3_bg_joint"] = round(time.time() - t_bg, 2)
    else:
        LOGGER.info("[Stage 2 & 3] 已跳過（--no-bg）")

    # Save final unified .ply at top level
    final_ply = output_dir / f"{stem}_unified.ply"
    save_ply(g_final.to("cpu"), f0, (H, W), final_ply)
    LOGGER.info("已輸出最終整合 3DGS: %s", final_ply)

    pivot = (
        pivot_override.to(device)
        if pivot_override is not None
        else _estimate_scene_pivot(g0, f0, W, H, object_mask_np=active_obj_mask)
    )

    # Render 3-panel (or 2-panel) side-by-side orbit demo video
    if render_orbit_compare:
        t_vid = time.time()
        methods_vid = {"SHARP": g0}
        order = ["SHARP"]
        if fg_res is not None:
            methods_vid["+FG (Zero123++)"] = fg_res.g_fg
            order.append("+FG (Zero123++)")
        if enable_bg:
            rm = (layered_cfg or LayeredConfig()).remove_with
            tag = ("layered LaMa+FLUX" if rm == "lama" else "layered FLUX") if bg_mode == "layered" else inpaint_backend
            label = f"+FG+BG ({tag})" if enable_fg else f"+BG ({tag})"
            methods_vid[label] = g_final
            order.append(label)
        w2c_fn = None
        if variants:  # v7: one video, SHARP and the final scene only (v6 showed all three variants)
            if "final" in variants:
                methods_vid = {"SHARP": g0, "final: outpaint + streaks removed + seam in holes": variants["final"]}
            else:
                labels = {"no_seam": "no seam (outpaint only)", "A_only": "A: generated seam", "A_B": "A+B: streaks removed"}
                methods_vid = {"SHARP": g0, **{labels.get(k, k): g for k, g in variants.items()}}
            order = list(methods_vid)
        if layered_report is not None:
            # diagnostic panel: only the generated points (tag 3), and the same gravity-axis path
            # that step 6 planned the reveal for (make_orbit_w2c turns about the camera y axis)
            from cvpdl_utils import subset_gs
            from demo_steps import TAG_GENERATED
            from demo_steps.camera_path import video_w2c

            gen = (_tags == TAG_GENERATED).to(g_final.mean_vectors.device)
            if bool(gen.any()) and not variants:
                methods_vid["filled only (tag 3)"] = subset_gs(g_final, gen)
                order.append("filled only (tag 3)")
            piv_np = pivot.detach().cpu().numpy().astype(np.float64)
            grav = np.asarray(layered_report.get("gravity", [0.0, 1.0, 0.0]), dtype=np.float64)
            w2c_fn = lambda yaw: video_w2c(piv_np, grav, yaw)  # noqa: E731

        _render_multi_orbit_mp4(
            methods_gpu=methods_vid,
            method_order=order,
            meta=meta,
            pivot=pivot,
            output_path=output_dir / f"{stem}_unified_orbit_compare.mp4",
            yaw_range=demo_yaw_range,
            num_frames=120,
            fps=30,
            w2c_fn=w2c_fn,
        )
        timings["render_video"] = round(time.time() - t_vid, 2)

    coverage = None
    if layered_report is not None:
        coverage = _gsplat_coverage(
            {"SHARP": g0, "ours": g_final}, meta, pivot, layered_report, output_dir / "stage2_layered", variants=variants or None
        )

    timings["total"] = round(time.time() - t_all, 2)
    report = {
        "stem": stem,
        "enable_fg": enable_fg,
        "enable_bg": enable_bg,
        "gsplat_coverage": coverage,
        "bg_mode": bg_mode if enable_bg else None,
        "inpaint_backend": inpaint_backend if (enable_bg and bg_mode == "recursive") else ("flux" if enable_bg else None),
        "view_mode": view_mode,
        "orbit_yaws": orbit_yaws,
        "refine_fg_colors": refine_fg_colors,
        "final_ply": str(final_ply),
        "n_gaussians": {
            "g0": int(squeeze_gs(g0)[0].shape[0]),
            "stage1_fg": int(squeeze_gs(fg_res.g_fg)[0].shape[0]) if fg_res is not None else None,
            "final": int(squeeze_gs(g_final)[0].shape[0]),
        },
        "stage1_align_metrics": fg_res.align_metrics if fg_res is not None else None,
        "stage2_bg_summary": bg_report["fusion_summary"] if bg_report is not None else None,
        "stage2_layered_summary": {k: v for k, v in layered_report.items() if k not in ("layout", "config")} if layered_report else None,
        "timings_sec": timings,
    }
    (output_dir / "unified_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return UnifiedPipelineResult(
        g0=g0,
        g_fg=fg_res.g_fg if fg_res is not None else None,
        g_final=g_final,
        meta=meta,
        fg_result=fg_res,
        pivot=pivot,
        report=report,
    )


@click.command()
@click.option("--image", type=click.Path(exists=True, path_type=Path), required=True, help="輸入單張原始圖片")
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None, help="SHARP 權重 .pt（未填則自動下載官方權重）")
@click.option("--focal-px", type=float, default=None, help="選配覆寫輸入圖焦距（像素）")
@click.option("--object-mask", type=click.Path(exists=True, path_type=Path), default=None, help="選配前景物體遮罩圖（未填則由 rembg 自動偵測）")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
# Modular stage toggles
@click.option("--enable-fg/--no-fg", default=True, show_default=True, help="啟用 Stage 1：Zero123++ 前景物體 360° 補全")
@click.option("--enable-bg/--no-bg", default=True, show_default=True, help="啟用 Stage 2 & 3：CVPDL 背景破洞修補 + 聯合 gsplat 微調")
# Stage 1 options
@click.option("--input-elev", type=float, default=None, help="輸入相機仰角（度），未填自動搜尋")
@click.option("--zp-steps", type=int, default=36, show_default=True, help="Zero123++ 去噪步數")
@click.option("--zp-seed", type=int, default=0, show_default=True)
@click.option("--regenerate-fg", is_flag=True, help="忽略 stage1_fg/fg_cache.pt 重跑 Zero123++")
# Stage 2 & 3 options
@click.option(
    "--inpaint-backend",
    type=click.Choice(["lama", "sdxl", "flux", "gemini", "manual"], case_sensitive=False),
    default="lama",
    show_default=True,
    help="Stage 2 背景修補後端（因前景已由 Stage 1 補實，lama 全自動即相當乾淨）",
)
@click.option("--manual-inpaint-dir", type=click.Path(file_okay=False, path_type=Path), default=None)
@click.option("--inpaint-prompt", type=str, default=None)
@click.option("--inpaint-neg-prompt", type=str, default=None)
@click.option("--inpaint-steps", type=int, default=None)
@click.option("--inpaint-guidance", type=float, default=None)
@click.option("--gemini-model", type=str, default="gemini-2.5-flash-image", show_default=True)
@click.option("--gemini-api-key", type=str, default=None)
@click.option("--view-mode", type=click.Choice(["orbit", "anchors"], case_sensitive=False), default="orbit", show_default=True)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--orbit-yaws", type=str, default="-30,30,-60,60", show_default=True)
@click.option("--orbit-pitch", type=float, default=0.0, show_default=True)
@click.option("--sort-by-angle/--keep-yaw-order", default=True, show_default=True)
@click.option("--iterative/--batch", default=True, show_default=True)
@click.option("--steps", type=int, default=150, show_default=True, help="Stage 3 聯合 gsplat 接縫微調步數")
@click.option("--front-dedup-ratio", type=float, default=0.03, show_default=True)
@click.option("--refine-fg-colors/--freeze-fg-colors", default=False, show_default=True, help="微調時是否對 Stage-1 前景做極輕量調色 (lr=0.002)")
@click.option("--render-video/--no-render-video", default=True, show_default=True)
@click.option("--demo-yaw-range", type=float, default=60.0, show_default=True)
@demo_options
@click.pass_context
def main(
    ctx: click.Context,
    image: Path,
    sharp_ckpt: Path | None,
    focal_px: float | None,
    object_mask: Path | None,
    output_dir: Path,
    enable_fg: bool,
    enable_bg: bool,
    input_elev: float | None,
    zp_steps: int,
    zp_seed: int,
    regenerate_fg: bool,
    inpaint_backend: str,
    manual_inpaint_dir: Path | None,
    inpaint_prompt: str | None,
    inpaint_neg_prompt: str | None,
    inpaint_steps: int | None,
    inpaint_guidance: float | None,
    gemini_model: str,
    gemini_api_key: str | None,
    view_mode: str,
    max_disparity: float,
    orbit_yaws: str,
    orbit_pitch: float,
    sort_by_angle: bool,
    iterative: bool,
    steps: int,
    front_dedup_ratio: float,
    refine_fg_colors: bool,
    render_video: bool,
    demo_yaw_range: float,
    **demo_kw,
):
    logging_utils.configure(logging.INFO)
    pre = apply_preset(ctx, dict(demo_kw, enable_fg=enable_fg, demo_yaw_range=demo_yaw_range))
    enable_fg, demo_yaw_range = pre.pop("enable_fg"), pre.pop("demo_yaw_range")
    demo_kw = pop_demo_kwargs(pre)
    layered_cfg, model_cfg = build_configs(demo_kw)
    if not torch.cuda.is_available():
        LOGGER.error("本統一管線需要 CUDA GPU。")
        raise SystemExit(1)

    device = torch.device("cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image.stem

    rgb0, _, f_exif = io.load_rgb(image)
    f0 = float(focal_px) if focal_px is not None else float(f_exif)
    h0, w0 = rgb0.shape[:2]

    obj_mask_np = None
    if object_mask is not None:
        obj_mask_np = cv2.imread(str(object_mask), cv2.IMREAD_GRAYSCALE) > 127

    sharp_net, sharp_predictor = _load_sharp_predictor(sharp_ckpt, device, use_fp16=True)
    base_ply = output_dir / f"{stem}_stage0_sharp.ply"
    if base_ply.exists():
        g0_cpu, meta = load_ply(base_ply)
        g0 = g0_cpu.to(device)
        LOGGER.info("已載入快取的 Stage 0 SHARP .ply: %s", base_ply)
    else:
        LOGGER.info("[Stage 0] 推論原始 SHARP 場景: %s (%dx%d, f_px=%.1f)", image.name, w0, h0, f0)
        torch.cuda.reset_peak_memory_stats()
        g0 = predict_image(sharp_predictor, rgb0, f0, device)
        peak0 = torch.cuda.max_memory_allocated() / 2**30
        LOGGER.info("[VRAM] Stage 0 SHARP 峰值 %.2f GB", peak0)
        (output_dir / "stage0_vram.json").write_text(json.dumps({"stage0_sharp_peak_gb": round(peak0, 2)}), encoding="utf-8")
        save_ply(g0.to("cpu"), f0, (h0, w0), base_ply)
        _, meta = load_ply(base_ply)

    yaws = [float(x.strip()) for x in orbit_yaws.split(",") if x.strip()]
    res = run_unified_pipeline(
        g0=g0,
        meta=meta,
        rgb0=rgb0,
        output_dir=output_dir,
        sharp_net=sharp_net,
        sharp_predictor=sharp_predictor,
        stem=stem,
        enable_fg=enable_fg,
        enable_bg=enable_bg,
        object_mask_np=obj_mask_np,
        input_elev=input_elev,
        zp_steps=zp_steps,
        zp_seed=zp_seed,
        regenerate_fg=regenerate_fg,
        inpaint_backend=inpaint_backend.lower(),
        manual_inpaint_dir=manual_inpaint_dir,
        inpaint_prompt=inpaint_prompt,
        inpaint_neg_prompt=inpaint_neg_prompt,
        inpaint_steps=inpaint_steps,
        inpaint_guidance=inpaint_guidance,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        view_mode=view_mode.lower(),
        max_disparity=max_disparity,
        orbit_yaws=yaws,
        orbit_pitch=orbit_pitch,
        sort_by_angle=sort_by_angle,
        iterative=iterative,
        steps=steps,
        front_dedup_ratio=front_dedup_ratio,
        refine_fg_colors=refine_fg_colors,
        render_orbit_compare=render_video,
        demo_yaw_range=demo_yaw_range,
        bg_mode=demo_kw["bg_mode"],
        layered_cfg=layered_cfg,
        model_cfg=model_cfg,
        reparse=demo_kw["reparse"],
    )
    LOGGER.info("全部完成！耗時: %s", json.dumps(res.report["timings_sec"], ensure_ascii=False))


if __name__ == "__main__":
    main()
