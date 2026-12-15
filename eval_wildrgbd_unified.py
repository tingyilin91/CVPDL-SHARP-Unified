"""WildRGB-D Progressive Ablation Evaluator for the Unified FG-BG Pipeline.

Compares under the EXACT same GT metric scale, camera poses, and renderer (gsplat or preview):
  1. sharp    : Official Apple SHARP single-image baseline (G0)
  2. fg_only  : + Stage 1 (sharp-side-completion: Zero123++ 360° foreground side completion)
  3. bg_only  : (optional --include-bg-only) + Stage 2 only (CVPDL background disocclusion)
  4. unified  : Stage 1 FG + Stage 2 BG (CVPDL) + Stage 3 Unified Joint gsplat Refinement

Outputs:
  - summary.md & results.json (BOTH Object-Mask Metrics and Full-Frame Metrics across 15°–120°)
  - <scene>_ablation_compare.jpg (stacked GT / sharp / fg_only / [bg_only] / unified)
  - <scene>_ablation_orbit.mp4   (side-by-side orbit comparison video when --orbit-video is set)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click
import imageio.v2 as iio
import numpy as np
import torch

from sharp.cli.predict import predict_image
from sharp.utils import gsplat
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import apply_transform, load_ply, save_ply

from compare_plys_wildrgbd import _render_multi_orbit_mp4
from cvpdl_utils import squeeze_gs
from eval_wildrgbd_cvpdl import (
    PARTS,
    load_wildrgbd_scene,
    object_front_mask,
    render_target_view,
    score_full_frame,
    score_object_mask,
    summarize,
)
from remote_zip import RemoteSplitZip
from run_multiview_pipeline import _load_sharp_predictor, run_multiview_pipeline
from run_unified_pipeline import run_unified_pipeline
from run_multiview_pipeline import _estimate_scene_pivot
from demo_steps.cli import apply_preset, build_configs, demo_options, pop_demo_kwargs

LOGGER = logging.getLogger(__name__)


@click.command()
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None, help="SHARP 權重 .pt（未填自動下載官方權重）")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("data/wildrgbd"), show_default=True)
@click.option("--scenes", type=int, default=2, show_default=True, help="未指定 --scene-names 時取前 N 個 val 場景")
@click.option("--scene-names", type=str, default=None, help="指定場景名，例如 scene_019,scene_025")
@click.option("--include-bg-only/--no-bg-only", default=True, show_default=True, help="是否額外跑純 CVPDL (bg_only) 湊滿四方完整消融表")
@click.option("--use-gt-mask/--use-rembg", default=False, show_default=True, help="Stage 1 使用 rembg（預設，公平對標 sharp-side-completion）或 GT 遮罩")
@click.option("--zp-steps", type=int, default=36, show_default=True, help="Stage 1 Zero123++ 去噪步數")
@click.option("--zp-seed", type=int, default=0, show_default=True)
@click.option(
    "--inpaint-backend",
    type=click.Choice(["lama", "sdxl", "flux", "gemini", "manual"], case_sensitive=False),
    default="lama",
    show_default=True,
)
@click.option("--inpaint-prompt", type=str, default=None)
@click.option("--inpaint-neg-prompt", type=str, default=None)
@click.option("--inpaint-steps", type=int, default=None)
@click.option("--inpaint-guidance", type=float, default=None)
@click.option("--gemini-model", type=str, default="gemini-2.5-flash-image", show_default=True)
@click.option("--gemini-api-key", type=str, default=None)
@click.option("--view-mode", type=click.Choice(["orbit", "anchors"], case_sensitive=False), default="orbit", show_default=True)
@click.option("--orbit-yaws", type=str, default="-30,30,-60,60", show_default=True)
@click.option("--steps", type=int, default=150, show_default=True, help="Stage 3 聯合 gsplat 接縫微調步數")
@click.option("--front-dedup-ratio", type=float, default=0.03, show_default=True)
@click.option("--refine-fg-colors/--freeze-fg-colors", default=False, show_default=True)
@click.option(
    "--renderer",
    "renderer_kind",
    type=click.Choice(["gsplat", "preview"], case_sensitive=False),
    default="gsplat",
    show_default=True,
    help="gsplat: 真正 3DGS 光柵化 | preview: 與 sharp-side-completion 相同 z-buffer 預覽",
)
@click.option("--orbit-video/--no-orbit-video", default=True, show_default=True, help="每個場景輸出多方法並排環繞 Demo 影片 (.mp4)")
@click.option("--demo-yaw-range", type=float, default=60.0, show_default=True)
@click.option("--target-angles", type=str, default="5,10,12,15,30,45,60,90,120", show_default=True, help="評測角度（含提案主軸 ±12° 內的小角度）")
@click.option("--methods", type=str, default="sharp,fg_only,bg_only,unified", show_default=True,
              help="逗號分隔，可選 sharp,fg_only,bg_only,unified,demo（demo = layered 第 2-8 步、不跑 Stage 1）")
@demo_options
@click.pass_context
def main(
    ctx: click.Context,
    sharp_ckpt: Path | None,
    output_dir: Path,
    data_dir: Path,
    scenes: int,
    scene_names: str | None,
    include_bg_only: bool,
    use_gt_mask: bool,
    zp_steps: int,
    zp_seed: int,
    inpaint_backend: str,
    inpaint_prompt: str | None,
    inpaint_neg_prompt: str | None,
    inpaint_steps: int | None,
    inpaint_guidance: float | None,
    gemini_model: str,
    gemini_api_key: str | None,
    view_mode: str,
    orbit_yaws: str,
    steps: int,
    front_dedup_ratio: float,
    refine_fg_colors: bool,
    renderer_kind: str,
    orbit_video: bool,
    demo_yaw_range: float,
    target_angles: str,
    methods: str,
    **demo_kw,
):
    logging_utils.configure(logging.INFO)
    if not torch.cuda.is_available():
        LOGGER.error("執行 WildRGB-D 統一評測需要 CUDA GPU。")
        raise SystemExit(1)

    device = torch.device("cuda")
    output_dir.mkdir(parents=True, exist_ok=True)

    z = RemoteSplitZip(PARTS, data_dir)
    nvs = json.loads(z.read("cup/nvs_list.json"))
    types = json.loads(z.read("cup/types.json"))
    hand = set(types.get("hand", []))
    all_val = [s for s in nvs["val"] if s not in hand]

    if scene_names:
        wanted = [s.strip() for s in scene_names.split(",") if s.strip()]
        selected = [s for s in all_val if any(s.endswith(w) or s == w for w in wanted)] or wanted
    else:
        selected = all_val[:scenes]

    LOGGER.info("WildRGB-D 統一整合消融評測場景 (%d): %s", len(selected), selected)

    sharp_net, sharp_predictor = _load_sharp_predictor(sharp_ckpt, device, use_fp16=True)
    yaws = [float(x.strip()) for x in orbit_yaws.split(",") if x.strip()]

    pre = apply_preset(ctx, dict(demo_kw, demo_yaw_range=demo_yaw_range))  # e.g. --preset demo-8gb for the demo column
    demo_yaw_range = pre.pop("demo_yaw_range")
    demo_kw = pop_demo_kwargs(pre)
    layered_cfg, model_cfg = build_configs(demo_kw)
    angles = [float(a) for a in target_angles.split(",") if a.strip()]
    method_order = [m.strip() for m in methods.split(",") if m.strip()]
    if not include_bg_only and "bg_only" in method_order:
        method_order.remove("bg_only")
    unknown = set(method_order) - {"sharp", "fg_only", "bg_only", "unified", "demo"}
    if unknown:
        raise click.BadParameter(f"未知方法: {sorted(unknown)}")

    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    for scene in selected:
        if scene in results:
            LOGGER.info("跳過已完成場景: %s", scene)
            continue

        t0 = time.time()
        sd = load_wildrgbd_scene(z, scene, data_dir / "cup", target_angles=angles)
        if not sd["targets"]:
            LOGGER.warning("%s 無符合角度的目標影格，跳過。", scene)
            continue

        safe_name = scene.replace("/", "_")
        scene_out = output_dir / safe_name
        scene_out.mkdir(parents=True, exist_ok=True)
        k = sd["k"]
        h, w = sd["depth0"].shape
        f0 = float(k[0, 0])

        # Stage 0: Baseline SHARP on frame 0 with exact GT focal length
        base_ply = scene_out / f"{safe_name}_stage0_sharp.ply"
        if base_ply.exists():
            g0_cpu, orig_meta = load_ply(base_ply)
            g0 = g0_cpu.to(device)
        else:
            sharp_net.to(device)
            g0 = predict_image(sharp_predictor, sd["rgb0"], f0, device)
            save_ply(g0.to("cpu"), f0, (h, w), base_ply)
            _, orig_meta = load_ply(base_ply)

        raw_methods = {"sharp": g0}
        pivot = None
        # Unified pipeline (Stage 1 FG -> Stage 2 BG -> Stage 3 Joint gsplat)
        unified_res = None
        if "unified" in method_order or "fg_only" in method_order:
            unified_res = run_unified_pipeline(
                g0=g0,
                meta=orig_meta,
                rgb0=sd["rgb0"],
                output_dir=scene_out / "unified",
                sharp_net=sharp_net,
                sharp_predictor=sharp_predictor,
                stem=safe_name,
                enable_fg=True,
                enable_bg=True,
                object_mask_np=sd["mask0"] if use_gt_mask else None,
                zp_steps=zp_steps,
                zp_seed=zp_seed,
                inpaint_backend=inpaint_backend.lower(),
                inpaint_prompt=inpaint_prompt,
                inpaint_neg_prompt=inpaint_neg_prompt,
                inpaint_steps=inpaint_steps,
                inpaint_guidance=inpaint_guidance,
                gemini_model=gemini_model,
                gemini_api_key=gemini_api_key,
                view_mode=view_mode.lower(),
                orbit_yaws=yaws,
                steps=steps,
                front_dedup_ratio=front_dedup_ratio,
                refine_fg_colors=refine_fg_colors,
                render_orbit_compare=False,
            )
            assert unified_res.g_fg is not None
            raw_methods["fg_only"] = unified_res.g_fg
            raw_methods["unified"] = unified_res.g_final
            pivot = unified_res.pivot

        # SHARP_DEMO layered steps 2-8 (no Stage 1)
        if "demo" in method_order:
            LOGGER.info("========== [Demo] layered steps 2-8 ==========")
            demo_res = run_unified_pipeline(
                g0=g0,
                meta=orig_meta,
                rgb0=sd["rgb0"],
                output_dir=scene_out / "demo",
                sharp_net=sharp_net,
                sharp_predictor=sharp_predictor,
                stem=f"{safe_name}_demo",
                enable_fg=False,
                enable_bg=True,
                object_mask_np=sd["mask0"] if use_gt_mask else None,
                render_orbit_compare=False,
                bg_mode="layered",
                layered_cfg=layered_cfg,
                model_cfg=model_cfg,
                reparse=demo_kw.get("reparse", False),
            )
            raw_methods["demo"] = demo_res.g_final
            pivot = pivot if pivot is not None else demo_res.pivot
        if pivot is None:
            pivot = _estimate_scene_pivot(g0, f0, w, h, object_mask_np=sd["mask0"])

        # Optional Stage-2-only ablation (CVPDL without Stage-1 Zero123++)
        if "bg_only" in method_order:
            LOGGER.info("========== [Ablation] BG-Only (CVPDL without Stage 1 FG) ==========")
            g_bg_only, _ = run_multiview_pipeline(
                orig_gs_gpu=g0,
                orig_meta=orig_meta,
                output_dir=scene_out / "bg_only",
                sharp_ckpt=None,
                inpaint_backend=inpaint_backend.lower(),
                inpaint_prompt=inpaint_prompt,
                inpaint_neg_prompt=inpaint_neg_prompt,
                inpaint_steps=inpaint_steps,
                inpaint_guidance=inpaint_guidance,
                gemini_model=gemini_model,
                gemini_api_key=gemini_api_key,
                view_mode=view_mode.lower(),
                orbit_yaws=yaws,
                object_mask_np=sd["mask0"],
                steps=steps,
                front_dedup_ratio=front_dedup_ratio,
                pivot_override=pivot,
                render_video=False,
                stem=f"{safe_name}_bg_only",
                sharp_net_and_wrapper=(sharp_net, sharp_predictor),
            )
            raw_methods["bg_only"] = g_bg_only

        # Identical GT metric depth scale for all methods
        front0 = object_front_mask(g0, sd["mask0"], f0)
        z_sharp = float(squeeze_gs(g0)[0][front0, 2].median().item())
        gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / max(z_sharp, 1e-4)
        s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)

        scaled_methods = {name: apply_transform(raw_methods[name], s_mat) for name in method_order}
        gsplat_r = gsplat.GSplatRenderer(color_space=orig_meta.color_space) if renderer_kind == "gsplat" else None

        rows, per_target = [], []
        for t in sd["targets"]:
            w2c = torch.from_numpy(t["rel"]).float().to(device)
            row = [t["rgb"]]
            rec = dict(
                target_angle=t["target_angle"],
                angle=round(float(t["angle"]), 2),
                fid=int(t["fid"]),
                object={},
                full_frame={},
            )
            for mname in method_order:
                pred_rgb, covered = render_target_view(
                    scaled_methods[mname], w2c, k, w, h, renderer_kind.lower(), orig_meta.color_space, gsplat_r
                )
                rec["object"][mname] = score_object_mask(pred_rgb, covered, t["rgb"], t["mask"])
                rec["full_frame"][mname] = score_full_frame(pred_rgb, covered, t["rgb"])
                row.append(pred_rgb)
            per_target.append(rec)
            rows.append(np.concatenate(row, axis=0))

        cmp_img = output_dir / f"{safe_name}_ablation_compare.jpg"
        iio.imwrite(cmp_img, np.concatenate(rows, axis=1), quality=90)

        if orbit_video:
            _render_multi_orbit_mp4(
                methods_gpu=raw_methods,
                method_order=method_order,
                meta=orig_meta,
                pivot=pivot,
                output_path=output_dir / f"{safe_name}_ablation_orbit.mp4",
                yaw_range=demo_yaw_range,
                num_frames=120,
                fps=30,
            )

        results[scene] = dict(
            scale=scale,
            methods=method_order,
            renderer=renderer_kind,
            inpaint_backend=inpaint_backend,
            targets=per_target,
            seconds=round(time.time() - t0, 1),
        )
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        LOGGER.info("%s 四方消融完成 (scale=%.3f, %.1fs) -> %s", scene, scale, time.time() - t0, cmp_img)

        del g0, unified_res, raw_methods, scaled_methods
        torch.cuda.empty_cache()

    summarize(results, output_dir, method_order, target_angles=angles)


if __name__ == "__main__":
    main()
