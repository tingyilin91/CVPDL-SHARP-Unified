"""Manual Gemini Web-Chat Upper-Bound Demo & WildRGB-D Evaluator (Zero API Billing Needed).

Workflow (two super easy modes):
  1. Batch mode (default, fastest):
       Step 1 (--stage export):
         Generates SHARP baseline G0 and exports ALL views into <out>/to_gemini/:
           - 01_rgb.png / 01_mask.png / 01_magenta_hole.png / 01_overlay.png
           - GEMINI_PROMPT.txt (copy-paste directly into Gemini Web UI!)
       Step 2 (Human in Gemini Web Chat):
         Upload the exported image(s) to Gemini chat, generate clean inpainted images,
         and drop them into <out>/from_gemini/ named 01.png (or 01.jpg / inpaint_01.png ...).
       Step 3 (--stage fuse):
         Automatically composites non-mask pixels back, runs Recursive SHARP with exact focal
         length, frustum-scoped streaky pruning, 3D dedup, joint multi-view gsplat refinement,
         and (for WildRGB-D scenes) computes full quantitative metrics + comparison grid!

  2. Iterative mode (--iterative --stage run):
       Progressive small-to-large angle repair (-30° -> +30° -> -60° -> +60°).
       Run the same command repeatedly: each time it finds a missing view in <out>/from_gemini/,
       it exports ONLY that next view (with already-repaired holes filled in!) and exits cleanly.
       Drop the Gemini result into <out>/from_gemini/ and re-run until all views are fused!
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click
import cv2
import imageio.v2 as iio
import numpy as np
import torch

from sharp.cli.predict import predict_image
from sharp.utils import gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import apply_transform, load_ply, save_ply

from compare_plys_wildrgbd import _render_multi_orbit_mp4
from cvpdl_utils import (
    build_intrinsics,
    clean_mask,
    composite_inpaint,
    compute_scale_and_fov_alignment,
    concat_gaussians,
    deduplicate_points,
    extract_and_transform_new_gaussians,
    get_streaky_mask_3d,
    overlay_mask_red,
    points_in_mask_frustum,
    postprocess_mask,
    squeeze_gs,
)
from eval_wildrgbd_cvpdl import (
    PARTS,
    load_wildrgbd_scene,
    object_front_mask,
    render_target_view,
    score_full_frame,
    score_object_mask,
    summarize,
)
from fg_side_completion import run_foreground_side_completion
from fuse_sharp_ply import ViewFusionInput, fuse_views
from remote_zip import RemoteSplitZip
from render import render_orbit_video
from run_multiview_pipeline import _estimate_scene_pivot, _load_sharp_predictor, build_repair_views

LOGGER = logging.getLogger(__name__)


GEMINI_PROMPT_TEMPLATE = """====================================================================
Gemini 網頁版修補指引（Upper-Bound Demo）
====================================================================

【推薦作法 A：單圖洋紅遮罩法（最不容易出錯）】
直接上傳：
  - <編號>_magenta_hole.png（例如 01_magenta_hole.png）
貼上以下 Prompt：

Please perform photorealistic image inpainting on this image.
Replace ONLY the bright solid magenta (#FF00FF) regions with realistic, seamless, geometrically consistent content that continues the existing objects, table/floor, and background naturally with matching lighting, shadows, and camera perspective.
Do NOT leave any magenta or black borders. Keep every non-magenta pixel completely unchanged in position, shape, color, and framing. Output a single clean photograph with the exact same aspect ratio and composition.

--------------------------------------------------------------------
【推薦作法 B：雙圖原圖 + 黑白遮罩法（適合複雜遮擋）】
同時上傳：
  1. <編號>_rgb.png
  2. <編號>_mask.png
貼上以下 Prompt：

Image 1 is a 3D-rendered camera view with missing/black disocclusion regions. Image 2 is its binary mask where WHITE marks the ONLY regions to inpaint and BLACK must stay identical.
Fill ONLY the white masked regions of Image 1 with realistic, sharp, photorealistic scene content continuing the foreground object and background seamlessly with matching lighting and perspective. Keep all black (unmasked) regions completely identical. Output a single clean photograph with the exact same aspect ratio.

--------------------------------------------------------------------
【存檔位置與檔名】
將 Gemini 生成的圖片下載並放到資料夾：
  {from_gemini_dir}

檔名只要包含對應編號即可（.png / .jpg / .jpeg 皆可），例如：
  01.png、02.png、03.png、04.png
（或 inpaint_01.jpg、01_orbit_yaw-30.png 等皆會自動辨識）
====================================================================
"""


def _make_magenta_hole_image(rgb_u8: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Paint masked pixels solid bright magenta (#FF00FF) so Gemini Web UI sees exact hole region."""
    out = rgb_u8.copy()
    m = mask_u8 > 127
    out[m] = np.array([255, 0, 255], dtype=np.uint8)
    return out


def _match_color_to_unmasked(
    orig_rgb: np.ndarray,
    inpaint_rgb: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """Gently match Gemini's global color/exposure to orig_rgb using the unmasked region,
    preventing tone seams when compositing Gemini web-chat outputs back."""
    if inpaint_rgb.shape[:2] != orig_rgb.shape[:2]:
        inpaint_rgb = cv2.resize(
            inpaint_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4
        )
    unmasked = mask_u8 <= 127
    if unmasked.sum() < 500:
        return inpaint_rgb

    src = inpaint_rgb.astype(np.float32)
    ref = orig_rgb.astype(np.float32)
    out = src.copy()
    for c in range(3):
        mu_s, sd_s = float(src[unmasked, c].mean()), float(src[unmasked, c].std())
        mu_r, sd_r = float(ref[unmasked, c].mean()), float(ref[unmasked, c].std())
        if sd_s > 1e-3:
            gain = np.clip(sd_r / sd_s, 0.75, 1.35)
            out[..., c] = (src[..., c] - mu_s) * gain + mu_r
    return np.clip(out, 0, 255).astype(np.uint8)


def _find_manual_image(from_dir: Path, order_idx: int, label: str) -> Path | None:
    """Forgiving lookup for user-dropped Gemini images inside from_dir."""
    if not from_dir.exists():
        return None
    exts = (".png", ".jpg", ".jpeg", ".webp")
    prefixes = [
        f"{order_idx:02d}",
        f"{order_idx:03d}",
        f"inpaint_{order_idx:02d}",
        f"inpaint_{order_idx:03d}",
        f"gemini_{order_idx:02d}",
        f"inpaint_{label}",
        f"{label}",
    ]
    # Exact stem match first
    for stem in prefixes:
        for ext in exts:
            cand = from_dir / f"{stem}{ext}"
            if cand.exists():
                return cand
    # Fallback: any file starting with "01_" or "01."
    for p in sorted(from_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            low = p.stem.lower()
            if low == f"{order_idx:02d}" or low.startswith(f"{order_idx:02d}_") or low.startswith(f"inpaint_{order_idx:02d}_"):
                return p
            if label.lower() in low:
                return p
    return None


def _export_view_bundle(to_dir: Path, order_idx: int, label: str, rgb_u8: np.ndarray, mask_clean: np.ndarray) -> None:
    to_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{order_idx:02d}_{label}"
    cv2.imwrite(str(to_dir / f"{prefix}_rgb.png"), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(to_dir / f"{prefix}_mask.png"), mask_clean)
    magenta = _make_magenta_hole_image(rgb_u8, mask_clean)
    cv2.imwrite(str(to_dir / f"{prefix}_magenta_hole.png"), cv2.cvtColor(magenta, cv2.COLOR_RGB2BGR))
    vis = overlay_mask_red(rgb_u8, mask_clean)
    cv2.imwrite(str(to_dir / f"{prefix}_overlay.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


@click.command()
@click.option(
    "--stage",
    type=click.Choice(["export", "fuse", "run"], case_sensitive=False),
    default="run",
    show_default=True,
    help="export: 一次匯出全部待補視角 | fuse: 讀取全部修補圖融合評測 | run: 自動偵測（支援 --iterative 逐視角續跑）",
)
@click.option("--scene-name", type=str, default=None, help="WildRGB-D cup 場景名，例如 scene_019 或 scene_025")
@click.option("--image", type=click.Path(exists=True, path_type=Path), default=None, help="或任意本機圖片（例如 deer/deer.jpg）")
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None, help="SHARP 權重 .pt（未填則自動下載官方權重）")
@click.option("--focal-px", type=float, default=None, help="選配覆寫本機圖片焦距（WildRGB-D 會自動用 GT 焦距）")
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("data/wildrgbd"), show_default=True)
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--view-mode",
    type=click.Choice(["orbit", "anchors"], case_sensitive=False),
    default="orbit",
    show_default=True,
)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--orbit-yaws", type=str, default="-30,30,-60,60", show_default=True)
@click.option("--sort-by-angle/--keep-yaw-order", default=True, show_default=True)
@click.option("--iterative/--batch", default=False, show_default=True, help="batch: 一次匯出全部視角；iterative: 由小到大逐視角續跑（每次匯出剩餘遮罩）")
@click.option("--tau-alpha", type=float, default=0.90, show_default=True)
@click.option("--ratio-thresh", type=float, default=15.0, show_default=True)
@click.option("--min-mask-ratio", type=float, default=0.002, show_default=True)
@click.option("--steps", type=int, default=150, show_default=True, help="最終多視角聯合微調步數")
@click.option("--front-dedup-ratio", type=float, default=0.03, show_default=True, help="貼近原圖正面可見表面去重比例（0.03 = 物體高度 3%，設 0 關閉）")
@click.option("--protect-front-surface/--no-protect-front-surface", default=True, show_default=True, help="丟棄浮在原圖第 0 幀可見表面前方的新點")
@click.option("--protect-front-opacity/--no-protect-front-opacity", default=True, show_default=True, help="微調時鎖定原圖第 0 幀正面點的 Opacity")
@click.option("--enable-fg/--no-fg", default=False, show_default=True, help="先跑 Stage 1 (Zero123++ 前景 360° 補全)，再將剩餘純背景匯出給 Gemini（最強上限展示模式）")
@click.option("--stage1-cache-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="選配：重複使用既有的 stage1_fg 資料夾（含 fg_cache.pt）免重跑 Zero123++")
@click.option("--use-gt-mask/--use-rembg", default=False, show_default=True, help="Stage 1 使用 rembg（預設）或 WildRGB-D GT 遮罩")
@click.option("--refine-fg-colors/--freeze-fg-colors", default=False, show_default=True, help="微調時對 Stage-1 前景做極輕量調色 (lr=0.002)")
@click.option("--match-color/--no-match-color", default=True, show_default=True, help="自動對齊 Gemini 回傳圖與原圖的整體亮度色溫")
@click.option(
    "--renderer",
    "renderer_kind",
    type=click.Choice(["gsplat", "preview"], case_sensitive=False),
    default="gsplat",
    show_default=True,
)
@click.option(
    "--side-completion-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="選配：sharp-side-completion 輸出目錄（WildRGB-D 模式自動納入三方對比）",
)
@click.option("--render-orbit-video/--no-render-orbit-video", "do_orbit_video", default=True, show_default=True, help="view-mode=orbit 時自動輸出 SHARP vs CVPDL 並排環繞 demo 影片 (.mp4)")
@click.option("--demo-yaw-range", type=float, default=None, help="環繞 demo 影片的最大擺角 (±deg)，未填則自動跟隨 --orbit-yaws 最大角度")
def main(
    stage: str,
    scene_name: str | None,
    image: Path | None,
    sharp_ckpt: Path | None,
    focal_px: float | None,
    data_dir: Path,
    output_dir: Path,
    view_mode: str,
    max_disparity: float,
    orbit_yaws: str,
    sort_by_angle: bool,
    iterative: bool,
    tau_alpha: float,
    ratio_thresh: float,
    min_mask_ratio: float,
    steps: int,
    front_dedup_ratio: float,
    protect_front_surface: bool,
    protect_front_opacity: bool,
    enable_fg: bool,
    stage1_cache_dir: Path | None,
    use_gt_mask: bool,
    refine_fg_colors: bool,
    match_color: bool,
    renderer_kind: str,
    side_completion_dir: Path | None,
    do_orbit_video: bool,
    demo_yaw_range: float | None,
):
    logging_utils.configure(logging.INFO)
    if scene_name is None and image is None:
        raise click.UsageError("請提供 --scene-name (例如 scene_019) 或 --image (例如 deer/deer.jpg) 其中之一。")
    if not torch.cuda.is_available():
        LOGGER.error("本腳本需要 CUDA GPU。")
        raise SystemExit(1)

    device = torch.device("cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    to_gemini_dir = output_dir / "to_gemini"
    from_gemini_dir = output_dir / "from_gemini"
    to_gemini_dir.mkdir(parents=True, exist_ok=True)
    from_gemini_dir.mkdir(parents=True, exist_ok=True)
    (to_gemini_dir / "GEMINI_PROMPT.txt").write_text(
        GEMINI_PROMPT_TEMPLATE.format(from_gemini_dir=from_gemini_dir.resolve()),
        encoding="utf-8",
    )

    # 1. Load source scene (WildRGB-D or local image) and cache SHARP baseline G0
    wild_sd = None
    object_mask_np = None
    if scene_name is not None:
        z = RemoteSplitZip(PARTS, data_dir)
        nvs = json.loads(z.read("cup/nvs_list.json"))
        types = json.loads(z.read("cup/types.json"))
        hand = set(types.get("hand", []))
        all_val = [s for s in nvs["val"] if s not in hand]
        matched = [s for s in all_val if s == scene_name or s.endswith(scene_name)]
        full_scene = matched[0] if matched else scene_name
        wild_sd = load_wildrgbd_scene(z, full_scene, data_dir / "cup")
        stem = full_scene.replace("/", "_")
        rgb0 = wild_sd["rgb0"]
        f0 = float(wild_sd["k"][0, 0])
        h0, w0 = wild_sd["depth0"].shape
        object_mask_np = wild_sd["mask0"]
    else:
        assert image is not None
        stem = image.stem
        rgb0, _, f_exif = io.load_rgb(image)
        f0 = float(focal_px) if focal_px is not None else float(f_exif)
        h0, w0 = rgb0.shape[:2]

    sharp_net, sharp_predictor = _load_sharp_predictor(sharp_ckpt, device, use_fp16=True)
    base_ply = output_dir / f"{stem}_sharp_baseline.ply"
    if base_ply.exists():
        orig_gs, orig_meta = load_ply(base_ply)
        orig_gs_gpu = orig_gs.to(device)
        LOGGER.info("已載入快取的原始 SHARP .ply: %s", base_ply)
    else:
        LOGGER.info("推論原始 SHARP 場景 %s (res=%dx%d, f_px=%.1f)...", stem, w0, h0, f0)
        orig_gs_gpu = predict_image(sharp_predictor, rgb0, f0, device)
        save_ply(orig_gs_gpu.to("cpu"), f0, (h0, w0), base_ply)
        _, orig_meta = load_ply(base_ply)

    # Optional Stage 1: Foreground Object 360° Side Completion (Zero123++)
    g0_raw = orig_gs_gpu
    fg_res = None
    base_gs_for_bg = orig_gs_gpu
    base_point_tags = torch.zeros(int(squeeze_gs(orig_gs_gpu)[0].shape[0]), dtype=torch.long, device=device)
    pivot_override = None
    active_obj_mask = object_mask_np

    if enable_fg:
        fg_dir = stage1_cache_dir if stage1_cache_dir is not None else (output_dir / "stage1_fg")
        LOGGER.info("========== [Stage 1] 啟用前景 360° 補全 (cache_dir=%s) ==========", fg_dir)
        fg_res = run_foreground_side_completion(
            g0=orig_gs_gpu,
            rgb0=rgb0,
            f0=f0,
            sharp_net=sharp_net,
            sharp_predictor=sharp_predictor,
            out_dir=fg_dir,
            object_mask_np=object_mask_np if use_gt_mask else None,
            dedup_ratio=front_dedup_ratio,
        )
        base_gs_for_bg = fg_res.g_fg
        base_point_tags = fg_res.point_tags
        pivot_override = fg_res.c0
        active_obj_mask = fg_res.mask0

    yaws = [float(x.strip()) for x in orbit_yaws.split(",") if x.strip()]
    if sort_by_angle:
        yaws = sorted(yaws, key=lambda y: (abs(y), y))

    (ext0, intr0, w0_c, h0_c), specs, camera_model, trajectory = build_repair_views(
        orig_gs_gpu=base_gs_for_bg,
        orig_meta=orig_meta,
        view_mode=view_mode.lower(),
        max_disparity=max_disparity,
        orbit_yaws=yaws,
        orbit_pitch=0.0,
        poses_json=None,
        object_mask_np=active_obj_mask,
        device=device,
        pivot_override=pivot_override,
    )

    renderer = gsplat.GSplatRenderer(color_space=orig_meta.color_space)
    m_o, s_o, _, _, o_o = squeeze_gs(base_gs_for_bg)
    is_tag0 = base_point_tags == 0
    orig_is_streaky = torch.zeros(len(m_o), dtype=torch.bool, device=device)
    if is_tag0.any():
        orig_is_streaky[is_tag0] = get_streaky_mask_3d(s_o[is_tag0], ratio_thresh=ratio_thresh)
    valid_z = m_o[(m_o[:, 2] > 0.1) & (o_o > 0.1), 2]
    dedup_dist = 0.004 * (float(valid_z.median().item()) if len(valid_z) > 0 else 2.0)

    # 2. Walk through views: either export missing views or load Gemini outputs & run Recursive SHARP
    running_gs = base_gs_for_bg
    running_is_orig_streaky = orig_is_streaky.clone()
    accum_new_xyz: torch.Tensor | None = None
    fusion_inputs: list[ViewFusionInput] = []
    missing_views: list[str] = []

    for order_idx, spec in enumerate(specs, start=1):
        has_batch = running_gs.mean_vectors.ndim == 3
        cur_op = squeeze_gs(running_gs)[4].clone()
        cur_op[running_is_orig_streaky] = 0.0
        filtered_gs = running_gs._replace(opacities=cur_op[None] if has_batch else cur_op)

        with torch.no_grad():
            out_orig = renderer(
                running_gs,
                extrinsics=spec.ext_w2c[None],
                intrinsics=spec.intr[None],
                image_width=spec.width,
                image_height=spec.height,
            )
            out_filt = renderer(
                filtered_gs,
                extrinsics=spec.ext_w2c[None],
                intrinsics=spec.intr[None],
                image_width=spec.width,
                image_height=spec.height,
            )

        rgb_u8 = (out_orig.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
        alpha_filt = out_filt.alpha[0].squeeze().detach().cpu().numpy()
        mask_raw = postprocess_mask(alpha_filt < tau_alpha, open_ksize=3, dilate_ksize=11)
        mask_clean = clean_mask(mask_raw, close_ksize=31, min_area=100)
        mask_ratio = float((mask_clean > 127).mean())

        if mask_ratio < min_mask_ratio:
            LOGGER.info("[%02d %s] 剩餘破洞僅 %.2f%%，略過。", order_idx, spec.label, mask_ratio * 100.0)
            continue

        # Always export clean bundle for inspection/upload
        _export_view_bundle(to_gemini_dir, order_idx, spec.label, rgb_u8, mask_clean)

        if stage == "export":
            LOGGER.info("[%02d %s] 已匯出待修補圖 (mask=%.1f%%) -> %s", order_idx, spec.label, mask_ratio * 100.0, to_gemini_dir)
            continue

        # Look for user's Gemini output image
        found = _find_manual_image(from_gemini_dir, order_idx, spec.label)
        if found is None:
            missing_views.append(f"{order_idx:02d}_{spec.label}")
            LOGGER.warning("[%02d %s] 尚未在 %s 找到 Gemini 修補圖（已匯出至 %s）。", order_idx, spec.label, from_gemini_dir, to_gemini_dir)
            if iterative:
                print("\n" + "=" * 72)
                print(f"[Iterative 模式暫停] 請先至 Gemini 網頁版修補第 {order_idx:02d} 張視角 ({spec.label})：")
                print(f"  上傳檔案：{to_gemini_dir / f'{order_idx:02d}_{spec.label}_magenta_hole.png'}")
                print(f"  （或雙圖：{to_gemini_dir / f'{order_idx:02d}_{spec.label}_rgb.png'} + mask）")
                print(f"  Prompt 見：{to_gemini_dir / 'GEMINI_PROMPT.txt'}")
                print(f"  存檔位置：{from_gemini_dir / f'{order_idx:02d}.png'}（或 .jpg）")
                print("存好後直接重新執行同一條指令，程式就會自動融合此視角並匯出下一個視角！")
                print("=" * 72 + "\n")
                return
            continue

        LOGGER.info("[%02d %s] 讀取 Gemini 修補圖: %s", order_idx, spec.label, found)
        raw_gemini = cv2.cvtColor(cv2.imread(str(found)), cv2.COLOR_BGR2RGB)
        if match_color:
            raw_gemini = _match_color_to_unmasked(rgb_u8, raw_gemini, mask_clean)
        inpaint_rgb = composite_inpaint(rgb_u8, raw_gemini, mask_clean, feather_ksize=9)

        comp_dir = output_dir / "checked_views"
        comp_dir.mkdir(parents=True, exist_ok=True)
        vis_comp = np.concatenate([rgb_u8, overlay_mask_red(rgb_u8, mask_clean), inpaint_rgb], axis=1)
        cv2.imwrite(str(comp_dir / f"{order_idx:02d}_{spec.label}_comp.png"), cv2.cvtColor(vis_comp, cv2.COLOR_RGB2BGR))

        # Recursive SHARP with exact camera focal length (cached per view for instant reruns!)
        f_target = float(spec.intr[0, 0].item())
        view_ply_cache = output_dir / "view_ply_cache" / f"{order_idx:02d}_{spec.label}.ply"
        view_ply_cache.parent.mkdir(parents=True, exist_ok=True)
        # Recompute if source manual image is newer than cached ply
        if view_ply_cache.exists() and view_ply_cache.stat().st_mtime >= found.stat().st_mtime:
            new_gs_cpu, _ = load_ply(view_ply_cache)
            new_gs_gpu = new_gs_cpu.to(device)
            LOGGER.info("[%02d %s] 使用快取的 Recursive SHARP .ply", order_idx, spec.label)
        else:
            new_gs_gpu = predict_image(sharp_predictor, inpaint_rgb, f_target, device)
            save_ply(new_gs_gpu.to("cpu"), f_target, (spec.height, spec.width), view_ply_cache)

        fusion_inputs.append(
            ViewFusionInput(
                label=f"{order_idx:02d}_{spec.label}",
                ext_w2c=spec.ext_w2c,
                intr=spec.intr,
                width=spec.width,
                height=spec.height,
                mask_clean=mask_clean,
                inpaint_rgb=inpaint_rgb,
                new_gs=new_gs_gpu.to("cpu"),
                new_f_px=f_target,
                new_wh=(spec.width, spec.height),
            )
        )

        # Update running scene when in iterative mode so the next angle has smaller remaining holes
        if iterative:
            eye_ext = torch.eye(4, device=device, dtype=torch.float32)
            new_intr = build_intrinsics(f_target, spec.width, spec.height, device)
            with torch.no_grad():
                out_new = renderer(
                    new_gs_gpu,
                    extrinsics=eye_ext[None],
                    intrinsics=new_intr[None],
                    image_width=spec.width,
                    image_height=spec.height,
                )
            d_orig = out_orig.depth[0].squeeze().cpu().numpy()
            d_new = out_new.depth[0].squeeze().cpu().numpy()
            sf, rx, ry = compute_scale_and_fov_alignment(
                d_orig, d_new, mask_clean, spec.intr, (spec.width, spec.height), f_target, (spec.width, spec.height)
            )
            m_w, s_k, q_w, c_k, o_k = extract_and_transform_new_gaussians(
                new_gs_gpu, f_target, (spec.width, spec.height), mask_clean, spec.ext_w2c, sf, rx, ry
            )
            if dedup_dist > 0.0 and accum_new_xyz is not None and len(m_w) > 0:
                kd = deduplicate_points(accum_new_xyz, m_w, min_dist=dedup_dist)
                m_w, s_k, q_w, c_k, o_k = m_w[kd], s_k[kd], q_w[kd], c_k[kd], o_k[kd]
            if len(m_w) > 0:
                run_m = squeeze_gs(running_gs)[0]
                run_o = squeeze_gs(running_gs)[4].clone()
                in_f = points_in_mask_frustum(run_m, spec.ext_w2c, spec.intr, mask_clean)
                run_o[running_is_orig_streaky & in_f] = 0.0
                running_gs = running_gs._replace(opacities=run_o[None] if has_batch else run_o)
                running_gs = concat_gaussians(running_gs, m_w, s_k, q_w, c_k, o_k)
                running_is_orig_streaky = torch.cat(
                    [running_is_orig_streaky, torch.zeros(len(m_w), dtype=torch.bool, device=device)], dim=0
                )
                accum_new_xyz = m_w if accum_new_xyz is None else torch.cat([accum_new_xyz, m_w], dim=0)

        del new_gs_gpu
        torch.cuda.empty_cache()

    if stage == "export" or missing_views:
        print("\n" + "=" * 72)
        print(f"已匯出待修補視角至：{to_gemini_dir}")
        print(f"Prompt 範本已存至：{to_gemini_dir / 'GEMINI_PROMPT.txt'}")
        if missing_views:
            print(f"目前尚缺修補圖：{missing_views}")
        print(f"請在 Gemini 網頁版生成後，將圖片依序存為 01.png, 02.png ... 放入：\n  {from_gemini_dir}")
        print("放好後加上 --stage fuse（或直接重跑同一指令）即可完成融合與定量評測！")
        print("=" * 72 + "\n")
        return

    # 3. Free SHARP predictor before joint gsplat optimization
    del sharp_net, sharp_predictor
    torch.cuda.empty_cache()

    t_fuse = time.time()
    final_gs, fuse_summary = fuse_views(
        orig_gs_gpu=base_gs_for_bg,
        orig_meta=orig_meta,
        views=fusion_inputs,
        ext0=ext0,
        intr0=intr0,
        w0=w0_c,
        h0=h0_c,
        steps=steps,
        prune_mode="frustum",
        unfreeze_mask_opacity=True,
        ratio_thresh=ratio_thresh,
        front_dedup_ratio=front_dedup_ratio,
        protect_front_surface=protect_front_surface,
        protect_front_opacity=protect_front_opacity,
        object_mask_np=active_obj_mask,
        base_point_tags=base_point_tags,
        refine_fg_colors=refine_fg_colors,
    )
    LOGGER.info("多視角聯合融合完成 (%.1fs)", time.time() - t_fuse)

    fused_name = f"{stem}_unified_gemini.ply" if enable_fg else f"{stem}_gemini_fused.ply"
    fused_ply = output_dir / fused_name
    save_ply(final_gs.to("cpu"), float(orig_meta.focal_length_px), (orig_meta.resolution_px[1], orig_meta.resolution_px[0]), fused_ply)
    (output_dir / "fusion_summary.json").write_text(json.dumps(fuse_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("已輸出融合 3DGS: %s", fused_ply)

    # 4. Evaluate on WildRGB-D GT poses if --scene-name was used; else render trajectory/orbit video
    if wild_sd is not None:
        k = wild_sd["k"]
        h, w = wild_sd["depth0"].shape
        front0 = object_front_mask(g0_raw, wild_sd["mask0"], f0)
        z_sharp = float(squeeze_gs(g0_raw)[0][front0, 2].median().item())
        gt_d = wild_sd["depth0"][wild_sd["mask0"] & (wild_sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / max(z_sharp, 1e-4)
        s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)

        methods = {"sharp": apply_transform(g0_raw, s_mat)}
        method_order = ["sharp"]
        if fg_res is not None:
            methods["fg_only"] = apply_transform(fg_res.g_fg, s_mat)
            method_order.append("fg_only")
        final_key = "unified_gemini" if enable_fg else "cvpdl_gemini"
        methods[final_key] = apply_transform(final_gs, s_mat)
        method_order.append(final_key)

        if side_completion_dir is not None:
            sc_ply = side_completion_dir / stem / "completed.ply"
            if not sc_ply.exists():
                sc_ply = side_completion_dir / wild_sd["scene"] / "completed.ply"
            if sc_ply.exists():
                sc_gs, _ = load_ply(sc_ply)
                methods["side_completion"] = apply_transform(sc_gs.to(device), s_mat)
                method_order.append("side_completion")

        gsplat_r = gsplat.GSplatRenderer(color_space=orig_meta.color_space) if renderer_kind == "gsplat" else None
        rows, per_target = [], []
        for t in wild_sd["targets"]:
            w2c = torch.from_numpy(t["rel"]).float().to(device)
            row = [t["rgb"]]
            rec = dict(target_angle=t["target_angle"], angle=round(float(t["angle"]), 2), fid=int(t["fid"]), object={}, full_frame={})
            for mname in method_order:
                pred_rgb, covered = render_target_view(methods[mname], w2c, k, w, h, renderer_kind.lower(), orig_meta.color_space, gsplat_r)
                rec["object"][mname] = score_object_mask(pred_rgb, covered, t["rgb"], t["mask"])
                rec["full_frame"][mname] = score_full_frame(pred_rgb, covered, t["rgb"])
                row.append(pred_rgb)
            per_target.append(rec)
            rows.append(np.concatenate(row, axis=0))

        cmp_img = output_dir / f"{stem}_{final_key}_compare.jpg"
        iio.imwrite(cmp_img, np.concatenate(rows, axis=1), quality=90)
        results = {wild_sd["scene"]: dict(scale=scale, methods=method_order, targets=per_target)}
        (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        summarize(results, output_dir, method_order)
        LOGGER.info("WildRGB-D 對照圖已存至: %s", cmp_img)

        if do_orbit_video and view_mode.lower() == "orbit":
            pivot = (
                pivot_override.to(device)
                if pivot_override is not None
                else _estimate_scene_pivot(g0_raw, f0, w, h, object_mask_np=wild_sd["mask0"])
            )
            max_y = demo_yaw_range if demo_yaw_range is not None else max([abs(y) for y in yaws] + [30.0])
            orbit_mp4 = output_dir / f"{stem}_{final_key}_orbit.mp4"
            if fg_res is not None:
                _render_multi_orbit_mp4(
                    methods_gpu={
                        "SHARP": g0_raw,
                        "+FG (Zero123++)": fg_res.g_fg,
                        "+FG+BG (Gemini)": final_gs,
                    },
                    method_order=["SHARP", "+FG (Zero123++)", "+FG+BG (Gemini)"],
                    meta=orig_meta,
                    pivot=pivot,
                    output_path=orbit_mp4,
                    yaw_range=max_y,
                    num_frames=120,
                    fps=30,
                )
            else:
                render_orbit_video(
                    gaussians_left=g0_raw,
                    metadata=orig_meta,
                    output_path=orbit_mp4,
                    yaw_min=-max_y,
                    yaw_max=max_y,
                    pitch_deg=0.0,
                    num_frames=120,
                    fps=30,
                    bounce=True,
                    pivot=pivot,
                    gaussians_right=final_gs,
                    left_label="SHARP Baseline",
                    right_label="CVPDL + Gemini",
                )
    else:
        if do_orbit_video and view_mode.lower() == "orbit":
            pivot = (
                pivot_override.to(device)
                if pivot_override is not None
                else _estimate_scene_pivot(g0_raw, f0, w0, h0, object_mask_np=active_obj_mask)
            )
            max_y = demo_yaw_range if demo_yaw_range is not None else max([abs(y) for y in yaws] + [30.0])
            orbit_mp4 = output_dir / f"{stem}_orbit_compare.mp4"
            if fg_res is not None:
                _render_multi_orbit_mp4(
                    methods_gpu={
                        "SHARP": g0_raw,
                        "+FG (Zero123++)": fg_res.g_fg,
                        "+FG+BG (Gemini)": final_gs,
                    },
                    method_order=["SHARP", "+FG (Zero123++)", "+FG+BG (Gemini)"],
                    meta=orig_meta,
                    pivot=pivot,
                    output_path=orbit_mp4,
                    yaw_range=max_y,
                    num_frames=120,
                    fps=30,
                )
            else:
                render_orbit_video(
                    gaussians_left=g0_raw,
                    metadata=orig_meta,
                    output_path=orbit_mp4,
                    yaw_min=-max_y,
                    yaw_max=max_y,
                    pitch_deg=0.0,
                    num_frames=120,
                    fps=30,
                    bounce=True,
                    pivot=pivot,
                    gaussians_right=final_gs,
                    left_label="SHARP Baseline",
                    right_label="CVPDL + Gemini",
                )
        else:
            video_path = output_dir / f"{stem}_gemini_fused.mp4"
            video_writer = io.VideoWriter(video_path)
            with torch.no_grad():
                for eye_position in trajectory:
                    cam_info = camera_model.compute(eye_position)
                    out = renderer(
                        final_gs,
                        extrinsics=cam_info.extrinsics[None].to(device),
                        intrinsics=cam_info.intrinsics[None].to(device),
                        image_width=cam_info.width,
                        image_height=cam_info.height,
                    )
                    color = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte()
                    video_writer.add_frame(color, out.depth[0])
            video_writer.close()
            LOGGER.info("融合影片已存至: %s", video_path)


if __name__ == "__main__":
    main()
