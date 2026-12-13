"""End-to-End Multi-View CVPDL Recursive SHARP Pipeline.

Supports:
  1. Single image (.jpg/.png) OR pre-built .ply input
  2. Automatic 4-extreme-view trajectory repair (anchors) OR orbit-view repair (for WildRGB-D) OR custom poses JSON
  3. Iterative hole detection (each view only repairs remaining holes!) + pluggable 2D inpainting (lama/sdxl/flux/gemini/manual)
  4. Recursive SHARP in-memory with EXACT target camera focal length (fixes focal mismatch bug!)
  5. Frustum-scoped streaky pruning + 3D overlap deduplication + Joint Multi-View gsplat refinement with frame-0 anchor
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
from sharp.models import PredictorParams, create_predictor
from sharp.utils import camera, gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply, save_ply

from cvpdl_utils import (
    HalfPrecisionSharp,
    build_intrinsics,
    clean_mask,
    compute_scale_and_fov_alignment,
    concat_gaussians,
    deduplicate_points,
    extract_and_transform_new_gaussians,
    get_anchor_indices,
    get_streaky_mask_3d,
    make_orbit_w2c,
    overlay_mask_red,
    points_in_mask_frustum,
    postprocess_mask,
    rebuild_gs,
    squeeze_gs,
)
from fuse_sharp_ply import ViewFusionInput, fuse_views
from inpaint_backends import create_inpainter
from render import render_orbit_video

LOGGER = logging.getLogger(__name__)


@dataclass
class RepairViewSpec:
    idx: int
    label: str
    ext_w2c: torch.Tensor   # (4, 4)
    intr: torch.Tensor      # (4, 4)
    width: int
    height: int


def _load_sharp_predictor(ckpt_path: Path | None, device: torch.device, use_fp16: bool = True):
    """Load official ml-sharp predictor (optionally from local checkpoint or default HF hub)."""
    net = create_predictor(PredictorParams())
    if ckpt_path is not None:
        state = torch.load(ckpt_path, weights_only=True, map_location="cpu")
        net.load_state_dict(state)
    else:
        # Fallback to official ml-sharp default download URL if available
        from sharp.cli.predict import DEFAULT_MODEL_URL

        state = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True, map_location="cpu")
        net.load_state_dict(state)
    net.eval().to(device)
    wrapper = HalfPrecisionSharp(net) if use_fp16 else net
    return net, wrapper


def _estimate_scene_pivot(
    gs_gpu: Gaussians3D,
    f_px: float,
    width: int,
    height: int,
    object_mask_np: np.ndarray | None = None,
) -> torch.Tensor:
    """Estimate a reasonable 3D orbit pivot (object front/center if mask given, else scene median)."""
    means, _, _, _, opacities = squeeze_gs(gs_gpu)
    device = means.device
    valid = (means[:, 2] > 0.1) & (opacities > 0.15)

    if object_mask_np is not None:
        mh, mw = object_mask_np.shape[:2]
        z = means[:, 2].clamp(min=1e-4)
        u = (means[:, 0] * f_px / z + (width - 1) / 2.0).round().long()
        v = (means[:, 1] * f_px / z + (height - 1) / 2.0).round().long()
        if (mh, mw) != (height, width):
            mask_resized = cv2.resize(object_mask_np.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask_resized = object_mask_np > 0
        inb = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        mask_t = torch.from_numpy(mask_resized).to(device)
        in_obj = torch.zeros(len(means), dtype=torch.bool, device=device)
        ids = torch.where(inb)[0]
        if len(ids) > 0:
            in_obj[ids] = mask_t[v[ids], u[ids]]
        if in_obj.sum() > 100:
            pts = means[in_obj]
            # Push slightly behind front median by half-width to approximate object center
            q = torch.quantile(
                pts[torch.randperm(len(pts), device=device)[:100_000]],
                torch.tensor([0.05, 0.5, 0.95], device=device),
                dim=0,
            )
            lo, med, hi = q
            half_w = 0.5 * (hi[0] - lo[0])
            return torch.stack([med[0], 0.5 * (lo[1] + hi[1]), med[2] + 0.8 * half_w])

    pts = means[valid]
    if len(pts) == 0:
        return torch.tensor([0.0, 0.0, 2.0], device=device)
    return pts.median(dim=0).values


def build_repair_views(
    orig_gs_gpu: Gaussians3D,
    orig_meta: SceneMetaData,
    view_mode: str,
    max_disparity: float,
    orbit_yaws: list[float],
    orbit_pitch: float,
    poses_json: Path | None,
    object_mask_np: np.ndarray | None,
    device: torch.device,
    pivot_override: torch.Tensor | None = None,
):
    """Build anchor view (frame 0), repair view list, camera_model, and preview trajectory."""
    (W, H) = orig_meta.resolution_px
    f_px = float(orig_meta.focal_length_px)
    intr_base = build_intrinsics(f_px, W, H, device)

    camera_model = camera.create_camera_model(orig_gs_gpu.to("cpu"), intr_base.to("cpu"), resolution_px=(W, H))
    params = camera.TrajectoryParams(max_disparity=max_disparity)
    trajectory = camera.create_eye_trajectory(orig_gs_gpu.to("cpu"), params, resolution_px=(W, H), f_px=f_px)

    cam0 = camera_model.compute(trajectory[0])
    ext0 = cam0.extrinsics.to(device)
    intr0 = cam0.intrinsics.to(device)
    w0, h0 = int(cam0.width), int(cam0.height)

    specs: list[RepairViewSpec] = []
    if view_mode == "anchors":
        anchor_indices = get_anchor_indices(trajectory)
        for idx in anchor_indices:
            c = camera_model.compute(trajectory[idx])
            specs.append(
                RepairViewSpec(
                    idx=int(idx),
                    label=f"anchor_{idx:03d}",
                    ext_w2c=c.extrinsics.to(device),
                    intr=c.intrinsics.to(device),
                    width=int(c.width),
                    height=int(c.height),
                )
            )
    elif view_mode == "orbit":
        pivot = (
            pivot_override.to(device).float()
            if pivot_override is not None
            else _estimate_scene_pivot(orig_gs_gpu, f_px, W, H, object_mask_np=object_mask_np)
        )
        LOGGER.info("Orbit 模式修補順序 pivot = %s, yaws = %s, pitch = %.1f", pivot.cpu().numpy().round(3).tolist(), orbit_yaws, orbit_pitch)
        for i, yaw in enumerate(orbit_yaws, start=1):
            ext = make_orbit_w2c(pivot, yaw_deg=yaw, pitch_deg=orbit_pitch, device=device)
            specs.append(
                RepairViewSpec(
                    idx=i,
                    label=f"orbit_{i:02d}_yaw{yaw:+.0f}",
                    ext_w2c=ext,
                    intr=intr_base,
                    width=W,
                    height=H,
                )
            )
    elif view_mode == "poses":
        if poses_json is None or not poses_json.exists():
            raise ValueError("view_mode='poses' 必須提供有效的 --poses-json")
        data = json.loads(poses_json.read_text(encoding="utf-8"))
        if "anchor_view" in data:
            av = data["anchor_view"]
            ext0 = torch.tensor(av["extrinsics"], dtype=torch.float32, device=device)
            intr0 = torch.tensor(av["intrinsics"], dtype=torch.float32, device=device)
            w0, h0 = int(av["width"]), int(av["height"])
        for i, v in enumerate(data["views"], start=1):
            specs.append(
                RepairViewSpec(
                    idx=int(v.get("idx", i)),
                    label=str(v.get("label", f"pose_{i:03d}")),
                    ext_w2c=torch.tensor(v["extrinsics"], dtype=torch.float32, device=device),
                    intr=torch.tensor(v["intrinsics"], dtype=torch.float32, device=device),
                    width=int(v.get("width", W)),
                    height=int(v.get("height", H)),
                )
            )
    else:
        raise ValueError(f"不支援的 view_mode: {view_mode}")

    return (ext0, intr0, w0, h0), specs, camera_model, trajectory


def run_multiview_pipeline(
    orig_gs_gpu: Gaussians3D,
    orig_meta: SceneMetaData,
    output_dir: Path,
    sharp_ckpt: Path | None = None,
    inpaint_backend: str = "lama",
    manual_inpaint_dir: Path | None = None,
    inpaint_prompt: str | None = None,
    inpaint_neg_prompt: str | None = None,
    inpaint_steps: int | None = None,
    inpaint_guidance: float | None = None,
    gemini_model: str = "gemini-2.5-flash-image",
    gemini_api_key: str | None = None,
    view_mode: str = "anchors",
    max_disparity: float = 0.25,
    orbit_yaws: list[float] | None = None,
    orbit_pitch: float = 0.0,
    sort_by_angle: bool = True,
    poses_json: Path | None = None,
    object_mask_np: np.ndarray | None = None,
    tau_alpha: float = 0.90,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
    min_mask_ratio: float = 0.002,
    iterative: bool = True,
    steps: int = 200,
    prune_mode: str = "frustum",
    unfreeze_mask_opacity: bool = True,
    dedup_ratio: float = 0.004,
    front_dedup_ratio: float = 0.03,
    protect_front_surface: bool = True,
    protect_front_opacity: bool = True,
    base_point_tags: torch.Tensor | None = None,
    pivot_override: torch.Tensor | None = None,
    refine_fg_colors: bool = False,
    use_fp16: bool = True,
    render_video: bool = True,
    stem: str = "scene",
    sharp_net_and_wrapper: tuple | None = None,
) -> tuple[Gaussians3D, dict]:
    """Run full iterative multi-view hole detection, 2D inpainting, Recursive SHARP, and joint refinement."""
    device = orig_gs_gpu.mean_vectors.device
    output_dir.mkdir(parents=True, exist_ok=True)
    views_dir = output_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    t_all = time.time()

    yaws_ordered = list(orbit_yaws or [-30.0, 30.0, -60.0, 60.0])
    if sort_by_angle:
        yaws_ordered = sorted(yaws_ordered, key=lambda y: (abs(y), y))

    (ext0, intr0, w0, h0), specs, camera_model, trajectory = build_repair_views(
        orig_gs_gpu=orig_gs_gpu,
        orig_meta=orig_meta,
        view_mode=view_mode,
        max_disparity=max_disparity,
        orbit_yaws=yaws_ordered,
        orbit_pitch=orbit_pitch,
        poses_json=poses_json,
        object_mask_np=object_mask_np,
        device=device,
        pivot_override=pivot_override,
    )

    renderer = gsplat.GSplatRenderer(color_space=orig_meta.color_space)

    # Load SHARP once (or reuse caller's instance)
    own_sharp = sharp_net_and_wrapper is None
    if own_sharp:
        t0 = time.time()
        sharp_net, sharp_predictor = _load_sharp_predictor(sharp_ckpt, device, use_fp16=use_fp16)
        timings["load_sharp"] = time.time() - t0
    else:
        sharp_net, sharp_predictor = sharp_net_and_wrapper

    # Keep SHARP on CPU while loading/running heavy 2D inpainters to save VRAM
    if inpaint_backend in ("sdxl", "flux"):
        sharp_net.to("cpu")
        torch.cuda.empty_cache()

    t0 = time.time()
    inpainter = create_inpainter(
        backend=inpaint_backend,
        manual_dir=manual_inpaint_dir,
        export_missing_dir=views_dir / "to_inpaint",
        prompt=inpaint_prompt,
        neg_prompt=inpaint_neg_prompt,
        inpaint_steps=inpaint_steps,
        guidance=inpaint_guidance,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
    )
    timings["load_inpainter"] = time.time() - t0

    # Pre-identify streaky Gaussians in ORIGINAL G0 (tag==0) ONLY; never mark Stage-1 FG (tag==1) streaky!
    m_orig_full, s_orig_full, _, _, o_orig_full = squeeze_gs(orig_gs_gpu)
    n_orig_total = len(m_orig_full)
    if base_point_tags is None:
        is_tag0 = torch.ones(n_orig_total, dtype=torch.bool, device=device)
    else:
        is_tag0 = base_point_tags.to(device).long() == 0
    orig_is_streaky = torch.zeros(n_orig_total, dtype=torch.bool, device=device)
    if is_tag0.any():
        orig_is_streaky[is_tag0] = get_streaky_mask_3d(
            s_orig_full[is_tag0], ratio_thresh=ratio_thresh, max_scale_percentile=max_scale_percentile
        )
    valid_orig_z = m_orig_full[(m_orig_full[:, 2] > 0.1) & (o_orig_full > 0.1), 2]
    scene_med_depth = float(valid_orig_z.median().item()) if len(valid_orig_z) > 0 else 2.0
    dedup_dist = max(0.0, float(dedup_ratio) * scene_med_depth)

    # Running scene used for iterative remaining-hole detection
    # Track which points in running_gs are original G0 (for streaky masking only on G0)
    running_gs = orig_gs_gpu
    running_is_orig_streaky = orig_is_streaky.clone()
    accum_new_xyz: torch.Tensor | None = None

    fusion_inputs: list[ViewFusionInput] = []
    t_inpaint_total = 0.0
    t_sharp_total = 0.0

    for spec in specs:
        LOGGER.info("=== 處理視角 [%s] (idx=%d) ===", spec.label, spec.idx)

        # Build temporary filtered scene: zero-out streaky points ONLY among original G0 points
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

        rgb_u8 = (
            (out_orig.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )
        alpha_filt = out_filt.alpha[0].squeeze().detach().cpu().numpy()
        mask_raw = postprocess_mask(alpha_filt < tau_alpha, open_ksize=3, dilate_ksize=11)
        mask_clean = clean_mask(mask_raw, close_ksize=31, min_area=100)
        mask_ratio = float((mask_clean > 127).mean())

        LOGGER.info("[%s] 偵測到剩餘破洞/拉絲遮罩比例: %.2f%%", spec.label, mask_ratio * 100.0)
        if mask_ratio < min_mask_ratio:
            LOGGER.info("[%s] 破洞面積低於門檻 (%.2f%% < %.2f%%)，跳過此視角。", spec.label, mask_ratio * 100.0, min_mask_ratio * 100.0)
            continue

        # Save pre-inpaint diagnostics
        cv2.imwrite(str(views_dir / f"rgb_{spec.label}.png"), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(views_dir / f"mask_{spec.label}.png"), mask_clean)

        # 2D Inpainting
        ti = time.time()
        inpaint_rgb = inpainter.inpaint(rgb_u8, mask_clean, spec.label)
        t_inpaint_total += time.time() - ti

        cv2.imwrite(str(views_dir / f"inpaint_{spec.label}.png"), cv2.cvtColor(inpaint_rgb, cv2.COLOR_RGB2BGR))
        vis_mask = overlay_mask_red(rgb_u8, mask_clean)
        comp = np.concatenate([rgb_u8, vis_mask, inpaint_rgb], axis=1)
        cv2.imwrite(str(views_dir / f"comp_{spec.label}.png"), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))

        # Recursive SHARP directly in memory with EXACT target camera focal length!
        ts = time.time()
        if next(sharp_net.parameters()).device.type != device.type:
            sharp_net.to(device)
        f_target = float(spec.intr[0, 0].item())
        new_gs_gpu = predict_image(sharp_predictor, inpaint_rgb, f_target, device)
        t_sharp_total += time.time() - ts

        if inpaint_backend in ("sdxl", "flux"):
            sharp_net.to("cpu")
            torch.cuda.empty_cache()

        fusion_inputs.append(
            ViewFusionInput(
                label=spec.label,
                ext_w2c=spec.ext_w2c,
                intr=spec.intr,
                width=spec.width,
                height=spec.height,
                mask_clean=mask_clean,
                inpaint_rgb=inpaint_rgb,
                new_gs=new_gs_gpu.to("cpu"),  # park on CPU until joint refinement to save VRAM
                new_f_px=f_target,
                new_wh=(spec.width, spec.height),
            )
        )

        # In iterative mode, immediately update `running_gs` so subsequent views see already-filled holes
        if iterative:
            eye_ext = torch.eye(4, device=device, dtype=torch.float32)
            new_intr = build_intrinsics(f_target, spec.width, spec.height, device)
            with torch.no_grad():
                out_new_t = renderer(
                    new_gs_gpu,
                    extrinsics=eye_ext[None],
                    intrinsics=new_intr[None],
                    image_width=spec.width,
                    image_height=spec.height,
                )
            d_orig = out_orig.depth[0].squeeze().cpu().numpy()
            d_new = out_new_t.depth[0].squeeze().cpu().numpy()
            scale_factor, fov_rx, fov_ry = compute_scale_and_fov_alignment(
                d_orig=d_orig,
                d_new=d_new,
                mask_clean=mask_clean,
                orig_intr=spec.intr,
                orig_wh=(spec.width, spec.height),
                new_f_px=f_target,
                new_wh=(spec.width, spec.height),
            )
            m_w, s_k, q_w, c_k, o_k = extract_and_transform_new_gaussians(
                new_gs_gpu=new_gs_gpu,
                new_f_px=f_target,
                new_wh=(spec.width, spec.height),
                mask_clean=mask_clean,
                ext_w2c=spec.ext_w2c,
                scale_factor=scale_factor,
                fov_ratio_x=fov_rx,
                fov_ratio_y=fov_ry,
            )
            if dedup_dist > 0.0 and accum_new_xyz is not None and len(m_w) > 0:
                keep_d = deduplicate_points(accum_new_xyz, m_w, min_dist=dedup_dist)
                m_w, s_k, q_w, c_k, o_k = m_w[keep_d], s_k[keep_d], q_w[keep_d], c_k[keep_d], o_k[keep_d]

            if len(m_w) > 0:
                # Zero-out original streaky points inside this view's frustum in running_gs
                if prune_mode == "frustum":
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

    timings["inpaint_total"] = t_inpaint_total
    timings["recursive_sharp_total"] = t_sharp_total

    # Free inpainter & SHARP before joint gsplat optimization to maximize VRAM headroom
    inpainter.unload()
    if own_sharp:
        del sharp_net, sharp_predictor
        torch.cuda.empty_cache()
    else:
        sharp_net.to("cpu")
        torch.cuda.empty_cache()

    # Final Joint Multi-View Fusion + Anchor-Protected gsplat Refinement
    t_fuse = time.time()
    final_gs, fuse_summary = fuse_views(
        orig_gs_gpu=orig_gs_gpu,
        orig_meta=orig_meta,
        views=fusion_inputs,
        ext0=ext0,
        intr0=intr0,
        w0=w0,
        h0=h0,
        steps=steps,
        prune_mode=prune_mode,
        unfreeze_mask_opacity=unfreeze_mask_opacity,
        ratio_thresh=ratio_thresh,
        max_scale_percentile=max_scale_percentile,
        dedup_ratio=dedup_ratio,
        front_dedup_ratio=front_dedup_ratio,
        protect_front_surface=protect_front_surface,
        protect_front_opacity=protect_front_opacity,
        object_mask_np=object_mask_np,
        base_point_tags=base_point_tags,
        refine_fg_colors=refine_fg_colors,
    )
    timings["joint_fusion_refine"] = time.time() - t_fuse

    # Save fused .ply
    (W, H) = orig_meta.resolution_px
    f_px = float(orig_meta.focal_length_px)
    fused_ply_path = output_dir / f"{stem}_multiview_fused.ply"
    save_ply(final_gs.to("cpu"), f_px, (H, W), fused_ply_path)
    LOGGER.info("已輸出多視角融合 3DGS: %s", fused_ply_path)

    # Render video (orbit side-by-side in orbit mode; ml-sharp trajectory in anchors/poses mode)
    if render_video:
        t_vid = time.time()
        if view_mode == "orbit":
            pivot = (
                pivot_override.to(device).float()
                if pivot_override is not None
                else _estimate_scene_pivot(orig_gs_gpu, f_px, W, H, object_mask_np=object_mask_np)
            )
            max_y = max([abs(y) for y in yaws_ordered] + [30.0])
            video_path = output_dir / f"{stem}_orbit_compare.mp4"
            render_orbit_video(
                gaussians_left=orig_gs_gpu,
                metadata=orig_meta,
                output_path=video_path,
                yaw_min=-max_y,
                yaw_max=max_y,
                pitch_deg=orbit_pitch,
                num_frames=120,
                fps=30,
                bounce=True,
                pivot=pivot,
                gaussians_right=final_gs,
                left_label="SHARP Baseline",
                right_label=f"CVPDL ({inpaint_backend})",
            )
        else:
            video_path = output_dir / f"{stem}_multiview_fused.mp4"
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
                    color = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).to(dtype=torch.uint8)
                    video_writer.add_frame(color, out.depth[0])
            video_writer.close()
        timings["render_video"] = time.time() - t_vid
        LOGGER.info("已輸出融合渲染影片: %s", video_path)

    timings["total"] = time.time() - t_all
    report = {
        "stem": stem,
        "view_mode": view_mode,
        "inpaint_backend": inpaint_backend,
        "iterative": iterative,
        "prune_mode": prune_mode,
        "steps": steps,
        "fused_ply": str(fused_ply_path),
        "fusion_summary": fuse_summary,
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
    }
    (output_dir / "pipeline_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return final_gs, report


@click.command()
@click.option("--image", type=click.Path(exists=True, path_type=Path), default=None, help="輸入單張原始圖片（自動先跑 SHARP）")
@click.option("--orig-ply", type=click.Path(exists=True, path_type=Path), default=None, help="或直接提供原始 SHARP .ply")
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None, help="SHARP 模型權重 .pt（未提供則使用官方預設下載）")
@click.option("--focal-px", type=float, default=None, help="覆寫輸入圖焦距（像素），若未設則依 EXIF 估計")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--inpaint-backend",
    type=click.Choice(["lama", "sdxl", "flux", "gemini", "manual"], case_sensitive=False),
    default="lama",
    show_default=True,
)
@click.option("--manual-inpaint-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="backend=manual 時的修補圖資料夾")
@click.option("--inpaint-prompt", type=str, default=None, help="選配自訂 Inpainting prompt (sdxl/flux/gemini)")
@click.option("--inpaint-neg-prompt", type=str, default=None, help="選配負向 prompt (sdxl)")
@click.option("--inpaint-steps", type=int, default=None, help="選配 Diffusion 去噪步數 (sdxl/flux)")
@click.option("--inpaint-guidance", type=float, default=None, help="選配 Diffusion guidance scale (sdxl/flux)")
@click.option("--gemini-model", type=str, default="gemini-2.5-flash-image", show_default=True)
@click.option("--gemini-api-key", type=str, default=None, help="Gemini API key（未填則讀 GEMINI_API_KEY 環境變數）")
@click.option(
    "--view-mode",
    type=click.Choice(["anchors", "orbit", "poses"], case_sensitive=False),
    default="anchors",
    show_default=True,
    help="anchors: 自動 4 極端視角 | orbit: 環繞角度 | poses: 自訂 cameras.json",
)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--orbit-yaws", type=str, default="-30,30,-60,60", show_default=True, help="view-mode=orbit 時的水平角度清單")
@click.option("--orbit-pitch", type=float, default=0.0, show_default=True)
@click.option("--sort-by-angle/--keep-yaw-order", default=True, show_default=True, help="orbit 模式是否自動依 |yaw| 由小角度到大角度修補")
@click.option("--poses-json", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--tau-alpha", type=float, default=0.90, show_default=True)
@click.option("--ratio-thresh", type=float, default=15.0, show_default=True)
@click.option("--min-mask-ratio", type=float, default=0.002, show_default=True, help="破洞比例小於此門檻則跳過該視角")
@click.option("--iterative/--batch", default=True, show_default=True, help="是否啟用迭代式剩餘遮罩偵測（推薦）")
@click.option("--steps", type=int, default=200, show_default=True, help="最終多視角聯合微調步數")
@click.option(
    "--prune-mode",
    type=click.Choice(["frustum", "global", "none"], case_sensitive=False),
    default="frustum",
    show_default=True,
)
@click.option("--unfreeze-mask-opacity/--no-unfreeze-mask-opacity", default=True, show_default=True)
@click.option("--dedup-ratio", type=float, default=0.004, show_default=True)
@click.option("--front-dedup-ratio", type=float, default=0.03, show_default=True, help="貼近原圖正面可見表面去重比例（0.03 = 物體高度 3%，設 0 關閉）")
@click.option("--protect-front-surface/--no-protect-front-surface", default=True, show_default=True, help="丟棄浮在原圖第 0 幀可見表面前方的新點")
@click.option("--protect-front-opacity/--no-protect-front-opacity", default=True, show_default=True, help="鎖定原圖第 0 幀正面點的 Opacity")
@click.option("--fp16/--fp32", "use_fp16", default=True, show_default=True, help="SHARP 推論使用 fp16 省 VRAM")
@click.option("--render-video/--no-render-video", default=True, show_default=True)
def main(
    image: Path | None,
    orig_ply: Path | None,
    sharp_ckpt: Path | None,
    focal_px: float | None,
    output_dir: Path,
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
    poses_json: Path | None,
    tau_alpha: float,
    ratio_thresh: float,
    min_mask_ratio: float,
    iterative: bool,
    steps: int,
    prune_mode: str,
    unfreeze_mask_opacity: bool,
    dedup_ratio: float,
    front_dedup_ratio: float,
    protect_front_surface: bool,
    protect_front_opacity: bool,
    use_fp16: bool,
    render_video: bool,
):
    logging_utils.configure(logging.INFO)
    if not torch.cuda.is_available():
        LOGGER.error("本管線需要 CUDA GPU 執行 gsplat 與 SHARP。")
        raise SystemExit(1)

    if image is None and orig_ply is None:
        raise click.UsageError("請提供 --image 或 --orig-ply 其中之一。")

    device = torch.device("cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    sharp_pair = None

    if orig_ply is not None:
        orig_gs, orig_meta = load_ply(orig_ply)
        orig_gs_gpu = orig_gs.to(device)
        stem = orig_ply.stem
    else:
        assert image is not None
        stem = image.stem
        img_rgb, _, f_exif = io.load_rgb(image)
        f0 = float(focal_px) if focal_px is not None else float(f_exif)
        h0, w0 = img_rgb.shape[:2]
        sharp_pair = _load_sharp_predictor(sharp_ckpt, device, use_fp16=use_fp16)
        LOGGER.info("以 SHARP 推論原始場景: %s (res=%dx%d, f_px=%.1f)", image.name, w0, h0, f0)
        orig_gs_gpu = predict_image(sharp_pair[1], img_rgb, f0, device)
        base_ply = output_dir / f"{stem}_sharp_baseline.ply"
        save_ply(orig_gs_gpu.to("cpu"), f0, (h0, w0), base_ply)
        _, orig_meta = load_ply(base_ply)

    yaws = [float(x.strip()) for x in orbit_yaws.split(",") if x.strip()]
    _, report = run_multiview_pipeline(
        orig_gs_gpu=orig_gs_gpu,
        orig_meta=orig_meta,
        output_dir=output_dir,
        sharp_ckpt=sharp_ckpt,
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
        poses_json=poses_json,
        tau_alpha=tau_alpha,
        ratio_thresh=ratio_thresh,
        min_mask_ratio=min_mask_ratio,
        iterative=iterative,
        steps=steps,
        prune_mode=prune_mode.lower(),
        unfreeze_mask_opacity=unfreeze_mask_opacity,
        dedup_ratio=dedup_ratio,
        front_dedup_ratio=front_dedup_ratio,
        protect_front_surface=protect_front_surface,
        protect_front_opacity=protect_front_opacity,
        use_fp16=use_fp16,
        render_video=render_video,
        stem=stem,
        sharp_net_and_wrapper=sharp_pair,
    )
    LOGGER.info("管線執行完畢！摘要: %s", json.dumps(report["timings_sec"], ensure_ascii=False))


if __name__ == "__main__":
    main()
