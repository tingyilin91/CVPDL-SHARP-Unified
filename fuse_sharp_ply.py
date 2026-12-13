"""Recursive SHARP Fusion (Single-View & Multi-View):
Scale + FOV align, frustum-scoped streaky pruning, 3D overlap deduplication,
and joint multi-view gsplat refinement with frame-0 anchor protection.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import click
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sharp.utils import camera, gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply, save_ply

from cvpdl_utils import (
    build_front_surface_reference,
    build_intrinsics,
    clean_mask,
    compute_scale_and_fov_alignment,
    concat_gaussians,
    deduplicate_points,
    extract_and_transform_new_gaussians,
    filter_candidates_against_front_surface,
    get_streaky_mask_3d,
    points_in_mask_frustum,
    rebuild_gs,
    squeeze_gs,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class ViewFusionInput:
    """One view to fuse into the base scene."""

    label: str
    ext_w2c: torch.Tensor       # (4, 4) float32 on device
    intr: torch.Tensor          # (4, 4) float32 on device
    width: int
    height: int
    mask_clean: np.ndarray      # (H, W) uint8 binary mask (>127 is hole/repair region)
    inpaint_rgb: np.ndarray     # (H, W, 3) uint8 sRGB
    new_gs: Gaussians3D         # predicted SHARP Gaussians for inpaint_rgb
    new_f_px: float
    new_wh: tuple[int, int]


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0)).item())
    return 10.0 * float(np.log10(1.0 / max(mse, 1e-10)))


def fuse_views(
    orig_gs_gpu: Gaussians3D,
    orig_meta: SceneMetaData,
    views: list[ViewFusionInput],
    ext0: torch.Tensor,
    intr0: torch.Tensor,
    w0: int,
    h0: int,
    steps: int = 150,
    prune_mode: str = "frustum",
    unfreeze_mask_opacity: bool = True,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
    dedup_ratio: float = 0.004,
    front_dedup_ratio: float = 0.03,
    protect_front_surface: bool = True,
    protect_front_opacity: bool = True,
    object_mask_np: np.ndarray | None = None,
    base_point_tags: torch.Tensor | None = None,
    fg_protect_ratio: float = 0.02,
    refine_fg_colors: bool = False,
    anchor_weight: float = 2.0,
    anchor_rgb_override: torch.Tensor | None = None,
) -> tuple[Gaussians3D, dict]:
    """Fuse one or more Recursive-SHARP views into `orig_gs_gpu` and run joint seam refinement.

    Fixes implemented over v2:
      1. `anchor_rgb` is rendered from UNMODIFIED `orig_gs_gpu` BEFORE any streaky pruning.
      2. `prune_mode='frustum'` only prunes original streaky Gaussians projecting inside repaired
         view masks, avoiding black holes in unrepaired viewpoints.
      3. Focal-length FOV correction aligns X/Y alongside depth `scale_factor`.
      4. Multi-view fusion deduplicates overlapping newly-added points via 3D proximity check
         and jointly optimizes all added views + frame-0 anchor.
    """
    device = ext0.device
    renderer = gsplat.GSplatRenderer(color_space=orig_meta.color_space)

    # 1. Cache pristine frame-0 anchor BEFORE any pruning or modification (Fixes Bug #2)
    with torch.no_grad():
        if anchor_rgb_override is not None:
            anchor_rgb = anchor_rgb_override.to(device).detach()
        else:
            anchor_rgb = renderer(
                orig_gs_gpu,
                extrinsics=ext0[None] if ext0.ndim == 2 else ext0,
                intrinsics=intr0[None] if intr0.ndim == 2 else intr0,
                image_width=w0,
                image_height=h0,
            ).color[0].detach()

    if not views:
        LOGGER.warning("沒有任何待融合視角，直接回傳原始 3DGS。")
        return orig_gs_gpu, {"views_fused": 0, "added_gaussians": 0}

    # 1b. Build Frame-0 visible front-surface reference BEFORE pruning (protects 0°–15° fidelity)
    front_ref = build_front_surface_reference(
        orig_gs_gpu=orig_gs_gpu,
        ext0=ext0,
        intr0=intr0,
        w0=w0,
        h0=h0,
        ratio_thresh=ratio_thresh,
        max_scale_percentile=max_scale_percentile,
        object_mask_np=object_mask_np,
    )
    LOGGER.info(
        "[FrontRef] 正面可見基準點: %d | ref_scale=%.4f m | front_dedup=%.4f m (ratio=%.3f)",
        len(front_ref.front_xyz),
        front_ref.ref_scale,
        front_dedup_ratio * front_ref.ref_scale,
        front_dedup_ratio,
    )

    # 2. Frustum-scoped (or global / none) streaky pruning on ORIGINAL G0 (tag==0) only
    m_o, s_o, q_o, c_o, o_o = squeeze_gs(orig_gs_gpu)
    n_orig_before = len(m_o)
    pruned_count = 0
    is_front0_kept = front_ref.is_front0_orig.clone()
    if base_point_tags is None:
        kept_tags = torch.zeros(n_orig_before, dtype=torch.long, device=device)
    else:
        kept_tags = base_point_tags.to(device).long().clone()

    if prune_mode != "none":
        is_tag0 = kept_tags == 0
        is_streaky = torch.zeros(n_orig_before, dtype=torch.bool, device=device)
        if is_tag0.any():
            is_streaky[is_tag0] = get_streaky_mask_3d(
                s_o[is_tag0], ratio_thresh=ratio_thresh, max_scale_percentile=max_scale_percentile
            )
        if prune_mode == "global":
            to_prune = is_streaky & is_tag0
        elif prune_mode == "frustum":
            in_any_mask = torch.zeros(len(m_o), dtype=torch.bool, device=device)
            for v in views:
                in_any_mask |= points_in_mask_frustum(m_o, v.ext_w2c, v.intr, v.mask_clean)
            to_prune = is_streaky & is_tag0 & in_any_mask
        else:
            raise ValueError(f"不支援的 prune_mode: {prune_mode}")

        pruned_count = int(to_prune.sum().item())
        keep_orig = ~to_prune
        is_front0_kept = is_front0_kept[keep_orig]
        kept_tags = kept_tags[keep_orig]
        orig_gs_gpu = rebuild_gs(
            orig_gs_gpu,
            m_o[keep_orig],
            s_o[keep_orig],
            q_o[keep_orig],
            c_o[keep_orig],
            o_o[keep_orig],
        )
        LOGGER.info(
            "[Prune:%s] 剔除原始拉絲點 (僅 tag==0): %d / %d (%.2f%%)",
            prune_mode,
            pruned_count,
            n_orig_before,
            100.0 * pruned_count / max(n_orig_before, 1),
        )

    m_o, s_o, q_o, c_o, o_o = squeeze_gs(orig_gs_gpu)
    fg_xyz_protect = m_o[kept_tags == 1] if (kept_tags == 1).any() else None
    fg_protect_dist = max(0.0, float(fg_protect_ratio) * front_ref.ref_scale)
    if fg_xyz_protect is not None:
        LOGGER.info(
            "[TagProtect] 保護 Stage-1 前景補全點: %d 個 (去重保護半徑=%.4f m)",
            len(fg_xyz_protect),
            fg_protect_dist,
        )
    valid_orig_z = m_o[(m_o[:, 2] > 0.1) & (o_o > 0.1), 2]
    scene_med_depth = float(valid_orig_z.median().item()) if len(valid_orig_z) > 0 else 2.0
    dedup_dist = max(0.0, float(dedup_ratio) * scene_med_depth)

    # 3. Align, crop, transform, and deduplicate new Gaussians across all views (Fixes Bug #3 & #4)
    eye_ext = torch.eye(4, device=device, dtype=torch.float32)
    all_m_new, all_s_new, all_q_new, all_c_new, all_o_new = [], [], [], [], []
    accum_new_xyz: torch.Tensor | None = None
    view_stats = []
    target_tensors = []

    for v in views:
        new_gs_gpu = v.new_gs.to(device)
        nW, nH = v.new_wh
        new_intr = build_intrinsics(v.new_f_px, nW, nH, device)

        with torch.no_grad():
            out_orig_t = renderer(
                orig_gs_gpu,
                extrinsics=v.ext_w2c[None],
                intrinsics=v.intr[None],
                image_width=v.width,
                image_height=v.height,
            )
            out_new_t = renderer(
                new_gs_gpu,
                extrinsics=eye_ext[None],
                intrinsics=new_intr[None],
                image_width=nW,
                image_height=nH,
            )

        d_orig = out_orig_t.depth[0].squeeze().cpu().numpy()
        d_new = out_new_t.depth[0].squeeze().cpu().numpy()

        scale_factor, fov_rx, fov_ry = compute_scale_and_fov_alignment(
            d_orig=d_orig,
            d_new=d_new,
            mask_clean=v.mask_clean,
            orig_intr=v.intr,
            orig_wh=(v.width, v.height),
            new_f_px=v.new_f_px,
            new_wh=v.new_wh,
        )
        if abs(fov_rx - 1.0) > 0.02 or abs(fov_ry - 1.0) > 0.02:
            LOGGER.info(
                "[%s] 偵測到焦距差異 -> scale=%.4f, fov_ratio=(%.4f, %.4f) (已進行 X/Y 視角校正)",
                v.label,
                scale_factor,
                fov_rx,
                fov_ry,
            )
        else:
            LOGGER.info("[%s] 深度對齊 scale_factor = %.4f (焦距一致)", v.label, scale_factor)

        m_w, s_k, q_w, c_k, o_k = extract_and_transform_new_gaussians(
            new_gs_gpu=new_gs_gpu,
            new_f_px=v.new_f_px,
            new_wh=v.new_wh,
            mask_clean=v.mask_clean,
            ext_w2c=v.ext_w2c,
            scale_factor=scale_factor,
            fov_ratio_x=fov_rx,
            fov_ratio_y=fov_ry,
        )
        raw_count = len(m_w)

        # Protect Frame-0 visible front surface + 3% proximity dedup (fixes 15° degradation!)
        front_stats = {"dropped_front_z": 0, "dropped_front_dedup": 0}
        if (protect_front_surface or front_dedup_ratio > 0.0) and len(m_w) > 0:
            keep_front, front_stats = filter_candidates_against_front_surface(
                candidate_xyz=m_w,
                front_ref=front_ref,
                protect_front_z=protect_front_surface,
                front_dedup_ratio=front_dedup_ratio,
            )
            m_w = m_w[keep_front]
            s_k = s_k[keep_front]
            q_w = q_w[keep_front]
            c_k = c_k[keep_front]
            o_k = o_k[keep_front]

        after_front_count = len(m_w)

        # Protect Stage-1 FG completed points (tag==1) from being overwritten by Stage-2 BG points
        dropped_fg_overlap = 0
        if fg_xyz_protect is not None and fg_protect_dist > 0.0 and len(m_w) > 0:
            keep_no_fg = deduplicate_points(fg_xyz_protect, m_w, min_dist=fg_protect_dist)
            dropped_fg_overlap = int((~keep_no_fg).sum().item())
            m_w = m_w[keep_no_fg]
            s_k = s_k[keep_no_fg]
            q_w = q_w[keep_no_fg]
            c_k = c_k[keep_no_fg]
            o_k = o_k[keep_no_fg]

        # Deduplicate against previously added views so overlapping masks don't stack redundant points
        if dedup_dist > 0.0 and accum_new_xyz is not None and len(m_w) > 0:
            keep_dedup = deduplicate_points(accum_new_xyz, m_w, min_dist=dedup_dist)
            m_w = m_w[keep_dedup]
            s_k = s_k[keep_dedup]
            q_w = q_w[keep_dedup]
            c_k = c_k[keep_dedup]
            o_k = o_k[keep_dedup]

        if len(m_w) > 0:
            all_m_new.append(m_w)
            all_s_new.append(s_k)
            all_q_new.append(q_w)
            all_c_new.append(c_k)
            all_o_new.append(o_k)
            accum_new_xyz = m_w if accum_new_xyz is None else torch.cat([accum_new_xyz, m_w], dim=0)

        LOGGER.info(
            "[%s] Mask 裁切: %d -> 正面保護/去重後: %d (front_z刪 %d, 3%%去重刪 %d, FG保護刪 %d) -> 跨視角去重後: %d",
            v.label,
            raw_count,
            after_front_count,
            front_stats["dropped_front_z"],
            front_stats["dropped_front_dedup"],
            dropped_fg_overlap,
            len(m_w),
        )
        view_stats.append(
            {
                "label": v.label,
                "scale_factor": scale_factor,
                "fov_ratio_x": fov_rx,
                "fov_ratio_y": fov_ry,
                "raw_added": raw_count,
                "dropped_front_z": front_stats["dropped_front_z"],
                "dropped_front_dedup": front_stats["dropped_front_dedup"],
                "kept_added": len(m_w),
            }
        )

        rgb_u8 = v.inpaint_rgb
        if rgb_u8.shape[1] != v.width or rgb_u8.shape[0] != v.height:
            rgb_u8 = cv2.resize(rgb_u8, (v.width, v.height), interpolation=cv2.INTER_LANCZOS4)
        target_tensors.append(
            torch.tensor(rgb_u8, dtype=torch.float32, device=device).permute(2, 0, 1) / 255.0
        )

    if not all_m_new:
        LOGGER.warning("所有視角的 Mask 區域皆未產生新點，回傳原始（或已清理）3DGS。")
        return orig_gs_gpu, {
            "views_fused": len(views),
            "pruned_streaky": pruned_count,
            "added_gaussians": 0,
            "per_view": view_stats,
        }

    m_world = torch.cat(all_m_new, dim=0)
    s_keep = torch.cat(all_s_new, dim=0)
    q_world = torch.cat(all_q_new, dim=0)
    c_keep = torch.cat(all_c_new, dim=0)
    o_keep = torch.cat(all_o_new, dim=0)
    LOGGER.info("總計準備融合新 Gaussians: %d 個（來自 %d 個視角）", len(m_world), len(views))

    # 4. Joint lightweight seam refinement across all views + frame-0 anchor
    ext0_b = ext0[None] if ext0.ndim == 2 else ext0
    intr0_b = intr0[None] if intr0.ndim == 2 else intr0
    has_batch = orig_gs_gpu.mean_vectors.ndim == 3

    if steps > 0:
        unfreeze_idx = torch.empty((0,), dtype=torch.long, device=device)
        if unfreeze_mask_opacity:
            in_any_mask = torch.zeros(len(m_o), dtype=torch.bool, device=device)
            for v in views:
                in_any_mask |= points_in_mask_frustum(m_o, v.ext_w2c, v.intr, v.mask_clean)
            in_any_mask &= kept_tags == 0  # NEVER erode Stage-1 FG completed opacities
            if protect_front_opacity:
                in_any_mask &= ~is_front0_kept
            unfreeze_idx = torch.where(in_any_mask)[0]
            LOGGER.info(
                "局部解凍 Mask 視錐內非正面 tag==0 舊點 Opacity: %d / %d (protect_front_opacity=%s)",
                len(unfreeze_idx),
                len(m_o),
                protect_front_opacity,
            )

        p_means = torch.nn.Parameter(m_world.clone())
        p_log_scales = torch.nn.Parameter(torch.log(s_keep.clamp(min=1e-5)))
        p_quats = torch.nn.Parameter(q_world.clone())
        p_colors_logit = torch.nn.Parameter(torch.logit(c_keep.clamp(0.01, 0.99)))
        p_opacities_logit = torch.nn.Parameter(torch.logit(o_keep.clamp(0.01, 0.99)))

        param_groups = [
            {"params": [p_means], "lr": 0.001},
            {"params": [p_log_scales], "lr": 0.003},
            {"params": [p_quats], "lr": 0.003},
            {"params": [p_colors_logit], "lr": 0.01},
            {"params": [p_opacities_logit], "lr": 0.01},
        ]

        p_orig_op_logit = None
        if len(unfreeze_idx) > 0:
            p_orig_op_logit = torch.nn.Parameter(torch.logit(o_o[unfreeze_idx].clamp(0.01, 0.99)))
            param_groups.append({"params": [p_orig_op_logit], "lr": 0.05})

        fg_color_idx = torch.where(kept_tags == 1)[0] if refine_fg_colors else torch.empty((0,), dtype=torch.long, device=device)
        p_fg_color_logit = None
        if len(fg_color_idx) > 0:
            p_fg_color_logit = torch.nn.Parameter(torch.logit(c_o[fg_color_idx].clamp(0.01, 0.99)))
            param_groups.append({"params": [p_fg_color_logit], "lr": 0.002})
            LOGGER.info("啟用 Stage-1 前景顏色輕量接縫調色 (lr=0.002, %d 點)", len(fg_color_idx))

        optimizer = torch.optim.Adam(param_groups)
        n_views = len(views)

        LOGGER.info("開始多視角聯合接縫微調 (%d steps, %d views)...", steps, n_views)
        for step in range(1, steps + 1):
            optimizer.zero_grad()

            cur_orig_gs = orig_gs_gpu
            if p_orig_op_logit is not None:
                cur_o_o = o_o.clone()
                cur_o_o[unfreeze_idx] = torch.sigmoid(p_orig_op_logit)
                cur_orig_gs = cur_orig_gs._replace(opacities=cur_o_o[None] if has_batch else cur_o_o)
            if p_fg_color_logit is not None:
                cur_c_o = c_o.clone()
                cur_c_o[fg_color_idx] = torch.sigmoid(p_fg_color_logit)
                cur_orig_gs = cur_orig_gs._replace(colors=cur_c_o[None] if has_batch else cur_c_o)

            combined_gs = concat_gaussians(
                cur_orig_gs,
                p_means,
                torch.exp(p_log_scales).clamp(max=0.5),
                F.normalize(p_quats, dim=-1),
                torch.sigmoid(p_colors_logit),
                torch.sigmoid(p_opacities_logit),
            )

            vi = (step - 1) % n_views
            v = views[vi]
            pred_t = renderer(
                combined_gs,
                extrinsics=v.ext_w2c[None],
                intrinsics=v.intr[None],
                image_width=v.width,
                image_height=v.height,
            ).color[0]
            loss_t = F.l1_loss(pred_t, target_tensors[vi])

            loss_anchor = torch.tensor(0.0, device=device)
            if step % 2 == 0 or step == steps:
                pred_0 = renderer(
                    combined_gs,
                    extrinsics=ext0_b,
                    intrinsics=intr0_b,
                    image_width=w0,
                    image_height=h0,
                ).color[0]
                loss_anchor = F.l1_loss(pred_0, anchor_rgb) * anchor_weight

            (loss_t + loss_anchor).backward()
            optimizer.step()

            if step % 50 == 0 or step == 1 or step == steps:
                LOGGER.info(
                    "Step %3d/%d [%s] | view_L1: %.4f | anchor_L1: %.4f",
                    step,
                    steps,
                    v.label,
                    loss_t.item(),
                    loss_anchor.item(),
                )

        with torch.no_grad():
            final_orig_gs = orig_gs_gpu
            if p_orig_op_logit is not None:
                final_o_o = o_o.clone()
                final_o_o[unfreeze_idx] = torch.sigmoid(p_orig_op_logit.detach())
                final_orig_gs = final_orig_gs._replace(opacities=final_o_o[None] if has_batch else final_o_o)
            if p_fg_color_logit is not None:
                final_c_o = c_o.clone()
                final_c_o[fg_color_idx] = torch.sigmoid(p_fg_color_logit.detach())
                final_orig_gs = final_orig_gs._replace(colors=final_c_o[None] if has_batch else final_c_o)

            final_gs = concat_gaussians(
                final_orig_gs,
                p_means.detach(),
                torch.exp(p_log_scales.detach()).clamp(max=0.5),
                F.normalize(p_quats.detach(), dim=-1),
                torch.sigmoid(p_colors_logit.detach()),
                torch.sigmoid(p_opacities_logit.detach()),
            )
    else:
        final_gs = concat_gaussians(orig_gs_gpu, m_world, s_keep, q_world, c_keep, o_keep)

    # 5. Evaluate frame-0 anchor fidelity
    with torch.no_grad():
        pred_0_final = renderer(
            final_gs,
            extrinsics=ext0_b,
            intrinsics=intr0_b,
            image_width=w0,
            image_height=h0,
        ).color[0]
        anchor_psnr = compute_psnr(pred_0_final, anchor_rgb)
        anchor_l1 = float(F.l1_loss(pred_0_final, anchor_rgb).item())

    LOGGER.info("第 0 幀原視角保真度: PSNR = %.2f dB | L1 = %.5f", anchor_psnr, anchor_l1)
    summary = {
        "views_fused": len(views),
        "pruned_streaky": pruned_count,
        "added_gaussians": int(len(m_world)),
        "total_gaussians": int(squeeze_gs(final_gs)[0].shape[0]),
        "anchor_psnr_db": round(anchor_psnr, 3),
        "anchor_l1": round(anchor_l1, 6),
        "per_view": view_stats,
    }
    return final_gs, summary


def _find_matching_file(directory: Path, stems: list[str], exts: tuple[str, ...]) -> Path | None:
    for stem in stems:
        for ext in exts:
            cand = directory / f"{stem}{ext}"
            if cand.exists():
                return cand
    return None


@click.command()
@click.option("-p", "--orig-ply", type=click.Path(exists=True, path_type=Path), required=True, help="原始場景 .ply")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
# Single-view legacy options
@click.option("-n", "--new-ply", type=click.Path(exists=True, path_type=Path), default=None, help="[單視角] 修補圖跑 SHARP 產出的新 .ply")
@click.option("-i", "--inpaint-img", type=click.Path(exists=True, path_type=Path), default=None, help="[單視角] 修補後的 2D 圖片")
@click.option("-m", "--mask-img", type=click.Path(exists=True, path_type=Path), default=None, help="[單視角] 對應的二值遮罩")
@click.option("--frame-idx", type=int, default=None, help="[單視角] 對應軌跡幀編號 (例如 44)")
# Multi-view directory options
@click.option("--mask-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None, help="[多視角] render_mask.py 輸出資料夾 (含 mask_xxx.png 與選配 cameras.json)")
@click.option("--inpaint-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None, help="[多視角] 2D 修補圖資料夾 (含 inpaint_xxx.png/.jpg)")
@click.option("--new-ply-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None, help="[多視角] 各視角修補圖跑 SHARP 的 .ply 資料夾 (含 new_xxx.ply 或 inpaint_xxx.ply)")
# Shared fusion options
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--steps", type=int, default=150, show_default=True, help="接縫微調步數 (設 0 看純融合效果)")
@click.option(
    "--prune-mode",
    type=click.Choice(["frustum", "global", "none"], case_sensitive=False),
    default="frustum",
    show_default=True,
    help="拉絲點剔除模式：frustum (僅刪修補視角遮罩內，推薦) / global / none",
)
@click.option("--prune-streaky/--no-prune-streaky", default=None, help="相容舊旗標：--no-prune-streaky 等同 --prune-mode none")
@click.option("--unfreeze-mask-opacity/--no-unfreeze-mask-opacity", default=True, show_default=True, help="解凍落在 Mask 視錐內舊點的 Opacity")
@click.option("--dedup-ratio", type=float, default=0.004, show_default=True, help="多視角重疊去重半徑 (場景中位數深度的比例，0 代表關閉)")
@click.option("--front-dedup-ratio", type=float, default=0.03, show_default=True, help="貼近原圖正面可見表面的去重比例 (0.03 = 物體高度 3%，設 0 關閉)")
@click.option("--protect-front-surface/--no-protect-front-surface", default=True, show_default=True, help="丟棄浮在原圖第 0 幀可見表面前方的新點")
@click.option("--protect-front-opacity/--no-protect-front-opacity", default=True, show_default=True, help="微調時鎖定原圖第 0 幀正面點的 Opacity 不被削弱")
@click.option("--render-video/--no-render-video", default=True, show_default=True)
def main(
    orig_ply: Path,
    output_dir: Path,
    new_ply: Path | None,
    inpaint_img: Path | None,
    mask_img: Path | None,
    frame_idx: int | None,
    mask_dir: Path | None,
    inpaint_dir: Path | None,
    new_ply_dir: Path | None,
    max_disparity: float,
    steps: int,
    prune_mode: str,
    prune_streaky: bool | None,
    unfreeze_mask_opacity: bool,
    dedup_ratio: float,
    front_dedup_ratio: float,
    protect_front_surface: bool,
    protect_front_opacity: bool,
    render_video: bool,
):
    logging_utils.configure(logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    if prune_streaky is False:
        prune_mode = "none"

    orig_gs, orig_meta = load_ply(orig_ply)
    orig_gs_gpu = orig_gs.to(device)

    (W, H) = orig_meta.resolution_px
    f_px = orig_meta.focal_length_px
    intrinsics_base = build_intrinsics(f_px, W, H, device)

    camera_model = camera.create_camera_model(orig_gs, intrinsics_base, resolution_px=(W, H))
    params = camera.TrajectoryParams(max_disparity=max_disparity)
    trajectory = camera.create_eye_trajectory(orig_gs, params, resolution_px=(W, H), f_px=f_px)

    cam0 = camera_model.compute(trajectory[0])
    ext0 = cam0.extrinsics.to(device)
    intr0 = cam0.intrinsics.to(device)
    w0, h0 = cam0.width, cam0.height

    views: list[ViewFusionInput] = []

    if mask_dir is not None and inpaint_dir is not None and new_ply_dir is not None:
        # Multi-view mode
        cameras_json = mask_dir / "cameras.json"
        if cameras_json.exists():
            cam_data = json.loads(cameras_json.read_text(encoding="utf-8"))
            if "anchor_view" in cam_data:
                av = cam_data["anchor_view"]
                ext0 = torch.tensor(av["extrinsics"], dtype=torch.float32, device=device)
                intr0 = torch.tensor(av["intrinsics"], dtype=torch.float32, device=device)
                w0, h0 = int(av["width"]), int(av["height"])
            view_entries = cam_data["views"]
        else:
            view_entries = []
            for mp in sorted(mask_dir.glob("mask_*.png")):
                idx = int(mp.stem.replace("mask_", ""))
                if idx >= len(trajectory):
                    continue
                cam_t = camera_model.compute(trajectory[idx])
                view_entries.append(
                    {
                        "idx": idx,
                        "label": f"frame_{idx:03d}",
                        "mask": mp.name,
                        "width": cam_t.width,
                        "height": cam_t.height,
                        "extrinsics": cam_t.extrinsics.cpu().tolist(),
                        "intrinsics": cam_t.intrinsics.cpu().tolist(),
                    }
                )

        for entry in view_entries:
            idx = int(entry["idx"])
            idx_str = f"{idx:03d}"
            m_path = mask_dir / entry.get("mask", f"mask_{idx_str}.png")
            inp_path = _find_matching_file(
                inpaint_dir,
                [f"inpaint_{idx_str}", f"gemini_inpaint_{idx_str}", f"rgb_{idx_str}"],
                (".png", ".jpg", ".jpeg"),
            )
            ply_path = _find_matching_file(
                new_ply_dir,
                [f"new_{idx_str}", f"inpaint_{idx_str}", f"gemini_inpaint_{idx_str}"],
                (".ply",),
            )
            if not m_path.exists() or inp_path is None or ply_path is None:
                LOGGER.warning("略過視角 %s (缺少 mask / inpaint / new_ply)", entry.get("label", idx_str))
                continue

            vw, vh = int(entry["width"]), int(entry["height"])
            mask_raw = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
            mask_clean = clean_mask(mask_raw, close_ksize=31)
            if mask_clean.shape[:2] != (vh, vw):
                mask_clean = cv2.resize(mask_clean, (vw, vh), interpolation=cv2.INTER_NEAREST)

            inp_rgb = cv2.cvtColor(cv2.imread(str(inp_path)), cv2.COLOR_BGR2RGB)
            n_gs, n_meta = load_ply(ply_path)
            views.append(
                ViewFusionInput(
                    label=entry.get("label", f"frame_{idx_str}"),
                    ext_w2c=torch.tensor(entry["extrinsics"], dtype=torch.float32, device=device),
                    intr=torch.tensor(entry["intrinsics"], dtype=torch.float32, device=device),
                    width=vw,
                    height=vh,
                    mask_clean=mask_clean,
                    inpaint_rgb=inp_rgb,
                    new_gs=n_gs,
                    new_f_px=float(n_meta.focal_length_px),
                    new_wh=n_meta.resolution_px,
                )
            )
    elif new_ply is not None and inpaint_img is not None and mask_img is not None and frame_idx is not None:
        # Backward-compatible single-view mode
        cam_t = camera_model.compute(trajectory[frame_idx])
        mask_raw = cv2.imread(str(mask_img), cv2.IMREAD_GRAYSCALE)
        mask_clean = clean_mask(mask_raw, close_ksize=31)
        if mask_clean.shape[:2] != (cam_t.height, cam_t.width):
            mask_clean = cv2.resize(mask_clean, (cam_t.width, cam_t.height), interpolation=cv2.INTER_NEAREST)
        inp_rgb = cv2.cvtColor(cv2.imread(str(inpaint_img)), cv2.COLOR_BGR2RGB)
        n_gs, n_meta = load_ply(new_ply)
        views.append(
            ViewFusionInput(
                label=f"frame_{frame_idx:03d}",
                ext_w2c=cam_t.extrinsics.to(device),
                intr=cam_t.intrinsics.to(device),
                width=cam_t.width,
                height=cam_t.height,
                mask_clean=mask_clean,
                inpaint_rgb=inp_rgb,
                new_gs=n_gs,
                new_f_px=float(n_meta.focal_length_px),
                new_wh=n_meta.resolution_px,
            )
        )
    else:
        raise click.UsageError(
            "請指定單視角參數 (-n, -i, -m, --frame-idx) 或多視角參數 (--mask-dir, --inpaint-dir, --new-ply-dir)。"
        )

    final_gs, summary = fuse_views(
        orig_gs_gpu=orig_gs_gpu,
        orig_meta=orig_meta,
        views=views,
        ext0=ext0,
        intr0=intr0,
        w0=w0,
        h0=h0,
        steps=steps,
        prune_mode=prune_mode.lower(),
        unfreeze_mask_opacity=unfreeze_mask_opacity,
        dedup_ratio=dedup_ratio,
        front_dedup_ratio=front_dedup_ratio,
        protect_front_surface=protect_front_surface,
        protect_front_opacity=protect_front_opacity,
    )

    fused_ply_path = output_dir / f"{orig_ply.stem}_fused.ply"
    save_ply(final_gs.to("cpu"), f_px, (H, W), fused_ply_path)
    LOGGER.info("已存出融合後的 3DGS: %s", fused_ply_path)

    (output_dir / "fusion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if render_video:
        renderer = gsplat.GSplatRenderer(color_space=orig_meta.color_space)
        video_path = output_dir / f"{orig_ply.stem}_fused.mp4"
        LOGGER.info("渲染融合後影片至 %s ...", video_path)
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
                depth = out.depth[0]
                video_writer.add_frame(color, depth)
        video_writer.close()
        LOGGER.info("完成！請檢視影片: %s", video_path)


if __name__ == "__main__":
    main()
