"""Render 3DGS hole + streaky-Gaussian masks along trajectory anchors, intervals, or orbit views."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
import cv2
import numpy as np
import torch

from sharp.utils import camera, gsplat
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply

from cvpdl_utils import (
    build_intrinsics,
    filter_streaky_gaussians,
    get_anchor_indices,
    make_orbit_w2c,
    overlay_mask_red,
    postprocess_mask,
    squeeze_gs,
)

LOGGER = logging.getLogger(__name__)


def extract_alpha(rendering_output) -> np.ndarray:
    """Safely extract (H, W) alpha array from GSplatRenderer output."""
    alpha_tensor = getattr(rendering_output, "alpha", None)
    if alpha_tensor is None:
        raise AttributeError(
            f"rendering_output 沒有 alpha 屬性，現有屬性: {dir(rendering_output)}"
        )
    return alpha_tensor[0].squeeze().detach().cpu().numpy()


def render_masks(
    gaussians: Gaussians3D,
    metadata: SceneMetaData,
    output_dir: Path,
    params: camera.TrajectoryParams,
    mode: str = "anchors",
    step: int = 10,
    orbit_yaws: list[float] | None = None,
    tau_alpha: float = 0.90,
    ratio_thresh: float = 15.0,
) -> list[dict]:
    (width, height) = metadata.resolution_px
    f_px = metadata.focal_length_px
    device = torch.device("cuda")

    output_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = build_intrinsics(f_px, width, height, device)
    camera_model = camera.create_camera_model(
        gaussians, intrinsics, resolution_px=metadata.resolution_px
    )
    trajectory = camera.create_eye_trajectory(
        gaussians, params, resolution_px=metadata.resolution_px, f_px=f_px
    )
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space)

    gaussians_gpu = gaussians.to(device)
    gaussians_filtered_gpu = filter_streaky_gaussians(
        gaussians_gpu, ratio_thresh=ratio_thresh
    )

    # Build target view list: (idx, label, ext_4x4, intr_4x4, w, h)
    view_specs = []
    if mode == "anchors":
        anchor_indices = get_anchor_indices(trajectory)
        LOGGER.info("自動選取的極端關鍵視角 index: %s", anchor_indices)
        for idx in anchor_indices:
            cam_info = camera_model.compute(trajectory[idx])
            view_specs.append(
                (idx, f"anchor_{idx:03d}", cam_info.extrinsics.to(device), cam_info.intrinsics.to(device), cam_info.width, cam_info.height)
            )
    elif mode == "interval":
        indices = list(range(0, len(trajectory), max(1, step)))
        LOGGER.info("等間隔選取視角 index (step=%d): %s", step, indices)
        for idx in indices:
            cam_info = camera_model.compute(trajectory[idx])
            view_specs.append(
                (idx, f"frame_{idx:03d}", cam_info.extrinsics.to(device), cam_info.intrinsics.to(device), cam_info.width, cam_info.height)
            )
    elif mode == "orbit":
        yaws = orbit_yaws or [-30.0, 30.0, -60.0, 60.0]
        means, _, _, _, opacities = squeeze_gs(gaussians_gpu)
        valid_pts = means[(means[:, 2] > 0.1) & (opacities > 0.2)]
        pivot = valid_pts.median(dim=0).values if len(valid_pts) > 0 else torch.tensor([0.0, 0.0, 2.0], device=device)
        LOGGER.info("環繞模式 pivot=%s, yaws=%s", pivot.cpu().numpy().round(3).tolist(), yaws)
        for i, yaw in enumerate(yaws):
            ext = make_orbit_w2c(pivot, yaw_deg=yaw, pitch_deg=0.0, device=device)
            view_specs.append((i + 1, f"orbit_yaw_{yaw:+.1f}", ext, intrinsics, width, height))
    else:
        raise ValueError(f"不支援的 mode: {mode}")

    cam0 = camera_model.compute(trajectory[0])
    cameras_meta = {
        "mode": mode,
        "max_disparity": float(params.max_disparity),
        "focal_length_px": float(f_px),
        "resolution_px": [int(width), int(height)],
        "anchor_view": {
            "idx": 0,
            "width": int(cam0.width),
            "height": int(cam0.height),
            "extrinsics": cam0.extrinsics.cpu().tolist(),
            "intrinsics": cam0.intrinsics.cpu().tolist(),
        },
        "views": [],
    }

    for idx, label, ext_4x4, intr_4x4, vw, vh in view_specs:
        ext = ext_4x4[None]
        intr = intr_4x4[None]

        with torch.no_grad():
            out_orig = renderer(
                gaussians_gpu,
                extrinsics=ext,
                intrinsics=intr,
                image_width=vw,
                image_height=vh,
            )
            out_filt = renderer(
                gaussians_filtered_gpu,
                extrinsics=ext,
                intrinsics=intr,
                image_width=vw,
                image_height=vh,
            )

        rgb_orig = (
            (out_orig.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )
        alpha_orig = extract_alpha(out_orig)
        alpha_filt = extract_alpha(out_filt)

        mask_alpha_only = (alpha_orig < tau_alpha).astype(np.uint8) * 255
        mask_final = postprocess_mask(
            alpha_filt < tau_alpha, open_ksize=3, dilate_ksize=11
        )

        vis_alpha = overlay_mask_red(rgb_orig, mask_alpha_only)
        vis_final = overlay_mask_red(rgb_orig, mask_final)
        comparison = np.concatenate([rgb_orig, vis_alpha, vis_final], axis=1)

        rgb_name = f"rgb_{idx:03d}.png"
        mask_name = f"mask_{idx:03d}.png"
        comp_name = f"comp_{idx:03d}.png"

        cv2.imwrite(str(output_dir / rgb_name), cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / comp_name), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / mask_name), mask_final)

        cameras_meta["views"].append(
            {
                "idx": int(idx),
                "label": label,
                "rgb": rgb_name,
                "mask": mask_name,
                "width": int(vw),
                "height": int(vh),
                "mask_ratio": float((mask_final > 127).mean()),
                "extrinsics": ext_4x4.detach().cpu().tolist(),
                "intrinsics": intr_4x4.detach().cpu().tolist(),
            }
        )

    meta_path = output_dir / "cameras.json"
    meta_path.write_text(json.dumps(cameras_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("完成！結果與相機資訊已存至: %s", output_dir)
    return cameras_meta["views"]


@click.command()
@click.option("-i", "--input-path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("-o", "--output-path", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option(
    "--mode",
    type=click.Choice(["anchors", "interval", "orbit"], case_sensitive=False),
    default="anchors",
    show_default=True,
    help="視角選取模式：anchors (4 極端視角) / interval (每隔 step 幀) / orbit (環繞角度)",
)
@click.option("--step", type=int, default=10, show_default=True, help="mode=interval 時的抽幀間隔")
@click.option(
    "--orbit-yaws",
    type=str,
    default="-30,30,-60,60",
    show_default=True,
    help="mode=orbit 時的水平環繞角度清單（度，以逗號分隔）",
)
@click.option("--tau-alpha", type=float, default=0.90, show_default=True)
@click.option("--ratio-thresh", type=float, default=15.0, show_default=True)
def main(
    input_path: Path,
    output_path: Path,
    max_disparity: float,
    mode: str,
    step: int,
    orbit_yaws: str,
    tau_alpha: float,
    ratio_thresh: float,
):
    logging_utils.configure(logging.INFO)
    if not torch.cuda.is_available():
        LOGGER.error("Requires CUDA.")
        exit(1)

    params = camera.TrajectoryParams(max_disparity=max_disparity)
    yaws = [float(x.strip()) for x in orbit_yaws.split(",") if x.strip()]
    scene_paths = [input_path] if input_path.suffix == ".ply" else list(input_path.glob("*.ply"))

    for scene_path in scene_paths:
        LOGGER.info("Processing %s", scene_path)
        gaussians, metadata = load_ply(scene_path)
        render_masks(
            gaussians=gaussians,
            metadata=metadata,
            output_dir=output_path / f"{scene_path.stem}_masks",
            params=params,
            mode=mode.lower(),
            step=step,
            orbit_yaws=yaws,
            tau_alpha=tau_alpha,
            ratio_thresh=ratio_thresh,
        )


if __name__ == "__main__":
    main()
