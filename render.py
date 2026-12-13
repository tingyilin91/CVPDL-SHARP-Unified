"""Render 3DGS .ply videos in either ml-sharp trajectory mode or smooth object-orbit demo mode.

Supports:
  - --mode trajectory : Official ml-sharp parallax trajectory (--max-disparity 0.25)
  - --mode orbit      : Smooth circular orbit around scene/object pivot (--yaw-range 45, --pitch 0)
  - --compare-ply     : Optional second .ply (e.g. fused) rendered side-by-side [Left: input | Right: compare]
                        with clean method & angle overlays for presentation demos.
"""

from __future__ import annotations

import logging
from pathlib import Path

import click
import cv2
import imageio.v2 as iio
import numpy as np
import torch

from sharp.utils import camera, gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, load_ply

from cvpdl_utils import build_intrinsics, make_orbit_w2c, squeeze_gs

LOGGER = logging.getLogger(__name__)


def estimate_orbit_pivot(
    gaussians_gpu: Gaussians3D,
    f_px: float,
    width: int,
    height: int,
    mask_path: Path | None = None,
    center_crop_frac: float = 0.5,
) -> torch.Tensor:
    """Estimate a stable 3D orbit pivot.

    Priority:
      1. If `mask_path` is provided, use the object's front median pushed back by 0.8 * half-width.
      2. Otherwise, use the median 3D point projecting into the central `center_crop_frac` box of the image
         (much closer to the foreground object than the full-scene background median).
    """
    means, _, _, _, opacities = squeeze_gs(gaussians_gpu)
    device = means.device
    valid = (means[:, 2] > 0.1) & (opacities > 0.15)

    z = means[:, 2].clamp(min=1e-4)
    u = (means[:, 0] * f_px / z + (width - 1) / 2.0).round().long()
    v = (means[:, 1] * f_px / z + (height - 1) / 2.0).round().long()
    inb = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    if mask_path is not None and mask_path.exists():
        mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_u8.shape[:2] != (height, width):
            mask_u8 = cv2.resize(mask_u8, (width, height), interpolation=cv2.INTER_NEAREST)
        mask_t = torch.from_numpy(mask_u8 > 127).to(device)
        in_obj = torch.zeros(len(means), dtype=torch.bool, device=device)
        ids = torch.where(inb)[0]
        if len(ids) > 0:
            in_obj[ids] = mask_t[v[ids], u[ids]]
        if in_obj.sum() > 100:
            pts = means[in_obj]
            sample = pts[torch.randperm(len(pts), device=device)[:100_000]]
            lo, med, hi = torch.quantile(sample, torch.tensor([0.05, 0.5, 0.95], device=device), dim=0)
            half_w = 0.5 * (hi[0] - lo[0])
            return torch.stack([med[0], 0.5 * (lo[1] + hi[1]), med[2] + 0.8 * half_w])

    # Fallback: central crop foreground points
    margin_x = int(width * (1.0 - center_crop_frac) * 0.5)
    margin_y = int(height * (1.0 - center_crop_frac) * 0.5)
    in_center = inb & (u >= margin_x) & (u < width - margin_x) & (v >= margin_y) & (v < height - margin_y)
    pts = means[in_center] if in_center.sum() > 100 else means[valid]
    if len(pts) == 0:
        return torch.tensor([0.0, 0.0, 2.0], device=device)
    return pts.median(dim=0).values


def _make_even_frame(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[: h - (h % 2), : w - (w % 2)]


def _draw_label(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, out.shape[1] / 1200.0)
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 10
    cv2.rectangle(out, (12, 12), (12 + tw + 2 * pad, 12 + th + baseline + 2 * pad), (0, 0, 0), -1)
    cv2.putText(out, text, (12 + pad, 12 + th + pad), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def build_orbit_yaws(yaw_min: float, yaw_max: float, num_frames: int, bounce: bool = True) -> list[float]:
    """Generate smooth cosine-eased yaw sequence (starts at 0 -> +max -> -min -> 0 when bounce=True)."""
    if not bounce:
        return np.linspace(yaw_min, yaw_max, max(2, num_frames)).tolist()
    # Smooth loop: 0 -> yaw_max -> yaw_min -> 0 using cosine interpolation
    n1 = max(2, num_frames // 4)
    n2 = max(2, num_frames // 2)
    n3 = max(2, num_frames - n1 - n2)
    seg1 = 0.0 + (yaw_max - 0.0) * 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n1, endpoint=False)))
    seg2 = yaw_max + (yaw_min - yaw_max) * 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n2, endpoint=False)))
    seg3 = yaw_min + (0.0 - yaw_min) * 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n3, endpoint=True)))
    return np.concatenate([seg1, seg2, seg3]).tolist()


@torch.no_grad()
def render_orbit_video(
    gaussians_left: Gaussians3D,
    metadata: SceneMetaData,
    output_path: Path,
    yaw_min: float = -45.0,
    yaw_max: float = 45.0,
    pitch_deg: float = 0.0,
    num_frames: int = 120,
    fps: int = 30,
    bounce: bool = True,
    pivot: torch.Tensor | None = None,
    mask_path: Path | None = None,
    gaussians_right: Gaussians3D | None = None,
    left_label: str = "SHARP Baseline",
    right_label: str = "CVPDL Fused",
    draw_labels: bool = True,
) -> None:
    """Render a smooth H.264 (.mp4) orbit video (single or side-by-side comparison)."""
    if not torch.cuda.is_available():
        raise RuntimeError("Rendering a checkpoint requires CUDA.")

    device = torch.device("cuda")
    (width, height) = metadata.resolution_px
    f_px = float(metadata.focal_length_px)
    intrinsics = build_intrinsics(f_px, width, height, device)
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space)

    gs_left_gpu = gaussians_left.to(device)
    gs_right_gpu = gaussians_right.to(device) if gaussians_right is not None else None

    if pivot is None:
        pivot = estimate_orbit_pivot(gs_left_gpu, f_px, width, height, mask_path=mask_path)
    else:
        pivot = pivot.to(device).float()
    LOGGER.info(
        "Orbit 渲染 pivot=%s | yaw=[%.1f°, %.1f°] | pitch=%.1f° | frames=%d @ %dfps",
        pivot.cpu().numpy().round(3).tolist(),
        yaw_min,
        yaw_max,
        pitch_deg,
        num_frames,
        fps,
    )

    yaws = build_orbit_yaws(yaw_min, yaw_max, num_frames, bounce=bounce)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = iio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        quality=8,
    )

    try:
        for yaw in yaws:
            w2c = make_orbit_w2c(pivot, yaw_deg=yaw, pitch_deg=pitch_deg, device=device)
            out_l = renderer(
                gs_left_gpu,
                extrinsics=w2c[None],
                intrinsics=intrinsics[None],
                image_width=width,
                image_height=height,
            )
            img_l = (out_l.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()

            if gs_right_gpu is not None:
                out_r = renderer(
                    gs_right_gpu,
                    extrinsics=w2c[None],
                    intrinsics=intrinsics[None],
                    image_width=width,
                    image_height=height,
                )
                img_r = (out_r.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
                if draw_labels:
                    img_l = _draw_label(img_l, f"{left_label}  (yaw {yaw:+.1f} deg)")
                    img_r = _draw_label(img_r, f"{right_label}  (yaw {yaw:+.1f} deg)")
                frame = np.concatenate([img_l, img_r], axis=1)
            else:
                frame = _draw_label(img_l, f"yaw {yaw:+.1f} deg") if draw_labels else img_l

            writer.append_data(_make_even_frame(frame))
    finally:
        writer.close()

    LOGGER.info("Orbit 影片渲染完成: %s", output_path)


def render_gaussians(
    gaussians: Gaussians3D,
    metadata: SceneMetaData,
    output_path: Path,
    params: camera.TrajectoryParams | None = None,
) -> None:
    """Render a single gaussian checkpoint file along the official ml-sharp trajectory."""
    (width, height) = metadata.resolution_px
    f_px = metadata.focal_length_px

    if params is None:
        params = camera.TrajectoryParams()

    if not torch.cuda.is_available():
        raise RuntimeError("Rendering a checkpoint requires CUDA.")

    device = torch.device("cuda")
    intrinsics = build_intrinsics(f_px, width, height, device)
    camera_model = camera.create_camera_model(
        gaussians, intrinsics, resolution_px=metadata.resolution_px
    )
    trajectory = camera.create_eye_trajectory(
        gaussians, params, resolution_px=metadata.resolution_px, f_px=f_px
    )
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space)
    video_writer = io.VideoWriter(output_path)

    gs_gpu = gaussians.to(device)
    with torch.no_grad():
        for eye_position in trajectory:
            camera_info = camera_model.compute(eye_position)
            rendering_output = renderer(
                gs_gpu,
                extrinsics=camera_info.extrinsics[None].to(device),
                intrinsics=camera_info.intrinsics[None].to(device),
                image_width=camera_info.width,
                image_height=camera_info.height,
            )
            color = (rendering_output.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).to(dtype=torch.uint8)
            depth = rendering_output.depth[0]
            video_writer.add_frame(color, depth)
    video_writer.close()


@click.command()
@click.option(
    "-i",
    "--input-path",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the .ply or a directory of .ply files (left panel when --compare-ply is set).",
    required=True,
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path, file_okay=False),
    help="Directory to save rendered .mp4 videos.",
    required=True,
)
@click.option(
    "--mode",
    type=click.Choice(["trajectory", "orbit"], case_sensitive=False),
    default="trajectory",
    show_default=True,
    help="trajectory: ml-sharp 平移視差軌跡 | orbit: 繞物體圓弧環繞 demo",
)
@click.option("--max-disparity", type=float, default=0.25, show_default=True, help="mode=trajectory 時的視差上限")
@click.option("--yaw-range", type=float, default=45.0, show_default=True, help="mode=orbit 時的對稱環繞角度 (±deg)")
@click.option("--yaw-min", type=float, default=None, help="覆寫左極限角度（deg），未填則為 -yaw-range")
@click.option("--yaw-max", type=float, default=None, help="覆寫右極限角度（deg），未填則為 +yaw-range")
@click.option("--pitch", type=float, default=0.0, show_default=True, help="mode=orbit 時的俯仰角（deg）")
@click.option("--num-frames", type=int, default=120, show_default=True, help="mode=orbit 總幀數")
@click.option("--fps", type=int, default=30, show_default=True)
@click.option("--bounce/--one-way", default=True, show_default=True, help="是否 0 -> +max -> -min -> 0 來回循環")
@click.option("--object-mask", type=click.Path(exists=True, path_type=Path), default=None, help="選配：第 0 幀物體遮罩圖（讓 orbit 精準對準物體中心）")
@click.option("--pivot", type=str, default=None, help="選配手動指定 3D 環繞中心 x,y,z")
@click.option("--compare-ply", type=click.Path(exists=True, path_type=Path), default=None, help="選配：第二個 .ply（放在右側做並排對比 demo 影片）")
@click.option("--left-label", type=str, default="SHARP Baseline", show_default=True)
@click.option("--right-label", type=str, default="CVPDL Fused", show_default=True)
@click.option("--labels/--no-labels", "draw_labels", default=True, show_default=True)
@click.option("-v", "--verbose", is_flag=True, help="Activate debug logs.")
def render_cli(
    input_path: Path,
    output_path: Path,
    mode: str,
    max_disparity: float,
    yaw_range: float,
    yaw_min: float | None,
    yaw_max: float | None,
    pitch: float,
    num_frames: int,
    fps: int,
    bounce: bool,
    object_mask: Path | None,
    pivot: str | None,
    compare_ply: Path | None,
    left_label: str,
    right_label: str,
    draw_labels: bool,
    verbose: bool,
):
    """Render trajectory or orbit demo videos from 3DGS .ply files."""
    logging_utils.configure(logging.DEBUG if verbose else logging.INFO)

    if not torch.cuda.is_available():
        LOGGER.error("Rendering a checkpoint requires CUDA.")
        exit(1)

    output_path.mkdir(exist_ok=True, parents=True)

    if input_path.suffix == ".ply":
        scene_paths = [input_path]
    elif input_path.is_dir():
        scene_paths = sorted(input_path.glob("*.ply"))
    else:
        LOGGER.error("Input path must be either directory or single PLY file.")
        exit(1)

    pivot_t = None
    if pivot is not None:
        vals = [float(x.strip()) for x in pivot.split(",")]
        if len(vals) != 3:
            raise click.UsageError("--pivot 必須是 3 個數字，例如 0.0,0.0,1.2")
        pivot_t = torch.tensor(vals, dtype=torch.float32)

    gs_right = None
    if compare_ply is not None:
        gs_right, _ = load_ply(compare_ply)

    for scene_path in scene_paths:
        LOGGER.info("Rendering %s (mode=%s)", scene_path, mode)
        gaussians, metadata = load_ply(scene_path)

        if mode.lower() == "orbit":
            ymin = -abs(yaw_range) if yaw_min is None else yaw_min
            ymax = abs(yaw_range) if yaw_max is None else yaw_max
            suffix = "_compare_orbit.mp4" if gs_right is not None else "_orbit.mp4"
            out_file = output_path / f"{scene_path.stem}{suffix}"
            render_orbit_video(
                gaussians_left=gaussians,
                metadata=metadata,
                output_path=out_file,
                yaw_min=ymin,
                yaw_max=ymax,
                pitch_deg=pitch,
                num_frames=num_frames,
                fps=fps,
                bounce=bounce,
                pivot=pivot_t,
                mask_path=object_mask,
                gaussians_right=gs_right,
                left_label=left_label,
                right_label=right_label,
                draw_labels=draw_labels,
            )
        else:
            params = camera.TrajectoryParams(max_disparity=max_disparity)
            render_gaussians(
                gaussians=gaussians,
                metadata=metadata,
                params=params,
                output_path=(output_path / scene_path.stem).with_suffix(".mp4"),
            )


if __name__ == "__main__":
    render_cli()
