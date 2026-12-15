"""Compare any set of pre-generated 3DGS .ply files on a WildRGB-D cup scene under
the EXACT same GT metric scale, camera poses, and renderer (gsplat or preview).

Ideal for Step 1 side-by-side benchmarking:
  - SHARP baseline .ply
  - CVPDL (before vs after front-surface 3% dedup) .ply
  - sharp-side-completion completed.ply

Example:
  python compare_plys_wildrgbd.py \
    --scene-name scene_025 \
    -m sharp=outputs/demo_gemini_scene025/scene_025_sharp_baseline.ply \
    -m cvpdl_gemini=outputs/demo_gemini_scene025/scene_025_gemini_fused.ply \
    -m side_completion=../sharp-side-completion/outputs/scene_025/completed.ply \
    --renderer gsplat \
    --orbit-video \
    -o outputs/compare_scene025
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
import imageio.v2 as iio
import numpy as np
import torch

from sharp.utils import gsplat
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import apply_transform, load_ply

from cvpdl_utils import build_intrinsics, make_orbit_w2c, squeeze_gs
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
from render import _draw_label, _make_even_frame, build_orbit_yaws
from run_multiview_pipeline import _estimate_scene_pivot

LOGGER = logging.getLogger(__name__)


def _parse_method_specs(method_specs: tuple[str, ...]) -> list[tuple[str, Path]]:
    parsed = []
    for item in method_specs:
        if "=" not in item:
            raise click.UsageError(f"--method 格式必須為 name=path/to/file.ply，收到: {item}")
        name, p_str = item.split("=", 1)
        name = name.strip()
        p = Path(p_str.strip())
        if not name:
            raise click.UsageError(f"方法名稱不可為空: {item}")
        if not p.exists():
            raise click.UsageError(f"找不到 .ply 檔案: {p}")
        parsed.append((name, p))
    if not parsed:
        raise click.UsageError("請至少提供一個 -m / --method name=path.ply")
    return parsed


@torch.no_grad()
def _render_multi_orbit_mp4(
    methods_gpu: dict,
    method_order: list[str],
    meta,
    pivot: torch.Tensor,
    output_path: Path,
    yaw_range: float,
    num_frames: int,
    fps: int,
    max_panel_width: int = 640,
    w2c_fn=None,
) -> None:
    """Render all compared methods side-by-side in a single H.264 orbit .mp4.

    w2c_fn(yaw_deg) -> (4,4) world-to-camera; defaults to make_orbit_w2c about the camera's y axis.
    """
    device = pivot.device
    (w, h) = meta.resolution_px
    f_px = float(meta.focal_length_px)
    intr = build_intrinsics(f_px, w, h, device)
    renderer = gsplat.GSplatRenderer(color_space=meta.color_space)

    yaws = build_orbit_yaws(-abs(yaw_range), abs(yaw_range), num_frames, bounce=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = iio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        quality=8,
    )

    import cv2

    scale_down = min(1.0, max_panel_width / max(w, 1))
    pw, ph = max(2, int(round(w * scale_down))), max(2, int(round(h * scale_down)))

    try:
        for yaw in yaws:
            if w2c_fn is None:
                w2c = make_orbit_w2c(pivot, yaw_deg=yaw, pitch_deg=0.0, device=device)
            else:
                w2c = torch.as_tensor(w2c_fn(yaw), dtype=torch.float32, device=device)
            panels = []
            for name in method_order:
                out = renderer(
                    methods_gpu[name],
                    extrinsics=w2c[None],
                    intrinsics=intr[None],
                    image_width=w,
                    image_height=h,
                )
                img = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
                if scale_down < 1.0:
                    img = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
                img = _draw_label(img, f"{name} ({yaw:+.1f} deg)")
                panels.append(img)
            frame = np.concatenate(panels, axis=1)
            writer.append_data(_make_even_frame(frame))
    finally:
        writer.close()
    LOGGER.info("多方法並排環繞影片已存至: %s", output_path)


@click.command()
@click.option("--scene-name", type=str, required=True, help="WildRGB-D cup 場景名，例如 scene_025 或 scene_019")
@click.option(
    "-m",
    "--method",
    "method_specs",
    type=str,
    multiple=True,
    required=True,
    help="可重複傳入多個 name=path/to/file.ply（第一個將作為深度尺度基準，建議放 sharp=baseline.ply）",
)
@click.option("--scale-ref", type=str, default=None, help="指定哪個 method 用來計算 GT 深度尺度（預設第一個）")
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("data/wildrgbd"), show_default=True)
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--renderer",
    "renderer_kind",
    type=click.Choice(["gsplat", "preview"], case_sensitive=False),
    default="gsplat",
    show_default=True,
)
@click.option("--orbit-video/--no-orbit-video", default=False, show_default=True, help="是否額外渲染所有方法並排環繞 .mp4（需 CUDA gsplat）")
@click.option("--yaw-range", type=float, default=60.0, show_default=True, help="並排環繞影片最大擺角 (±deg)")
@click.option("--num-frames", type=int, default=120, show_default=True)
@click.option("--fps", type=int, default=30, show_default=True)
def main(
    scene_name: str,
    method_specs: tuple[str, ...],
    scale_ref: str | None,
    data_dir: Path,
    output_dir: Path,
    renderer_kind: str,
    orbit_video: bool,
    yaw_range: float,
    num_frames: int,
    fps: int,
):
    logging_utils.configure(logging.INFO)
    if not torch.cuda.is_available():
        LOGGER.error("本評測腳本需要 CUDA GPU。")
        raise SystemExit(1)

    parsed = _parse_method_specs(method_specs)
    method_order = [name for name, _ in parsed]
    ref_name = scale_ref or method_order[0]
    if ref_name not in method_order:
        raise click.UsageError(f"--scale-ref={ref_name} 不在傳入的方法中: {method_order}")

    device = torch.device("cuda")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load WildRGB-D scene GT frames & camera poses
    z = RemoteSplitZip(PARTS, data_dir)
    nvs = json.loads(z.read("cup/nvs_list.json"))
    types = json.loads(z.read("cup/types.json"))
    hand = set(types.get("hand", []))
    all_val = [s for s in nvs["val"] if s not in hand]
    matched = [s for s in all_val if s == scene_name or s.endswith(scene_name)]
    full_scene = matched[0] if matched else scene_name

    sd = load_wildrgbd_scene(z, full_scene, data_dir / "cup")
    safe_name = full_scene.replace("/", "_")
    k = sd["k"]
    h, w = sd["depth0"].shape
    f0 = float(k[0, 0])

    # 2. Load all .ply files and compute identical GT metric scale from `ref_name`
    raw_methods = {}
    metas = {}
    for name, ply_path in parsed:
        gs, meta = load_ply(ply_path)
        raw_methods[name] = gs.to(device)
        metas[name] = meta
        n_pts = int(squeeze_gs(gs)[0].shape[0])
        LOGGER.info("載入 [%s]: %s (%d Gaussians)", name, ply_path, n_pts)

    ref_gs = raw_methods[ref_name]
    ref_meta = metas[ref_name]
    front0 = object_front_mask(ref_gs, sd["mask0"], f0)
    z_ref = float(squeeze_gs(ref_gs)[0][front0, 2].median().item())
    gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
    scale = float(np.median(gt_d)) / max(z_ref, 1e-4)
    s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)
    LOGGER.info("以 [%s] 計算 GT 公制尺度縮放比 scale = %.4f", ref_name, scale)

    scaled_methods = {name: apply_transform(gs, s_mat) for name, gs in raw_methods.items()}
    gsplat_r = gsplat.GSplatRenderer(color_space=ref_meta.color_space) if renderer_kind == "gsplat" else None

    # 3. Render & score every target angle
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
        for name in method_order:
            pred_rgb, covered = render_target_view(
                scaled_methods[name],
                w2c,
                k,
                w,
                h,
                renderer_kind.lower(),
                metas[name].color_space,
                gsplat_r,
            )
            rec["object"][name] = score_object_mask(pred_rgb, covered, t["rgb"], t["mask"])
            rec["full_frame"][name] = score_full_frame(pred_rgb, covered, t["rgb"])
            row.append(pred_rgb)
        per_target.append(rec)
        rows.append(np.concatenate(row, axis=0))

    cmp_img = output_dir / f"{safe_name}_multi_compare.jpg"
    iio.imwrite(cmp_img, np.concatenate(rows, axis=1), quality=90)
    results = {full_scene: dict(scale=scale, methods=method_order, renderer=renderer_kind, targets=per_target)}
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summarize(results, output_dir, method_order)
    LOGGER.info("多方法對照圖 (由上到下: GT / %s) 已存至: %s", " / ".join(method_order), cmp_img)

    if orbit_video:
        pivot = _estimate_scene_pivot(ref_gs, f0, w, h, object_mask_np=sd["mask0"])
        _render_multi_orbit_mp4(
            methods_gpu=raw_methods,
            method_order=method_order,
            meta=ref_meta,
            pivot=pivot,
            output_path=output_dir / f"{safe_name}_multi_orbit.mp4",
            yaw_range=yaw_range,
            num_frames=num_frames,
            fps=fps,
        )


if __name__ == "__main__":
    main()
