"""Evaluate SHARP Baseline vs CVPDL Multi-View (and optional sharp-side-completion .ply)
on the EXACT same WildRGB-D cup validation scenes used by sharp-side-completion.

Protocol parity with jameshsu1973/sharp-side-completion:
  - Streams only needed frames from HuggingFace WildRGB-D via RemoteSplitZip (no 139 GB download).
  - Selects the same val split (no hand scenes), input = frame 0, target frames at ~15/30/45/60/90/120/180 deg.
  - Scales all methods to GT metric depth using the identical median ratio on frame 0's visible object surface.
  - Reports BOTH:
      1. Object-mask metrics (identical to sharp-side-completion's README table: PSNR / SSIM / LPIPS / DISTS / coverage)
      2. Full-frame metrics (evaluates whole scene including background disocclusion where CVPDL shines!)
  - Supports --renderer gsplat (true 3DGS) OR --renderer preview (matches sharp-side-completion's z-buffer preview).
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
import piq
import torch
from PIL import Image
from scipy import ndimage

from sharp.cli.predict import predict_image
from sharp.utils import gsplat
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import Gaussians3D, apply_transform, load_ply, save_ply

from cvpdl_utils import (
    build_intrinsics,
    render_zbuffer_preview,
    squeeze_gs,
)
from remote_zip import RemoteSplitZip
from run_multiview_pipeline import _load_sharp_predictor, run_multiview_pipeline

LOGGER = logging.getLogger(__name__)

TARGET_ANGLES = [15, 30, 45, 60, 90, 120, 180]
ANGLE_TOL = 7.5
PARTS = ["cup.z01", "cup.z02", "cup.z03", "cup.zip"]


# ---------------------------------------------------------------------------
# WildRGB-D scene loading (identical pose & target selection to sharp-side-completion)
# ---------------------------------------------------------------------------
def angle_tolerance(target_angle: float) -> float:
    """±7.5° for the original 15°+ targets; tighter for small angles so 5° never picks the input frame."""
    return ANGLE_TOL if target_angle >= 15 else max(1.0, 0.3 * float(target_angle))


def load_wildrgbd_scene(z: RemoteSplitZip, scene: str, cache: Path, target_angles: list[float] | None = None) -> dict:
    root = f"cup/{scene}"
    meta = json.loads(z.read(f"{root}/metadata"))
    k = np.array(meta["K"]).reshape(3, 3).T  # stored column-major
    poses = {}
    for line in z.read(f"{root}/cam_poses.txt").decode().splitlines():
        vals = line.split()
        if len(vals) == 17:
            poses[int(vals[0])] = np.array(vals[1:], float).reshape(4, 4)  # C2W, OpenCV

    def fetch_frame(kind: str, fid: int) -> np.ndarray:
        path = cache / scene / kind / f"{fid:05d}.png"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(f"{root}/{kind}/{fid:05d}.png"))
        return np.asarray(Image.open(path))

    fid0 = min(poses)
    depth0 = fetch_frame("depth", fid0).astype(np.float32) / 1000.0
    mask0 = fetch_frame("masks", fid0) > 127
    ys, xs = np.nonzero(mask0 & (depth0 > 0))
    zc = depth0[ys, xs]
    pts_cam = np.stack([(xs - k[0, 2]) * zc / k[0, 0], (ys - k[1, 2]) * zc / k[1, 1], zc], 1)
    center = np.median(pts_cam @ poses[fid0][:3, :3].T + poses[fid0][:3, 3], axis=0)

    def view_dir(fid):
        d = poses[fid][:3, 3] - center
        return d / np.linalg.norm(d)

    d0 = view_dir(fid0)
    angles = {fid: float(np.degrees(np.arccos(np.clip(view_dir(fid) @ d0, -1, 1)))) for fid in poses}
    targets = []
    for a in target_angles or TARGET_ANGLES:
        fid, ang = min(((f, x) for f, x in angles.items() if f != fid0), key=lambda kv: abs(kv[1] - a))
        if abs(ang - a) <= angle_tolerance(a):
            targets.append(dict(target_angle=a, angle=ang, fid=fid))

    input_png = cache / scene / "rgb" / f"{fid0:05d}.png"
    rgb0 = fetch_frame("rgb", fid0)
    for t in targets:
        t["rgb"] = fetch_frame("rgb", t["fid"])
        t["mask"] = fetch_frame("masks", t["fid"]) > 127
        t["rel"] = np.linalg.inv(poses[t["fid"]]) @ poses[fid0]  # input cam -> target cam (W2C)

    return dict(
        scene=scene,
        k=k,
        input_png=input_png,
        rgb0=rgb0,
        depth0=depth0,
        mask0=mask0,
        targets=targets,
    )


def object_front_mask(g: Gaussians3D, mask: np.ndarray, f_px: float, tol: float = 0.06) -> torch.Tensor:
    """Identify Gaussians on the visible front surface of the GT object mask (for GT metric scaling)."""
    h, w = mask.shape
    xyz, _, _, _, op = squeeze_gs(g)
    dev = xyz.device
    m_t = torch.from_numpy(mask).to(dev)
    z = xyz[:, 2].clamp(min=1e-4)
    u = (f_px * xyz[:, 0] / z + w / 2.0).long()
    v = (f_px * xyz[:, 1] / z + h / 2.0).long()
    inb = (xyz[:, 2] > 1e-4) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u_c, v_c = u.clamp(0, w - 1), v.clamp(0, h - 1)
    in_mask = inb & m_t[v_c, u_c] & (op > 0.1)

    cell = 4
    gw, gh = (w + cell - 1) // cell, (h + cell - 1) // cell
    idx = (v_c // cell) * gw + (u_c // cell)
    zb = torch.full((gw * gh,), float("inf"), device=dev)
    zb.scatter_reduce_(0, idx[in_mask], xyz[in_mask, 2], reduce="amin")
    zf = zb[idx]
    med = xyz[in_mask, 2].median()
    return in_mask & (xyz[:, 2] <= zf + tol * med)


# ---------------------------------------------------------------------------
# Rendering & Metrics
# ---------------------------------------------------------------------------
METRIC_DEV = torch.device("cpu")
_LPIPS = None
_DISTS = None


def _get_perceptual_nets():
    global _LPIPS, _DISTS
    if _LPIPS is None:
        _LPIPS = piq.LPIPS(reduction="none").to(METRIC_DEV)
        _DISTS = piq.DISTS(reduction="none").to(METRIC_DEV)
    return _LPIPS, _DISTS


def _score_tensors(p: torch.Tensor, g: torch.Tensor, coverage: float) -> dict:
    lpips_net, dists_net = _get_perceptual_nets()
    if min(p.shape[-2:]) < 162:
        sc = 162.0 / min(p.shape[-2:])
        p = torch.nn.functional.interpolate(p, scale_factor=sc, mode="bilinear", align_corners=False)
        g = torch.nn.functional.interpolate(g, scale_factor=sc, mode="bilinear", align_corners=False)
    p = p.clamp(0.0, 1.0)
    g = g.clamp(0.0, 1.0)
    mse = float(((p - g) ** 2).mean().item())
    return dict(
        psnr=10.0 * float(np.log10(1.0 / max(mse, 1e-10))),
        ssim=float(piq.ssim(p, g, data_range=1.0).item()),
        lpips=float(lpips_net(p, g).item()),
        dists=float(dists_net(p, g).item()),
        coverage=float(coverage),
    )


def score_object_mask(pred: np.ndarray, covered: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """Object-masked metrics identical to sharp-side-completion/pipeline/eval_wildrgbd.py."""
    m = ndimage.binary_dilation(mask, iterations=3)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return dict(psnr=0.0, ssim=0.0, lpips=1.0, dists=1.0, coverage=0.0)
    y0, y1 = max(0, int(ys.min()) - 8), min(m.shape[0], int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(m.shape[1], int(xs.max()) + 9)

    def prep(img):
        t = torch.from_numpy(img[y0:y1, x0:x1].copy()).float().div(255.0).permute(2, 0, 1)[None].to(METRIC_DEV)
        mm = torch.from_numpy(m[y0:y1, x0:x1]).to(METRIC_DEV)
        return torch.where(mm, t, torch.ones_like(t))

    return _score_tensors(prep(pred), prep(gt), float(covered[mask].mean()))


def score_full_frame(pred: np.ndarray, covered: np.ndarray, gt: np.ndarray) -> dict:
    """Full-frame metrics evaluating both foreground object and repaired background."""
    # Downscale very high-res frames to max 512 on long side for fast CPU LPIPS/DISTS
    h, w = gt.shape[:2]
    if max(h, w) > 512:
        sc = 512.0 / max(h, w)
        nh, nw = int(round(h * sc)), int(round(w * sc))
        pred_r = cv2.resize(pred, (nw, nh), interpolation=cv2.INTER_AREA)
        gt_r = cv2.resize(gt, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        pred_r, gt_r = pred, gt

    p = torch.from_numpy(pred_r.copy()).float().div(255.0).permute(2, 0, 1)[None].to(METRIC_DEV)
    g = torch.from_numpy(gt_r.copy()).float().div(255.0).permute(2, 0, 1)[None].to(METRIC_DEV)
    return _score_tensors(p, g, float(covered.mean()))


@torch.no_grad()
def render_target_view(
    gs_gpu: Gaussians3D,
    w2c: torch.Tensor,
    k_np: np.ndarray,
    w: int,
    h: int,
    renderer_kind: str,
    color_space: str,
    gsplat_renderer=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render target view returning (rgb_u8 HxWx3, covered_bool HxW)."""
    device = gs_gpu.mean_vectors.device
    intr = build_intrinsics(
        float(k_np[0, 0]), w, h, device, cx=float(k_np[0, 2]), cy=float(k_np[1, 2])
    )
    intr[1, 1] = float(k_np[1, 1])

    if renderer_kind == "gsplat":
        out = gsplat_renderer(
            gs_gpu,
            extrinsics=w2c[None],
            intrinsics=intr[None],
            image_width=w,
            image_height=h,
        )
        rgb_u8 = (out.color[0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
        alpha = out.alpha[0].squeeze().detach().cpu().numpy()
        covered = alpha > 0.5
        return rgb_u8, covered

    # preview z-buffer renderer (matches sharp-side-completion)
    white_t, _, alpha_t = render_zbuffer_preview(
        gs_gpu, intr, w, h, extrinsics=w2c, min_opacity=0.3, bg=1.0, color_space=color_space
    )
    return white_t.numpy(), (alpha_t.numpy() > 0.5)


def summarize(results: dict, out_dir: Path, method_names: list[str], target_angles: list[float] | None = None) -> None:
    if target_angles is None:
        seen = {r["target_angle"] for s in results.values() for r in s["targets"]}
        target_angles = sorted(seen) if seen else TARGET_ANGLES

    def build_table(scope_key: str, title: str) -> list[str]:
        lines = [
            f"### {title}",
            "",
            "| target angle | n | method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | coverage ↑ |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for a in target_angles:
            recs = [r for s in results.values() for r in s["targets"] if r["target_angle"] == a]
            if not recs:
                continue
            for name in method_names:
                valid = [r[scope_key][name] for r in recs if name in r[scope_key]]
                if not valid:
                    continue
                mean = {m: float(np.mean([v[m] for v in valid])) for m in ("psnr", "ssim", "lpips", "dists", "coverage")}
                lines.append(
                    f"| {a}° | {len(valid)} | {name} | {mean['psnr']:.2f} | {mean['ssim']:.3f} | "
                    f"{mean['lpips']:.3f} | {mean['dists']:.3f} | {mean['coverage']:.2f} |"
                )
        lines.append("")
        return lines

    md = "\n".join(
        build_table("object", "Object-Mask Metrics (Same Protocol as sharp-side-completion)")
        + build_table("full_frame", "Full-Frame Metrics (Includes Background Disocclusion)")
    )
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


@click.command()
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None, help="SHARP 權重 .pt（未填則用官方預設）")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("data/wildrgbd"), show_default=True)
@click.option("--scenes", type=int, default=2, show_default=True, help="未指定 --scene-names 時取前 N 個 val 場景")
@click.option("--scene-names", type=str, default=None, help="指定特定場景名稱，例如 scene_019,scene_025（對應 sharp-side-completion README 範例）")
@click.option("--prepare-only", is_flag=True, help="僅下載並匯出 WildRGB-D 場景原圖、focal_px 與目標視角，不跑推論")
@click.option(
    "--inpaint-backend",
    type=click.Choice(["lama", "sdxl", "flux", "gemini", "manual"], case_sensitive=False),
    default="lama",
    show_default=True,
)
@click.option("--manual-inpaint-root", type=click.Path(file_okay=False, path_type=Path), default=None, help="backend=manual 時的根資料夾（子資料夾為場景名）")
@click.option("--inpaint-prompt", type=str, default=None, help="選配自訂 Inpainting prompt (sdxl/flux/gemini)")
@click.option("--inpaint-neg-prompt", type=str, default=None, help="選配負向 prompt (sdxl)")
@click.option("--inpaint-steps", type=int, default=None, help="選配 Diffusion 去噪步數 (sdxl/flux)")
@click.option("--inpaint-guidance", type=float, default=None, help="選配 Diffusion guidance scale (sdxl/flux)")
@click.option("--gemini-model", type=str, default="gemini-2.5-flash-image", show_default=True)
@click.option("--gemini-api-key", type=str, default=None, help="Gemini API key（未填則讀 GEMINI_API_KEY）")
@click.option(
    "--view-mode",
    type=click.Choice(["anchors", "orbit"], case_sensitive=False),
    default="orbit",
    show_default=True,
    help="CVPDL 修補視角模式：anchors (平移 4 極端視角) 或 orbit (繞物體水平角度)",
)
@click.option("--max-disparity", type=float, default=0.25, show_default=True)
@click.option("--orbit-yaws", type=str, default="-30,30,-60,60", show_default=True)
@click.option("--sort-by-angle/--keep-yaw-order", default=True, show_default=True, help="orbit 模式自動依 |yaw| 由小角度到大角度修補")
@click.option("--steps", type=int, default=150, show_default=True)
@click.option("--front-dedup-ratio", type=float, default=0.03, show_default=True, help="貼近原圖正面可見表面去重比例（0.03 = 物體高度 3%，設 0 關閉）")
@click.option("--protect-front-surface/--no-protect-front-surface", default=True, show_default=True)
@click.option("--protect-front-opacity/--no-protect-front-opacity", default=True, show_default=True)
@click.option(
    "--renderer",
    "renderer_kind",
    type=click.Choice(["gsplat", "preview"], case_sensitive=False),
    default="gsplat",
    show_default=True,
    help="gsplat: 真正 3DGS 光柵化 | preview: 與 sharp-side-completion 相同的點雲 z-buffer",
)
@click.option(
    "--side-completion-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="選配：sharp-side-completion 輸出目錄（讀取 <scene>/completed.ply 同場三方對比）",
)
def main(
    sharp_ckpt: Path | None,
    output_dir: Path,
    data_dir: Path,
    scenes: int,
    scene_names: str | None,
    prepare_only: bool,
    inpaint_backend: str,
    manual_inpaint_root: Path | None,
    inpaint_prompt: str | None,
    inpaint_neg_prompt: str | None,
    inpaint_steps: int | None,
    inpaint_guidance: float | None,
    gemini_model: str,
    gemini_api_key: str | None,
    view_mode: str,
    max_disparity: float,
    orbit_yaws: str,
    sort_by_angle: bool,
    steps: int,
    front_dedup_ratio: float,
    protect_front_surface: bool,
    protect_front_opacity: bool,
    renderer_kind: str,
    side_completion_dir: Path | None,
):
    logging_utils.configure(logging.INFO)
    output_dir.mkdir(parents=True, exist_ok=True)
    z = RemoteSplitZip(PARTS, data_dir)
    nvs = json.loads(z.read("cup/nvs_list.json"))
    types = json.loads(z.read("cup/types.json"))
    hand = set(types.get("hand", []))
    all_val = [s for s in nvs["val"] if s not in hand]

    if scene_names:
        wanted = [s.strip() for s in scene_names.split(",") if s.strip()]
        selected = [s for s in all_val if any(s.endswith(w) or s == w for w in wanted)]
        if not selected:
            # Allow direct exact names even if formatted differently
            selected = wanted
    else:
        selected = all_val[:scenes]

    LOGGER.info("評測 WildRGB-D cup 場景 (%d): %s", len(selected), selected)

    if prepare_only:
        for scene in selected:
            sd = load_wildrgbd_scene(z, scene, data_dir / "cup")
            safe_name = scene.replace("/", "_")
            s_out = output_dir / safe_name
            s_out.mkdir(parents=True, exist_ok=True)
            info = {
                "scene": scene,
                "input_png": str(sd["input_png"]),
                "focal_px": float(sd["k"][0, 0]),
                "K": sd["k"].tolist(),
                "targets": [
                    {"target_angle": t["target_angle"], "angle": round(t["angle"], 2), "fid": t["fid"]}
                    for t in sd["targets"]
                ],
            }
            (s_out / "scene_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            LOGGER.info("已匯出 %s -> %s (f_px=%.1f)", scene, sd["input_png"], sd["k"][0, 0])
        return

    if not torch.cuda.is_available():
        LOGGER.error("執行推論與評測需要 CUDA GPU。")
        raise SystemExit(1)

    device = torch.device("cuda")
    sharp_pair = _load_sharp_predictor(sharp_ckpt, device, use_fp16=True)
    yaws = [float(x.strip()) for x in orbit_yaws.split(",") if x.strip()]

    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    method_order = ["sharp", "cvpdl"]
    if side_completion_dir is not None:
        method_order.append("side_completion")

    for scene in selected:
        if scene in results:
            LOGGER.info("跳過已完成場景: %s", scene)
            continue

        t0 = time.time()
        sd = load_wildrgbd_scene(z, scene, data_dir / "cup")
        if not sd["targets"]:
            LOGGER.warning("%s 無符合角度的目標影格，跳過。", scene)
            continue

        safe_name = scene.replace("/", "_")
        scene_out = output_dir / safe_name
        scene_out.mkdir(parents=True, exist_ok=True)
        k = sd["k"]
        h, w = sd["depth0"].shape
        f0 = float(k[0, 0])

        # 1. Baseline SHARP prediction on frame 0 with exact GT focal length
        sharp_pair[0].to(device)
        g0 = predict_image(sharp_pair[1], sd["rgb0"], f0, device)
        base_ply = scene_out / f"{safe_name}_sharp.ply"
        save_ply(g0.to("cpu"), f0, (h, w), base_ply)
        _, orig_meta = load_ply(base_ply)

        # 2. Run CVPDL Multi-View Pipeline
        manual_dir = (manual_inpaint_root / safe_name) if manual_inpaint_root is not None else None
        g_cvpdl, _ = run_multiview_pipeline(
            orig_gs_gpu=g0,
            orig_meta=orig_meta,
            output_dir=scene_out / "cvpdl",
            sharp_ckpt=sharp_ckpt,
            inpaint_backend=inpaint_backend.lower(),
            manual_inpaint_dir=manual_dir,
            inpaint_prompt=inpaint_prompt,
            inpaint_neg_prompt=inpaint_neg_prompt,
            inpaint_steps=inpaint_steps,
            inpaint_guidance=inpaint_guidance,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            view_mode=view_mode.lower(),
            max_disparity=max_disparity,
            orbit_yaws=yaws,
            sort_by_angle=sort_by_angle,
            object_mask_np=sd["mask0"],
            steps=steps,
            front_dedup_ratio=front_dedup_ratio,
            protect_front_surface=protect_front_surface,
            protect_front_opacity=protect_front_opacity,
            render_video=False,
            stem=safe_name,
            sharp_net_and_wrapper=sharp_pair,
        )

        # 3. Align all compared models to GT metric depth using identical scale factor
        front0 = object_front_mask(g0, sd["mask0"], f0)
        z_sharp = float(squeeze_gs(g0)[0][front0, 2].median().item())
        gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / max(z_sharp, 1e-4)
        s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)

        methods = {
            "sharp": apply_transform(g0, s_mat),
            "cvpdl": apply_transform(g_cvpdl, s_mat),
        }

        if side_completion_dir is not None:
            sc_ply = side_completion_dir / safe_name / "completed.ply"
            if not sc_ply.exists():
                sc_ply = side_completion_dir / scene / "completed.ply"
            if sc_ply.exists():
                sc_gs, _ = load_ply(sc_ply)
                methods["side_completion"] = apply_transform(sc_gs.to(device), s_mat)
            else:
                LOGGER.warning("找不到 sharp-side-completion 的 %s，此場景僅評 sharp 與 cvpdl。", sc_ply)

        gsplat_renderer = gsplat.GSplatRenderer(color_space=orig_meta.color_space) if renderer_kind == "gsplat" else None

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
            for mname, gs_m in methods.items():
                pred_rgb, covered = render_target_view(
                    gs_m, w2c, k, w, h, renderer_kind.lower(), orig_meta.color_space, gsplat_renderer
                )
                rec["object"][mname] = score_object_mask(pred_rgb, covered, t["rgb"], t["mask"])
                rec["full_frame"][mname] = score_full_frame(pred_rgb, covered, t["rgb"])
                row.append(pred_rgb)
            per_target.append(rec)
            rows.append(np.concatenate(row, axis=0))  # GT / SHARP / CVPDL (/ side_completion) stacked vertically

        iio.imwrite(output_dir / f"{safe_name}_compare.jpg", np.concatenate(rows, axis=1), quality=88)
        results[scene] = dict(scale=scale, targets=per_target, seconds=round(time.time() - t0, 1))
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        LOGGER.info("%s 完成 (scale=%.3f, %d targets, %.1fs)", scene, scale, len(per_target), time.time() - t0)

        del g0, g_cvpdl, methods
        torch.cuda.empty_cache()

    summarize(results, output_dir, method_order)


if __name__ == "__main__":
    main()
