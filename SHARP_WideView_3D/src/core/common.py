"""Shared infrastructure for Fast SHARP Extension (M1-M4) ablation experiments.

Strictly read-only with respect to existing scripts and caches:
- Reads registered photos from data/photos_sharp/
- Reads cached E38-C orbit cameras from results/e38/cam/ and output/e36_page/frames_cam/
- Reads cached Florence-2 specs from data/seg_prompts/auto/
- Writes all new outputs exclusively under results/fast_ext/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import compare_page as cp  # noqa: E402
import e36_side_orbit as so  # noqa: E402
import layered_scene as ls  # noqa: E402
import lift_fill as lf  # noqa: E402
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402
from sharp.utils.gaussians import Gaussians3D  # noqa: E402

OUT_ROOT = ROOT / "work" / "fast_ext"
BASE_FRAMES = ROOT / "output" / "e36_page" / "frames_cam"
CAM_CACHE = ROOT / "work" / "e38" / "cam"
DEFAULT_DEGS = [-12, -9, -6, -3, 0, 3, 6, 9, 12]


def load_photo_meta() -> dict[str, dict[str, Any]]:
    return json.loads((cp.PHOTOS / "intrinsics.json").read_text())


def resolve_stems(prefixes: list[str]) -> list[str]:
    meta = load_photo_meta()
    out = []
    for p in prefixes:
        matches = [k for k in meta if k.startswith(p)]
        for m in matches:
            if m not in out:
                out.append(m)
    return out


def load_photo_and_camera(stem: str) -> dict[str, Any]:
    """Load registered photo, intrinsics, cached E38-C orbit camera, and frame size."""
    meta = load_photo_meta()[stem]
    slug = cp.slug(stem)
    img = np.array(Image.open(cp.PHOTOS / f"{stem}.png").convert("RGB"))
    h, w, f_px = int(meta["h"]), int(meta["w"]), float(meta["f_px"])

    # Match the exact frame dimensions of the cached SHARP / v5 / split_e38_rfix frames
    base_dir = BASE_FRAMES / slug
    if (base_dir / "sharp_4.jpg").exists():
        W, H = Image.open(base_dir / "sharp_4.jpg").size
    else:
        sc = 1280 / max(w, h)
        W, H = round(w * sc), round(h * sc)

    # Exact E38-C camera from cache
    cam_path = CAM_CACHE / f"{slug}.json"
    if not cam_path.exists():
        raise FileNotFoundError(f"Cached E38-C camera missing: {cam_path}")
    cam_json = json.loads(cam_path.read_text())
    P = np.array([*cam_json["P"], cam_json["scale"], *cam_json["g"]], dtype=float)
    orbit_path = base_dir / "orbit.json"
    if orbit_path.exists():
        orb = json.loads(orbit_path.read_text())
        degs = [float(d) for d in orb.get("deg", DEFAULT_DEGS)]
    else:
        degs = [float(d) for d in DEFAULT_DEGS]

    # Auto-detect pure-black letterbox bars (e.g., 64898957 top/bottom bars)
    letterbox = detect_letterbox(img)

    # Load auto Florence-2 spec key
    spec_path = ls.SEG / ls.spec_name(stem)
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}

    K_render = core.intrinsics(f_px * W / w, W / 2.0, H / 2.0)
    return {
        "stem": stem,
        "slug": slug,
        "img": img,
        "w": w,
        "h": h,
        "f_px": f_px,
        "W": W,
        "H": H,
        "K": K_render,
        "P": P,
        "degs": degs,
        "scale": float(cam_json["scale"]),
        "angle_max": float(cam_json.get("angle_max", 12 * float(cam_json["scale"]))),
        "cam_json": cam_json,
        "letterbox": letterbox,
        "letterbox_render": np.asarray(
            Image.fromarray(letterbox.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
        ) > 127,
        "spec": spec,
        "base_dir": base_dir,
    }


def detect_letterbox(img: np.ndarray, thr: int = 8) -> np.ndarray:
    """Detect solid near-black letterbox bars touching top/bottom/left/right borders."""
    h, w = img.shape[:2]
    dark = img.max(axis=2) <= thr
    lb = np.zeros((h, w), dtype=bool)
    # Top rows
    row_dark = dark.mean(axis=1) > 0.98
    y = 0
    while y < h // 3 and row_dark[y]:
        lb[y, :] = True
        y += 1
    # Bottom rows
    y = h - 1
    while y >= h - h // 3 and row_dark[y]:
        lb[y, :] = True
        y -= 1
    # Left cols
    col_dark = dark.mean(axis=0) > 0.98
    x = 0
    while x < w // 3 and col_dark[x]:
        lb[:, x] = True
        x += 1
    # Right cols
    x = w - 1
    while x >= w - w // 3 and col_dark[x]:
        lb[:, x] = True
        x -= 1
    return lb


def orbit_extrinsic(P: np.ndarray, deg: float) -> torch.Tensor:
    return so.cam(P, deg)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert normalized quaternions (N, 4) in (w, x, y, z) convention to rotation matrices (N, 3, 3)."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def ray_elongation_stats(g: Gaussians3D) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-Gaussian (sigma_par, sigma_perp, ratio = sigma_par / sigma_perp) along camera rays.

    sigma_par: 1D std-dev of the 3D ellipsoid projected onto the camera viewing ray p / ||p||.
    sigma_perp: RMS std-dev in the 2D plane orthogonal to the viewing ray.
    A curtain Gaussian bridging foreground and background has sigma_par >> sigma_perp.
    """
    p = g.mean_vectors[0]  # (N, 3)
    s = g.singular_values[0].clamp(min=1e-7)  # (N, 3)
    R = quat_to_rotmat(g.quaternions[0])  # (N, 3, 3), columns are principal axes
    v = F.normalize(p, dim=-1)  # (N, 3)
    # Projection of viewing ray onto each principal axis: R^T v
    proj = torch.einsum("nji,nj->ni", R, v)  # (N, 3)
    var_par = ((s * proj) ** 2).sum(dim=-1)
    var_tot = (s ** 2).sum(dim=-1)
    var_perp = (0.5 * (var_tot - var_par)).clamp(min=1e-14)
    sigma_par = torch.sqrt(var_par.clamp(min=1e-14))
    sigma_perp = torch.sqrt(var_perp)
    ratio = sigma_par / sigma_perp.clamp(min=1e-7)
    return sigma_par, sigma_perp, ratio


def single_pass_sharp(model, img: np.ndarray, f_px: float) -> tuple[Gaussians3D, torch.Tensor]:
    """Run SHARP once (fp32 + GPU Jacobi) and return (g0, d0_1536)."""
    store = core.capture_monodepth(model)
    g0 = core.predict(model, img, f_px)
    d0 = store["depth"].clone()
    return g0, d0


def render_orbit_frames(
    g: Gaussians3D,
    info: dict[str, Any],
    keep_mask_render: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Render all orbit frames for a 3DGS scene. Returns (rgb_list, alpha_list, depth_list)."""
    W, H, K, P, degs = info["W"], info["H"], info["K"], info["P"], info["degs"]
    lb = info["letterbox_render"]
    rgbs, alphas, depths = [], [], []
    with torch.no_grad():
        for d in degs:
            col, al, dep = lf.render_full(g, K, orbit_extrinsic(P, d), W, H)
            rgb = rf.to_u8(col)
            al_np = al.cpu().numpy()
            dep_np = dep.cpu().numpy()
            if lb.any():
                rgb[lb] = 0
                al_np[lb] = 1.0
            rgbs.append(rgb)
            alphas.append(al_np)
            depths.append(dep_np)
    return rgbs, alphas, depths


# -----------------------------------------------------------------------------
# Evaluation metrics (exact definitions matching e38_blursrc.py & e38_blurarea.py)
# -----------------------------------------------------------------------------
def _lap_energy(arr: np.ndarray) -> np.ndarray:
    g = arr.astype(np.float32).mean(axis=2)
    return np.abs(g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1])


def detail_ratio(frame: np.ndarray, photo_resized: np.ndarray, letterbox: np.ndarray | None = None) -> float:
    """Laplacian detail energy ratio of frame vs photo on valid non-black pixels (same as e38_blursrc.py)."""
    valid_f = frame.max(axis=2) > 8
    valid_p = photo_resized.max(axis=2) > 8
    if letterbox is not None:
        valid_f = valid_f & ~letterbox
        valid_p = valid_p & ~letterbox
    lf_e = _lap_energy(frame)[valid_f[1:-1, 1:-1]]
    lp_e = _lap_energy(photo_resized)[valid_p[1:-1, 1:-1]]
    if lf_e.size == 0 or lp_e.size == 0:
        return float("nan")
    return float(lf_e.mean() / max(lp_e.mean(), 1e-6))


def psnr_valid(frame: np.ndarray, photo_resized: np.ndarray, letterbox: np.ndarray | None = None) -> float:
    """PSNR (dB) on non-letterbox pixels."""
    diff = frame.astype(np.float32) - photo_resized.astype(np.float32)
    if letterbox is not None and (~letterbox).any():
        mse = float((diff[~letterbox] ** 2).mean())
    else:
        mse = float((diff ** 2).mean())
    return float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6)))


def smeared_pct(frame: np.ndarray, photo_resized: np.ndarray, tile: int = 16) -> float:
    """Share (%) of frame that is smeared relative to photo baseline (exact e38_blurarea.py formula)."""
    H, W = photo_resized.shape[:2]
    w2, h2 = W // 2, H // 2
    ph = np.asarray(Image.fromarray(photo_resized).resize((w2, h2), Image.BILINEAR))
    fr = np.asarray(Image.fromarray(frame).resize((w2, h2), Image.BILINEAR))

    def _tiles(a: np.ndarray):
        l = _lap_energy(a)
        hh, ww = (l.shape[0] // tile) * tile, (l.shape[1] // tile) * tile
        e = l[:hh, :ww].reshape(hh // tile, tile, ww // tile, tile).mean((1, 3))
        v = a[1:hh + 1, 1:ww + 1].max(2).reshape(hh // tile, tile, ww // tile, tile).mean((1, 3)) > 10
        return e, v

    pe, pv = _tiles(ph)
    if not pv.any():
        return 0.0
    ref = float(np.median(pe[pv & (pe > np.percentile(pe[pv], 30))]))
    base = float((pe[pv] < 0.2 * ref).mean())
    fe, fv = _tiles(fr)
    if not fv.any():
        return 0.0
    return float(100.0 * (float((fe[fv] < 0.2 * ref).mean()) - base))


def evaluate_frames(
    frames: list[np.ndarray],
    info: dict[str, Any],
    alphas: list[np.ndarray] | None = None,
    density_holes: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute full metrics for 9 orbit frames (0=-max, 4=0 deg, 8=+max)."""
    W, H = info["W"], info["H"]
    lb = info["letterbox_render"]
    valid = ~lb
    ph_res = np.asarray(Image.fromarray(info["img"]).resize((W, H), Image.LANCZOS))

    f0 = frames[4]
    f_neg = frames[0]
    f_pos = frames[8]

    psnr0 = psnr_valid(f0, ph_res, lb)
    det0 = detail_ratio(f0, ph_res, lb)
    det_neg = detail_ratio(f_neg, ph_res, lb)
    det_pos = detail_ratio(f_pos, ph_res, lb)

    sm0 = smeared_pct(f0, ph_res)
    sm_neg = smeared_pct(f_neg, ph_res)
    sm_pos = smeared_pct(f_pos, ph_res)

    # Hole % at max angles:
    # - alpha_hole_%: true rendered alpha < 0.5 (or near-black pixels if alpha unavailable)
    # - density_hole_%: surface point density hole (when provided)
    if alphas is not None:
        h_neg = float(100.0 * ((alphas[0] < 0.5) & valid).sum() / max(valid.sum(), 1))
        h_pos = float(100.0 * ((alphas[8] < 0.5) & valid).sum() / max(valid.sum(), 1))
    else:
        # For pre-rendered JPG baselines (v5, split_e38_rfix), measure pure-black empty pixels
        h_neg = float(100.0 * ((f_neg.max(axis=2) <= 4) & valid).sum() / max(valid.sum(), 1))
        h_pos = float(100.0 * ((f_pos.max(axis=2) <= 4) & valid).sum() / max(valid.sum(), 1))

    res = {
        "psnr_0": round(psnr0, 2),
        "detail_0": round(det0, 3),
        "detail_neg": round(det_neg, 3),
        "detail_pos": round(det_pos, 3),
        "detail_max_avg": round(0.5 * (det_neg + det_pos), 3),
        "smeared_0_%": round(sm0, 2),
        "smeared_neg_%": round(sm_neg, 2),
        "smeared_pos_%": round(sm_pos, 2),
        "smeared_max_avg_%": round(0.5 * (sm_neg + sm_pos), 2),
        "hole_neg_%": round(h_neg, 2),
        "hole_pos_%": round(h_pos, 2),
        "hole_max_avg_%": round(0.5 * (h_neg + h_pos), 2),
    }
    if density_holes is not None:
        dh_neg = float(100.0 * (density_holes[0] & valid).sum() / max(valid.sum(), 1))
        dh_pos = float(100.0 * (density_holes[8] & valid).sum() / max(valid.sum(), 1))
        res["density_hole_max_avg_%"] = round(0.5 * (dh_neg + dh_pos), 2)
    return res
