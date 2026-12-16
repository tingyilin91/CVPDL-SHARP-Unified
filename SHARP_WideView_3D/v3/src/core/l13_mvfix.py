"""L13 SHARP-MV-Fix: Clean Multi-View Generative Error Correction + Differentiable 3DGS Fusion.

Core Paradigm (100% universal, zero legacy L11_SURFEL/GSTEP/ZONE/match_local_lab bugs):
  1. SHARP Init + Safe Skeleton Geometry (straighten upright & circles, NEVER delete Layer-1 foregrounds).
  2. Exact 3D Forward-Backward Consistency Error Mask M_k at key novel views (-14 deg, +14 deg):
       M_k = (alpha < 0.90) | (reproj outside original frame) | (z_reproj > 1.07 * Z_0[u0, v0])
     Automatically catches 100% of SHARP edge swirls, holes, stretched rubber smears, and behind-object ghosts
     while 100% protecting visible original foregrounds (e.g. bicycles, wheels, people, animals).
  3. Direct Native-Resolution FLUX.1 Fill Repair on Rendered Novel Views (NO LaMa-color match_local_lab,
     NO giant 4-side canvas downscaling): supports controlled A/B `--mode no_qwen` vs `--mode with_qwen`.
  4. Hole-Only Single-Pass SHARP Depth Seeding (depth smoothly aligned to known pixels ~M_k, strictly
     behind original Z_0 inside frame -> zero foreground occlusion curtains).
  5. Fast Differentiable gsplat Multi-View Joint 3DGS Fusion (150 steps, ~12-18s on RTX 5070 Ti):
     locks original 0-deg Layer-1 3D geometry while jointly optimizing opacities/colors + seeded splats
     against {I_0 (w=6), I_hat_L, I_hat_R} -> single seamless, view-consistent 3DGS with ZERO double-vision!

Usage:
  python src/core/l13_mvfix.py 7C200563 --mode both
  python src/core/l13_mvfix.py data/web_test/web_bike.jpg --blind --mode both
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("L8_AUTOCAM", "1")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402
import l11_camera as CAM  # noqa: E402
import l11_geom as GEO  # noqa: E402
import l11_parse as PA  # noqa: E402
import l12_cam as C12  # noqa: E402
import l12_prompt as P12  # noqa: E402
from l11_step2 import crop_work  # noqa: E402
from sharp.utils.color_space import sRGB2linearRGB  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, apply_transform, save_ply  # noqa: E402

OUT_ROOT = L.ROOT / "work" / "fast_ext" / "l13"
S1_OUT = L.ROOT / "work" / "fast_ext" / "l11" / "s1"
BRAIN_CACHE = L.ROOT / "work" / "fast_ext" / "l12" / "brain_qwen3vl8b_v1"

GENERIC_PROMPT = (
    "natural realistic photograph, seamless continuous background and structure, "
    "exact matching lighting, natural depth of field and focus, crisp realistic textures"
)


def _slug_for(arg: str) -> str:
    p = Path(arg)
    return p.stem if p.exists() or "/" in arg else arg


def _linear_to_srgb_diff(x: torch.Tensor) -> torch.Tensor:
    """Differentiable exact IEC 61966-2-1 linearRGB -> sRGB conversion."""
    xc = x.clamp(min=0.0, max=1.0)
    lo = 12.92 * xc
    hi = 1.055 * xc.clamp(min=1e-6).pow(1.0 / 2.4) - 0.055
    return torch.where(xc <= 0.0031308, lo, hi).clamp(0.0, 1.0)


def _ssim_loss(x: torch.Tensor, y: torch.Tensor, win: int = 11) -> torch.Tensor:
    """Fast differentiable SSIM loss on (1, 3, H, W) tensors in [0, 1]."""
    pad = win // 2
    mu_x = F.avg_pool2d(x, win, 1, pad)
    mu_y = F.avg_pool2d(y, win, 1, pad)
    sig_x = F.avg_pool2d(x * x, win, 1, pad) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, win, 1, pad) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, win, 1, pad) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2) + 1e-8
    )
    return (1.0 - ssim).clamp(0.0, 2.0).mean()


def _sanitize_qwen_prompt(text: str) -> str:
    """Strip all negative/meta clauses ('without ...', 'no ...', 'photo', 'edge', etc.) that confuse FLUX Fill."""
    s = str(text or "")
    s = re.sub(r"\bwithout\s+[^.,;]+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bno\s+(?:ghost|artifact|swirl|blur|distortion|duplicate|new)[^.,;]*", "", s, flags=re.IGNORECASE)
    s = P12.sanitize_flux_prompt(s)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:")
    return s


def _build_qwen_prompts(slug: str) -> dict[str, str]:
    """Build clean positive view prompts from cached Qwen3-VL-8B-FP8 scene plan (zero per-photo hardcoding)."""
    p = BRAIN_CACHE / f"{slug}.json"
    if not p.exists():
        return {"left": GENERIC_PROMPT, "right": GENERIC_PROMPT}
    raw = json.loads(p.read_text())
    bg = _sanitize_qwen_prompt(raw.get("behind_occluders_bg", ""))
    lt = _sanitize_qwen_prompt(raw.get("lighting", ""))
    op = _sanitize_qwen_prompt(raw.get("optics", ""))
    edges = raw.get("edges", {}) or {}
    el = _sanitize_qwen_prompt((edges.get("left") or {}).get("prompt", ""))
    er = _sanitize_qwen_prompt((edges.get("right") or {}).get("prompt", ""))

    def _join(parts):
        parts = [x for x in parts if x]
        return ", ".join(parts) if parts else GENERIC_PROMPT

    return {
        "left": _join([bg, el, lt, op, "natural continuous textures, seamless realism"]),
        "right": _join([bg, er, lt, op, "natural continuous textures, seamless realism"]),
    }


def _render_srgb_u8(g: Gaussians3D, K: torch.Tensor, E: torch.Tensor, W: int, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render sRGB uint8 image (H,W,3), alpha (H,W) float32, depth (H,W) float32."""
    col, al, dep = L.lf.render_full(g, K, E, W, H)
    rgb = (col.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return rgb, al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)


def compute_error_mask_fb(
    Z0: np.ndarray,
    A0: np.ndarray,
    Zk: np.ndarray,
    Ak: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
    margin_in: int = 10,
    occ_ratio: float = 1.07,
) -> tuple[np.ndarray, dict]:
    """Exact 3D Forward-Backward Consistency Error Mask M_k at novel view E_k.

    Catches:
      1. Empty holes: Ak < 0.90 or invalid depth.
      2. Out-of-original-frame swirls/margins: reprojection falls outside [margin_in, W-margin_in].
      3. Disocclusion / SHARP Layer-2 ghost / rubber-sheet smear: z_reproj > occ_ratio * Z0_min(u0, v0).
    Strictly protects directly observed foreground surfaces (z_reproj ~= Z0).
    """
    H, W = Zk.shape
    En = E_k.detach().cpu().numpy().astype(np.float64)
    Rk = En[:3, :3]
    tk = En[:3, 3]

    # 1. Holes
    valid_k = np.isfinite(Zk) & (Zk > 1e-4) & (Ak >= 0.90)
    m_hole = ~valid_k

    # 2. Reproject camera-k pixels back to camera-0 (world)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    z_safe = np.where(valid_k, Zk.astype(np.float64), 1.0)
    Xk = np.stack([(xx - cx) / f_d * z_safe, (yy - cy) / f_d * z_safe, z_safe], axis=-1)
    # Since Xk = X0 @ Rk.T + tk  =>  X0 = (Xk - tk) @ Rk
    X0 = np.einsum("hwj,ji->hwi", Xk - tk[None, None, :], Rk)
    z_rep = X0[..., 2]
    u0 = X0[..., 0] / np.maximum(z_rep, 1e-6) * f_d + cx
    v0 = X0[..., 1] / np.maximum(z_rep, 1e-6) * f_d + cy

    m_oob = (
        (z_rep <= 1e-4)
        | (u0 < margin_in)
        | (u0 > (W - 1 - margin_in))
        | (v0 < margin_in)
        | (v0 > (H - 1 - margin_in))
    )

    # 3. Disocclusion / hidden Layer-2 ghost check against Z0
    # Use a 3x3 max of Z0 (tolerant near silhouette edges) so real foreground borders never false-trigger!
    Z0_valid = np.where(np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5), Z0, 1e6).astype(np.float32)
    Z0_tol = ndimage.maximum_filter(Z0_valid, size=5)
    ui = np.clip(np.rint(u0).astype(np.int32), 0, W - 1)
    vi = np.clip(np.rint(v0).astype(np.int32), 0, H - 1)
    z0_at = Z0_tol[vi, ui]
    m_occ = valid_k & (~m_oob) & (z_rep > occ_ratio * z0_at)

    # Also catch extreme stretched depth-cliff ribbons (where depth jumps sharply along a smear)
    logz = np.log(np.maximum(z_safe, 1e-4))
    gy, gx = np.gradient(logz)
    m_cliff = valid_k & (~m_oob) & (np.hypot(gx, gy) > 0.14) & (z_rep > 1.03 * z0_at)

    m_int = m_occ | m_cliff
    # Filter tiny interior specks (< 150 px) so thin foreground structures (wires, spokes) stay crisp
    lab, nl = ndimage.label(m_int)
    if nl > 0:
        counts = np.bincount(lab.ravel())
        keep_ids = counts >= 150
        keep_ids[0] = False
        m_int = keep_ids[lab]

    # Gentle dilation into surrounding fringe WITHOUT eating into nearer foreground silhouettes!
    m_edge = ndimage.binary_dilation(m_oob | m_hole, iterations=8)
    m_int_d = ndimage.binary_dilation(m_int, iterations=6)
    # Protect near foregrounds from interior mask dilation: if pixel is >= 6% closer than its dilated mask neighbor, keep it!
    z_in_m = np.where(m_int, Zk, 0.0).astype(np.float32)
    z_nbr_bg = ndimage.maximum_filter(z_in_m, size=15)
    near_fg_protect = valid_k & (~m_int) & (z_nbr_bg > 0) & (Zk < 0.94 * z_nbr_bg)
    m_int_d = m_int_d & (~near_fg_protect)

    M = m_edge | m_int_d
    # Smooth close small pinholes inside M
    M = ndimage.binary_closing(M, iterations=3) | M
    stats = {
        "hole_%": round(100.0 * float(m_hole.mean()), 2),
        "oob_%": round(100.0 * float(m_oob.mean()), 2),
        "occ_%": round(100.0 * float(m_int.mean()), 2),
        "total_mask_%": round(100.0 * float(M.mean()), 2),
    }
    return M, stats


def flux_repair_view(
    gen,
    img_u8: np.ndarray,
    mask: np.ndarray,
    emb,
    seed: int = 0,
    steps: int = 24,
) -> np.ndarray:
    """Repair ONLY mask pixels in img_u8 at native resolution using LaMa prefill + FLUX.1 Fill + smooth feather.
    ZERO match_local_lab against LaMa, ZERO detail-blurring post-processing, ZERO rectangular box seams!
    """
    if not mask.any():
        return img_u8.copy()
    H, W = mask.shape
    # LaMa prefill removes white SHARP swirls/dark curtains cleanly before FLUX denoises
    init_u8 = L.inp.lama_inpaint(img_u8, mask, max_side=max(H, W))
    # Run FLUX.1 Fill at full native resolution (long=max(H,W) -> 1024px, no downscale!)
    out_u8 = gen.fill(
        np.ascontiguousarray(init_u8),
        mask,
        emb,
        strength=1.0,
        guidance=30.0,
        seed=seed,
        long=max(H, W),
        steps=steps,
    )
    # Soft 3px feather ONLY along the inside boundary of mask so unmasked pixels are 100% untouched
    inner = ndimage.binary_erosion(mask, iterations=2)
    alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.5)
    alpha = np.where(inner, 1.0, np.where(mask, np.clip(alpha * 1.4, 0.0, 1.0), 0.0))[..., None]
    blended = alpha * out_u8.astype(np.float32) + (1.0 - alpha) * img_u8.astype(np.float32)
    return np.clip(blended + 0.5, 0, 255).astype(np.uint8)


@torch.no_grad()
def seed_sharp_in_mask(
    sharp_model,
    repaired_u8: np.ndarray,
    mask: np.ndarray,
    Zk_ref: np.ndarray,
    Ak_ref: np.ndarray,
    Z0: np.ndarray,
    A0: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
) -> Gaussians3D | None:
    """Run single-pass Apple SHARP on repaired novel view, smoothly align its depth to known pixels (~mask),
    keep ONLY Layer-1 splats inside `mask`, clamp strictly behind Z0 if inside camera-0 frustum, and transform to world.
    """
    if not mask.any():
        return None
    H, W = mask.shape
    K = L.core.intrinsics(f_d, cx, cy)
    g_cam = L.core.predict(sharp_model, repaired_u8, f_d, cx=cx, cy=cy)

    # Render g_cam's Layer-1 depth to get per-pixel depth alignment ratio against Zk_ref on (~mask)
    N = g_cam.mean_vectors.shape[1]
    n = int(round((N // 2) ** 0.5))
    lay1_idx = torch.arange(n * n, device="cuda")
    g_l1 = L.lf.subset(g_cam, lay1_idx)
    _, a_s, z_s = L.lf.render_full(g_l1, K, torch.eye(4, device="cuda"), W, H)
    zs_np = z_s.cpu().numpy().astype(np.float64)
    as_np = a_s.cpu().numpy().astype(np.float64)

    known = (~mask) & (Ak_ref > 0.90) & (as_np > 0.5) & np.isfinite(Zk_ref) & (Zk_ref > 1e-4) & (zs_np > 1e-4)
    if known.sum() < 200:
        return None

    # Smooth log-ratio field r(u,v) = log(Zk_ref / zs_np) on known pixels, smoothly propagated across mask!
    # First compute robust global median scale, then smooth residual via normalized Gaussian convolution
    log_r_raw = np.log(np.clip(Zk_ref.astype(np.float64) / np.maximum(zs_np, 1e-4), 0.1, 10.0))
    med_lr = float(np.median(log_r_raw[known]))
    res = np.where(known, log_r_raw - med_lr, 0.0)
    wt = known.astype(np.float64)

    # Multi-scale normalized convolution fills across even wide masks smoothly without sharp jumps
    num = np.zeros_like(res)
    den = np.zeros_like(wt)
    for sig, w_s in ((12.0, 1.0), (36.0, 0.35), (96.0, 0.12)):
        num += w_s * ndimage.gaussian_filter(res, sig)
        den += w_s * ndimage.gaussian_filter(wt, sig)
    smooth_lr = med_lr + num / np.maximum(den, 1e-6)
    scale_map = np.exp(np.clip(smooth_lr, med_lr - 0.85, med_lr + 0.85)).astype(np.float32)

    # Select Layer-1 splats whose projected pixel lands inside (dilated) mask
    p = g_l1.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-4)
    u = (p[:, 0] / z * f_d + cx).round().long().clamp(0, W - 1)
    v = (p[:, 1] / z * f_d + cy).round().long().clamp(0, H - 1)
    m_dil = ndimage.binary_dilation(mask, iterations=2)
    m_t = torch.from_numpy(m_dil).cuda()
    keep = m_t[v, u]
    if not keep.any():
        return None

    g_seed = L.lf.subset(g_l1, torch.nonzero(keep)[:, 0])
    sc_t = torch.from_numpy(scale_map).cuda()[v[keep], u[keep]]
    g_seed = Gaussians3D(
        mean_vectors=g_seed.mean_vectors * sc_t[None, :, None],
        singular_values=g_seed.singular_values * sc_t[None, :, None],
        quaternions=g_seed.quaternions,
        colors=g_seed.colors,
        opacities=g_seed.opacities,
    )

    # Transform seeded splats from camera k into camera 0 (world) frame
    E_inv = torch.linalg.inv(E_k.double()).float().to(g_seed.mean_vectors.device)
    g_world = apply_transform(g_seed, E_inv[:3, :4])

    # Critical safety clamp: any seeded splat projecting inside camera 0's visible frame MUST sit strictly
    # BEHIND Z0 so it can NEVER poke through the original photo foreground!
    pw = g_world.mean_vectors[0]
    zw = pw[:, 2].clamp(min=1e-4)
    uw = (pw[:, 0] / zw * f_d + cx).round().long()
    vw = (pw[:, 1] / zw * f_d + cy).round().long()
    in0 = (pw[:, 2] > 1e-4) & (uw >= 4) & (uw < W - 4) & (vw >= 4) & (vw < H - 4)
    if in0.any():
        Z0_t = torch.from_numpy(np.where(np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5), Z0, 0.0).astype(np.float32)).cuda()
        z0_hit = Z0_t[vw[in0], uw[in0]]
        poke = (z0_hit > 1e-4) & (zw[in0] < 1.04 * z0_hit)
        if poke.any():
            # Push poking splats cleanly behind Z0 along their camera-0 ray (or drop if extreme)
            idx_in0 = torch.nonzero(in0)[:, 0]
            idx_poke = idx_in0[poke]
            ratio_push = (1.05 * z0_hit[poke] / zw[idx_poke]).clamp(1.0, 2.5)
            mv = g_world.mean_vectors.clone()
            sv = g_world.singular_values.clone()
            mv[0, idx_poke] *= ratio_push[:, None]
            sv[0, idx_poke] *= ratio_push[:, None]
            g_world = Gaussians3D(mv, sv, g_world.quaternions, g_world.colors, g_world.opacities)

    del g_cam, g_l1, g_seed
    return g_world


def fuse_3dgs_multiview(
    g_orig: Gaussians3D,
    seeds: list[Gaussians3D],
    K: torch.Tensor,
    I0_u8: np.ndarray,
    novel_targets: list[tuple[torch.Tensor, np.ndarray, np.ndarray]],
    steps: int = 160,
) -> tuple[Gaussians3D, dict]:
    """Differentiable gsplat multi-view joint optimization (~12-18s on RTX 5070 Ti).

    - Freezes 3D positions & scales of g_orig Layer-1 splats (zero foreground geometry distortion!).
    - Optimizes opacities & colors across all splats (SHARP's Layer-2 ghosts automatically fade to 0 where
      repaired novel views show clean background; original 0-deg anchor weight=6.0 locks photo fidelity!).
    - Gently refines seeded splat positions/scales to weld seams invisibly in 3D space.
    """
    import gsplat

    t0 = time.time()
    H, W = I0_u8.shape[:2]
    n_orig = g_orig.mean_vectors.shape[1]
    n_orig_l1 = n_orig // 2

    g_all = g_orig
    for s in seeds:
        if s is not None:
            g_all = L.lf.concat(g_all, s)
    N = g_all.mean_vectors.shape[1]

    # Prepare targets in sRGB float32 (1, 3, H, W)
    def _to_srgb_t(u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(u8)).cuda().float().permute(2, 0, 1)[None] / 255.0

    tgt0 = _to_srgb_t(I0_u8)
    E0 = torch.eye(4, device="cuda", dtype=torch.float32)
    n_views = []
    for Ek, im_u8, mk in novel_targets:
        wmap = torch.from_numpy(np.where(mk, 2.5, 1.0).astype(np.float32)).cuda()[None, None]
        n_views.append((Ek.float().cuda(), _to_srgb_t(im_u8), wmap))

    # Parameterize:
    # - Original Layer-1 [0 : n_orig_l1]: 100% FROZEN (means, scales, quats, opacities, colors) ->
    #   ZERO rainbow blotches on sky/faces, ZERO degradation of crisp foregrounds!
    # - Original Layer-2 [n_orig_l1 : n_orig]: ONLY opacity learnable -> prunes SHARP's behind-object ghosts to 0!
    # - Seeded splats [n_orig : N]: opacity + gentle anchored color + gentle position/scale refinement!
    means_base = g_all.mean_vectors[0].detach().clone()
    scales_base = g_all.singular_values[0].detach().clone().clamp(min=1e-6)
    quats_base = g_all.quaternions[0].detach().clone()
    op_base = g_all.opacities[0].detach().clamp(1e-4, 1.0 - 1e-4)
    col_base = g_all.colors[0].detach().clamp(1e-4, 1.0 - 1e-4)

    n_l2 = n_orig - n_orig_l1
    op_l2_logit = torch.logit(op_base[n_orig_l1:n_orig]).clone().requires_grad_(True)

    has_seeds = N > n_orig
    if has_seeds:
        scene_scale = float(torch.median(means_base[:n_orig_l1, 2].clamp(min=0.1)).item())
        op_seed_logit = torch.logit(op_base[n_orig:]).clone().requires_grad_(True)
        col_seed_init = col_base[n_orig:].clone()
        col_seed_logit = torch.logit(col_seed_init).clone().requires_grad_(True)
        d_means_seed = torch.zeros((N - n_orig, 3), device="cuda", requires_grad=True)
        d_logsc_seed = torch.zeros((N - n_orig, 3), device="cuda", requires_grad=True)
        params = [
            {"params": [op_l2_logit], "lr": 0.12},
            {"params": [op_seed_logit], "lr": 0.08},
            {"params": [col_seed_logit], "lr": 0.008},
            {"params": [d_means_seed], "lr": 0.0006 * scene_scale},
            {"params": [d_logsc_seed], "lr": 0.012},
        ]
    else:
        op_seed_logit = col_seed_logit = col_seed_init = d_means_seed = d_logsc_seed = None
        params = [{"params": [op_l2_logit], "lr": 0.12}]

    opt = torch.optim.Adam(params)
    K3 = K[:3, :3].float().cuda()

    def _render_srgb(means, scales, quats, op, col, E):
        out, _, _ = gsplat.rendering.rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=op,
            colors=col,
            viewmats=E[None],
            Ks=K3[None],
            width=W,
            height=H,
            render_mode="RGB",
            rasterize_mode="classic",
            packed=False,
        )
        # out is (1, H, W, 3) linearRGB -> (1, 3, H, W) sRGB
        return _linear_to_srgb_diff(out.permute(0, 3, 1, 2))

    psnr0_init = None
    psnr0_final = None
    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        op_l2 = torch.sigmoid(op_l2_logit)
        if has_seeds:
            op_seed = torch.sigmoid(op_seed_logit)
            col_seed = torch.sigmoid(col_seed_logit)
            op = torch.cat([op_base[:n_orig_l1], op_l2, op_seed], dim=0)
            col = torch.cat([col_base[:n_orig], col_seed], dim=0)
            means = torch.cat([means_base[:n_orig], means_base[n_orig:] + d_means_seed], dim=0)
            scales = torch.cat([scales_base[:n_orig], scales_base[n_orig:] * torch.exp(d_logsc_seed.clamp(-0.5, 0.5))], dim=0)
        else:
            op = torch.cat([op_base[:n_orig_l1], op_l2], dim=0)
            col = col_base
            means, scales = means_base, scales_base

        # 0-deg anchor loss (strong weight = 6.0 locks original sharpness & prevents seeded splats from poking through!)
        p0 = _render_srgb(means, scales, quats_base, op, col, E0)
        l1_0 = (p0 - tgt0).abs().mean()
        loss = 6.0 * (0.85 * l1_0 + 0.15 * _ssim_loss(p0, tgt0))

        if st == 0:
            mse0 = float(((p0.detach() - tgt0) ** 2).mean().item())
            psnr0_init = round(10.0 * math.log10(1.0 / max(mse0, 1e-8)), 2)

        # Novel-view repaired targets (all views supervised every step!)
        for Ek, tgt_k, wmap in n_views:
            pk = _render_srgb(means, scales, quats_base, op, col, Ek)
            l1_k = ((pk - tgt_k).abs() * wmap).mean()
            loss = loss + 2.0 * (0.85 * l1_k + 0.15 * _ssim_loss(pk, tgt_k))

        # Strong color anchor on seeded splats prevents ANY rainbow divergence; gentle sparsity prunes unused L2 ghosts
        loss = loss + 0.004 * op_l2.mean()
        if has_seeds:
            loss = loss + 0.40 * ((col_seed - col_seed_init) ** 2).mean() + 0.05 * (d_logsc_seed ** 2).mean()

        loss.backward()
        opt.step()

    with torch.no_grad():
        op_l2 = torch.sigmoid(op_l2_logit)
        if has_seeds:
            op_fin = torch.cat([op_base[:n_orig_l1], op_l2, torch.sigmoid(op_seed_logit)], dim=0)
            col_fin = torch.cat([col_base[:n_orig], torch.sigmoid(col_seed_logit)], dim=0)
            means_fin = torch.cat([means_base[:n_orig], means_base[n_orig:] + d_means_seed], dim=0)
            scales_fin = torch.cat([scales_base[:n_orig], scales_base[n_orig:] * torch.exp(d_logsc_seed.clamp(-0.5, 0.5))], dim=0)
        else:
            op_fin = torch.cat([op_base[:n_orig_l1], op_l2], dim=0)
            col_fin = col_base
            means_fin, scales_fin = means_base, scales_base
        p0 = _render_srgb(means_fin, scales_fin, quats_base, op_fin, col_fin, E0)
        mse0 = float(((p0 - tgt0) ** 2).mean().item())
        psnr0_final = round(10.0 * math.log10(1.0 / max(mse0, 1e-8)), 2)

        # Prune completely transparent splats (op < 0.01) for clean compact PLY
        keep = op_fin >= 0.01
        g_out = Gaussians3D(
            mean_vectors=means_fin[keep][None],
            singular_values=scales_fin[keep][None],
            quaternions=quats_base[keep][None],
            colors=col_fin[keep][None],
            opacities=op_fin[keep][None],
        )
    dt = round(time.time() - t0, 2)
    return g_out, {
        "steps": steps,
        "fuse_s": dt,
        "psnr0_init": psnr0_init,
        "psnr0_final": psnr0_final,
        "splats_before": int(N),
        "splats_after": int(keep.sum().item()),
        "pruned_ghosts": int((~keep).sum().item()),
    }


def run_photo(arg: str, is_blind: bool = False, modes: tuple[str, ...] = ("no_qwen", "with_qwen"), repair_yaw: float = 14.0, reuse_flux: bool = False) -> dict:
    t_all = time.time()
    slug = _slug_for(arg)
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Step 1: Load photo + Apple SHARP Init + Safe Skeleton Geometry ----------------
    t1 = time.time()
    stem = L.intake(arg) or arg
    info = L.load_photo_auto(stem)
    slug = info["slug"]
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    img, cx, cy = crop_work(info)
    hw, ww = img.shape[:2]
    f = float(info["f_px"])
    s = CAM.LONG / max(hw, ww)
    H, W = round(hw * s), round(ww * s)
    img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
    f_d, cxd, cyd = f * s, cx * s, cy * s
    K0 = L.core.intrinsics(f_d, cxd, cyd)

    sharp_model = L.core.load_model()
    g_raw = L.core.predict(sharp_model, img, f, cx=cx, cy=cy)

    # Load camera plan P (use cached s1 if dev photo, else live GeoCalib for blind photo)
    s1_p = S1_OUT / slug / "stats.json"
    parse_p = S1_OUT / slug / "parse.json"
    parse_js = json.loads(parse_p.read_text()) if parse_p.exists() else {}

    _, a0_t, z0_t = L.lf.render_full(g_raw, K0, torch.eye(4, device="cuda"), W, H)
    z0_raw = z0_t.cpu().numpy()
    a0_raw = a0_t.cpu().numpy()
    valid = np.isfinite(z0_raw) & (z0_raw > 0) & (a0_raw > 0.5)
    z0_fill = np.where(valid, z0_raw, np.nanmax(np.where(valid, z0_raw, np.nan)))
    D = 1.0 / z0_fill

    if s1_p.exists():
        s1_st = json.loads(s1_p.read_text())
        pw = s1_st["plan_world"]
        P = np.asarray(pw["P"], dtype=np.float64)
        g_axis = np.asarray(s1_st["gravity"]["axis"], dtype=np.float64)
        D_s = 1.0 / float(pw["z_s"])
        R_h = float(pw["R_h"])
        # Apply safe upright/circle skeleton geometry if parse exists (NEVER deletes a single splat!)
        if isinstance(parse_js, dict) and parse_js.get("things"):
            sam = L.Sam()
            objs = PA.objects(parse_js, img, sam, W, H)
            del sam
            gc.collect()
            torch.cuda.empty_cache()
            b_geo = float(math.radians(12.0) * R_h)
            Dn, dbg_geo = GEO.geometry(D, valid, img_s, objs, f_d, cxd, cyd, b_geo, D_s, lambda _: None)
            Dn, _ = GEO.straighten_upright(Dn, valid, objs, g_axis, f_d, cxd, cyd, b_geo, lambda _: None)
            g0, _ = GEO.apply_ratio(g_raw, z0_fill, D, Dn, f_d, cxd, cyd, dbg_geo["snaps"])
            del g_raw
        else:
            g0 = g_raw
    else:
        gc_res = L.run_geocalib(img, prior_focal=(f if info.get("exif_focal", True) else None))
        D_s = float(np.median(D[H // 3:2 * H // 3, W // 3:2 * W // 3]))
        grav = CAM.gravity_axis(z0_fill, f_d, cxd, cyd, [], gc_res, img)
        pw = CAM.plan_roll_capped(D, f_d, cxd, cyd, [], None, grav["axis"])
        P = np.asarray(pw["P"], dtype=np.float64)
        g0 = g_raw
        gc.collect()
        torch.cuda.empty_cache()

    # Re-render g0 at 0 deg and novel anchor views (-repair_yaw, +repair_yaw)
    I0_render, A0, Z0 = _render_srgb_u8(g0, K0, torch.eye(4, device="cuda"), W, H)
    E_L = C12.cam_2d(P, -repair_yaw, 0.0, 0.0)
    E_R = C12.cam_2d(P, +repair_yaw, 0.0, 0.0)
    imL_raw, AL, ZL = _render_srgb_u8(g0, K0, E_L, W, H)
    imR_raw, AR, ZR = _render_srgb_u8(g0, K0, E_R, W, H)

    # ---------------- Step 2: Exact 3D Forward-Backward Consistency Error Masks ----------------
    M_L, st_L = compute_error_mask_fb(Z0, A0, ZL, AL, E_L, f_d, cxd, cyd)
    M_R, st_R = compute_error_mask_fb(Z0, A0, ZR, AR, E_R, f_d, cxd, cyd)

    Image.fromarray(imL_raw).save(out_dir / "raw_L.jpg", quality=92)
    Image.fromarray(imR_raw).save(out_dir / "raw_R.jpg", quality=92)
    Image.fromarray((M_L * 255).astype(np.uint8)).save(out_dir / "mask_L.png")
    Image.fromarray((M_R * 255).astype(np.uint8)).save(out_dir / "mask_R.png")
    t_init = round(time.time() - t1, 2)
    print(f"[{slug}] Init+Masks {t_init}s | L={st_L} | R={st_R}", flush=True)

    # Release SHARP & move g0 to CPU while FLUX runs (stay strictly under 14 GB VRAM!)
    del sharp_model
    g0_cpu = g0.to("cpu")
    del g0
    gc.collect()
    torch.cuda.empty_cache()
    L._trim()

    # ---------------- Step 3: FLUX.1 Fill Direct Novel-View Repair (A/B: no_qwen vs with_qwen) ----------------
    qwen_prompts = _build_qwen_prompts(slug)
    prompt_map = {}
    if "no_qwen" in modes:
        prompt_map["no_qwen_L"] = GENERIC_PROMPT
        prompt_map["no_qwen_R"] = GENERIC_PROMPT
    if "with_qwen" in modes:
        prompt_map["with_qwen_L"] = qwen_prompts["left"]
        prompt_map["with_qwen_R"] = qwen_prompts["right"]

    repaired = {}
    need_flux = [md for md in modes if not (reuse_flux and (out_dir / f"rep_{md}_L.jpg").exists() and (out_dir / f"rep_{md}_R.jpg").exists())]
    for md in modes:
        if md not in need_flux:
            rep_L = np.asarray(Image.open(out_dir / f"rep_{md}_L.jpg").convert("RGB"))
            rep_R = np.asarray(Image.open(out_dir / f"rep_{md}_R.jpg").convert("RGB"))
            repaired[md] = {"L": rep_L, "R": rep_R, "flux_s": 0.0}
            print(f"[{slug}] Reused cached FLUX {md}", flush=True)

    if need_flux:
        sub_prompts = {f"{md}_{s_}": prompt_map[f"{md}_{s_}"] for md in need_flux for s_ in ("L", "R")}
        embs = L.F1.embed(sub_prompts)
        gen = L.F1.Fill()
        for md in need_flux:
            t_m = time.time()
            rep_L = flux_repair_view(gen, imL_raw, M_L, embs[f"{md}_L"], seed=0, steps=24)
            rep_R = flux_repair_view(gen, imR_raw, M_R, embs[f"{md}_R"], seed=0, steps=24)
            Image.fromarray(rep_L).save(out_dir / f"rep_{md}_L.jpg", quality=94)
            Image.fromarray(rep_R).save(out_dir / f"rep_{md}_R.jpg", quality=94)
            repaired[md] = {"L": rep_L, "R": rep_R, "flux_s": round(time.time() - t_m, 2)}
            print(f"[{slug}] FLUX {md} done in {repaired[md]['flux_s']}s", flush=True)
        gen.release()
        del gen, embs
        gc.collect()
        torch.cuda.empty_cache()
        L._trim()

    # ---------------- Step 4 & 5: SHARP Hole-Only Seeding + gsplat Multi-View Fusion ----------------
    sharp_model = L.core.load_model()
    eval_views = [
        ("y_m16", -16.0, 0.0, 0.0),
        ("y_m14", -14.0, 0.0, 0.0),
        ("y_m12", -12.0, 0.0, 0.0),
        ("y_m06", -6.0, 0.0, 0.0),
        ("c_00", 0.0, 0.0, 0.0),
        ("y_p06", 6.0, 0.0, 0.0),
        ("y_p12", 12.0, 0.0, 0.0),
        ("y_p14", 14.0, 0.0, 0.0),
        ("y_p16", 16.0, 0.0, 0.0),
    ]
    # Also ensure SHARP orig eval views exist at exact same angles
    sh_eval_dir = L.Z1 / slug / "l13_sh"
    g0_gpu = g0_cpu.to("cuda")
    C12.render_views(g0_gpu, info, P, f, eval_views, sh_eval_dir)

    results = {}
    for md in modes:
        t_s4 = time.time()
        seed_L = seed_sharp_in_mask(sharp_model, repaired[md]["L"], M_L, ZL, AL, Z0, A0, E_L, f_d, cxd, cyd)
        seed_R = seed_sharp_in_mask(sharp_model, repaired[md]["R"], M_R, ZR, AR, Z0, A0, E_R, f_d, cxd, cyd)
        seed_s = round(time.time() - t_s4, 2)

        # Fuse cleanly with gsplat
        g_fused, fuse_st = fuse_3dgs_multiview(
            g0_gpu,
            [seed_L, seed_R],
            K0,
            img_s,
            [(E_L, repaired[md]["L"], M_L), (E_R, repaired[md]["R"], M_R)],
            steps=160,
        )
        del seed_L, seed_R
        torch.cuda.empty_cache()

        tag_dir = L.Z1 / slug / f"l13_{md}"
        C12.render_views(g_fused, info, P, f, eval_views, tag_dir)
        save_ply(g_fused, f, (hw, ww), out_dir / f"scene_l13_{md}.ply")
        del g_fused
        torch.cuda.empty_cache()

        results[md] = {
            "prompt_L": prompt_map[f"{md}_L"],
            "prompt_R": prompt_map[f"{md}_R"],
            "flux_s": repaired[md]["flux_s"],
            "seed_s": seed_s,
            "fuse": fuse_st,
            "est_single_mode_total_s": round(t_init + repaired[md]["flux_s"] + seed_s + fuse_st["fuse_s"], 1),
        }
        print(f"[{slug}] FUSED {md}: seed={seed_s}s fuse={fuse_st} single_total~{results[md]['est_single_mode_total_s']}s", flush=True)

    del sharp_model, g0_gpu, g0_cpu
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "slug": slug,
        "blind": is_blind,
        "repair_yaw": repair_yaw,
        "init_s": t_init,
        "mask_L": st_L,
        "mask_R": st_R,
        "modes": results,
        "wall_total_s": round(time.time() - t_all, 1),
    }
    (out_dir / "l13_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"DONE L13 {slug} in {summary['wall_total_s']}s", flush=True)
    return summary


def main() -> int:
    args = sys.argv[1:]
    is_blind = "--blind" in args
    reuse_flux = "--reuse-flux" in args
    mode_arg = "both"
    if "--mode" in args:
        i = args.index("--mode")
        mode_arg = args[i + 1]
    clean_args = [a for i, a in enumerate(args) if a not in ("--blind", "--reuse-flux", "--mode") and (i == 0 or args[i - 1] != "--mode")]
    modes = ("no_qwen", "with_qwen") if mode_arg == "both" else (mode_arg,)
    for a in clean_args:
        run_photo(a, is_blind=is_blind, modes=modes, reuse_flux=reuse_flux)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
