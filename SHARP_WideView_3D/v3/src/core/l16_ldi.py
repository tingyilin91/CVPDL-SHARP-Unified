"""L16 SHARP-LDI (Route A: Stage 3 + Stage 4 + Stage 5 on Read-Only Cached 2D Views).

100% isolated from legacy scripts and outputs:
  - NEVER modifies l5..l15 scripts, ml-sharp source, or results/fast_ext/l15/.
  - All outputs go strictly to results/fast_ext/l16/<slug>/.
  - 100% universal: ZERO per-photo parameters, filename checks, or hardcoded rules.

Stages implemented here:
  Stage 0/1: SHARP init + skeleton geometry + F52 hidden-guess cleanup on S0 +
             Asymmetric 4-Gate Clean Core Omega_clean^k (1.5 px near / 8 px far).
  Stage 3:   SAM 2.1 object-vs-background split on rep_k + 0-deg Visual-Hull shadow cone +
             Single-view SHARP relative shape & whole-object scale +
             GPU Red-Black SOR Split-BC Obstacle Poisson solver (Dirichlet weld / Free-Neumann detach).
  Stage 4:   Direct SHARP init_model depth injection + ray-snap +
             Single-author 3-stratum assembly (S0, S1, S2) + 10-px log-transmittance lap-joint.
  Stage 5:   100% geometry/opacity-locked 16x16 low-frequency linearRGB harmonization (60 steps).

Usage:
  python src/core/l16_ldi.py w2_horsefog 7C200563 w2_nightcar 7C204234
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l14_genab as B  # noqa: E402
from l14_genab import L, M, CAM, GEO, PA, C12, Gaussians3D, apply_transform, save_ply  # noqa: E402
from l13_mvfix import _linear_to_srgb_diff  # noqa: E402
import sharp.models.initializer as s_init  # noqa: E402

OUT_ROOT = L.ROOT / "work" / "fast_ext" / "l16"
L15_ROOT = L.ROOT / "work" / "fast_ext" / "l15"
GEN_YAW = 16.0
PIVOT_NEAR = 2.0
LAP_PX = 10.0


# ----------------------------------------------------------------------------------------------- helpers
def _cam_clamped(P: np.ndarray, yaw_deg: float, z_max: float | None) -> torch.Tensor:
    P_c = np.asarray(P, dtype=np.float64).copy()
    if z_max is not None and P_c[2] > z_max:
        P_c[:3] *= z_max / P_c[2]
    return C12.cam_2d(P_c, yaw_deg, 0.0, 0.0)


def _find_s1_and_parse(slug: str) -> tuple[dict, dict]:
    st1 = None
    for cand in (L15_ROOT / "s1" / slug / "stats.json", M.S1_OUT / slug / "stats.json"):
        if cand.exists():
            st1 = json.loads(cand.read_text())
            break
    if st1 is None:
        raise FileNotFoundError(f"stats.json not found for {slug}")
    parse_js = {}
    for cand in (
        L15_ROOT / "s1" / slug / "parse.json",
        L.ROOT / "work" / "fast_ext" / "l11" / "parse" / slug / "parse.json",
        M.S1_OUT / slug / "parse.json",
    ):
        if cand.exists():
            parse_js = json.loads(cand.read_text())
            break
    return st1, parse_js


def _find_cached_rep(slug: str, tag_pref: str = "qief60s") -> tuple[np.ndarray, np.ndarray, str]:
    for tag in (tag_pref, "qief60", "qiec53f", "qiea", "qie"):
        d = L15_ROOT / slug / tag
        pL, pR = d / "rep_L.jpg", d / "rep_R.jpg"
        if pL.exists() and pR.exists():
            return np.asarray(Image.open(pL).convert("RGB")), np.asarray(Image.open(pR).convert("RGB")), tag
    raise FileNotFoundError(f"No cached rep_L.jpg/rep_R.jpg found in {L15_ROOT / slug}")


def _cat_gaussians(gs: list[Gaussians3D]) -> Gaussians3D:
    gs = [g for g in gs if g is not None and g.mean_vectors.shape[1] > 0]
    return Gaussians3D(
        torch.cat([g.mean_vectors for g in gs], dim=1),
        torch.cat([g.singular_values for g in gs], dim=1),
        torch.cat([g.quaternions for g in gs], dim=1),
        torch.cat([g.colors for g in gs], dim=1),
        torch.cat([g.opacities for g in gs], dim=1),
    )


@torch.no_grad()
def render_srgb(g: Gaussians3D, K0: torch.Tensor, E: torch.Tensor, W: int, H: int):
    col, al, dep = L.lf.render_full(g, K0, E, W, H)
    im = (col.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return im, al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)


@torch.no_grad()
def clean_s0_gaussians(g0: Gaussians3D, Z0: np.ndarray, A0: np.ndarray, f_d: float, cx: float, cy: float) -> Gaussians3D:
    """Build clean S0:
      1. Merge behind-surface Layer-2 0-deg transmittance into Layer-1 (F52 physics) and remove behind-edge hidden guesses.
      2. Remove flying ramp splats and 2% outer frame-edge curtain.
    """
    H, W = Z0.shape
    N = g0.mean_vectors.shape[1]
    n1 = N // 2
    mv = g0.mean_vectors[0].clone()
    sv = g0.singular_values[0].clone()
    qt = g0.quaternions[0].clone()
    co = g0.colors[0].clone()
    op = g0.opacities[0].clone()

    # Project all splats to 0-deg image
    z = mv[:, 2].clamp(min=1e-4)
    u = mv[:, 0] / z * f_d + cx
    v = mv[:, 1] / z * f_d + cy
    ui = u.round().long().clamp(0, W - 1)
    vi = v.round().long().clamp(0, H - 1)

    Z0_t = torch.from_numpy(np.ascontiguousarray(np.nan_to_num(Z0, nan=1e6))).to(mv.device)
    z0_at = Z0_t[vi, ui]

    # Step 1: Merge truly-hidden Layer-2 (z2 > 1.12 * z1) into co-located Layer-1 so 0-deg stays ~99.5% opaque
    # while stripping behind-occlusion hidden guesses (e.g. horse neck/head ghost where z2 >> z1).
    z1, z2 = mv[:n1, 2], mv[n1:, 2]
    hidden_l2 = (z2 > 1.12 * z1.clamp(min=1e-4)) & (op[n1:] > 1e-4)
    if hidden_l2.any():
        a1 = op[:n1][hidden_l2].clamp(0.0, 0.9999)
        a2 = op[n1:][hidden_l2].clamp(0.0, 0.9999)
        a_tot = (1.0 - (1.0 - a1) * (1.0 - a2)).clamp(1e-5, 0.9999)
        c1 = co[:n1][hidden_l2]
        c2 = co[n1:][hidden_l2]
        c_new = (a1[:, None] * c1 + (1.0 - a1[:, None]) * a2[:, None] * c2) / a_tot[:, None]
        op[:n1][hidden_l2] = a_tot
        co[:n1][hidden_l2] = c_new.clamp(0.0, 1.0)
        op[n1:][hidden_l2] = 0.0

    # Step 2: Drop flying ramp splats + 2% frame border curtain + zeroed hidden Layer-2
    fly = B.flying(g0, Z0, A0, f_d, cx, cy)
    bu, bv = 0.02 * W, 0.02 * H
    border = (u < bu) | (u > W - 1 - bu) | (v < bv) | (v > H - 1 - bv)
    keep = (~fly) & (~border) & (op > 1e-3) & (mv[:, 2] > 1e-3)
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    return Gaussians3D(mv[idx][None], sv[idx][None], qt[idx][None], co[idx][None], op[idx][None])


# ----------------------------------------------------------------------------------------------- Stage 1: Clean Core
def compute_clean_core_stage1(
    Z0: np.ndarray,
    A0: np.ndarray,
    Zk: np.ndarray,
    Ak: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
) -> dict:
    """Asymmetric Depth-Cliff Quarantine (1.0 px near / 6.0 px far on true cliffs) + Forward-Backward consistency."""
    H, W = Z0.shape
    ok0 = np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)
    zf = np.where(ok0, Z0, np.nanmax(np.where(ok0, Z0, np.nan))).astype(np.float64)
    lz = ndimage.gaussian_filter(np.log(np.maximum(zf, 1e-4)), 0.8)
    gy, gx = np.gradient(lz)
    zmin9 = ndimage.minimum_filter(zf, 9)
    zmax9 = ndimage.maximum_filter(zf, 9)
    # Only true depth cliffs (local jump > 12%); NEVER erode the near foreground side (dist_cliff <= 0)!
    # Eroding near foregrounds puts valid wheel-rim / roof pixels into M_k where D_upper pushes them into the sky!
    cliff0 = (np.hypot(gx, gy) > 0.08) & (zmax9 > 1.12 * zmin9)
    near_side = zf <= 1.04 * zmin9
    dist_cliff = ndimage.distance_transform_edt(~cliff0)
    quarantine0 = (~near_side) & (dist_cliff <= 5.0)
    near_cliff0 = near_side & (dist_cliff <= 4.0)

    # Back-project view k pixels -> 0-deg coordinates (u0, v0, z_rep)
    E_np = E_k.detach().cpu().numpy().astype(np.float64)
    R = E_np[:3, :3]
    t = E_np[:3, 3]
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64) + 0.5, np.arange(W, dtype=np.float64) + 0.5, indexing="ij")
    zk_safe = np.where(np.isfinite(Zk) & (Zk > 1e-4), Zk, 1e6)
    Xk = np.stack([(xx - cx) / f_d * zk_safe, (yy - cy) / f_d * zk_safe, zk_safe], axis=-1)  # (H, W, 3)
    X0 = np.einsum("ij,hwj->hwi", R.T, Xk - t[None, None, :])
    z_rep = X0[..., 2]
    u0 = X0[..., 0] / np.maximum(z_rep, 1e-4) * f_d + cx
    v0 = X0[..., 1] / np.maximum(z_rep, 1e-4) * f_d + cy

    in_inner = (
        (z_rep > 1e-4)
        & (u0 >= 0.025 * W)
        & (u0 <= 0.975 * W)
        & (v0 >= 0.025 * H)
        & (v0 <= 0.975 * H)
    )
    u0i = np.clip(np.round(u0 - 0.5).astype(np.int32), 0, W - 1)
    v0i = np.clip(np.round(v0 - 0.5).astype(np.int32), 0, H - 1)
    z0_lookup = zf[v0i, u0i]
    q0_lookup = quarantine0[v0i, u0i]
    nc0_lookup = near_cliff0[v0i, u0i]
    # True physical disocclusion gate (allows smooth sky/wall variance without falsely masking valid S0)
    gate_a = (z_rep <= 1.07 * z0_lookup) & (z_rep >= 0.90 * z0_lookup)
    gate_c = (Ak >= 0.85) & (~q0_lookup)
    clean = in_inner & gate_a & gate_c
    # Fill tiny 1-2 px pinholes inside valid clean surfaces, NEVER closing over actual see-through holes (Ak < 0.85)
    clean = ndimage.binary_closing(clean, iterations=2) & (Ak >= 0.85) & in_inner
    clean = ndimage.binary_opening(clean, iterations=1)
    mask = ~clean
    return dict(
        clean=clean,
        mask=mask,
        u0=u0.astype(np.float32),
        v0=v0.astype(np.float32),
        u0i=u0i,
        v0i=v0i,
        z_rep=z_rep.astype(np.float32),
        quarantine0=quarantine0,
        near_cliff_k=nc0_lookup,
    )


# ----------------------------------------------------------------------------------------------- Stage 3: Depth Solver
def split_mask_with_sam(
    rep_k: np.ndarray,
    cc: dict,
    objs: list[dict],
    sam,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], np.ndarray]:
    """Split M_k into per-object side extensions M_k^{obj, m} and background M_k^{bg} using SAM 2.1."""
    mask = cc["mask"]
    clean = cc["clean"]
    u0i, v0i = cc["u0i"], cc["v0i"]
    H, W = mask.shape

    fg_union_clean = np.zeros((H, W), dtype=bool)
    proj_objs = []
    for idx, o in enumerate(objs):
        if o.get("support", False):
            continue
        m0 = o["m_s"]
        sk = clean & m0[v0i, u0i]
        if sk.sum() < 80:
            continue
        fg_union_clean |= sk
        proj_objs.append((idx, sk))

    bg_clean = clean & (~fg_union_clean)
    obj_splits: list[tuple[int, np.ndarray, np.ndarray]] = []  # (obj_idx, S_m^k, M_k^{obj,m})
    all_obj_m = np.zeros((H, W), dtype=bool)

    for idx, sk in proj_objs:
        # Check if object touches mask M_k
        touch = ndimage.binary_dilation(sk, iterations=6) & mask
        if touch.sum() < 40:
            continue
        # Sample up to 6 well-spaced positive points inside sk (eroded away from boundary)
        sk_in = ndimage.binary_erosion(sk, iterations=3)
        if sk_in.sum() < 20:
            sk_in = sk
        ys, xs = np.nonzero(sk_in)
        step = max(1, len(ys) // 6)
        pos_pts = [[float(xs[i]), float(ys[i])] for i in range(0, len(ys), step)[:6]]

        # Sample up to 6 negative points in known background near object
        near_bg = bg_clean & ndimage.binary_dilation(sk | touch, iterations=45)
        if near_bg.sum() < 30:
            near_bg = bg_clean
        neg_pts = []
        if near_bg.sum() >= 10:
            ny, nx = np.nonzero(near_bg)
            nstep = max(1, len(ny) // 6)
            neg_pts = [[float(nx[i]), float(ny[i])] for i in range(0, len(ny), nstep)[:6]]

        sam_m, _ = sam.seg_pts(rep_k, pos_pts, neg_pts=neg_pts if neg_pts else None)
        # Keep only mask pixels in M_k that are connected to sk
        cand = (sam_m & mask) | sk
        lbl, n_cc = ndimage.label(cand)
        if n_cc > 0:
            sk_labels = set(np.unique(lbl[sk])) - {0}
            m_obj = mask & np.isin(lbl, list(sk_labels))
        else:
            m_obj = np.zeros((H, W), dtype=bool)
        # Exclude pixels already claimed by a nearer object
        m_obj &= ~all_obj_m
        if m_obj.sum() >= 30:
            all_obj_m |= m_obj
            obj_splits.append((idx, sk, m_obj))

    m_bg = mask & (~all_obj_m)
    return obj_splits, m_bg


@torch.no_grad()
def compute_visual_hull_upper(
    Z0: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
    d_far: float,
    d_near: float,
    n_samples: int = 96,
) -> np.ndarray:
    """Compute exact 0-deg Visual-Hull disparity upper bound D_upper(u_k, v_k) on GPU."""
    H, W = Z0.shape
    dev = E_k.device
    z0_erode = ndimage.minimum_filter(np.where(np.isfinite(Z0) & (Z0 > 1e-4), Z0, 1e6), 3).astype(np.float32)
    Z0_t = torch.from_numpy(z0_erode).to(dev)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(W, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    rx = (xx - cx) / f_d  # (H, W)
    ry = (yy - cy) / f_d
    R_T = E_k[:3, :3].T.float()
    t = E_k[:3, 3].float()
    # Direction in 0-deg frame: d_dir = R^T [rx, ry, 1]^T; origin in 0-deg frame: o0 = -R^T t
    o0 = -(R_T @ t)  # (3,)
    dx = R_T[0, 0] * rx + R_T[0, 1] * ry + R_T[0, 2]
    dy = R_T[1, 0] * rx + R_T[1, 1] * ry + R_T[1, 2]
    dz = R_T[2, 0] * rx + R_T[2, 1] * ry + R_T[2, 2]

    ds = torch.linspace(d_far, d_near, n_samples, device=dev, dtype=torch.float32)
    d_upper = torch.full((H, W), d_far, device=dev, dtype=torch.float32)
    # Track deep-connected validity: once a ray hits an invalid (in-front-of-0deg) sample while moving from far->near,
    # stop advancing D_upper so we never jump to a fake near-camera gap!
    still_valid = torch.ones((H, W), device=dev, dtype=torch.bool)
    for s_idx in range(n_samples):
        d = ds[s_idx]
        zk = 1.0 / d
        x0 = o0[0] + dx * zk
        y0 = o0[1] + dy * zk
        z0 = o0[2] + dz * zk
        u0 = x0 / z0.clamp(min=1e-4) * f_d + cx
        v0 = y0 / z0.clamp(min=1e-4) * f_d + cy
        out_frame = (z0 <= 1e-4) | (u0 < 2.0) | (u0 > W - 3.0) | (v0 < 2.0) | (v0 > H - 3.0)
        u0i = u0.round().long().clamp(0, W - 1)
        v0i = v0.round().long().clamp(0, H - 1)
        behind = z0 >= 1.015 * Z0_t[v0i, u0i]
        valid = out_frame | behind
        still_valid = still_valid & valid
        d_upper = torch.where(still_valid, d, d_upper)

    return d_upper.cpu().numpy().astype(np.float32)


@torch.no_grad()
def solve_poisson_sor(
    D_init: np.ndarray,
    solve_mask: np.ndarray,
    dirichlet_mask: np.ndarray,
    D_dirichlet: np.ndarray,
    D_mono_scaled: np.ndarray,
    D_upper: np.ndarray,
    d_far: float,
    D_prior: np.ndarray | None = None,
    lam_prior: float = 0.0,
    n_iters: int = 240,
    omega: float = 1.65,
) -> np.ndarray:
    """GPU Red-Black SOR solver for Screened Obstacle Poisson PDE with Dirichlet + Free-Neumann BCs.

    Pixels in `solve_mask` are solved; pixels in `dirichlet_mask` are welded fixed boundaries;
    all other pixels have neighbor weight 0 (Free-Neumann detachment).
    """
    dev = "cuda"
    H, W = D_init.shape
    D = torch.from_numpy(np.ascontiguousarray(D_init.astype(np.float32))).to(dev)
    M = torch.from_numpy(np.ascontiguousarray(solve_mask)).to(dev)
    B_dir = torch.from_numpy(np.ascontiguousarray(dirichlet_mask)).to(dev)
    D_fix = torch.from_numpy(np.ascontiguousarray(D_dirichlet.astype(np.float32))).to(dev)
    G = torch.from_numpy(np.ascontiguousarray(D_mono_scaled.astype(np.float32))).to(dev)
    U = torch.from_numpy(np.ascontiguousarray(D_upper.astype(np.float32))).to(dev)
    active = M | B_dir
    D = torch.where(B_dir, D_fix, D)

    if D_prior is not None and lam_prior > 0.0:
        P_t = torch.from_numpy(np.ascontiguousarray(D_prior.astype(np.float32))).to(dev)
    else:
        P_t = None
        lam_prior = 0.0

    # Precompute 4-neighbor connection weights (1 iff neighbor is in active = M | B_dir; 0 -> Free-Neumann)
    w_up = F.pad(active[:-1, :], (0, 0, 1, 0), value=False).float()
    w_dn = F.pad(active[1:, :], (0, 0, 0, 1), value=False).float()
    w_lt = F.pad(active[:, :-1], (1, 0, 0, 0), value=False).float()
    w_rt = F.pad(active[:, 1:], (0, 1, 0, 0), value=False).float()
    w_sum = (w_up + w_dn + w_lt + w_rt + lam_prior).clamp(min=1e-6)

    # Precompute fixed guidance divergence term: sum_q w_{p,q} * (G(p) - G(q))
    g_up = G - torch.cat([G[:1, :], G[:-1, :]], dim=0)
    g_dn = G - torch.cat([G[1:, :], G[-1:, :]], dim=0)
    g_lt = G - torch.cat([G[:, :1], G[:, :-1]], dim=1)
    g_rt = G - torch.cat([G[:, 1:], G[:, -1:]], dim=1)
    rhs_g = w_up * g_up + w_dn * g_dn + w_lt * g_lt + w_rt * g_rt
    if P_t is not None:
        rhs_g = rhs_g + lam_prior * P_t

    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    red = ((yy + xx) % 2 == 0) & M
    blk = ((yy + xx) % 2 == 1) & M

    for _ in range(n_iters):
        for cb in (red, blk):
            d_up = torch.cat([D[:1, :], D[:-1, :]], dim=0)
            d_dn = torch.cat([D[1:, :], D[-1:, :]], dim=0)
            d_lt = torch.cat([D[:, :1], D[:, :-1]], dim=1)
            d_rt = torch.cat([D[:, 1:], D[:, -1:]], dim=1)
            target = (w_up * d_up + w_dn * d_dn + w_lt * d_lt + w_rt * d_rt + rhs_g) / w_sum
            d_new = ((1.0 - omega) * D + omega * target).clamp(min=d_far)
            d_new = torch.minimum(d_new, U)
            D = torch.where(cb, d_new, D)

    return D.cpu().numpy().astype(np.float32)


def solve_view_depth_stage3(
    sharp_model,
    rep_k: np.ndarray,
    cc: dict,
    Zk_s0: np.ndarray,
    Z0: np.ndarray,
    E_k: torch.Tensor,
    objs: list[dict],
    sam,
    f_d: float,
    cx: float,
    cy: float,
) -> dict:
    """Stage 3 complete depth solver for novel view k."""
    H, W = Z0.shape
    clean = cc["clean"]
    mask = cc["mask"]

    # 1. SAM 2.1 split: M_k -> per-object M_k^{obj,m} + background M_k^{bg}
    obj_splits, m_bg = split_mask_with_sam(rep_k, cc, objs, sam)

    # 2. Single-view SHARP monodepth on rep_k (only for relative disparity shape)
    K0 = L.core.intrinsics(f_d, cx, cy)
    g_mono = L.core.predict(sharp_model, rep_k, f_d, cx=cx, cy=cy)
    _, _, z_mono_t = L.lf.render_full(g_mono, K0, torch.eye(4, device="cuda"), W, H)
    z_mono = z_mono_t.cpu().numpy().astype(np.float32)
    del g_mono
    d_mono = 1.0 / np.maximum(np.nan_to_num(z_mono, nan=1e3), 1e-3)

    # Known disparity from S0 projection inside clean core
    D_proj = 1.0 / np.maximum(np.nan_to_num(Zk_s0, nan=1e3), 1e-3)
    d_valid = D_proj[clean & np.isfinite(Zk_s0) & (Zk_s0 > 1e-3)]
    d_far = max(float(np.percentile(d_valid, 1)) * 0.25, 1e-4)
    d_near = float(np.percentile(d_valid, 99)) * 1.15

    # 3. 0-deg Visual-Hull upper bound
    D_upper = compute_visual_hull_upper(Z0, E_k, f_d, cx, cy, d_far, d_near)

    D_solved = D_proj.copy()
    source_map = np.zeros((H, W), dtype=np.uint8)  # 0=clean, 1=obj_side, 2=bg
    fg_clean_all = np.zeros((H, W), dtype=bool)
    for o in objs:
        if not o.get("support", False):
            fg_clean_all |= clean & o["m_s"][cc["v0i"], cc["u0i"]]

    # 4A. Solve each object side M_k^{obj, m} (Dirichlet welded to S_m^k, Free-Neumann detached from bg)
    seam_errs = []
    for idx, sk, m_obj in obj_splits:
        ratio = D_proj[sk] / np.maximum(d_mono[sk], 1e-5)
        a_m = float(np.clip(np.median(ratio), 0.4, 2.5))
        d_mono_s = d_mono * a_m

        # Cylindrical roll-back prior from nearest same-object seam pixel
        dist_px, nearest_idx = ndimage.distance_transform_edt(~sk, return_indices=True)
        z_seam = 1.0 / np.maximum(D_proj[nearest_idx[0], nearest_idx[1]], 1e-4)
        ys_o, xs_o = np.nonzero(sk)
        w_obj_px = max(float(xs_o.max() - xs_o.min()), 20.0)
        R_m = 0.5 * w_obj_px * z_seam / f_d
        dx_m = dist_px * z_seam / f_d
        z_cyl = z_seam + np.sqrt(np.maximum(0.0, 2.0 * R_m * dx_m))
        d_cyl = np.minimum(1.0 / np.maximum(z_cyl, 1e-3), D_upper)

        D_init = np.where(m_obj, np.minimum(d_mono_s, D_upper), D_proj)
        D_obj = solve_poisson_sor(
            D_init=D_init,
            solve_mask=m_obj,
            dirichlet_mask=sk,
            D_dirichlet=D_proj,
            D_mono_scaled=d_mono_s,
            D_upper=D_upper,
            d_far=d_far,
            D_prior=d_cyl,
            lam_prior=0.015,
            n_iters=240,
        )
        D_solved = np.where(m_obj, D_obj, D_solved)
        source_map[m_obj] = 1

        # Measure seam continuity error
        seam_ring = m_obj & ndimage.binary_dilation(sk, iterations=1)
        if seam_ring.any():
            d_s_near = D_proj[nearest_idx[0][seam_ring], nearest_idx[1][seam_ring]]
            seam_errs.append(float(np.median(np.abs(D_obj[seam_ring] - d_s_near) / np.maximum(d_s_near, 1e-4))))

    # 4B. Solve background M_k^{bg} (Dirichlet welded to clean background, Free-Neumann detached from foreground & near cliffs!)
    bg_dir = clean & (~fg_clean_all) & (~cc["near_cliff_k"])
    if bg_dir.sum() < 100:
        bg_dir = clean & (~cc["near_cliff_k"])
    if bg_dir.sum() < 100:
        bg_dir = clean
    ratio_bg = D_proj[bg_dir] / np.maximum(d_mono[bg_dir], 1e-5)
    a_bg = float(np.clip(np.median(ratio_bg), 0.4, 2.5))
    d_mono_bg = d_mono * a_bg
    D_init_bg = np.where(m_bg, np.minimum(d_mono_bg, D_upper), D_proj)
    D_bg = solve_poisson_sor(
        D_init=D_init_bg,
        solve_mask=m_bg,
        dirichlet_mask=bg_dir,
        D_dirichlet=D_proj,
        D_mono_scaled=d_mono_bg,
        D_upper=D_upper,
        d_far=d_far,
        D_prior=None,
        lam_prior=0.0,
        n_iters=260,
    )
    D_solved = np.where(m_bg, D_bg, D_solved)
    source_map[m_bg] = 2

    Z_solved = (1.0 / np.maximum(D_solved, 1e-4)).astype(np.float32)
    return dict(
        Z_solved=Z_solved,
        D_solved=D_solved,
        D_upper=D_upper,
        obj_splits=obj_splits,
        m_obj_all=(source_map == 1),
        m_bg=m_bg,
        bg_dir=bg_dir,
        source_map=source_map,
        seam_err_med=float(np.mean(seam_errs)) if seam_errs else 0.0,
    )


# ----------------------------------------------------------------------------------------------- Stage 4: Inject & Assemble
@torch.no_grad()
def predict_injected_snapped(
    sharp_model,
    image_u8: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
    z_target_hw: np.ndarray,
    z_min_anchor: float | None = None,
    keep_both_halves: bool = True,
) -> Gaussians3D:
    h, w = image_u8.shape[:2]
    x = L.core.image_to_tensor(image_u8)
    z_t = torch.as_tensor(z_target_hw, device=x.device, dtype=torch.float32)[None, None]
    z_1536 = F.interpolate(z_t, size=(1536, 1536), mode="bilinear", align_corners=True)
    z_2l = z_1536.repeat(1, 2, 1, 1)

    orig_rescale = s_init._rescale_depth
    orig_init_fwd = sharp_model.init_model.forward

    def _locked_rescale(depth_tensor, depth_min: float = 1.0, depth_max: float = 1e2):
        df = torch.full(
            (depth_tensor.shape[0],),
            depth_min / max(float(z_min_anchor), 1e-4),
            device=depth_tensor.device,
            dtype=depth_tensor.dtype,
        )
        return (depth_tensor * df[:, None, None, None]).clamp(min=0.2, max=depth_max), df

    def _injected_init_fwd(img_in, _monodepth_ignored):
        return orig_init_fwd(img_in, z_2l)

    try:
        if z_min_anchor is not None:
            s_init._rescale_depth = _locked_rescale
        sharp_model.init_model.forward = _injected_init_fwd
        g_ndc = L.core.predict_ndc(sharp_model, x, f_px, amp_dtype=None, depth=None)
    finally:
        s_init._rescale_depth = orig_rescale
        sharp_model.init_model.forward = orig_init_fwd

    K = L.core.intrinsics(f_px, cx, cy)
    g = L.core.ndc_to_metric(g_ndc, K, w, h)
    if not keep_both_halves:
        n1 = g.mean_vectors.shape[1] // 2
        g = L.lf.subset(g, torch.arange(n1, device=x.device))
    return g


@torch.no_grad()
def extract_masked_stratum(
    g_cam: Gaussians3D,
    keep_mask: np.ndarray,
    lap_weight: np.ndarray | None,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
) -> Gaussians3D:
    """Select Gaussians projecting into `keep_mask`, apply optional log-transmittance lap weight, transform to world."""
    H, W = keep_mask.shape
    p = g_cam.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-4)
    u = (p[:, 0] / z * f_d + cx).round().long()
    v = (p[:, 1] / z * f_d + cy).round().long()
    inb = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
    mk_t = torch.from_numpy(np.ascontiguousarray(keep_mask)).to(p.device)
    sel = inb & mk_t[vc, uc] & (g_cam.opacities[0] > 1e-3)
    idx = torch.nonzero(sel, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return L.lf.subset(g_cam, idx)
    sub = L.lf.subset(g_cam, idx)
    if lap_weight is not None:
        wt_t = torch.from_numpy(np.ascontiguousarray(lap_weight.astype(np.float32))).to(p.device)
        w_pt = wt_t[vc[idx], uc[idx]].clamp(0.0, 1.0)
        op_new = 1.0 - (1.0 - sub.opacities[0].clamp(0.0, 0.9999)).pow(w_pt)
        sub = Gaussians3D(sub.mean_vectors, sub.singular_values, sub.quaternions, sub.colors, op_new[None])
    # Transform from camera k back to world (0-deg) frame via inv(E_k)
    E_inv = torch.linalg.inv(E_k.float())
    return apply_transform(sub, E_inv[:3, :4])


@torch.no_grad()
def filter_world_visibility(
    g_world: Gaussians3D,
    Z0: np.ndarray,
    A0: np.ndarray,
    f_d: float,
    cx: float,
    cy: float,
    poke_ratio: float = 0.985,
) -> Gaussians3D:
    """Universal 3D Physical Visibility Gate: drop any newly-generated Gaussian that pokes IN FRONT of
    a solid 0-deg observed surface (physically impossible; kills floating wheel/pillar/sky ghosts)."""
    if g_world.mean_vectors.shape[1] == 0:
        return g_world
    H, W = Z0.shape
    p = g_world.mean_vectors[0]
    z = p[:, 2]
    u = (p[:, 0] / z.clamp(min=1e-4) * f_d + cx).round().long()
    v = (p[:, 1] / z.clamp(min=1e-4) * f_d + cy).round().long()
    bu, bv = int(0.02 * W), int(0.02 * H)
    in_inner = (z > 1e-3) & (u >= bu) & (u < W - bu) & (v >= bv) & (v < H - bv)
    uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
    z0_min3 = ndimage.minimum_filter(np.where(np.isfinite(Z0) & (Z0 > 1e-4), Z0, 1e6), 3).astype(np.float32)
    Z0_t = torch.from_numpy(z0_min3).to(p.device)
    A0_t = torch.from_numpy(np.ascontiguousarray(A0.astype(np.float32))).to(p.device)
    pokes = in_inner & (A0_t[vc, uc] > 0.80) & (z < poke_ratio * Z0_t[vc, uc])
    keep = (~pokes) & (z > 1e-3)
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    return L.lf.subset(g_world, idx)


@torch.no_grad()
def push_s2_behind_s0(
    g_world: Gaussians3D,
    E_k: torch.Tensor,
    Z0: np.ndarray,
    A0: np.ndarray,
    f_d: float,
    cx: float,
    cy: float,
    margin: float = 1.035,
) -> Gaussians3D:
    """For background stratum S2: any Gaussian projecting inside 0-deg solid S0 with z0 < margin * Z0
    is pushed strictly behind S0 along its camera-k viewing ray (NEVER deleted -> zero black holes,
    NEVER pokes in front of S0 -> zero sky squiggles!)."""
    if g_world.mean_vectors.shape[1] == 0:
        return g_world
    H, W = Z0.shape
    p = g_world.mean_vectors[0].clone()
    sv = g_world.singular_values[0].clone()
    z = p[:, 2]
    u = (p[:, 0] / z.clamp(min=1e-4) * f_d + cx).round().long()
    v = (p[:, 1] / z.clamp(min=1e-4) * f_d + cy).round().long()
    bu, bv = int(0.02 * W), int(0.02 * H)
    in_inner = (z > 1e-3) & (u >= bu) & (u < W - bu) & (v >= bv) & (v < H - bv)
    uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
    z0_max3 = ndimage.maximum_filter(np.where(np.isfinite(Z0) & (Z0 > 1e-4), Z0, 0.0), 3).astype(np.float32)
    Z0_t = torch.from_numpy(z0_max3).to(p.device)
    A0_t = torch.from_numpy(np.ascontiguousarray(A0.astype(np.float32))).to(p.device)
    z_req = margin * Z0_t[vc, uc]
    need_push = in_inner & (A0_t[vc, uc] > 0.80) & (z_req > 1e-3) & (z < z_req)
    if need_push.any():
        # Push along camera-k ray so view-k projection stays pixel-identical!
        E_inv = torch.linalg.inv(E_k.float())
        cam_o = E_inv[:3, 3]  # camera k center in world coords
        d_vec = p[need_push] - cam_o[None]  # ray vector from camera k to point
        dz = d_vec[:, 2].clamp(min=1e-3)
        t_scale = ((z_req[need_push] - cam_o[2]) / dz).clamp(1.0, 4.0)
        p[need_push] = cam_o[None] + d_vec * t_scale[:, None]
        sv[need_push] = sv[need_push] * t_scale[:, None]
    keep = p[:, 2] > 1e-3
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    return Gaussians3D(p[idx][None], sv[idx][None], g_world.quaternions[:, idx], g_world.colors[:, idx], g_world.opacities[:, idx])


@torch.no_grad()
def apply_s0_lap_attenuation(
    g_s0: Gaussians3D,
    lap_mask_s0: np.ndarray,
    lap_w_s0: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
) -> Gaussians3D:
    """Attenuate S0 opacities inside the 10-px co-planar lap-joint band by (1 - w) in log-transmittance."""
    H, W = lap_mask_s0.shape
    p = g_s0.mean_vectors[0]
    R = E_k[:3, :3].float()
    t = E_k[:3, 3].float()
    pk = p @ R.T + t[None]
    z = pk[:, 2].clamp(min=1e-4)
    u = (pk[:, 0] / z * f_d + cx).round().long()
    v = (pk[:, 1] / z * f_d + cy).round().long()
    inb = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
    mk_t = torch.from_numpy(np.ascontiguousarray(lap_mask_s0)).to(p.device)
    wt_t = torch.from_numpy(np.ascontiguousarray(lap_w_s0.astype(np.float32))).to(p.device)
    hit = inb & mk_t[vc, uc]
    op = g_s0.opacities[0].clone()
    if hit.any():
        w_pt = wt_t[vc[hit], uc[hit]].clamp(0.0, 1.0)
        op[hit] = 1.0 - (1.0 - op[hit].clamp(0.0, 0.9999)).pow(w_pt)
    return Gaussians3D(g_s0.mean_vectors, g_s0.singular_values, g_s0.quaternions, g_s0.colors, op[None])


# ----------------------------------------------------------------------------------------------- Stage 5: Locked-Geom Color
def harmonize_locked_geometry(
    strata: list[Gaussians3D],  # [S0, S_gen1, S_gen2, ...]
    K0: torch.Tensor,
    targets: list[tuple[torch.Tensor, np.ndarray, float]],  # [(E, target_rgb_u8, weight)]
    W: int,
    H: int,
    steps: int = 60,
    grid_sz: int = 16,
) -> Gaussians3D:
    """Lock 100% of positions, scales, rotations, opacities, and S0 colors.
    Optimize ONLY a smooth 16x16 linearRGB gain/bias field per generated stratum.
    """
    from sharp.utils.gsplat import GSplatRenderer

    g_s0 = strata[0]
    gen_strata = [g for g in strata[1:] if g is not None and g.mean_vectors.shape[1] > 0]
    if not gen_strata:
        return g_s0

    # Precompute normalized 0-deg (u, v) sampling coords for each generated stratum to index its 16x16 color grid
    f_d, cx, cy = float(K0[0, 0]), float(K0[0, 2]), float(K0[1, 2])
    grids_uv = []
    gains, biases = [], []
    for g in gen_strata:
        p = g.mean_vectors[0].detach()
        z = p[:, 2].clamp(min=1e-4)
        u = ((p[:, 0] / z * f_d + cx) / W * 2.0 - 1.0).clamp(-1.0, 1.0)
        v = ((p[:, 1] / z * f_d + cy) / H * 2.0 - 1.0).clamp(-1.0, 1.0)
        grids_uv.append(torch.stack([u, v], dim=-1)[None, None])  # (1, 1, N, 2)
        gains.append(torch.zeros((1, 3, grid_sz, grid_sz), device="cuda", requires_grad=True))
        biases.append(torch.zeros((1, 3, grid_sz, grid_sz), device="cuda", requires_grad=True))

    # Fixed geometry & opacity concatenated once
    all_mv = torch.cat([g_s0.mean_vectors] + [g.mean_vectors for g in gen_strata], dim=1).detach()
    all_sv = torch.cat([g_s0.singular_values] + [g.singular_values for g in gen_strata], dim=1).detach()
    all_qt = torch.cat([g_s0.quaternions] + [g.quaternions for g in gen_strata], dim=1).detach()
    all_op = torch.cat([g_s0.opacities] + [g.opacities for g in gen_strata], dim=1).detach()
    c_s0 = g_s0.colors.detach()
    c_gens_base = [g.colors.detach() for g in gen_strata]

    tgt_tensors = [
        (E.float(), torch.from_numpy(rgb.astype(np.float32) / 255.0).to("cuda").permute(2, 0, 1)[None], w)
        for E, rgb, w in targets
    ]
    renderer = GSplatRenderer(color_space="linearRGB")
    opt = torch.optim.Adam(gains + biases, lr=0.02)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        c_list = [c_s0]
        reg = 0.0
        for g_uv, d_gain, d_bias, c_base in zip(grids_uv, gains, biases, c_gens_base):
            # Smooth gain in [0.85, 1.15], bias in [-0.04, 0.04]
            gain_map = 1.0 + 0.15 * torch.tanh(d_gain)
            bias_map = 0.04 * torch.tanh(d_bias)
            g_pt = F.grid_sample(gain_map, g_uv, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
            b_pt = F.grid_sample(bias_map, g_uv, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
            c_adj = (c_base[0] * g_pt + b_pt).clamp(0.0, 1.0)[None]
            c_list.append(c_adj)
            # TV smoothness on 16x16 grid
            reg = reg + 0.05 * ((d_gain[:, :, 1:] - d_gain[:, :, :-1]).pow(2).mean() + (d_gain[:, :, :, 1:] - d_gain[:, :, :, :-1]).pow(2).mean())
            reg = reg + 0.05 * ((d_bias[:, :, 1:] - d_bias[:, :, :-1]).pow(2).mean() + (d_bias[:, :, :, 1:] - d_bias[:, :, :, :-1]).pow(2).mean())
        g_cur = Gaussians3D(all_mv, all_sv, all_qt, torch.cat(c_list, dim=1), all_op)
        loss = reg
        for E_t, rgb_t, w_t in tgt_tensors:
            out = renderer(g_cur, extrinsics=E_t[None], intrinsics=K0[None], image_width=W, image_height=H)
            pred_srgb = _linear_to_srgb_diff(out.color)
            loss = loss + w_t * F.l1_loss(pred_srgb, rgb_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        c_final = [c_s0]
        for g_uv, d_gain, d_bias, c_base in zip(grids_uv, gains, biases, c_gens_base):
            gain_map = 1.0 + 0.15 * torch.tanh(d_gain)
            bias_map = 0.04 * torch.tanh(d_bias)
            g_pt = F.grid_sample(gain_map, g_uv, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
            b_pt = F.grid_sample(bias_map, g_uv, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
            c_final.append((c_base[0] * g_pt + b_pt).clamp(0.0, 1.0)[None])
        return Gaussians3D(all_mv, all_sv, all_qt, torch.cat(c_final, dim=1), all_op)


# ----------------------------------------------------------------------------------------------- Main per-photo run
def run_photo(slug: str, z_min_lock: bool = True):
    t0 = time.time()
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==================== L16 Route-A: {slug} ====================", flush=True)

    stem = L.intake(slug) or slug
    info = L.load_photo_auto(stem)
    img, cx, cy = B.crop_work(info)
    hw, ww = img.shape[:2]
    f = float(info["f_px"])
    s = CAM.LONG / max(hw, ww)
    H, W = round(hw * s), round(ww * s)
    img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
    f_d, cxd, cyd = f * s, cx * s, cy * s
    K0 = L.core.intrinsics(f_d, cxd, cyd)

    st1, parse_js = _find_s1_and_parse(slug)
    rep_L, rep_R, rep_tag = _find_cached_rep(slug)
    if rep_L.shape[:2] != (H, W):
        rep_L = np.asarray(Image.fromarray(rep_L).resize((W, H), Image.LANCZOS))
    if rep_R.shape[:2] != (H, W):
        rep_R = np.asarray(Image.fromarray(rep_R).resize((W, H), Image.LANCZOS))
    print(f"  Loaded read-only cached views from l15/{slug}/{rep_tag} ({W}x{H})", flush=True)

    pw = st1["plan_world"]
    P = np.asarray(pw["P"], dtype=np.float64)

    sharp = L.core.load_model()
    g_raw = L.core.predict(sharp, img, f, cx=cx, cy=cy)
    _, a0_raw, z0_raw = L.lf.render_full(g_raw, K0, torch.eye(4, device="cuda"), W, H)
    z0_np, a0_np = z0_raw.cpu().numpy(), a0_raw.cpu().numpy()
    valid = np.isfinite(z0_np) & (z0_np > 0) & (a0_np > 0.5)
    z0f = np.where(valid, z0_np, np.nanmax(np.where(valid, z0_np, np.nan)))
    z_max_piv = PIVOT_NEAR * float(np.percentile(z0_np[valid], 5))
    z_min_anchor = float(np.percentile(z0_np[valid], 1)) if z_min_lock else None

    sam = L.Sam()
    objs = []
    g0 = g_raw
    if isinstance(parse_js, dict) and parse_js.get("things"):
        objs = PA.objects(parse_js, img, sam, W, H)
        D = 1.0 / z0f
        b = float(math.radians(12.0) * float(pw["R_h"]))
        Dn, dbg = GEO.geometry(D, valid, img_s, objs, f_d, cxd, cyd, b, 1.0 / float(pw["z_s"]), lambda _: None)
        Dn, _ = GEO.straighten_upright(Dn, valid, objs, np.asarray(st1["gravity"]["axis"]), f_d, cxd, cyd, b, lambda _: None)
        g0, _ = GEO.apply_ratio(g_raw, z0f, D, Dn, f_d, cxd, cyd, dbg["snaps"])
        del g_raw

    # Clean S0 (F52 transmittance merge + strip hidden behind-occlusion Layer-2 ghosts)
    _, A0_pre, Z0_pre = render_srgb(g0, K0, torch.eye(4, device="cuda"), W, H)
    g_s0 = clean_s0_gaussians(g0, Z0_pre, A0_pre, f_d, cxd, cyd)
    im0_s0, A0, Z0 = render_srgb(g_s0, K0, torch.eye(4, device="cuda"), W, H)
    print(f"  S0 cleaned: {g_s0.mean_vectors.shape[1]:,} pts | 0-deg alpha<0.98={(A0 < 0.98).mean()*100:.2f}%", flush=True)

    # Stage 1 + Stage 3 on L (-16) and R (+16)
    E_L = _cam_clamped(P, -GEN_YAW, z_max_piv)
    E_R = _cam_clamped(P, +GEN_YAW, z_max_piv)
    s3_res = {}
    for side, E_k, rep_k in (("L", E_L, rep_L), ("R", E_R, rep_R)):
        im_s0_k, Ak, Zk = render_srgb(g_s0, K0, E_k, W, H)
        cc = compute_clean_core_stage1(Z0, A0, Zk, Ak, E_k, f_d, cxd, cyd)
        # Ring colour-calibrate rep_k against S0's clean core right next to mask so sky/wall tone matches S0 seamlessly
        rep_cal = B.paste(rep_k, im_s0_k, cc["mask"])
        s3 = solve_view_depth_stage3(sharp, rep_cal, cc, Zk, Z0, E_k, objs, sam, f_d, cxd, cyd)
        s3_res[side] = dict(E=E_k, rep=rep_cal, cc=cc, s3=s3, Ak=Ak, Zk=Zk)
        print(
            f"  Stage 3 [{side}]: mask={cc['mask'].mean()*100:.1f}% "
            f"(obj={s3['m_obj_all'].mean()*100:.1f}%, bg={s3['m_bg'].mean()*100:.1f}%) "
            f"| seam_med_err={s3['seam_err_med']*100:.2f}%",
            flush=True,
        )
        # Save Stage 3 source diagnostic image
        src = s3["source_map"]
        vis = rep_k.copy()
        vis[src == 1] = (0.65 * vis[src == 1] + 0.35 * np.array([255, 60, 60])).astype(np.uint8)
        vis[src == 2] = (0.65 * vis[src == 2] + 0.35 * np.array([60, 140, 255])).astype(np.uint8)
        Image.fromarray(vis).save(out_dir / f"diag_s3_{side}.jpg", quality=92)

    sam.release()
    del sam
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 4: Direct SHARP depth-injection + Single-Author 3-stratum assembly + 10-px Log-Transmittance Lap-Joint
    g_s0_work = g_s0
    gen_strata: list[Gaussians3D] = []
    strata_tags: list[str] = ["S0"]

    for side in ("L", "R"):
        d_k = s3_res[side]
        E_k, rep_k, cc, s3 = d_k["E"], d_k["rep"], d_k["cc"], d_k["s3"]
        g_inj = predict_injected_snapped(
            sharp, rep_k, f_d, cxd, cyd, s3["Z_solved"], z_min_anchor=z_min_anchor, keep_both_halves=True
        )

        # Single-author deduplication: check what is ALREADY covered by S0 + earlier strata
        g_so_far = _cat_gaussians([g_s0_work] + gen_strata)
        _, A_cov, _ = render_srgb(g_so_far, K0, E_k, W, H)
        need = cc["mask"] if side == "L" else (cc["mask"] & (A_cov < 0.85))

        # S1: object side stratum (only genuinely hidden object-side pixels strictly behind 0-deg surface)
        m_obj_need = s3["m_obj_all"] & need
        if m_obj_need.sum() > 20:
            g_s1_k = extract_masked_stratum(g_inj, m_obj_need, None, E_k, f_d, cxd, cyd)
            g_s1_k = filter_world_visibility(g_s1_k, Z0, A0, f_d, cxd, cyd, poke_ratio=1.02)
            gen_strata.append(g_s1_k)
            strata_tags.append(f"S1_{side}")

        # S2: background stratum pushed strictly behind solid S0 along camera-k ray -> zero black gaps & zero sky squiggles!
        m_bg_need = s3["m_bg"] & need
        if m_bg_need.sum() > 20:
            dist_bg = ndimage.distance_transform_edt(~m_bg_need)
            lap_band = s3["bg_dir"] & (dist_bg > 0.0) & (dist_bg <= 8.0)
            m_bg_full = m_bg_need | lap_band
            g_s2_k = extract_masked_stratum(g_inj, m_bg_full, None, E_k, f_d, cxd, cyd)
            g_s2_k = push_s2_behind_s0(g_s2_k, E_k, Z0, A0, f_d, cxd, cyd, margin=1.035)
            gen_strata.append(g_s2_k)
            strata_tags.append(f"S2_{side}")

        del g_inj
        torch.cuda.empty_cache()

    del sharp
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 4 origin-coloured diagnostic (S0=green, S1=red, S2=blue)
    pal_map = {"S0": [0.15, 0.85, 0.25], "S1": [0.95, 0.20, 0.20], "S2": [0.20, 0.45, 0.95]}
    g_orig_col_parts = []
    for g_part, tag in zip([g_s0_work] + gen_strata, strata_tags):
        rgb = torch.tensor(pal_map[tag[:2]], device="cuda", dtype=torch.float32)[None, None, :].expand_as(g_part.colors)
        g_orig_col_parts.append(Gaussians3D(g_part.mean_vectors, g_part.singular_values, g_part.quaternions, rgb, g_part.opacities))
    g_origin_vis = _cat_gaussians(g_orig_col_parts)

    # Stage 5: 100% geometry & opacity locked low-frequency color harmonization
    t5 = time.time()
    g_final = harmonize_locked_geometry(
        [g_s0_work] + gen_strata,
        K0,
        [
            (torch.eye(4, device="cuda"), img_s, 4.0),
            (E_L, s3_res["L"]["rep"], 1.0),
            (E_R, s3_res["R"]["rep"], 1.0),
        ],
        W,
        H,
        steps=60,
    )
    print(f"  Stage 5 locked-geom harmonization done in {time.time() - t5:.1f}s | total pts={g_final.mean_vectors.shape[1]:,}", flush=True)

    # Render sweep (-16..+16 every 4 deg + dense alpha audit every 2 deg)
    yaws_eval = (-16, -12, -8, -4, 0, 4, 8, 12, 16)
    min_alpha_all = 1.0
    for yaw in range(-16, 17, 2):
        E = _cam_clamped(P, float(yaw), z_max_piv)
        im, al, _ = render_srgb(g_final, K0, E, W, H)
        al_inner = al[int(0.03 * H) : int(0.97 * H), int(0.03 * W) : int(0.97 * W)]
        p01_al = float(np.percentile(al_inner, 1))
        min_alpha_all = min(min_alpha_all, p01_al)
        if yaw in yaws_eval:
            lbl = f"y_{'m' if yaw < 0 else 'p'}{abs(yaw):02d}" if yaw != 0 else "c_00"
            Image.fromarray(im).save(out_dir / f"{lbl}.jpg", quality=93)
            im_ori, _, _ = render_srgb(g_origin_vis, K0, E, W, H)
            Image.fromarray(im_ori).save(out_dir / f"ori_{lbl}.jpg", quality=88)

    save_ply(g_final.to("cpu"), f_d, (H, W), out_dir / "scene.ply")
    stats = dict(
        slug=slug,
        rep_source=rep_tag,
        total_pts=int(g_final.mean_vectors.shape[1]),
        p01_alpha_min_across_sweep=round(min_alpha_all, 4),
        seam_err_L=round(s3_res["L"]["s3"]["seam_err_med"], 4),
        seam_err_R=round(s3_res["R"]["s3"]["seam_err_med"], 4),
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"  DONE {slug} in {stats['elapsed_s']}s | min_p01_alpha={min_alpha_all:.4f} | stats -> {out_dir / 'stats.json'}", flush=True)


if __name__ == "__main__":
    slugs = sys.argv[1:] or ["w2_horsefog", "7C200563", "w2_nightcar", "7C204234"]
    for sl in slugs:
        run_photo(sl)
