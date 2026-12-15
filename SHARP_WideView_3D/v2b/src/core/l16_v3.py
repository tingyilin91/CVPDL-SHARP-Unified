"""L16 v3 Fast Re-Assembly (Stage 3-5, ~60s for 4 photos, reuses clean ab_qie 2D views + v2 nightcar).

Fixes the exact 2 physical root causes verified by visual audit:
  1. Removes S0's far-side depth-cliff color-bleed Gaussians (`quarantine0 = ~near_side & dist_cliff <= 5.0`),
     which sit at background depth (15m) with foreground rusty-wheel color and swing 240 px into the water!
  2. Matches S0's 24-px smoothstep border feather [2.0%..4.5%] with Stage 1 `in_inner = [4.5%..95.5%]`
     so Poisson-matched S2 cleanly backs 100% of the feathered edge -> zero Mach-band rectangle AND alpha >= 0.98!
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
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l14_genab as B  # noqa: E402
import l16_ldi as L16  # noqa: E402
import l16_full as LF  # noqa: E402
import l16_v2 as V2  # noqa: E402
from l14_genab import L, CAM, GEO, PA, Gaussians3D, save_ply  # noqa: E402

OUT_V3 = L.ROOT / "work" / "fast_ext" / "l16_v3"


@torch.no_grad()
def build_s0_v3(g0: Gaussians3D, Z0: np.ndarray, A0: np.ndarray, f_d: float, cx: float, cy: float) -> tuple[Gaussians3D, np.ndarray]:
    """Build S0 with:
      1. Hidden Layer-2 (z2 > 1.06*z1) merged into Layer-1 & stripped.
      2. Far-side depth-cliff color-bleed (`~near_side & dist_cliff <= 5.0`) strictly removed!
      3. Smooth 24-px border feather on outer [2.0%..4.5%] matching S2 backing.
    """
    H, W = Z0.shape
    N = g0.mean_vectors.shape[1]
    n1 = N // 2
    mv = g0.mean_vectors[0].clone()
    sv = g0.singular_values[0].clone()
    qt = g0.quaternions[0].clone()
    co = g0.colors[0].clone()
    op = g0.opacities[0].clone()

    # 1. Merge hidden Layer-2 into Layer-1
    z1, z2 = mv[:n1, 2], mv[n1:, 2]
    hidden_l2 = (z2 > 1.06 * z1.clamp(min=1e-4)) & (op[n1:] > 1e-4)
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

    # 2. Detect true 0-deg depth cliffs & far-side color-bleed zone
    ok = np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)
    zf = np.where(ok, Z0, np.nanmax(np.where(ok, Z0, np.nan))).astype(np.float64)
    lz = ndimage.gaussian_filter(np.log(np.maximum(zf, 1e-4)), 0.8)
    gy, gx = np.gradient(lz)
    zmin9 = ndimage.minimum_filter(zf, 9)
    zmax9 = ndimage.maximum_filter(zf, 9)
    cliff0 = (np.hypot(gx, gy) > 0.08) & (zmax9 > 1.12 * zmin9)
    near_side = zf <= 1.04 * zmin9
    dist_cliff = ndimage.distance_transform_edt(~cliff0)
    far_bleed0 = (~near_side) & (dist_cliff <= 5.0)

    z = mv[:, 2].clamp(min=1e-4)
    u = mv[:, 0] / z * f_d + cx
    v = mv[:, 1] / z * f_d + cy
    ui = u.round().long().clamp(0, W - 1)
    vi = v.round().long().clamp(0, H - 1)

    lo_t = torch.from_numpy(np.ascontiguousarray(zmin9.astype(np.float32))).to(mv.device)[vi, ui]
    hi_t = torch.from_numpy(np.ascontiguousarray(zmax9.astype(np.float32))).to(mv.device)[vi, ui]
    fb_t = torch.from_numpy(np.ascontiguousarray(far_bleed0)).to(mv.device)[vi, ui]
    # Drop mid-air ramp splats AND far-side cliff-bleed splats (strictly z > 1.04*lo so near foreground is 100% untouched!)
    drop_bleed = fb_t & (z > 1.04 * lo_t)
    fly = (z > 1.06 * lo_t) & (z < 0.94 * hi_t) & torch.from_numpy(np.ascontiguousarray(ndimage.binary_dilation(cliff0, iterations=2))).to(mv.device)[vi, ui]

    # 3. Smooth 24-px border feather [2.0%..4.5%]
    d_edge = torch.minimum(
        torch.minimum(u / W, (W - 1.0 - u) / W),
        torch.minimum(v / H, (H - 1.0 - v) / H),
    )
    border_w = ((d_edge - 0.020) / 0.025).clamp(0.0, 1.0)
    border_w = border_w * border_w * (3.0 - 2.0 * border_w)
    op = op * border_w

    keep = (~fly) & (~drop_bleed) & (d_edge > 0.020) & (op > 1e-3) & (mv[:, 2] > 1e-3)
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    return Gaussians3D(mv[idx][None], sv[idx][None], qt[idx][None], co[idx][None], op[idx][None]), far_bleed0


def compute_clean_core_v3(Z0, A0, Zk, Ak, E_k, f_d, cx, cy) -> dict:
    """Matches S0's 4.5% inner solid border so S2 fully backs the entire 2.0%..4.5% feathered strip!"""
    cc = V2.compute_clean_core_v2(Z0, A0, Zk, Ak, E_k, f_d, cx, cy)
    H, W = Z0.shape
    u0, v0 = cc["u0"], cc["v0"]
    in_solid = (u0 >= 0.045 * W) & (u0 <= 0.955 * W) & (v0 >= 0.045 * H) & (v0 <= 0.955 * H)
    cc["clean"] = cc["clean"] & in_solid
    cc["mask"] = ~cc["clean"]
    return cc


def main():
    slugs = sys.argv[1:] or []
    OUT_V3.mkdir(parents=True, exist_ok=True)

    sharp = L.core.load_model()
    sam = L.Sam()
    preps = {}
    reps = {}
    for slug in slugs:
        t0 = time.time()
        print(f"\n[L16-v3 Prep] {slug}", flush=True)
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
        st1, parse_js = L16._find_s1_and_parse(slug)
        pw = st1["plan_world"]
        P = np.asarray(pw["P"], dtype=np.float64)

        g_raw = L.core.predict(sharp, img, f, cx=cx, cy=cy)
        _, a0_raw, z0_raw = L.lf.render_full(g_raw, K0, torch.eye(4, device="cuda"), W, H)
        z0_np, a0_np = z0_raw.cpu().numpy(), a0_raw.cpu().numpy()
        valid = np.isfinite(z0_np) & (z0_np > 0) & (a0_np > 0.5)
        z0f = np.where(valid, z0_np, np.nanmax(np.where(valid, z0_np, np.nan)))
        z_max_piv = L16.PIVOT_NEAR * float(np.percentile(z0_np[valid], 5))
        z_min_anchor = float(np.percentile(z0_np[valid], 1))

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

        _, A0_pre, Z0_pre = L16.render_srgb(g0, K0, torch.eye(4, device="cuda"), W, H)
        g_s0, _ = build_s0_v3(g0, Z0_pre, A0_pre, f_d, cxd, cyd)
        _, A0, Z0 = L16.render_srgb(g_s0, K0, torch.eye(4, device="cuda"), W, H)

        E_L = L16._cam_clamped(P, -L16.GEN_YAW, z_max_piv)
        E_R = L16._cam_clamped(P, +L16.GEN_YAW, z_max_piv)
        views = {}
        for side, E_k in (("L", E_L), ("R", E_R)):
            im_s0_k, Ak, Zk = L16.render_srgb(g_s0, K0, E_k, W, H)
            cc = compute_clean_core_v3(Z0_pre, A0_pre, Zk, Ak, E_k, f_d, cxd, cyd)
            im_clean = LF.bicubic_warp_from_i0(img, cc, im_s0_k, s)
            views[side] = dict(E=E_k.cpu(), im_s0=im_s0_k, raw=im_clean, mask=cc["mask"], cc=cc, Ak=Ak, Zk=Zk)

        # Also prune hidden-at-0deg S0 splats that project into M_L or M_R
        n_before = g_s0.mean_vectors.shape[1]
        g_s0 = V2.prune_s0_masked_ghosts(
            g_s0, Z0_pre, [(E_L, views["L"]["mask"]), (E_R, views["R"]["mask"])], f_d, cxd, cyd
        )
        print(f"  S0 v3: {n_before:,} -> {g_s0.mean_vectors.shape[1]:,} pts ({time.time()-t0:.1f}s)", flush=True)

        # Reuse clean ab_qie 2D views (or ab_fill for 7C204234? No, keep 100% uniform ab_qie so it's 100% universal!)
        src_dir = L16.OUT_ROOT / "ab_qie" / slug
        reps[slug] = {
            "L": np.asarray(Image.open(src_dir / "rep_L.jpg").convert("RGB")),
            "R": np.asarray(Image.open(src_dir / "rep_R.jpg").convert("RGB")),
        }
        preps[slug] = dict(
            slug=slug, img_s=img_s, W=W, H=H, f_d=f_d, cx=cxd, cy=cyd, K0=K0.cpu(),
            P=P, z_max_piv=z_max_piv, z_min_anchor=z_min_anchor,
            g_s0=g_s0.to("cpu"), Z0=Z0_pre, A0=A0_pre, objs=objs, views=views,
        )

    sam.release()
    del sam, sharp
    gc.collect()
    torch.cuda.empty_cache()

    LF.run_stage345_all("qie_v3", preps, reps, OUT_V3)


if __name__ == "__main__":
    main()
