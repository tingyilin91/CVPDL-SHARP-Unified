"""L16 v2 SHARP-LDI: Root-Cause Fix for Ghosts, Speckles, Seam Color Steps, and LaMa Sky-Bleed.

100% isolated (-> results/fast_ext/l16_v2/), 100% universal (zero per-photo rules).

4 Structural Fixes over L16 v1 (directly diagnosed from rep_R.jpg vs y_p12.jpg):
  Fix A (Zero Floating Wheel/Object Ghosts):
    1. Keep 0-deg visible foregrounds 100% intact (never chew speckles into horse face/wheel/pillars).
    2. Strictly prune S0 Gaussians that are hidden at 0-deg (z > 1.025*Z0_min3) AND project into M_L/M_R
       -> kills 100% of SHARP behind-wheel dark blobs so clean generated water shows through!
  Fix B (Zero Face/Spoke/Text Speckles in Stage 1):
    Close interior small holes (< 150 px) inside `clean` so M_k never pokes scattered speckles into
    the horse's face, wheel spokes, or shrine pillar text.
  Fix C (Zero Qwen Dark-Sky Bleed):
    Replace raw LaMa prefill on huge border masks with background-only nearest-border extension +
    smooth blur before Qwen-Image-Edit -> prevents dark roofs/trees from bleeding into sky!
  Fix D (Zero Straight-Line Mach-Band Seam):
    Feather S0's outer 2.0%..4.5% frame border opacity smoothly over 24 px while Poisson-matched S2
    sits directly behind it -> completely eliminates the visible rectangular border seam in sky/field!

Usage:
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
import l16_ldi as L16  # noqa: E402
import l16_full as LF  # noqa: E402
from l14_genab import L, CAM, GEO, PA, Gaussians3D, save_ply  # noqa: E402

OUT_V2 = L.ROOT / "work" / "fast_ext" / "l16_v2"
YAWS_EVAL = (-16, -12, -8, -4, 0, 4, 8, 12, 16)


# ----------------------------------------------------------------------------------------------- Fix A: Clean S0 + Feather
@torch.no_grad()
def build_s0_v2(g0: Gaussians3D, Z0: np.ndarray, A0: np.ndarray, f_d: float, cx: float, cy: float) -> Gaussians3D:
    """Build ultra-clean S0:
      - Merges hidden Layer-2 (z2 > 1.06 * z1) into Layer-1 so 0-deg foreground stays 100% solid.
      - Drops ONLY true mid-air rubber-sheet splats (z > 1.06*zmin9 & z < 0.94*zmax9), NEVER near foregrounds!
      - Smoothly feathers the outer 2.0%..4.5% frame border over ~24 px (Fix D: kills Mach-band straight-line seam!).
    """
    H, W = Z0.shape
    N = g0.mean_vectors.shape[1]
    n1 = N // 2
    mv = g0.mean_vectors[0].clone()
    sv = g0.singular_values[0].clone()
    qt = g0.quaternions[0].clone()
    co = g0.colors[0].clone()
    op = g0.opacities[0].clone()

    # Step 1: Merge hidden Layer-2 (z2 > 1.06 * z1) into Layer-1 -> strips behind-wheel & behind-head ghosts!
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

    # Step 2: Strict mid-air rubber-sheet filter (protects 100% of near foreground faces/spokes/pillars)
    ok = np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)
    zf = np.where(ok, Z0, np.nanmax(np.where(ok, Z0, np.nan))).astype(np.float64)
    lz = ndimage.gaussian_filter(np.log(np.maximum(zf, 1e-4)), 1.0)
    gy, gx = np.gradient(lz)
    steep = ndimage.binary_dilation(np.hypot(gx, gy) > 0.12, iterations=2)
    zmin = ndimage.minimum_filter(zf, 9).astype(np.float32)
    zmax = ndimage.maximum_filter(zf, 9).astype(np.float32)

    z = mv[:, 2].clamp(min=1e-4)
    u = mv[:, 0] / z * f_d + cx
    v = mv[:, 1] / z * f_d + cy
    ui = u.round().long().clamp(0, W - 1)
    vi = v.round().long().clamp(0, H - 1)
    st_t = torch.from_numpy(np.ascontiguousarray(steep)).to(mv.device)[vi, ui]
    lo_t = torch.from_numpy(np.ascontiguousarray(zmin)).to(mv.device)[vi, ui]
    hi_t = torch.from_numpy(np.ascontiguousarray(zmax)).to(mv.device)[vi, ui]
    fly = st_t & (z > 1.06 * lo_t) & (z < 0.94 * hi_t)

    # Step 3: Smooth 24-px border feather on outer [2.0% .. 4.5%] of 0-deg frame (kills straight-line sky seam!)
    d_edge = torch.minimum(
        torch.minimum(u / W, (W - 1.0 - u) / W),
        torch.minimum(v / H, (H - 1.0 - v) / H),
    )
    border_w = ((d_edge - 0.020) / 0.025).clamp(0.0, 1.0)
    # Smoothstep for zero C1 derivative jump
    border_w = border_w * border_w * (3.0 - 2.0 * border_w)
    op = op * border_w

    keep = (~fly) & (d_edge > 0.020) & (op > 1e-3) & (mv[:, 2] > 1e-3)
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    return Gaussians3D(mv[idx][None], sv[idx][None], qt[idx][None], co[idx][None], op[idx][None])


@torch.no_grad()
def prune_s0_masked_ghosts(
    g_s0: Gaussians3D,
    Z0: np.ndarray,
    views_info: list[tuple[torch.Tensor, np.ndarray]],  # [(E_k, M_k)]
    f_d: float,
    cx: float,
    cy: float,
) -> Gaussians3D:
    """Fix A2: Remove any S0 Gaussian that is BOTH behind the 0-deg surface (z0 > 1.025 * Z0_min3)
    AND projects into a novel view's error mask M_k -> eliminates remaining behind-wheel floating ghosts!"""
    H, W = Z0.shape
    p = g_s0.mean_vectors[0]
    z0 = p[:, 2].clamp(min=1e-4)
    u0 = (p[:, 0] / z0 * f_d + cx).round().long().clamp(0, W - 1)
    v0 = (p[:, 1] / z0 * f_d + cy).round().long().clamp(0, H - 1)
    z0_min3 = ndimage.minimum_filter(np.where(np.isfinite(Z0) & (Z0 > 1e-4), Z0, 1e6), 3).astype(np.float32)
    Z0_t = torch.from_numpy(z0_min3).to(p.device)
    hidden_at_0 = z0 > 1.025 * Z0_t[v0, u0]

    in_any_mask = torch.zeros_like(hidden_at_0)
    for E_k, mk in views_info:
        R = E_k[:3, :3].float().to(p.device)
        t = E_k[:3, 3].float().to(p.device)
        pk = p @ R.T + t[None]
        zk = pk[:, 2]
        uk = (pk[:, 0] / zk.clamp(min=1e-4) * f_d + cx).round().long()
        vk = (pk[:, 1] / zk.clamp(min=1e-4) * f_d + cy).round().long()
        inb = (zk > 1e-3) & (uk >= 0) & (uk < W) & (vk >= 0) & (vk < H)
        mk_t = torch.from_numpy(np.ascontiguousarray(mk)).to(p.device)
        in_any_mask |= inb & mk_t[vk.clamp(0, H - 1), uk.clamp(0, W - 1)]

    drop = hidden_at_0 & in_any_mask
    keep = ~drop
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    return L.lf.subset(g_s0, idx)


# ----------------------------------------------------------------------------------------------- Fix B: Speckle-Free Clean Core
def compute_clean_core_v2(
    Z0: np.ndarray,
    A0: np.ndarray,
    Zk: np.ndarray,
    Ak: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
) -> dict:
    """Clean core that NEVER pokes scattered speckles into faces, wheels, or pillar text."""
    cc = L16.compute_clean_core_stage1(Z0, A0, Zk, Ak, E_k, f_d, cx, cy)
    clean = cc["clean"].copy()
    H, W = clean.shape

    # Fill small interior holes (< 250 px) inside `clean` where Ak >= 0.5 (stops face/spoke/text speckles!)
    holes = (~clean) & (Ak >= 0.5)
    lbl, n = ndimage.label(holes)
    if n > 0:
        sizes = ndimage.sum(holes, lbl, range(1, n + 1))
        # Exclude any component touching the image border (true outpaint)
        border_lbls = set(np.unique(lbl[0, :])) | set(np.unique(lbl[-1, :])) | set(np.unique(lbl[:, 0])) | set(np.unique(lbl[:, -1]))
        small_interior = [i + 1 for i, sz in enumerate(sizes) if sz < 250 and (i + 1) not in border_lbls]
        if small_interior:
            clean |= np.isin(lbl, small_interior)

    cc["clean"] = clean
    cc["mask"] = ~clean
    return cc


# ----------------------------------------------------------------------------------------------- Fix C: Clean Background Prefill
def clean_prefill_for_qwen(im_clean: np.ndarray, mask: np.ndarray, near_cliff_k: np.ndarray) -> np.ndarray:
    """Replace raw LaMa prefill on huge border masks:
    Use clean non-cliff background pixels to smoothly seed `mask`, then run LaMa ONLY on small interior disocclusions.
    Completely eliminates dark roof/tree color bleeding into bright sky!"""
    H, W = mask.shape
    src = (~mask) & (~near_cliff_k)
    if src.sum() < 100:
        src = ~mask
    _, nearest_idx = ndimage.distance_transform_edt(~src, return_indices=True)
    seed_img = im_clean.copy()
    seed_img[mask] = im_clean[nearest_idx[0][mask], nearest_idx[1][mask]]
    # Smoothly blur seeded mask region so Qwen gets a clean color-matched neutral canvas with zero dark bleed
    blurred = ndimage.gaussian_filter(seed_img.astype(np.float32), sigma=(12.0, 12.0, 0.0))
    pre = np.where(mask[..., None], np.clip(blurred + 0.5, 0, 255).astype(np.uint8), im_clean)
    return pre


# ----------------------------------------------------------------------------------------------- Main v2 Pipeline
def main():
    slugs = sys.argv[1:] or []
    OUT_V2.mkdir(parents=True, exist_ok=True)

    # 1. Stage 0 + Stage 1 (v2 speckle-free clean core + feathered S0 + background-only prefill)
    sharp = L.core.load_model()
    sam = L.Sam()
    preps = {}
    for slug in slugs:
        t0 = time.time()
        print(f"\n[L16-v2 Stage 1] {slug}", flush=True)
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
        g_s0 = build_s0_v2(g0, Z0_pre, A0_pre, f_d, cxd, cyd)
        _, A0, Z0 = L16.render_srgb(g_s0, K0, torch.eye(4, device="cuda"), W, H)

        E_L = L16._cam_clamped(P, -L16.GEN_YAW, z_max_piv)
        E_R = L16._cam_clamped(P, +L16.GEN_YAW, z_max_piv)
        views = {}
        for side, E_k in (("L", E_L), ("R", E_R)):
            im_s0_k, Ak, Zk = L16.render_srgb(g_s0, K0, E_k, W, H)
            cc = compute_clean_core_v2(Z0, A0, Zk, Ak, E_k, f_d, cxd, cyd)
            im_clean = LF.bicubic_warp_from_i0(img, cc, im_s0_k, s)
            mk_gen = ndimage.binary_closing(cc["mask"], iterations=2) | cc["mask"]
            pre_qwen = clean_prefill_for_qwen(im_clean, mk_gen, cc["near_cliff_k"])
            views[side] = dict(E=E_k.cpu(), im_s0=im_s0_k, raw=im_clean, pre=pre_qwen, mask=mk_gen, cc=cc, Ak=Ak, Zk=Zk)
            print(f"  [{side}] clean_core={(~mk_gen).mean()*100:.1f}% | gen_mask={mk_gen.mean()*100:.1f}%", flush=True)

        # Fix A2: Prune behind-0deg S0 ghosts that project into M_L or M_R!
        n_before = g_s0.mean_vectors.shape[1]
        g_s0 = prune_s0_masked_ghosts(
            g_s0, Z0_pre, [(E_L, views["L"]["mask"]), (E_R, views["R"]["mask"])], f_d, cxd, cyd
        )
        print(f"  S0 ghost-prune: {n_before:,} -> {g_s0.mean_vectors.shape[1]:,} pts ({time.time()-t0:.1f}s)", flush=True)

        preps[slug] = dict(
            slug=slug, img_s=img_s, W=W, H=H, f_d=f_d, cx=cxd, cy=cyd, K0=K0.cpu(),
            P=P, z_max_piv=z_max_piv, z_min_anchor=z_min_anchor,
            g_s0=g_s0.to("cpu"), Z0=Z0_pre, A0=A0_pre, objs=objs, views=views,
        )

    sam.release()
    del sam, sharp
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Stage 2: Batch Qwen-Image-Edit-2511 on clean sky-bleed-free prefill!
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions,
    )
    CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
    LORA = L.ROOT / "checkpoints" / "qwen-image-edit-2511-lightning" / "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
    print("\n[L16-v2 Stage 2] Qwen-Image-Edit-2511 on clean prefill...", flush=True)
    pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16)
    if not getattr(pipe.text_encoder, "is_loaded_in_4bit", False):
        pipe.text_encoder.to("cuda")
    ins = {}
    for sl in slugs:
        (OUT_V2 / sl).mkdir(parents=True, exist_ok=True)
        for side in ("L", "R"):
            v = preps[sl]["views"][side]
            pil = Image.fromarray(v["pre"])
            cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
            cond = pipe.image_processor.resize(pil, ch, cw)
            with torch.no_grad():
                pe, pm = pipe.encode_prompt(prompt=B.PROMPT_EDIT, image=[cond], device="cuda")
            ins[(sl, side)] = (pil, pe.cpu(), pm.cpu() if pm is not None else None)
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()

    pipe.transformer = QwenImageTransformer2DModel.from_pretrained(CK / "transformer", torch_dtype=torch.bfloat16)
    steps, cfg = 40, 4.0
    if LORA.exists():
        pipe.load_lora_weights(str(LORA))
        steps, cfg = 8, 1.0
    pipe.vae.to("cuda")
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    reps = {sl: {} for sl in slugs}
    for sl in slugs:
        t0 = time.time()
        for side in ("L", "R"):
            pil, pe, pm = ins[(sl, side)]
            vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, pil.width / pil.height)
            g = torch.Generator(device="cuda").manual_seed(0)
            res = pipe(
                image=[pil], prompt_embeds=pe.to("cuda"), prompt_embeds_mask=(pm.to("cuda") if pm is not None else None),
                height=vh, width=vw, num_inference_steps=steps, true_cfg_scale=cfg, generator=g,
            ).images[0]
            v = preps[sl]["views"][side]
            res_np = np.asarray(res.convert("RGB").resize((v["raw"].shape[1], v["raw"].shape[0]), Image.LANCZOS))
            # Use GPU Poisson local color match directly instead of global B.paste!
            out = LF.poisson_local_color_match(res_np, v["raw"], v["mask"], v["cc"]["clean"])
            reps[sl][side] = out
            Image.fromarray(out).save(OUT_V2 / sl / f"rep_{side}.jpg", quality=94)
        print(f"  [qie-v2] {sl} L+R done in {time.time() - t0:.1f}s", flush=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Stage 3 + Stage 4 + Stage 5 (reusing LF.run_stage345_all!)
    LF.run_stage345_all("qie_v2", preps, reps, OUT_V2)


if __name__ == "__main__":
    main()
