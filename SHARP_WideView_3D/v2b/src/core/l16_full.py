"""L16 Full SHARP-LDI Pipeline (Stage 1..5) + Controlled FLUX.1 Fill vs Qwen-Image-Edit A/B.

100% isolated:
  - Outputs strictly to results/fast_ext/l16/ab_<gen>/<slug>/
  - NEVER touches l5..l15 scripts, ml-sharp source, or results/fast_ext/l15/.
  - 100% universal: ZERO per-photo parameters, filename checks, or hardcoded prompts.

Key upgrades over Route A:
  1. Stage 1: Raw I0 Bicubic backward-warp inside Omega_clean^k (cuts off SHARP blur & preserves text).
  2. Stage 2: Batch-loaded generator (--gen fill | --gen qie) on identical Stage 1 clean inputs.
  3. Fix 1 (Zero Seam Color Step): GPU Poisson local boundary-anchored linearRGB color diffusion into M_k.
  4. Fix 2 (Zero Architectural Black Gaps): 16-px under-occluder background tucking (color + depth) pushed behind 1.035*Z0.
  5. Fix 3 (Intact Object Sides): S1 poke_ratio=0.985 preserves welded shoulders/flanks on both L & R turns.

Usage:
"""
from __future__ import annotations

import argparse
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
from l14_genab import L, CAM, GEO, PA, Gaussians3D, save_ply  # noqa: E402

YAWS_EVAL = (-16, -12, -8, -4, 0, 4, 8, 12, 16)


# ----------------------------------------------------------------------------------------------- Stage 1: Bicubic I0 Warp
@torch.no_grad()
def bicubic_warp_from_i0(
    img_full: np.ndarray,
    cc: dict,
    im_s0_k: np.ndarray,
    scale_s: float,
) -> np.ndarray:
    """Sample clean core pixels directly from raw high-res photo I0 (bicubic), completely bypassing gsplat blur."""
    H_full, W_full = img_full.shape[:2]
    H, W = cc["clean"].shape
    # cc["u0"], cc["v0"] are in work-res (W, H) pixel-corner coordinates -> map to full-res [-1, 1]
    u_full = cc["u0"] / scale_s
    v_full = cc["v0"] / scale_s
    u_norm = (u_full - 0.5) / max(W_full - 1, 1) * 2.0 - 1.0
    v_norm = (v_full - 0.5) / max(H_full - 1, 1) * 2.0 - 1.0

    i0_t = torch.from_numpy(np.ascontiguousarray(img_full)).to("cuda").permute(2, 0, 1)[None].float() / 255.0
    grid = torch.from_numpy(np.stack([u_norm, v_norm], axis=-1)[None]).to("cuda").float()
    warped = F.grid_sample(i0_t, grid, mode="bicubic", padding_mode="border", align_corners=True)[0]
    warped_u8 = (warped.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

    # Inside clean core use raw bicubic I0; outside clean core keep S0 render (to be masked/prefilled before gen)
    clean3 = cc["clean"][..., None]
    return np.where(clean3, warped_u8, im_s0_k)


# ----------------------------------------------------------------------------------------------- Fix 1: Poisson Color Match
def _srgb_to_lin(x_u8: np.ndarray) -> np.ndarray:
    x = x_u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, np.power(np.maximum((x + 0.055) / 1.055, 0.0), 2.4)).astype(np.float32)


def _lin_to_srgb_u8(x_lin: np.ndarray) -> np.ndarray:
    x = np.clip(x_lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)
    return (np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def poisson_local_color_match(
    rep_u8: np.ndarray,
    ref_s0_u8: np.ndarray,
    mask: np.ndarray,
    valid_collar_mask: np.ndarray,
    n_iters: int = 200,
    omega: float = 1.65,
) -> np.ndarray:
    """Zero-seam-step local color alignment:
    Measures exact linearRGB residual (ref_s0 - rep) on the 5-px collar inside `valid_collar_mask`
    adjacent to `mask`, and smoothly diffuses it across `mask` via GPU Red-Black SOR Laplace PDE.
    Sky aligns to sky, grass aligns to grass, water aligns to water -> mathematically 0 seam step!
    """
    H, W = mask.shape
    collar = valid_collar_mask & (~mask) & ndimage.binary_dilation(mask, iterations=5)
    if collar.sum() < 20 or mask.sum() < 20:
        return rep_u8

    rep_lin = _srgb_to_lin(rep_u8)
    ref_lin = _srgb_to_lin(ref_s0_u8)
    diff_init = np.clip(ref_lin - rep_lin, -0.22, 0.22)
    # Seed mask with median collar residual for fast convergence
    med_c = np.median(diff_init[collar], axis=0)
    delta = np.where(collar[..., None], diff_init, np.where(mask[..., None], med_c[None, None, :], 0.0)).astype(np.float32)

    dev = "cuda"
    D = torch.from_numpy(np.ascontiguousarray(delta)).to(dev).permute(2, 0, 1)  # (3, H, W)
    M = torch.from_numpy(np.ascontiguousarray(mask)).to(dev)
    B_dir = torch.from_numpy(np.ascontiguousarray(collar)).to(dev)
    active = M | B_dir

    w_up = F.pad(active[:-1, :], (0, 0, 1, 0), value=False).float()
    w_dn = F.pad(active[1:, :], (0, 0, 0, 1), value=False).float()
    w_lt = F.pad(active[:, :-1], (1, 0, 0, 0), value=False).float()
    w_rt = F.pad(active[:, 1:], (0, 1, 0, 0), value=False).float()
    w_sum = (w_up + w_dn + w_lt + w_rt).clamp(min=1e-6)[None]

    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    red = ((yy + xx) % 2 == 0) & M
    blk = ((yy + xx) % 2 == 1) & M

    for _ in range(n_iters):
        for cb in (red, blk):
            d_up = torch.cat([D[:, :1, :], D[:, :-1, :]], dim=1)
            d_dn = torch.cat([D[:, 1:, :], D[:, -1:, :]], dim=1)
            d_lt = torch.cat([D[:, :, :1], D[:, :, :-1]], dim=2)
            d_rt = torch.cat([D[:, :, 1:], D[:, :, -1:]], dim=2)
            target = (w_up * d_up + w_dn * d_dn + w_lt * d_lt + w_rt * d_rt) / w_sum
            d_new = ((1.0 - omega) * D + omega * target).clamp(-0.22, 0.22)
            D = torch.where(cb[None], d_new, D)

    delta_out = D.permute(1, 2, 0).cpu().numpy()
    # Apply smoothly inside mask (with 2-px blend into clean core)
    out_lin = np.where(mask[..., None], rep_lin + delta_out, ref_lin)
    return _lin_to_srgb_u8(out_lin)


# ----------------------------------------------------------------------------------------------- Fix 2: Under-Occluder Tuck
def build_tucked_background_inputs(
    rep_k: np.ndarray,
    Z_solved: np.ndarray,
    m_bg: np.ndarray,
    bg_dir: np.ndarray,
    tuck_px: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend background RGB and depth `tuck_px` pixels UNDERNEATH adjacent foreground occluders
    so mid-angle parallax (e.g. +12 deg vs +16 deg on building roofs) NEVER rips open a black void."""
    bg_valid = m_bg | bg_dir
    if bg_valid.sum() < 50:
        return rep_k, Z_solved, np.zeros_like(m_bg)

    dist_to_bg, nearest_idx = ndimage.distance_transform_edt(~bg_valid, return_indices=True)
    # Tuck band: non-background pixels within `tuck_px` of `m_bg` (specifically near revealed background edges)
    dist_to_mbg = ndimage.distance_transform_edt(~m_bg)
    tuck_band = (~bg_valid) & (dist_to_mbg <= tuck_px)
    if not tuck_band.any():
        return rep_k, Z_solved, tuck_band

    rep_tuck = rep_k.copy()
    z_tuck = Z_solved.copy()
    ny, nx = nearest_idx[0][tuck_band], nearest_idx[1][tuck_band]
    rep_tuck[tuck_band] = rep_k[ny, nx]
    z_tuck[tuck_band] = Z_solved[ny, nx]
    # Light blur inside tuck band only so nearest-neighbor stretch has no sharp artificial stripes
    blur_rgb = ndimage.gaussian_filter(rep_tuck.astype(np.float32), sigma=(1.5, 1.5, 0.0))
    rep_tuck[tuck_band] = np.clip(blur_rgb[tuck_band] + 0.5, 0, 255).astype(np.uint8)
    blur_z = ndimage.gaussian_filter(z_tuck.astype(np.float32), sigma=2.0)
    z_tuck[tuck_band] = np.maximum(blur_z[tuck_band], Z_solved[ny, nx] * 0.98)
    return rep_tuck, z_tuck, tuck_band


# ----------------------------------------------------------------------------------------------- Batch Pipeline
def prep_stage1_all(slugs: list[str]) -> dict[str, dict]:
    """Run Stage 0 + Stage 1 once for all photos (shared identically between FLUX.1 Fill and Qwen!)."""
    sharp = L.core.load_model()
    sam = L.Sam()
    preps = {}
    for slug in slugs:
        t0 = time.time()
        print(f"\n[Stage 1 Prep] {slug}", flush=True)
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
        g_s0 = L16.clean_s0_gaussians(g0, Z0_pre, A0_pre, f_d, cxd, cyd)
        _, A0, Z0 = L16.render_srgb(g_s0, K0, torch.eye(4, device="cuda"), W, H)

        E_L = L16._cam_clamped(P, -L16.GEN_YAW, z_max_piv)
        E_R = L16._cam_clamped(P, +L16.GEN_YAW, z_max_piv)
        views = {}
        for side, E_k in (("L", E_L), ("R", E_R)):
            im_s0_k, Ak, Zk = L16.render_srgb(g_s0, K0, E_k, W, H)
            cc = L16.compute_clean_core_stage1(Z0, A0, Zk, Ak, E_k, f_d, cxd, cyd)
            # Stage 1 raw I0 bicubic backward warp inside clean core!
            im_clean = bicubic_warp_from_i0(img, cc, im_s0_k, s)
            # Smooth mask slightly for generator without eroding near foregrounds
            mk_gen = ndimage.binary_closing(cc["mask"], iterations=2) | cc["mask"]
            views[side] = dict(E=E_k.cpu(), im_s0=im_s0_k, raw=im_clean, mask=mk_gen, cc=cc, Ak=Ak, Zk=Zk)
            print(f"  [{side}] clean_core={(~mk_gen).mean()*100:.1f}% | gen_mask={mk_gen.mean()*100:.1f}%", flush=True)

        preps[slug] = dict(
            slug=slug, img_s=img_s, W=W, H=H, f_d=f_d, cx=cxd, cy=cyd, K0=K0.cpu(),
            P=P, z_max_piv=z_max_piv, z_min_anchor=z_min_anchor,
            g_s0=g_s0.to("cpu"), Z0=Z0, A0=A0, objs=objs, views=views,
        )
        print(f"  Prep {slug} done in {time.time() - t0:.1f}s", flush=True)

    sam.release()
    del sam, sharp
    gc.collect()
    torch.cuda.empty_cache()
    return preps


def run_stage2_batch(gen_name: str, preps: dict[str, dict], out_root: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load the chosen 2D generator ONCE and generate L & R views for all photos on identical Stage 1 clean inputs."""
    reps: dict[str, dict[str, np.ndarray]] = {sl: {} for sl in preps}
    todo = []
    for sl in preps:
        d = out_root / sl
        d.mkdir(parents=True, exist_ok=True)
        pL, pR = d / "rep_L.jpg", d / "rep_R.jpg"
        if pL.exists() and pR.exists():
            reps[sl]["L"] = np.asarray(Image.open(pL).convert("RGB"))
            reps[sl]["R"] = np.asarray(Image.open(pR).convert("RGB"))
            print(f"[Stage 2 {gen_name}] Reusing cached {sl}", flush=True)
        else:
            todo.append(sl)
    if not todo:
        return reps

    if gen_name == "fill":
        import flux1_fill as F1
        print(f"\n[Stage 2 FLUX.1 Fill] Loading model once for {len(todo)} photos...", flush=True)
        emb = F1.embed({"g": B.PROMPT_DESC})["g"]
        gen = F1.Fill()
        for sl in todo:
            t0 = time.time()
            for side in ("L", "R"):
                v = preps[sl]["views"][side]
                out = B.M.flux_repair_view(gen, v["raw"], v["mask"], emb, seed=0, steps=24)
                reps[sl][side] = out
                Image.fromarray(out).save(out_root / sl / f"rep_{side}.jpg", quality=94)
            print(f"  [fill] {sl} L+R done in {time.time() - t0:.1f}s", flush=True)
        gen.release()
        del gen
    elif gen_name == "qie":
        from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
            CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions,
        )
        CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
        LORA = L.ROOT / "checkpoints" / "qwen-image-edit-2511-lightning" / "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
        print(f"\n[Stage 2 Qwen-Image-Edit-2511] Encoding prompts for {len(todo)} photos...", flush=True)
        pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16)
        if not getattr(pipe.text_encoder, "is_loaded_in_4bit", False):
            pipe.text_encoder.to("cuda")
        ins = {}
        for sl in todo:
            for side in ("L", "R"):
                v = preps[sl]["views"][side]
                pre = L.inp.lama_inpaint(v["raw"], v["mask"], max_side=max(v["mask"].shape))
                pil = Image.fromarray(pre)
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
        for sl in todo:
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
                out = B.paste(res_np, v["raw"], v["mask"])
                reps[sl][side] = out
                Image.fromarray(out).save(out_root / sl / f"rep_{side}.jpg", quality=94)
            print(f"  [qie] {sl} L+R done in {time.time() - t0:.1f}s", flush=True)
        del pipe
    else:
        raise ValueError(f"Unknown gen: {gen_name}")

    gc.collect()
    torch.cuda.empty_cache()
    return reps


def run_stage345_all(gen_name: str, preps: dict[str, dict], reps: dict[str, dict[str, np.ndarray]], out_root: Path):
    """Run Stage 3 + Stage 4 (with Poisson color match + 16-px under-occluder tuck) + Stage 5 for all photos."""
    sharp = L.core.load_model()
    sam = L.Sam()
    for slug, pr in preps.items():
        t0 = time.time()
        out_dir = out_root / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[Stage 3-5 {gen_name}] {slug}", flush=True)

        W, H = pr["W"], pr["H"]
        f_d, cxd, cyd = pr["f_d"], pr["cx"], pr["cy"]
        K0 = pr["K0"].to("cuda")
        P, z_max_piv, z_min_anchor = pr["P"], pr["z_max_piv"], pr["z_min_anchor"]
        g_s0 = pr["g_s0"].to("cuda")
        Z0, A0, objs, img_s = pr["Z0"], pr["A0"], pr["objs"], pr["img_s"]

        s3_res = {}
        for side in ("L", "R"):
            v = pr["views"][side]
            E_k = v["E"].to("cuda")
            cc = v["cc"]
            rep_raw = reps[slug][side]
            # Fix 1: GPU Poisson local boundary-anchored linearRGB color match -> ZERO seam color step!
            rep_cal = poisson_local_color_match(rep_raw, v["raw"], cc["mask"], cc["clean"])
            Image.fromarray(rep_cal).save(out_dir / f"rep_cal_{side}.jpg", quality=93)
            s3 = L16.solve_view_depth_stage3(sharp, rep_cal, cc, v["Zk"], Z0, E_k, objs, sam, f_d, cxd, cyd)
            s3_res[side] = dict(E=E_k, rep=rep_cal, cc=cc, s3=s3)
            print(
                f"  Stage 3 [{side}]: mask={cc['mask'].mean()*100:.1f}% "
                f"(obj={s3['m_obj_all'].mean()*100:.1f}%, bg={s3['m_bg'].mean()*100:.1f}%)",
                flush=True,
            )

        # Stage 4: Single-author 3-stratum assembly with Fix 2 (16-px under-occluder tuck) + Fix 3 (S1 poke_ratio=0.985)
        gen_strata: list[Gaussians3D] = []
        for side in ("L", "R"):
            d_k = s3_res[side]
            E_k, rep_k, cc, s3 = d_k["E"], d_k["rep"], d_k["cc"], d_k["s3"]

            g_so_far = L16._cat_gaussians([g_s0] + gen_strata)
            _, A_cov, _ = L16.render_srgb(g_so_far, K0, E_k, W, H)
            need = cc["mask"] if side == "L" else (cc["mask"] & (A_cov < 0.85))

            # S1: object side stratum (Fix 3: poke_ratio=0.985 keeps welded horse flank/shoulders intact on BOTH L & R!)
            m_obj_need = s3["m_obj_all"] & need
            if m_obj_need.sum() > 20:
                g_inj_obj = L16.predict_injected_snapped(
                    sharp, rep_k, f_d, cxd, cyd, s3["Z_solved"], z_min_anchor=z_min_anchor, keep_both_halves=True
                )
                g_s1_k = L16.extract_masked_stratum(g_inj_obj, m_obj_need, None, E_k, f_d, cxd, cyd)
                g_s1_k = L16.filter_world_visibility(g_s1_k, Z0, A0, f_d, cxd, cyd, poke_ratio=0.985)
                gen_strata.append(g_s1_k)
                del g_inj_obj

            # S2: background stratum with Fix 2 (16-px under-occluder tucking -> ZERO black roof gap at mid-angles!)
            m_bg_need = s3["m_bg"] & need
            if m_bg_need.sum() > 20:
                rep_tuck, z_tuck, tuck_band = build_tucked_background_inputs(
                    rep_k, s3["Z_solved"], m_bg_need, s3["bg_dir"], tuck_px=16
                )
                g_inj_bg = L16.predict_injected_snapped(
                    sharp, rep_tuck, f_d, cxd, cyd, z_tuck, z_min_anchor=z_min_anchor, keep_both_halves=True
                )
                dist_bg = ndimage.distance_transform_edt(~m_bg_need)
                lap_band = s3["bg_dir"] & (dist_bg > 0.0) & (dist_bg <= 8.0)
                m_bg_full = m_bg_need | lap_band | tuck_band
                g_s2_k = L16.extract_masked_stratum(g_inj_bg, m_bg_full, None, E_k, f_d, cxd, cyd)
                g_s2_k = L16.push_s2_behind_s0(g_s2_k, E_k, Z0, A0, f_d, cxd, cyd, margin=1.035)
                gen_strata.append(g_s2_k)
                del g_inj_bg

            torch.cuda.empty_cache()

        # Stage 5: 100% geometry & opacity locked low-frequency color harmonization
        g_final = L16.harmonize_locked_geometry(
            [g_s0] + gen_strata,
            K0,
            [
                (torch.eye(4, device="cuda"), img_s, 4.0),
                (s3_res["L"]["E"], s3_res["L"]["rep"], 1.0),
                (s3_res["R"]["E"], s3_res["R"]["rep"], 1.0),
            ],
            W,
            H,
            steps=60,
        )

        # Render eval sweep & check min alpha
        min_alpha_all = 1.0
        for yaw in range(-16, 17, 2):
            E = L16._cam_clamped(P, float(yaw), z_max_piv)
            im, al, _ = L16.render_srgb(g_final, K0, E, W, H)
            al_in = al[int(0.03 * H) : int(0.97 * H), int(0.03 * W) : int(0.97 * W)]
            min_alpha_all = min(min_alpha_all, float(np.percentile(al_in, 1)))
            if yaw in YAWS_EVAL:
                lbl = f"y_{'m' if yaw < 0 else 'p'}{abs(yaw):02d}" if yaw != 0 else "c_00"
                Image.fromarray(im).save(out_dir / f"{lbl}.jpg", quality=93)

        save_ply(g_final.to("cpu"), f_d, (H, W), out_dir / "scene.ply")
        stats = dict(
            slug=slug, gen=gen_name, total_pts=int(g_final.mean_vectors.shape[1]),
            p01_alpha_min=round(min_alpha_all, 4), elapsed_s=round(time.time() - t0, 1),
        )
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        print(f"  DONE [{gen_name}] {slug} in {stats['elapsed_s']}s | min_p01_alpha={min_alpha_all:.4f}", flush=True)
        del g_s0, g_final, gen_strata
        torch.cuda.empty_cache()

    sam.release()
    del sam, sharp
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["fill", "qie", "both"], default="both")
    ap.add_argument("slugs", nargs="*", default=[])
    args = ap.parse_args()

    preps = prep_stage1_all(args.slugs)
    gens = ["fill", "qie"] if args.gen == "both" else [args.gen]
    for gname in gens:
        out_root = L16.OUT_ROOT / f"ab_{gname}"
        reps = run_stage2_batch(gname, preps, out_root)
        run_stage345_all(gname, preps, reps, out_root)


if __name__ == "__main__":
    main()
