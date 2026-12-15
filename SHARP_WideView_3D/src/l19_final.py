"""L19 Final SHARP-LDI:
  Universal upgrades over the previous version targeting the 5 exact visual failure modes:
    1. Straight Skeleton Preservation (F34 LSD 3D straight-line depth + F47 attached thin parts)
       -> Straight poles, pillars, blinds, and roof edges NEVER bend when rotating.
    2. Eliminating 3D Rectangular Frustum Seams & Disconnected Lines:
       - F55 + F69 flattens SHARP's bent outer 7% frame-edge depth curtain on all 4 sides.
       - F42 locks S0's smooth outer-border opacity taper (2%..5.5%) so fusion cannot re-sharpen it.
       - Inward 6px seam cleanup + guaranteed 3.5% all-4-sides (including bottom!) mask coverage.
    3. Solid, Non-Transparent Object Bodies:
       - F52 merges SHARP's semi-transparent Layer-2 ghosts into Layer-1 (no ghostly overlap).
       - Stage 3 object-side seeds (SAM m_obj_all) receive a solid opacity floor (0.78).
    4. Open-Scenery Preference & Crisp Texture Continuation:
       - Universal prompt distinguishes cut-off structures (exact line continuation) vs open borders
         (pure natural sky/trees/ground/mist; never invent extra gates, buildings, or people).
       - Stronger deep-border prefill grain prevents flat blurry gray patches.
    5. Per-Photo Orbit Pivot Isolation + Soft Background Fallback (zero black strips).

Stage 2 generator here: Qwen-Image-Edit-2511 (20 steps, TRUE CFG=3.8) -> outputs/qwen2511/ (or $L19_OUT).
No per-photo parameters. Each photo needs Stage 0 (src/stage0_prepare.py) first; run_demo.sh does both.
Usage (from the project root):
  python src/l19_final.py input_photos/a.jpg input_photos/b.jpg
"""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import sys
import time
from pathlib import Path

# Universal geometric & fusion flags:
# - core flags carried over from the previous version: 6,7,9,10,11,12,13,14,17,19,22,24,26,48
# - L19 universal upgrades:
#     34 (LSD 3D straight-line depth), 47 (attached thin parts),
#     42 (S0 may only fade, preserving smooth frustum feathering),
#     52 (merge Layer-2 ghosts into Layer-1 for solid object bodies),
#     55,69 (flatten outer 7% bent depth curtain on all 4 edges with object-edge guard)
os.environ["L15_FIX"] = "6,7,9,10,11,12,13,14,17,19,22,24,26,34,42,47,48,52,55,69"
os.environ["L15_DET"] = "1"

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF / "core")]  # L19 entry scripts + the core library they build on
import l15_fix as F15  # noqa: E402
import l14_genab as B  # noqa: E402
import l16_ldi as L16  # noqa: E402
import l16_v4 as V4  # noqa: E402
from l14_genab import L, PA, C12, Gaussians3D, save_ply  # noqa: E402

OUT_L19 = Path(os.environ.get("L19_OUT", str(L.ROOT / "outputs" / "qwen2511")))
YAWS_EVAL = (-16, -12, -8, -4, 0, 4, 8, 12, 16)

PROMPT_SHARP = (
    "Repair and seamlessly outpaint this photograph with crisp, photorealistic detail matching the exact "
    "lighting, color tone, and depth of field of the original scene. "
    "Rule 1 (Cut-off structures & lines): Wherever an existing wall, shutter, blind, roof, railing, canal, "
    "road, or straight architectural line is cut off at the boundary, continue its exact lines, spacing, "
    "and perspective straight across the seam with zero offset or break. "
    "Rule 2 (Cut-off foreground subjects): Wherever an animal, person, or foreground object is partially "
    "occluded or cut off, naturally complete its full, solid, opaque 3D body, limbs, and ground contact. "
    "Rule 3 (Open outer background): Wherever the outer boundary has NO cut-off man-made structure, extend "
    "ONLY clean, natural open scenery matching the surrounding sky, mist, trees, grass, water, or ground—"
    "do NOT invent new buildings, gates, torii, poles, vehicles, people, animals, or any other new object, "
    "and never repeat or duplicate a subject that is already in the picture. "
    "Never leave blurry gray patches, glowing border lines, or torn bottom edges. Keep existing clear areas unchanged."
)
NEG_PROMPT = (
    "oversaturated, neon colors, blurry gray patch, flat smear, glowing border line, rectangular frame seam, "
    "disconnected lines, misaligned stripes, broken bottom edge, semi-transparent ghost body, "
    "invented extra buildings, extra gates, extra people, extra animals, duplicated subject, extra head, "
    "new object that is not in the original photo, bent pole, distortion, artifacts"
)


def _refine_mask_all_edges(mask: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Universal 4-side edge & seam-edge mask refinement:
    1. Dilates the low-alpha/frustum seam slightly inward (6px) so Qwen never sees or copies S0's jagged edge.
    2. Ensures a clean 3.5% margin on ALL 4 sides (especially bottom on portrait photos!) when alpha drops or nears border.
    """
    H, W = mask.shape
    m = mask.copy()
    # Expand true empty/low-alpha boundary inward by 6px to swallow S0's jagged border pixels
    low_a = alpha < 0.96
    if low_a.any():
        m |= ndimage.binary_dilation(low_a, iterations=6)
    # Guarantee all 4 sides (especially bottom!) cover outer 3.5% where any edge distortion occurs
    bh = max(12, int(round(0.035 * H)))
    bw = max(12, int(round(0.035 * W)))
    border4 = np.zeros((H, W), dtype=bool)
    border4[:bh, :] = True
    border4[H - bh :, :] = True
    border4[:, :bw] = True
    border4[:, W - bw :] = True
    # Only force border4 where alpha < 0.99 or already touching mask (keeps clean interior intact)
    near_mask = ndimage.binary_dilation(m, iterations=10)
    m |= border4 & (near_mask | (alpha < 0.99))
    return m


def _prep_qwen_prefill(raw_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """LaMa interior prefill + fine grain in deep outpaint borders (>25px) so dark forests/skies stay crisp."""
    pre = L.inp.lama_inpaint(raw_u8, mask, max_side=max(mask.shape))
    dist = ndimage.distance_transform_edt(mask)
    deep = dist > 25.0
    if deep.any():
        rng = np.random.default_rng(0)
        noise = rng.normal(0.0, 7.0, size=pre.shape).astype(np.float32)
        w = np.clip((dist - 25.0) / 25.0, 0.0, 1.0)[..., None]
        pre = np.clip(pre.astype(np.float32) + w * noise, 0, 255).astype(np.uint8)
    return pre


def _match_collar_chroma_feathered(
    out_u8: np.ndarray,
    ref_u8: np.ndarray,
    mask: np.ndarray,
    collar: np.ndarray,
    alpha_raw: np.ndarray,
    feather_px: float = 20.0,
) -> np.ndarray:
    """Match chroma on the clean collar to prevent oversaturation, then blend across the mask boundary
    with a smooth 20px cosine feather ramp (only where raw alpha >= 0.95) to eliminate seam steps."""
    o = out_u8.astype(np.float32) / 255.0
    r = ref_u8.astype(np.float32) / 255.0
    if collar.sum() >= 100:
        l_o = 0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2]
        l_r = 0.2126 * r[..., 0] + 0.7152 * r[..., 1] + 0.0722 * r[..., 2]
        c_o = np.sqrt(((o - l_o[..., None]) ** 2).mean(axis=-1))
        c_r = np.sqrt(((r - l_r[..., None]) ** 2).mean(axis=-1))
        sat_scale = float(np.clip(np.median(c_r[collar]) / max(float(np.median(c_o[collar])), 1e-4), 0.65, 1.05))
        o = l_o[..., None] + (o - l_o[..., None]) * sat_scale

    dist_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    t = np.clip(dist_in / max(feather_px, 1.0), 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * t)
    w = np.where(alpha_raw < 0.95, 1.0, w)
    w = np.where(~mask, 0.0, w)
    res = w[..., None] * o + (1.0 - w[..., None]) * r
    return (np.clip(res, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def render_srgb_softbg(g: Gaussians3D, K0: torch.Tensor, E: torch.Tensor, W: int, H: int):
    """Render Gaussians and composite any tiny residual alpha<0.98 gap over a smooth nearest-color background."""
    col, al, dep = L.lf.render_full(g, K0, E, W, H)
    col_np = col.clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float32)
    al_np = al.clamp(0, 1).cpu().numpy().astype(np.float32)
    dep_np = dep.cpu().numpy().astype(np.float32)

    low = al_np < 0.98
    if low.any() and (~low).any():
        valid = al_np >= 0.92
        if valid.any():
            unpre = np.where(valid[..., None], np.clip(col_np / np.maximum(al_np[..., None], 0.1), 0.0, 1.0), 0.0)
            _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
            bg = unpre[idx[0], idx[1]]
            for ch in range(3):
                bg[..., ch] = ndimage.gaussian_filter(bg[..., ch], sigma=10.0)
            col_np = np.clip(col_np + (1.0 - al_np[..., None]) * bg, 0.0, 1.0)

    im = (col_np * 255.0 + 0.5).astype(np.uint8)
    return im, al_np, dep_np


def gen_qie_sharp_batch(preps: dict[str, dict], steps: int = 20, cfg: float = 3.8) -> dict[str, dict[str, np.ndarray]]:
    """High-sharpness Qwen-Image-Edit-2511 with TRUE CFG=3.8 + feathered color lock."""
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions,
    )

    reps: dict[str, dict[str, np.ndarray]] = {sl: {} for sl in preps}
    todo = []
    for sl in preps:
        d = OUT_L19 / sl
        d.mkdir(parents=True, exist_ok=True)
        pL, pR = d / "rep_L.jpg", d / "rep_R.jpg"
        if pL.exists() and pR.exists():
            reps[sl]["L"] = np.asarray(Image.open(pL).convert("RGB"))
            reps[sl]["R"] = np.asarray(Image.open(pR).convert("RGB"))
            print(f"[L19 Stage 2] Reusing cached Qwen views for {sl}", flush=True)
        else:
            todo.append(sl)
    if not todo:
        return reps

    CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
    print(f"\n[L19 Stage 2] Loading Qwen-Image-Edit-2511 ({steps}-step, TRUE CFG={cfg})...", flush=True)
    pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16)
    if not getattr(pipe.text_encoder, "is_loaded_in_4bit", False):
        pipe.text_encoder.to("cuda")

    ins = {}
    for sl in todo:
        for side, v in preps[sl]["views"].items():
            pre = _prep_qwen_prefill(v["raw"], v["mask"])
            pil = Image.fromarray(pre)
            cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
            cond = pipe.image_processor.resize(pil, ch, cw)
            with torch.no_grad():
                pe, pm = pipe.encode_prompt(prompt=PROMPT_SHARP, image=[cond], device="cuda")
                npe, npm = pipe.encode_prompt(prompt=NEG_PROMPT, image=[cond], device="cuda")
            ins[(sl, side)] = (
                pil,
                pe.cpu(),
                pm.cpu() if pm is not None else None,
                npe.cpu(),
                npm.cpu() if npm is not None else None,
            )

    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()

    pipe.transformer = QwenImageTransformer2DModel.from_pretrained(CK / "transformer", torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda")
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    for sl in todo:
        t0 = time.time()
        for side, v in preps[sl]["views"].items():
            pil, pe, pm, npe, npm = ins[(sl, side)]
            vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, pil.width / pil.height)
            g = torch.Generator(device="cuda").manual_seed(0)
            res = pipe(
                image=[pil],
                prompt_embeds=pe.to("cuda"),
                prompt_embeds_mask=(pm.to("cuda") if pm is not None else None),
                negative_prompt_embeds=npe.to("cuda"),
                negative_prompt_embeds_mask=(npm.to("cuda") if npm is not None else None),
                height=vh,
                width=vw,
                num_inference_steps=steps,
                true_cfg_scale=cfg,
                generator=g,
            ).images[0]
            raw = v["raw"]
            res_np = np.asarray(res.convert("RGB").resize((raw.shape[1], raw.shape[0]), Image.LANCZOS))
            collar_ok = (~v["mask"]) & (v["A"] >= 0.96)
            if collar_ok.sum() < 100:
                collar_ok = ~v["mask"]
            out = V4.poisson_color_match_v4(res_np, raw, v["mask"], collar_ok, n_iters=260, max_delta=0.22)
            out = _match_collar_chroma_feathered(out, raw, v["mask"], collar_ok, v["A"], feather_px=20.0)
            reps[sl][side] = out
            Image.fromarray(out).save(OUT_L19 / sl / f"rep_{side}.jpg", quality=95)
        print(f"  [L19 qie-CFG{cfg}-{steps}step] {sl} L+R done in {time.time() - t0:.1f}s", flush=True)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return reps


@torch.no_grad()
def seed_stage3_welded(
    sharp_model,
    sam,
    rep_k: np.ndarray,
    v: dict,
    c: dict,
    objs: list[dict],
    z_min_anchor: float,
) -> Gaussians3D | None:
    """L16 Stage 3 Split-BC Poisson Depth Welding + Direct SHARP Injection with solid object-side opacity."""
    mask = v["mask"]
    if not mask.any():
        return None
    H, W = mask.shape
    f_d, cx, cy = c["f_d"], c["cx"], c["cy"]
    E_k = v["E"].to("cuda")
    Z0, A0 = c["Z0"], c["A0"]

    E_np = E_k.detach().cpu().numpy().astype(np.float64)
    R, t = E_np[:3, :3], E_np[:3, 3]
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64) + 0.5, np.arange(W, dtype=np.float64) + 0.5, indexing="ij")
    zk_safe = np.where(np.isfinite(v["Z"]) & (v["Z"] > 1e-4), v["Z"], 1e6)
    Xk = np.stack([(xx - cx) / f_d * zk_safe, (yy - cy) / f_d * zk_safe, zk_safe], axis=-1)
    X0 = np.einsum("ij,hwj->hwi", R.T, Xk - t[None, None, :])
    z_rep = X0[..., 2]
    u0 = X0[..., 0] / np.maximum(z_rep, 1e-4) * f_d + cx
    v0 = X0[..., 1] / np.maximum(z_rep, 1e-4) * f_d + cy
    u0i = np.clip(np.round(u0 - 0.5).astype(np.int32), 0, W - 1)
    v0i = np.clip(np.round(v0 - 0.5).astype(np.int32), 0, H - 1)

    ok0 = np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)
    zf = np.where(ok0, Z0, np.nanmax(np.where(ok0, Z0, np.nan))).astype(np.float64)
    lz = ndimage.gaussian_filter(np.log(np.maximum(zf, 1e-4)), 0.8)
    gy, gx = np.gradient(lz)
    zmin9 = ndimage.minimum_filter(zf, 9)
    zmax9 = ndimage.maximum_filter(zf, 9)
    cliff0 = (np.hypot(gx, gy) > 0.08) & (zmax9 > 1.12 * zmin9)
    near_cliff0 = (zf <= 1.04 * zmin9) & (ndimage.distance_transform_edt(~cliff0) <= 4.0)

    cc = dict(clean=(~mask), mask=mask, u0i=u0i, v0i=v0i, near_cliff_k=near_cliff0[v0i, u0i])

    s3 = L16.solve_view_depth_stage3(sharp_model, rep_k, cc, v["Z"], Z0, E_k, objs, sam, f_d, cx, cy)
    print(
        f"    Stage 3 weld: mask={mask.mean()*100:.1f}% "
        f"(obj={s3['m_obj_all'].mean()*100:.1f}%, bg={s3['m_bg'].mean()*100:.1f}%) "
        f"| seam_err={s3['seam_err_med']*100:.2f}%",
        flush=True,
    )

    g_inj = L16.predict_injected_snapped(
        sharp_model, rep_k, f_d, cx, cy, s3["Z_solved"], z_min_anchor=z_min_anchor, keep_both_halves=True
    )

    # Boost opacity floor for object-side seeds (m_obj_all) so completed bodies (horse, dog, etc.) are solid, never ghostly!
    m_obj = s3["m_obj_all"]
    if m_obj.any():
        p = g_inj.mean_vectors[0]
        z = p[:, 2].clamp(min=1e-4)
        u = (p[:, 0] / z * f_d + cx).round().long().clamp(0, W - 1)
        vv = (p[:, 1] / z * f_d + cy).round().long().clamp(0, H - 1)
        m_obj_t = torch.from_numpy(m_obj).to(p.device)[vv, u]
        op_new = torch.where(m_obj_t, g_inj.opacities[0].clamp(min=0.78), g_inj.opacities[0])
        g_inj = Gaussians3D(
            g_inj.mean_vectors, g_inj.singular_values, g_inj.quaternions, g_inj.colors, op_new[None]
        )

    # Wide 20px overlap collar tucked cleanly behind S0 (including bottom & side edges)
    m_dil = ndimage.binary_dilation(mask, iterations=20)
    g_world = L16.extract_masked_stratum(g_inj, m_dil, None, E_k, f_d, cx, cy)
    del g_inj

    # F6 poke filter: drop any seed poking IN FRONT of 0-deg surface (z < 0.985 * Z0)
    g_world = L16.filter_world_visibility(g_world, Z0, A0, f_d, cx, cy, poke_ratio=0.985)
    return g_world


def _smooth_wm(mask: np.ndarray, feather_px: float = 24.0) -> np.ndarray:
    """Smooth fusion weight ramp (0.20 outside -> 1.0 inside mask) to prevent hard seam steps."""
    dist_out = ndimage.distance_transform_edt(~mask).astype(np.float32)
    ramp = np.clip(1.0 - dist_out / max(feather_px, 1.0), 0.0, 1.0)
    ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
    return (0.20 + 0.80 * ramp).astype(np.float32)


def _feather_s0_outer_border(g0: Gaussians3D, Z0: np.ndarray, f_d: float, cx: float, cy: float) -> Gaussians3D:
    """Smoothly taper S0 outer frustum border opacity (2.0%..5.5% from 0-deg frame edge).
    Because F42 is enabled in L19, F15.fuse CANNOT push this feathered edge back to a hard 1.0 cliff!"""
    H, W = Z0.shape
    p = g0.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-4)
    u = p[:, 0] / z * f_d + cx
    v = p[:, 1] / z * f_d + cy

    du = torch.minimum(u / W, (W - 1.0 - u) / W)
    dv = torch.minimum(v / H, (H - 1.0 - v) / H)
    d_edge = torch.minimum(du, dv)
    t = ((d_edge - 0.020) / 0.035).clamp(0.0, 1.0)
    taper = 0.15 + 0.85 * (0.5 - 0.5 * torch.cos(torch.pi * t))

    return Gaussians3D(
        g0.mean_vectors,
        g0.singular_values,
        g0.quaternions,
        g0.colors,
        (g0.opacities * taper[None, :]).clamp(1e-4, 1.0),
    )


def build_review_html(slugs: list[str], preps: dict[str, dict], out_name: str = "l19_review.html"):
    """Build 100% self-contained 1024px embedded HTML review page: SHARP 原版 vs L19 Final."""
    def _jpg_b64_full(im_u8: np.ndarray, quality: int = 88) -> str:
        buf = io.BytesIO()
        Image.fromarray(im_u8).save(buf, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    sharp = L.core.load_model()
    data = {}
    for slug in slugs:
        c = preps[slug]
        F15._pivot_max[0] = c["pivot_max"]
        W, H, K0, P = c["W"], c["H"], c["K0"].to("cuda"), c["P"]
        img, cx, cy = B.crop_work(c["info"])
        g_raw = L.core.predict(sharp, img, c["f"], cx=cx, cy=cy)

        frames = {"sharp": [], "l19": []}
        for yaw in YAWS_EVAL:
            E = C12.cam_2d(P, float(yaw), 0.0, 0.0)
            im_sh, _, _ = L16.render_srgb(g_raw, K0, E, W, H)
            frames["sharp"].append(_jpg_b64_full(im_sh))
            lbl = f"y_{'m' if yaw < 0 else 'p'}{abs(yaw):02d}" if yaw != 0 else "c_00"
            im_19 = np.asarray(Image.open(OUT_L19 / slug / f"{lbl}.jpg").convert("RGB"))
            frames["l19"].append(_jpg_b64_full(im_19))
        st19 = json.loads((OUT_L19 / slug / "stats.json").read_text())
        data[slug] = dict(frames=frames, stats=st19)
        del g_raw
        torch.cuda.empty_cache()
    del sharp
    gc.collect()
    torch.cuda.empty_cache()

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SHARP + 2D 生成補全（L19 Final）±16° 互動對比 Demo</title>
<style>
  body {{ background:#111; color:#eee; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:16px; max-width:1500px; margin:auto; }}
  h1 {{ font-size:20px; margin:0 0 8px; }}
  .note {{ color:#bbb; font-size:13px; line-height:1.6; margin-bottom:14px; background:#191a1e; padding:12px 14px; border-radius:8px; border:1px solid #2d3038; }}
  .note b {{ color:#8cf; }}
  .ctrl {{ position:sticky; top:0; z-index:10; background:#1c1c1e; padding:10px 14px; border-radius:10px;
           display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-bottom:16px; border:1px solid #333; }}
  input[type=range] {{ width:280px; }}
  button {{ background:#2d6cdf; color:#fff; border:0; border-radius:6px; padding:6px 14px; cursor:pointer; font-weight:600; }}
  .card {{ background:#1a1a1d; border:1px solid #2e2e32; border-radius:10px; padding:12px; margin-bottom:18px; }}
  .card h2 {{ font-size:15px; margin:0 0 8px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }}
  .meta {{ color:#9ad; font-size:12px; font-weight:normal; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(2, 1fr); gap:12px; }}
  @media (max-width: 1000px) {{ .grid3, .grid2 {{ grid-template-columns:1fr; }} }}
  .col {{ text-align:center; }}
  .col .lbl {{ font-size:13px; color:#ccc; margin-bottom:5px; font-weight:600; }}
  .col img {{ width:100%; border-radius:6px; background:#000; display:block; }}
</style>
</head>
<body>
<h1>SHARP 單張照片轉 3D ＋ 視角補全系統（L19 Final）— ±16° 互動 Demo</h1>
<div class="note">
  <b>L19 通用升級重點（100% 通用演算法、零單圖特調）：</b><br/>
  1. <b>骨架直線保持（F34 + F47）</b>：LSD 直線 3D 深度校正與附著細長物件錨定，確保電線桿、柱體、百葉窗與屋簷轉動時維持筆直。<br/>
  2. <b>消除 3D 外框接縫與斷線（F55 + F69 + F42）</b>：壓平 SHARP 外圍 7% 彎曲深度簾幕，鎖定 2%～5.5% 視錐柔邊衰減（F42 防止最佳化重新銳化），並對四邊（含底部）做 3.5% 完整遮罩與 20px 羽化銜接。<br/>
  3. <b>實體不透明物體補全（F52 + 物體側面實體下限）</b>：合併清除 SHARP 第二層半透明殘影，並提升 SAM 物體側面種子實體透明度下限（0.78），消除馬身/動物半透明霧感。<br/>
  4. <b>空景優先延伸原則</b>：邊界有被切斷之建築/線條/生物時精準延續結構；開放式外緣則優先延伸自然空景（天空/樹林/草地/水面），不憑空亂生多餘建築或人物。<br/>
  <span style="color:#8f8">本檔案為 100% 獨立離線內嵌 HTML，共 {len(slugs)} 張場景。</span>
</div>
<div class="ctrl">
  <label>視角 Yaw：<strong id="yawLbl">0°</strong></label>
  <input id="slider" type="range" min="0" max="{len(YAWS_EVAL)-1}" value="{YAWS_EVAL.index(0)}" step="1" />
  <button id="playBtn">自動來回播放</button>
</div>
<div id="root"></div>
<script>
const YAWS = {json.dumps(list(YAWS_EVAL))};
const DATA = {json.dumps(data)};
const root = document.getElementById("root");
for (const [slug, d] of Object.entries(DATA)) {{
  const card = document.createElement("div");
  card.className = "card";
  const cols = `<div class="grid2">
         <div class="col"><div class="lbl">Apple SHARP 原版</div><img id="img_${{slug}}_sharp" /></div>
         <div class="col"><div class="lbl" style="color:#6f9">L19 Final</div><img id="img_${{slug}}_l19" /></div>
       </div>`;
  card.innerHTML = `<h2><span>${{slug}}</span><span class="meta">總耗時 ${{d.stats.elapsed_s}}s | 高斯點數=${{d.stats.total_pts.toLocaleString()}} | 0° PSNR=${{d.stats.psnr0}} dB</span></h2>${{cols}}`;
  root.appendChild(card);
}}
const slider = document.getElementById("slider");
const yawLbl = document.getElementById("yawLbl");
function update(idx) {{
  yawLbl.textContent = (YAWS[idx] > 0 ? "+" : "") + YAWS[idx] + "°";
  for (const [slug, d] of Object.entries(DATA)) {{
    document.getElementById(`img_${{slug}}_sharp`).src = d.frames.sharp[idx];
    document.getElementById(`img_${{slug}}_l19`).src = d.frames.l19[idx];
  }}
}}
slider.addEventListener("input", () => update(parseInt(slider.value)));
update(parseInt(slider.value));
let timer = null, dir = 1;
document.getElementById("playBtn").addEventListener("click", (e) => {{
  if (timer) {{ clearInterval(timer); timer = null; e.target.textContent = "自動來回播放"; return; }}
  e.target.textContent = "暫停";
  timer = setInterval(() => {{
    let v = parseInt(slider.value) + dir;
    if (v >= YAWS.length - 1) {{ v = YAWS.length - 1; dir = -1; }}
    if (v <= 0) {{ v = 0; dir = 1; }}
    slider.value = v;
    update(v);
  }}, 350);
}});
</script>
</body>
</html>"""

    out_html = OUT_L19 / out_name
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote self-contained L19 review page ({out_html.stat().st_size / 1e6:.2f} MB) -> {out_html}", flush=True)


def main():
    if not sys.argv[1:]:
        sys.exit("usage: python src/l19_final.py <photo path or name> [...]")
    slugs = [L.intake(a) or a for a in sys.argv[1:]]
    OUT_L19.mkdir(parents=True, exist_ok=True)

    # 1. Prep with F34, F47, F52, F55, F69 + per-photo pivot_max + 4-side seam mask refinement
    preps = {}
    for sl in slugs:
        F15._shadow_s1(L.intake(sl) or sl)
        c = B.prep(sl)
        c["pivot_max"] = F15._pivot_max[0]
        for side in ("L", "R"):
            v = c["views"][side]
            v["mask"] = _refine_mask_all_edges(v["mask"], v["A"])
        preps[sl] = c
        print(
            f"[L19 Prep] {sl}: pivot_max={c['pivot_max']}, "
            f"L mask={c['views']['L']['mask'].mean()*100:.1f}%, "
            f"R mask={c['views']['R']['mask'].mean()*100:.1f}%",
            flush=True,
        )

    # 2. High-sharpness 20-step Qwen (TRUE CFG=3.8) with open-scenery preference & 20px cosine feathering
    t_gen0 = time.time()
    reps = gen_qie_sharp_batch(preps, steps=20, cfg=3.8)
    t_gen_per = (time.time() - t_gen0) / max(len(slugs), 1)

    # 3. Stage 3 Welded Seeding (solid object floor) + F42-locked feathered S0 + 160-step Fusion
    sharp = L.core.load_model()
    sam = L.Sam()
    for sl in slugs:
        t0 = time.time()
        c = preps[sl]
        F15._pivot_max[0] = c["pivot_max"]

        od = OUT_L19 / sl
        od.mkdir(parents=True, exist_ok=True)
        print(f"\n[L19 Stage 3+4+5] {sl} (pivot_max={c['pivot_max']})", flush=True)

        img, _, _ = B.crop_work(c["info"])
        _, parse_js = L16._find_s1_and_parse(sl)
        objs = PA.objects(parse_js, img, sam, c["W"], c["H"]) if isinstance(parse_js, dict) and parse_js.get("things") else []
        valid0 = np.isfinite(c["Z0"]) & (c["Z0"] > 1e-3) & (c["A0"] > 0.5)
        z_min_anchor = float(np.percentile(c["Z0"][valid0], 1))

        seeds = []
        for side in ("L", "R"):
            sd = seed_stage3_welded(sharp, sam, reps[sl][side], c["views"][side], c, objs, z_min_anchor)
            if sd is not None:
                seeds.append(sd)

        # Feather S0 outer 2..5.5% frustum border (F42 ensures fusion cannot re-sharpen it!)
        g0 = _feather_s0_outer_border(c["g0"].to("cuda"), c["Z0"], c["f_d"], c["cx"], c["cy"])

        novel_targets = []
        for side in ("L", "R"):
            v = c["views"][side]
            wm = _smooth_wm(v["mask"], feather_px=24.0)
            novel_targets.append((v["E"], reps[sl][side], wm))

        for cyaw in (-6.0, -3.0, 3.0, 6.0):
            Ec = C12.cam_2d(c["P"], cyaw, 0.0, 0.0)
            col, al, dep = L.lf.render_full(g0, c["K0"].to("cuda"), Ec, c["W"], c["H"])
            un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
            col = torch.where((al > 0.3)[None], un, col)
            imc = (col.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            Ac, Zc = al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)
            mkc, _ = B.M.compute_error_mask_fb(c["Z0"], c["A0"], Zc, Ac, Ec, c["f_d"], c["cx"], c["cy"])
            wm_c = ((~mkc) & (Ac >= 0.98)).astype(np.float32)
            novel_targets.append((Ec, imc, wm_c))

        g_fused, fstats = F15.fuse(g0, seeds, c["K0"].to("cuda"), c["img_s"], novel_targets, steps=160)
        print(f"  L19 fuse done: {fstats}", flush=True)

        K0 = c["K0"].to("cuda")
        for yaw in YAWS_EVAL:
            E = C12.cam_2d(c["P"], float(yaw), 0.0, 0.0)
            im, _, _ = render_srgb_softbg(g_fused, K0, E, c["W"], c["H"])
            lbl = f"y_{'m' if yaw < 0 else 'p'}{abs(yaw):02d}" if yaw != 0 else "c_00"
            Image.fromarray(im).save(od / f"{lbl}.jpg", quality=94)

        save_ply(g_fused.to("cpu"), c["f_d"], (c["H"], c["W"]), od / "scene.ply")
        # drag-to-turn HTML viewer of this scene (frames rendered on a yaw x pitch grid)
        import viewer as VW
        VW.write_viewer(lambda E_: render_srgb_softbg(g_fused, K0, E_, c["W"], c["H"])[0],
                        lambda y_, p_: C12.cam_2d(c["P"], y_, p_, 0.0), od / "viewer.html", title=sl)
        stats = dict(
            slug=sl,
            total_pts=int(g_fused.mean_vectors.shape[1]),
            psnr0=round(float(fstats.get("psnr0_final", 0.0)), 2),
            elapsed_s=round(time.time() - t0 + t_gen_per, 1),
        )
        (od / "stats.json").write_text(json.dumps(stats, indent=2))
        print(f"  DONE [L19] {sl} in {stats['elapsed_s']}s | pts={stats['total_pts']:,}", flush=True)
        del g0, g_fused, seeds
        torch.cuda.empty_cache()

    sam.release()
    del sam, sharp
    gc.collect()
    torch.cuda.empty_cache()

    build_review_html(slugs, preps)


if __name__ == "__main__":
    main()
