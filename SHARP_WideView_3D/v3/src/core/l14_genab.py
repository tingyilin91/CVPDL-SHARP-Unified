"""L14 generator A/B on a fixed, corrected L13 pipeline .

Same pipeline for every photo and every generator -- only step 3 (the 2D generator) changes.  No per-photo values.
Fixes over L13 (tools/fast_ext/l13_mvfix.py, which is imported, never modified):
  F1  flying splats removed before anything is rendered: a splat that sits on a steep depth ramp of the 0-deg depth
      (|grad log z| > FLY_GRAD) and is neither the front (> 1.04 x local min) nor the back (< 0.96 x local max) surface
      is the rubber sheet / ghost between an object and its background -> opacity 0.  L13 froze layer 1, so this
      smear could never be fixed there; now it becomes a hole the generator must fill.
  F2  generated views at +-GEN_YAW (16 deg = the widest evaluated angle) instead of +-14, so +-16 is supervised.
  F3  mask smoothed (closing + blur threshold) -> no jagged diamond edges for the generator to follow.
  F4  lifting: a seeded splat that would land in front of the original surface is DROPPED (L13 pushed it behind
      along its ray, which put generated copies of the wheel/pipe onto the sky).
  F5  blind photos go through the same geometry step (s1 parse run beforehand), like dev photos.
Generators (one per process):  fill = FLUX.1 Fill dev (L13 setting) | klein = FLUX.2 klein 4B (4 steps, ring colour
calibration) | qie = Qwen-Image-Edit-2511 NF4 + Lightning 8-step LoRA (instruction edit, pasted back by the mask with
ring colour calibration).  All use one fixed prompt.

    python src/core/l14_genab.py <slug|path> --gen fill|klein|qie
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
import l13_mvfix as M  # noqa: E402  (also sets up the l8/l11 imports)
from l13_mvfix import L, CAM, GEO, PA, C12, crop_work, Gaussians3D, apply_transform, save_ply  # noqa: E402

OUT_ROOT = L.ROOT / "work" / "fast_ext" / "l14"
GEN_YAW = 16.0
FLY_GRAD = 0.10
PROMPT_DESC = ("natural realistic photograph, seamless continuous background and structure, exact matching lighting, "
               "natural depth of field and focus, crisp realistic textures")
PROMPT_EDIT = ("Repair this photo: the smeared, blurry, streaked and empty areas are missing content. Fill them with a "
               "realistic, sharp continuation of the surrounding scene with the same lighting, colours and focus. Do not "
               "add new objects. Keep everything else, the framing and all existing objects exactly the same.")
EVAL_VIEWS = [
    ("y_m16", -16.0, 0.0, 0.0), ("y_m14", -14.0, 0.0, 0.0), ("y_m12", -12.0, 0.0, 0.0), ("y_m06", -6.0, 0.0, 0.0),
    ("c_00", 0.0, 0.0, 0.0), ("y_p06", 6.0, 0.0, 0.0), ("y_p12", 12.0, 0.0, 0.0), ("y_p14", 14.0, 0.0, 0.0),
    ("y_p16", 16.0, 0.0, 0.0)]


# ----------------------------------------------------------------------------------------------- step 1 (+F1, F5)
def flying(g: Gaussians3D, Z0: np.ndarray, A0: np.ndarray, f_d, cx, cy) -> torch.Tensor:
    H, W = Z0.shape
    ok = np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)
    zf = np.where(ok, Z0, np.nanmax(np.where(ok, Z0, np.nan))).astype(np.float64)
    lz = ndimage.gaussian_filter(np.log(zf), 1.0)
    gy, gx = np.gradient(lz)
    steep = ndimage.binary_dilation(np.hypot(gx, gy) > FLY_GRAD, iterations=2)
    zmin = ndimage.minimum_filter(zf, 9)
    zmax = ndimage.maximum_filter(zf, 9)
    p = g.mean_vectors[0]
    z = p[:, 2]
    u = (p[:, 0] / z.clamp(min=1e-4) * f_d + cx).round().long()
    v = (p[:, 1] / z.clamp(min=1e-4) * f_d + cy).round().long()
    inb = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(z.device)  # noqa: E731
    st, lo, hi = T(steep)[vc, uc], T(zmin.astype(np.float32))[vc, uc], T(zmax.astype(np.float32))[vc, uc]
    return inb & st & (z > 1.04 * lo) & (z < 0.96 * hi)


def prep(arg: str) -> dict:
    stem = L.intake(arg) or arg
    info = L.load_photo_auto(stem)
    slug = info["slug"]
    img, cx, cy = crop_work(info)
    hw, ww = img.shape[:2]
    f = float(info["f_px"])
    s = CAM.LONG / max(hw, ww)
    H, W = round(hw * s), round(ww * s)
    img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
    f_d, cxd, cyd = f * s, cx * s, cy * s
    K0 = L.core.intrinsics(f_d, cxd, cyd)
    sharp = L.core.load_model()
    g_raw = L.core.predict(sharp, img, f, cx=cx, cy=cy)
    del sharp
    s1 = M.S1_OUT / slug
    st1 = json.loads((s1 / "stats.json").read_text())  # F5: s1 must exist for every photo (run l11_step1 first)
    parse_js = json.loads((s1 / "parse.json").read_text()) if (s1 / "parse.json").exists() else {}
    pw = st1["plan_world"]
    P = np.asarray(pw["P"], dtype=np.float64)
    _, a0, z0 = L.lf.render_full(g_raw, K0, torch.eye(4, device="cuda"), W, H)
    z0, a0 = z0.cpu().numpy(), a0.cpu().numpy()
    valid = np.isfinite(z0) & (z0 > 0) & (a0 > 0.5)
    z0f = np.where(valid, z0, np.nanmax(np.where(valid, z0, np.nan)))
    D = 1.0 / z0f
    g0 = g_raw
    if isinstance(parse_js, dict) and parse_js.get("things"):
        sam = L.Sam()
        objs = PA.objects(parse_js, img, sam, W, H)
        del sam
        gc.collect()
        torch.cuda.empty_cache()
        b = float(math.radians(12.0) * float(pw["R_h"]))
        Dn, dbg = GEO.geometry(D, valid, img_s, objs, f_d, cxd, cyd, b, 1.0 / float(pw["z_s"]), lambda _: None)
        Dn, _ = GEO.straighten_upright(Dn, valid, objs, np.asarray(st1["gravity"]["axis"]), f_d, cxd, cyd, b, lambda _: None)
        g0, _ = GEO.apply_ratio(g_raw, z0f, D, Dn, f_d, cxd, cyd, dbg["snaps"])
        del g_raw
    _, A0, Z0 = M._render_srgb_u8(g0, K0, torch.eye(4, device="cuda"), W, H)
    fly = flying(g0, Z0, A0, f_d, cxd, cyd)
    # opacity 0 AND moved behind the camera: the fusion's learnable layer-2 opacity cannot bring them back (culled ->
    # no gradient); the halves layout (layer 1 | layer 2) the fusion relies on is kept
    op = g0.opacities.clone()
    op[0, fly] = 0.0
    mv = g0.mean_vectors.clone()
    mv[0, fly] = torch.tensor([0.0, 0.0, -1.0], device=mv.device)
    g0 = Gaussians3D(mv, g0.singular_values, g0.quaternions, g0.colors, op)
    _, A0, Z0 = M._render_srgb_u8(g0, K0, torch.eye(4, device="cuda"), W, H)
    views = {}
    for side, yaw in (("L", -GEN_YAW), ("R", GEN_YAW)):
        E = C12.cam_2d(P, yaw, 0.0, 0.0)
        # un-premultiplied: a half-transparent pixel shows its own colour, not that colour darkened over black (the
        # dark rim the generator then continued as dark wedges / smears at the frame edges)
        col, al, dep = L.lf.render_full(g0, K0, E, W, H)
        un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
        col = torch.where((al > 0.3)[None], un, col)
        im = (col.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        A, Z = al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)
        mk, mst = M.compute_error_mask_fb(Z0, A0, Z, A, E, f_d, cxd, cyd)
        # F3 smoothing; scipy closing/erosion eat the image border (border_value 0) -> a 1 px unmasked black frame line
        # that FLUX continued inwards as dark wedges, so OR with the mask and every not-opaque pixel is always masked
        mk = ndimage.binary_closing(mk, iterations=4) | mk
        mk = (ndimage.gaussian_filter(mk.astype(np.float32), 3.0, mode="nearest") > 0.4) | ndimage.binary_erosion(mk, iterations=3, border_value=1)
        mk |= A < 0.9
        mst["total_mask_%"] = round(100.0 * float(mk.mean()), 2)
        views[side] = dict(E=E, raw=im, A=A, Z=Z, mask=mk, stats=mst)
    return dict(info=info, slug=slug, hw=(hw, ww), f=f, W=W, H=H, f_d=f_d, cx=cxd, cy=cyd, K0=K0, P=P, img_s=img_s,
                g0=g0.to("cpu"), Z0=Z0, A0=A0, views=views, n_fly=int(fly.sum().item()), n_all=int(fly.numel()))


# ----------------------------------------------------------------------------------------------- step 3 generators
def _lin(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055) * 255.0


def paste(out: np.ndarray, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ring colour calibration (per-channel linear gain/offset fitted on 3..8 % ring outside the mask), then paste the
    generated pixels inside the mask with a 3 px seam."""
    L_ = max(mask.shape)
    dist = ndimage.distance_transform_edt(~mask)
    ring = (dist > 3) & (dist < max(8, 0.08 * L_))
    if ring.sum() > 200:
        a, b = _lin(out[ring].astype(np.float64)), _lin(img[ring].astype(np.float64))
        lin = _lin(out.astype(np.float64))
        for c in range(3):
            va = a[:, c].var()
            g = np.clip(((a[:, c] - a[:, c].mean()) * (b[:, c] - b[:, c].mean())).mean() / max(va, 1e-8), 0.7, 1.4)
            lin[..., c] = lin[..., c] * g + (b[:, c].mean() - g * a[:, c].mean())
        out = _srgb(lin).round().clip(0, 255).astype(np.uint8)
    wgt = np.clip(1 - dist / 3.0, 0, 1)[..., None]
    return (wgt * out + (1 - wgt) * img).round().astype(np.uint8)


def gen_fill(views):
    import flux1_fill as F1
    emb = F1.embed({"g": PROMPT_DESC})["g"]
    gen = F1.Fill()
    out = {k: M.flux_repair_view(gen, v["raw"], v["mask"], emb, seed=0, steps=24) for k, v in views.items()}
    gen.release()
    return out


def gen_klein(views):
    import flux_fill as FK
    import klein_cal as KC
    emb = FK.embed({"g": PROMPT_DESC})["g"]
    gen = KC.calibrate(FK.Gen())
    out = {k: gen.fill(v["raw"], v["mask"], emb, strength=1.0, long=1024, steps=4) for k, v in views.items()}
    gen.release()
    return out


def gen_qie(views):
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions
    CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
    LORA = L.ROOT / "checkpoints" / "qwen-image-edit-2511-lightning" / "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
    pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to("cuda") if not getattr(pipe.text_encoder, "is_loaded_in_4bit", False) else None
    ins = {}
    for k, v in views.items():
        # the edit model sees the view with its bad areas LaMa-prefilled (smooth, no swirls) -> it re-renders them
        pre = L.inp.lama_inpaint(v["raw"], v["mask"], max_side=max(v["mask"].shape))
        pil = Image.fromarray(pre)
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
        cond = pipe.image_processor.resize(pil, ch, cw)
        with torch.no_grad():
            pe, pm = pipe.encode_prompt(prompt=PROMPT_EDIT, image=[cond], device="cuda")
        ins[k] = (pil, pe, pm)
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
    out = {}
    for k, (pil, pe, pm) in ins.items():
        vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, pil.width / pil.height)
        g = torch.Generator(device="cuda").manual_seed(0)
        t0 = time.time()
        res = pipe(image=[pil], prompt_embeds=pe, prompt_embeds_mask=pm, height=vh, width=vw, num_inference_steps=steps,
                   true_cfg_scale=cfg, generator=g).images[0]
        print(f"  qie {k} {vw}x{vh} {steps} steps {time.time() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        raw = views[k]["raw"]
        res = np.asarray(res.convert("RGB").resize((raw.shape[1], raw.shape[0]), Image.LANCZOS))
        out[k] = paste(res, raw, views[k]["mask"])
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return out


def gen_kontext(views):
    """FLUX.1 Kontext [dev] inpaint: same T5/CLIP/VAE as FLUX.1 Fill (reused from that checkpoint); the transformer is
    converted once to fp8 (Linear weights) shard by shard, like flux1_fill.convert."""
    import flux1_fill as F1
    from accelerate import init_empty_weights
    from diffusers import FluxKontextInpaintPipeline, FluxTransformer2DModel
    from diffusers.hooks import apply_layerwise_casting
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    CKK = L.ROOT / "checkpoints" / "flux1-kontext-dev"
    FP8 = CKK / "transformer_fp8"
    if not FP8.exists() or not any(FP8.glob("*.safetensors")):
        FP8.mkdir(parents=True, exist_ok=True)
        for sh in sorted((CKK / "transformer").glob("*.safetensors")):
            out = {}
            with safe_open(str(sh), "pt", device="cpu") as fh:
                for k in fh.keys():
                    t = fh.get_tensor(k)
                    fp8 = t.ndim == 2 and k.endswith(".weight") and not any(q in k for q in F1.SKIP)
                    out[k] = t.to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
                    del t
            save_file(out, str(FP8 / sh.name))
            del out
            gc.collect()
            print("  kontext fp8:", sh.name, flush=True)
    emb = F1.embed({"g": PROMPT_EDIT})["g"]
    cfg = FluxTransformer2DModel.load_config(CKK / "transformer")
    with init_empty_weights():
        tr = FluxTransformer2DModel.from_config(cfg)
    sd = {}
    for f_ in sorted(FP8.glob("*.safetensors")):
        sd.update(load_file(str(f_), device="cuda"))
    tr.load_state_dict(sd, assign=True, strict=True)
    del sd
    apply_layerwise_casting(tr, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16, skip_modules_pattern=F1.SKIP)
    tr.eval()
    pipe = FluxKontextInpaintPipeline.from_pretrained(F1.CK, transformer=tr, text_encoder=None, text_encoder_2=None,
                                                      tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda")
    pipe.vae.enable_tiling()
    pipe.vae.tile_sample_min_size = 512
    pipe.vae.tile_latent_min_size = 64
    pipe.set_progress_bar_config(disable=True)
    pe, pooled = emb
    out = {}
    for k, v in views.items():
        raw, mk = v["raw"], v["mask"]
        pre = L.inp.lama_inpaint(raw, mk, max_side=max(mk.shape))
        H, W = mk.shape
        h2, w2 = (round(H * 1024 / max(H, W) / 16) * 16, round(W * 1024 / max(H, W) / 16) * 16)
        g = torch.Generator(device="cuda").manual_seed(0)
        t0 = time.time()
        with torch.no_grad():
            res = pipe(image=Image.fromarray(pre).resize((w2, h2), Image.LANCZOS),
                       mask_image=Image.fromarray((ndimage.binary_dilation(mk, iterations=2) * 255).astype(np.uint8)).resize((w2, h2)),
                       prompt_embeds=pe.to("cuda", torch.bfloat16), pooled_prompt_embeds=pooled.to("cuda", torch.bfloat16),
                       height=h2, width=w2, strength=1.0, num_inference_steps=28, guidance_scale=2.5, generator=g,
                       max_sequence_length=512, _auto_resize=False, output_type="latent").images
            # decode after the denoiser's leftovers are freed, small VAE tiles ("device not ready" at 16 GB otherwise)
            torch.cuda.empty_cache()
            lat = pipe._unpack_latents(res, h2, w2, pipe.vae_scale_factor)
            lat = (lat / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
            res = pipe.image_processor.postprocess(pipe.vae.decode(lat.to(pipe.vae.dtype), return_dict=False)[0], output_type="pil")[0]
            del lat
            torch.cuda.empty_cache()
        print(f"  kontext {k} {w2}x{h2} {time.time() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        res = np.asarray(res.convert("RGB").resize((W, H), Image.LANCZOS))
        out[k] = paste(res, raw, mk)
    del pipe, tr
    gc.collect()
    torch.cuda.empty_cache()
    return out


GENS = {"fill": gen_fill, "klein": gen_klein, "qie": gen_qie, "kontext": gen_kontext}


# ----------------------------------------------------------------------------------------------- step 4 (+F4)
# copied from l13_mvfix.seed_sharp_in_mask; only the poke handling differs (F4)
@torch.no_grad()
def seed(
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
) -> tuple | None:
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
    n_drop = 0
    in0 = (pw[:, 2] > 1e-4) & (uw >= 4) & (uw < W - 4) & (vw >= 4) & (vw < H - 4)
    if in0.any():
        Z0_t = torch.from_numpy(np.where(np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5), Z0, 0.0).astype(np.float32)).cuda()
        z0_hit = Z0_t[vw[in0], uw[in0]]
        poke = (z0_hit > 1e-4) & (zw[in0] < 1.04 * z0_hit)
        if poke.any():
            # F4: L13 pushed these behind Z0 along their ray (generated copies of the object landed on the background);
            # they are the object's own pixels repainted by the generator -> drop them
            drop = torch.zeros(g_world.mean_vectors.shape[1], dtype=torch.bool, device=pw.device)
            drop[torch.nonzero(in0)[:, 0][poke]] = True
            n_drop = int(drop.sum().item())
            g_world = L.lf.subset(g_world, torch.nonzero(~drop)[:, 0])
    del g_cam, g_l1, g_seed
    return g_world, n_drop



def run(arg: str, gen: str) -> dict:
    t0 = time.time()
    c = prep(arg)
    slug = c["slug"]
    od = OUT_ROOT / slug / gen
    od.mkdir(parents=True, exist_ok=True)
    for k, v in c["views"].items():
        Image.fromarray(v["raw"]).save(od / f"raw_{k}.jpg", quality=92)
        Image.fromarray((v["mask"] * 255).astype(np.uint8)).save(od / f"mask_{k}.png")
    t_prep = time.time() - t0
    gc.collect()
    torch.cuda.empty_cache()
    L._trim()
    t1 = time.time()
    reps = GENS[gen](c["views"])
    t_gen = time.time() - t1
    for k, r in reps.items():
        Image.fromarray(r).save(od / f"rep_{k}.jpg", quality=94)
    gc.collect()
    torch.cuda.empty_cache()
    L._trim()
    t2 = time.time()
    sharp = L.core.load_model()
    g0 = c["g0"].to("cuda")
    seeds, n_drop = [], 0
    for k, v in c["views"].items():
        r = seed(sharp, reps[k], v["mask"], v["Z"], v["A"], c["Z0"], c["A0"], v["E"], c["f_d"], c["cx"], c["cy"])
        if r is not None:
            seeds.append(r[0])
            n_drop += r[1]
    del sharp
    targets = [(v["E"], reps[k], v["mask"]) for k, v in c["views"].items()]
    g, fst = M.fuse_3dgs_multiview(g0, seeds, c["K0"], c["img_s"], targets, steps=160)
    C12.render_views(g, c["info"], c["P"], c["f"], EVAL_VIEWS, L.Z1 / slug / f"l14_{gen}")
    save_ply(g, c["f"], c["hw"], od / "scene.ply")
    st = {"slug": slug, "gen": gen, "prep_s": round(t_prep, 1), "gen_s": round(t_gen, 1), "lift_fuse_s": round(time.time() - t2, 1),
          "total_s": round(time.time() - t0, 1), "flying_removed": c["n_fly"], "splats": c["n_all"], "seed_dropped_front": n_drop,
          "mask": {k: v["stats"] for k, v in c["views"].items()}, "fuse": fst}
    (od / "stats.json").write_text(json.dumps(st, indent=2))
    print("DONE", json.dumps(st), flush=True)
    return st


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[a.index("--gen") + 1])
