"""L20 plate test: which generator gives a background plate (objects removed) without re-drawing the objects?
  flux_blob : FLUX.1 Fill, mask = convex blob around each object (no object-shaped hole)
  qie_rm    : Qwen-Image-Edit-2511 told to remove the objects (whole image edited, only the region is used)
Usage: python l20_plate.py <slug> [...]   -> results/fast_ext/l20/plate/<slug>_*.jpg
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF))
import l20_base as Bz  # noqa: E402
import l20_obj as O  # noqa: E402
from l14_genab import L  # noqa: E402

OD = Bz.OUT / "plate"
QIE_STEPS = int(os.environ.get("L20_QIE_STEPS", "16"))


def blob(mask, grow):
    from scipy.spatial import ConvexHull
    from PIL import ImageDraw
    m = ndimage.binary_dilation(mask, iterations=grow)
    lab, n = ndimage.label(m)
    im = Image.new("L", (m.shape[1], m.shape[0]), 0)
    dr = ImageDraw.Draw(im)
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        pts = np.stack([xs, ys], 1)
        if len(pts) < 4:
            continue
        h = ConvexHull(pts)
        dr.polygon([tuple(map(float, pts[i])) for i in h.vertices], fill=255)
    return (np.asarray(im) > 127) | m


def regions(slug, sharp):
    d = Bz.load_scene(slug, sharp)
    g1, _ = O.rigid(d)
    A0, Z0 = O.render0(g1, d)
    sel = O.select_objects(g1, d, Z0)
    union = np.zeros((d["H"], d["W"]), bool)
    for o in sel:
        union |= o["m_s"]
    Wd = max(d["W"], d["H"])
    reg = ndimage.binary_dilation(union, iterations=max(6, round(0.012 * Wd)))
    return d, sel, union, reg


def qie_remove(items):
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions
    CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
    pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16)
    if not getattr(pipe.text_encoder, "is_loaded_in_4bit", False):
        pipe.text_encoder.to("cuda")
    neg = ("ghost, silhouette, shadow of the removed object, outline, duplicate, new object, person, statue, "
           "blurry patch, smear, text, watermark")
    enc = {}
    for slug, img, names in items:
        pil = Image.fromarray(img)
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
        cond = pipe.image_processor.resize(pil, ch, cw)
        pr = (f"Remove the {', '.join(names)} completely from the photo. Show only the natural background that was "
              f"behind them, continuing the surrounding background exactly. Keep every other part of the photo unchanged.")
        with torch.no_grad():
            pe, pm = pipe.encode_prompt(prompt=pr, image=[cond], device="cuda")
            npe, npm = pipe.encode_prompt(prompt=neg, image=[cond], device="cuda")
        enc[slug] = (pil, pe.cpu(), pm.cpu() if pm is not None else None, npe.cpu(), npm.cpu() if npm is not None else None)
    pipe.text_encoder = None
    gc.collect(); torch.cuda.empty_cache()
    pipe.transformer = QwenImageTransformer2DModel.from_pretrained(CK / "transformer", torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda"); pipe.vae.enable_tiling(); pipe.set_progress_bar_config(disable=True)
    outs = {}
    for slug, img, names in items:
        pil, pe, pm, npe, npm = enc[slug]
        vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, pil.width / pil.height)
        t0 = time.time()
        res = pipe(image=[pil], prompt_embeds=pe.cuda(), prompt_embeds_mask=pm.cuda() if pm is not None else None,
                   negative_prompt_embeds=npe.cuda(), negative_prompt_embeds_mask=npm.cuda() if npm is not None else None,
                   height=vh, width=vw, num_inference_steps=QIE_STEPS, true_cfg_scale=3.8,
                   generator=torch.Generator(device="cuda").manual_seed(0)).images[0]
        outs[slug] = (np.asarray(res.convert("RGB").resize((img.shape[1], img.shape[0]), Image.LANCZOS)), time.time() - t0)
        print(f"  qie {slug} {vw}x{vh} {QIE_STEPS} steps {time.time() - t0:.1f}s", flush=True)
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    return outs


def align(gen, img, region):
    """Register the edited image to the photo on pixels outside the region (Qwen-Image-Edit shifts/zooms slightly)."""
    import cv2
    a = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    b = cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    msk = (~ndimage.binary_dilation(region, iterations=8)).astype(np.uint8)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    best = (np.eye(2, 3, dtype=np.float32), 0.0, "none")
    for mode, nm in ((cv2.MOTION_AFFINE, "affine"), (cv2.MOTION_TRANSLATION, "shift")):
        try:
            cc, Wm = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), mode, crit, msk, 5)
        except cv2.error:
            continue
        A = Wm[:, :2]
        if nm == "affine" and (abs(A[0, 0] - A[1, 1]) > 0.01 or abs(A[0, 1]) > 0.01 or abs(A[1, 0]) > 0.01
                               or abs(A[0, 0] - 1) > 0.05):
            continue
        if abs(Wm[0, 2]) > 0.02 * a.shape[1] or abs(Wm[1, 2]) > 0.02 * a.shape[0]:
            continue
        if cc > best[1]:
            best = (Wm, cc, nm)
    Wm, cc, nm = best
    out = cv2.warpAffine(gen, Wm, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REFLECT)
    return out, dict(mode=nm, cc=round(float(cc), 3), W=np.round(Wm, 3).tolist())


def drift_fix(gen, img, region, sigma=24.0, tol=80.0, feather=6):
    """Qwen keeps most of the photo but drifts in tone. Measure the drift (photo - gen) where it kept the photo
    (outside the region, |diff| < tol), spread it smoothly by normalized convolution, add it inside the region,
    then paste with a short feather. Object pixels next to the region never act as a colour source."""
    g = gen.astype(np.float32)
    f = img.astype(np.float32)
    diff = f - g
    ok = (~ndimage.binary_dilation(region, iterations=4)) & (np.abs(diff).max(-1) < tol)
    w = ndimage.gaussian_filter(ok.astype(np.float32), sigma)
    corr = np.stack([ndimage.gaussian_filter(np.where(ok, diff[..., c], 0), sigma) for c in range(3)], -1)
    corr = corr / np.maximum(w, 1e-3)[..., None]
    # far from any inlier: fall back to the global median drift
    glob = np.median(diff[ok], 0) if ok.any() else np.zeros(3)
    a = np.clip(w / 0.05, 0, 1)[..., None]
    corr = a * corr + (1 - a) * glob
    out = np.clip(g + corr, 0, 255)
    dist = ndimage.distance_transform_edt(region)
    wt = np.clip(dist / feather, 0, 1)[..., None]
    res = wt * out + (1 - wt) * f
    return res.round().astype(np.uint8)


def clone(gen, img, region):
    """Poisson seamless clone: gen's gradients inside the region, the photo's colours on its boundary."""
    import cv2
    m = region.copy()
    m[:2], m[-2:], m[:, :2], m[:, -2:] = False, False, False, False
    if not m.any():
        return img.copy()
    ys, xs = np.nonzero(m)
    bb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    ctr = ((bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2)
    src = cv2.cvtColor(gen, cv2.COLOR_RGB2BGR)
    dst = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    mk = (m * 255).astype(np.uint8)
    # seamlessClone centres the mask's bounding box at ctr: pass the full-size images so positions match
    out = cv2.seamlessClone(src, dst, mk, ctr, cv2.NORMAL_CLONE)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def color_lock(gen, img, region):
    """Match gen's low-frequency colour to img on a ring around the region (per channel gain+offset, smooth)."""
    ring = ndimage.binary_dilation(region, iterations=10) & ~region
    out = gen.astype(np.float32)
    for c in range(3):
        a, b = out[..., c][ring], img[..., c][ring].astype(np.float32)
        s = b.std() / max(a.std(), 1e-3)
        s = float(np.clip(s, 0.8, 1.25))
        out[..., c] = (out[..., c] - a.mean()) * s + b.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    slugs = sys.argv[1:]
    OD.mkdir(parents=True, exist_ok=True)
    sharp = L.core.load_model()
    R = {s: regions(s, sharp) for s in slugs}
    del sharp
    gc.collect(); torch.cuda.empty_cache()
    if os.environ.get("L20_SKIP_FLUX") == "1":
        slugs_f = []
    else:
        slugs_f = slugs
    # flux_blob
    emb_p = {s: f"{R[s][0]['parse'].get('background') or 'the background'}. natural photograph, same lens blur and lighting, empty background." for s in slugs}
    embs = L.F1.embed(emb_p) if slugs_f else {}
    gen = L.F1.Fill() if slugs_f else None
    for s in slugs_f:
        d, sel, union, reg = R[s]
        bl = blob(union, max(6, round(0.03 * max(d["W"], d["H"]))))
        t0 = time.time()
        out = gen.fill(np.ascontiguousarray(d["img_s"]), bl, embs[s], long=1280, steps=24, guidance=30.0, seed=0)
        Image.fromarray(out).save(OD / f"{s}_flux_blob.jpg", quality=90)
        print(f"  flux_blob {s} {time.time() - t0:.1f}s", flush=True)
    if gen is not None:
        gen.release()
    del gen; gc.collect(); torch.cuda.empty_cache()
    outs = qie_remove([(s, R[s][0]["img_s"], [o["name"] for o in R[s][1]]) for s in slugs])
    for s in slugs:
        d, sel, union, reg = R[s]
        q, _ = outs[s]
        Image.fromarray(q).save(OD / f"{s}_qie_full.jpg", quality=90)
        q, ainfo = align(q, d["img_s"], reg)
        print("  align", s, ainfo, flush=True)
        out = drift_fix(q, d["img_s"], reg)
        Image.fromarray(out).save(OD / f"{s}_qie_rm.jpg", quality=90)
        lam = L.inp.lama_inpaint(d["img_s"], reg, max_side=1024)
        Image.fromarray(lam).save(OD / f"{s}_lama.jpg", quality=90)


if __name__ == "__main__":
    main()
