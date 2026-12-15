"""L19 main pipeline: SHARP + L19 geometry + Stage 3 Poisson depth welding + 160-step fusion.
Only the Stage 2 (2D) generator is swappable:
    - flux_hq : FLUX.1 Fill [dev] FP8, 44 steps, 1408 px, object-aware two-pass fill (default) -> outputs/flux_hq/
    - plugin  : any generator in a .py file (see examples/generators/)                          -> outputs/<NAME>/
    - html    : comparison page of every model already run on these photos                    -> outputs/comparison/
Qwen-Image-Edit-2511 runs through l19_final.py (-> outputs/qwen2511/).

Each photo needs Stage 0 (src/stage0_prepare.py) first; run_demo.sh does both.
Usage (from the project root):
  python src/l19_gen_ab.py --gen flux_hq input_photos/a.jpg input_photos/b.jpg
  python src/l19_gen_ab.py --gen plugin --plugin examples/generators/lama_example.py input_photos/a.jpg
  python src/l19_gen_ab.py --gen html input_photos/a.jpg
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ["L15_FIX"] = "6,7,9,10,11,12,13,14,17,19,22,24,26,34,42,47,48,52,55,69"
os.environ["L15_DET"] = "1"

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF / "core")]  # L19 entry scripts + the core library they build on
import l19_final as L19  # noqa: E402
import l15_fix as F15  # noqa: E402
import l14_genab as B  # noqa: E402
import l16_ldi as L16  # noqa: E402
import l16_v4 as V4  # noqa: E402
from l14_genab import L, PA, C12, save_ply  # noqa: E402

# Final results of each generator go to outputs/<model>/<photo>/; the comparison page to outputs/comparison/.
# The qwen2511 directory is shared with l19_final.py (L19.OUT_L19) so the comparison page finds those results too.
OUT_DIRS = {
    "flux_hq": L.ROOT / "outputs" / "flux_hq",
    "qwen2511": L19.OUT_L19,
}
OUT_AB = L.ROOT / "outputs" / "comparison"

# Two-pass object-aware fill (flux_hq):
#   pass 1 sees NO objects (every VLM/SAM object is masked out of the context too) and only continues the background,
#   so a half-masked animal / person next to a big hole cannot be "continued" into an extra one;
#   pass 2 then repaints only the masked parts of the existing objects plus the outpaint band next to an object the
#   original frame cut off (completing it), with the objects visible as context.
PROMPT_FLUX_BG = (
    "Seamless photorealistic continuation of the same background surfaces already visible at the border, "
    "repeating their exact materials, patterns, lighting, color tone and depth of field, "
    "an empty quiet scene with nothing new added."
)  # no scene nouns: listing sky / terrain / vegetation made FLUX paint an outdoor view next to a city wall
PROMPT_FLUX_OBJ = (
    "Seamless photorealistic completion of the existing subject and its immediate surroundings, "
    "exactly matching its shape, texture, lighting, color tone and depth of field."
)

def _clean_flux_mask(mask: np.ndarray, min_hole_px: int = 350, min_speck_px: int = 160) -> np.ndarray:
    """Eliminate fragmented 3D-reprojection pinholes & specks that cause diamond confetti artifacts in FLUX.1 Fill:
    1. Fill all small unmasked pinholes (< min_hole_px) trapped inside the mask.
    2. Remove tiny isolated masked noise specks (< min_speck_px) in clean regions.
    3. Smooth ragged edges with a circular disk morphological closing (radius=5).
    """
    from scipy import ndimage
    m = mask.astype(bool).copy()
    # 1. Fill interior False pinholes trapped inside mask
    inv = ~m
    lbl, n = ndimage.label(inv)
    if n > 0:
        sizes = np.bincount(lbl.ravel())
        small_holes = (sizes < min_hole_px)
        small_holes[0] = False
        m[small_holes[lbl]] = True
    # 2. Remove tiny isolated True specks outside main mask regions
    lbl2, n2 = ndimage.label(m)
    if n2 > 0:
        sizes2 = np.bincount(lbl2.ravel())
        small_specks = (sizes2 < min_speck_px)
        small_specks[0] = False
        m[small_specks[lbl2]] = False
    # 3. Circular disk closing WITH edge-padding so image borders are NEVER eroded to False (black frame bug!)
    yy, xx = np.ogrid[-5:6, -5:6]
    disk = (xx * xx + yy * yy) <= 25
    m_pad = np.pad(m, 6, mode="edge")
    m = ndimage.binary_closing(m_pad, structure=disk)[6:-6, 6:-6]
    # 4. Final hole fill after closing
    inv2 = ~m
    lbl3, n3 = ndimage.label(inv2)
    if n3 > 0:
        sizes3 = np.bincount(lbl3.ravel())
        sh3 = (sizes3 < min_hole_px)
        sh3[0] = False
        m[sh3[lbl3]] = True
    return m


def _novel_view_objects(preps: dict[str, dict]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Per photo and side: 'obj' = pixels of the VLM's objects (role 'object', SAM masks at 0 deg) as seen in the novel
    view (forward-warped with the 0 deg depth, z-tested against the novel depth); 'cut_band' = the part of the novel
    view outside the original frame that lies within 8 % of an object the original frame cut off (where completing that
    object is expected). Surfaces (ground, sky, walls...) are never objects."""
    from scipy import ndimage

    sam = L.Sam()
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    dbg_dir = L.ROOT / "work" / "fast_ext" / "flux_hq_objects"
    dbg_dir.mkdir(parents=True, exist_ok=True)
    for sl, c in preps.items():
        H, W, Z0, f, cx, cy = c["H"], c["W"], c["Z0"], c["f_d"], c["cx"], c["cy"]
        img, _, _ = B.crop_work(c["info"])
        _, parse_js = L16._find_s1_and_parse(sl)
        objs = PA.objects(parse_js, img, sam, W, H) if isinstance(parse_js, dict) and parse_js.get("things") else []
        objs = [o for o in objs if not o["support"] and o["m_s"].any()]
        e_ = max(3, round(0.01 * max(H, W)))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        Zs = np.where(np.isfinite(Z0) & (Z0 > 1e-4), Z0, 1.0).astype(np.float64)
        X0 = np.stack([(xx - cx) / f * Zs, (yy - cy) / f * Zs, Zs], axis=-1)
        valid0 = np.isfinite(Z0) & (Z0 > 1e-4) & (c["A0"] > 0.5)
        out[sl] = {}
        for side in ("L", "R"):
            v = c["views"][side]
            En = v["E"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["E"]) else np.asarray(v["E"], np.float64)
            Xk = X0 @ En[:3, :3].T + En[:3, 3]
            zk = Xk[..., 2]
            u = np.round(Xk[..., 0] / np.maximum(zk, 1e-6) * f + cx).astype(np.int64)
            w = np.round(Xk[..., 1] / np.maximum(zk, 1e-6) * f + cy).astype(np.int64)
            inb = valid0 & (zk > 1e-4) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
            Zk = np.where(np.isfinite(v["Z"]) & (v["Z"] > 1e-4), v["Z"], np.inf)

            def splat(sel: np.ndarray, ztest: bool) -> np.ndarray:
                m = np.zeros((H, W), bool)
                ui, wi, zz = u[sel], w[sel], zk[sel]
                if ztest:
                    keep = zz <= 1.03 * Zk[wi, ui]
                    ui, wi = ui[keep], wi[keep]
                m[wi, ui] = True
                return ndimage.binary_closing(m, iterations=2, border_value=0) | m

            # "outside the original frame": the novel pixel, taken at the background depth, projects outside the 0 deg
            # image. (Pixels no 0 deg pixel lands on are NOT enough: the disocclusion behind a subject has none either,
            # and treating that subject-shaped hole as "outside" made the completion pass paint a second subject.)
            Rm, tv = En[:3, :3], En[:3, 3]
            z_bg = float(np.percentile(Z0[valid0], 90)) if valid0.any() else 1.0
            Xk_bg = np.stack([(xx - cx) / f * z_bg, (yy - cy) / f * z_bg, np.full_like(xx, z_bg)], axis=-1)
            X0_bg = (Xk_bg - tv) @ Rm
            zb = np.maximum(X0_bg[..., 2], 1e-6)
            ub, vb = X0_bg[..., 0] / zb * f + cx, X0_bg[..., 1] / zb * f + cy
            outside = (ub < 0) | (ub > W - 1) | (vb < 0) | (vb > H - 1)
            outside &= ~ndimage.binary_fill_holes(splat(inb, ztest=False))
            border0 = np.zeros((H, W), bool)
            border0[:e_ + 1, :] = border0[-e_ - 1:, :] = border0[:, :e_ + 1] = border0[:, -e_ - 1:] = True
            obj = np.zeros((H, W), bool)
            band = np.zeros((H, W), bool)
            for o in objs:
                ov = splat(inb & o["m_s"], ztest=True)
                obj |= ov
                cut_px = o["m_s"] & border0          # where the original frame cuts this object
                if cut_px.any() and ov.any():
                    cut_k = splat(inb & cut_px, ztest=False)
                    if cut_k.any():
                        band |= outside & (ndimage.distance_transform_edt(~cut_k) < 0.08 * max(H, W))
            # the warp leaves specks where SHARP smeared object pixels sideways; keep only the solid object bodies so the
            # object pass can never paint "subject" into the background around them
            body = ndimage.binary_opening(obj, iterations=2)
            lbl, n = ndimage.label(body)
            if n:
                sizes = np.bincount(lbl.ravel())
                sizes[0] = 0
                keep = sizes >= max(300, 0.02 * sizes.max())
                body = keep[lbl]
            out[sl][side] = {"obj": obj, "body": body, "cut_band": band}
            ovl = v["raw"].astype(np.float32).copy()
            ovl[obj] = 0.5 * ovl[obj] + [0, 110, 0]
            ovl[band] = 0.5 * ovl[band] + [0, 0, 120]
            ovl[v["mask"] & ~obj & ~band] = 0.6 * ovl[v["mask"] & ~obj & ~band] + [90, 0, 90]
            Image.fromarray(ovl.clip(0, 255).astype(np.uint8)).save(dbg_dir / f"{sl}_{side}.jpg", quality=85)
        print(f"[FLUX.1 Fill HQ] {sl}: {len(objs)} objects for the two-pass fill "
              f"({', '.join(o['name'] for o in objs) or 'none'})", flush=True)
    del sam
    gc.collect()
    torch.cuda.empty_cache()
    return out


def gen_object_aware_batch(preps: dict[str, dict], out_root: Path, make_filler, label: str) -> dict[str, dict[str, np.ndarray]]:
    """Stage 2 for any mask-based generator (object-aware two-pass fill + colour match + feathering).

    make_filler() returns an object with
        fill(image_u8, mask_bool, kind, strength) -> (H, W, 3) uint8   kind: "bg" (background) or "obj" (existing object)
        release()                                                        frees the GPU
    and is only called when at least one photo still needs its views generated (results are cached as rep_L/R.jpg).
    """
    reps: dict[str, dict[str, np.ndarray]] = {sl: {} for sl in preps}
    todo = []
    for sl in preps:
        d = out_root / sl
        d.mkdir(parents=True, exist_ok=True)
        pL, pR = d / "rep_L.jpg", d / "rep_R.jpg"
        if pL.exists() and pR.exists():
            reps[sl]["L"] = np.asarray(Image.open(pL).convert("RGB"))
            reps[sl]["R"] = np.asarray(Image.open(pR).convert("RGB"))
            print(f"[{label}] Reusing cached views for {sl}", flush=True)
        else:
            todo.append(sl)

    # object layers in every novel view (VLM parse -> SAM at 0 deg -> forward-warped with the 0 deg depth); the object
    # bodies are also kept on the views so Stage 3 does not lift them again (see run_stage345)
    obj_layers = _novel_view_objects(preps)
    for sl in preps:
        for side in ("L", "R"):
            preps[sl]["views"][side]["obj_body"] = obj_layers[sl][side]["body"]
    if not todo:
        return reps

    print(f"\n[{label}] Loading the generator...", flush=True)
    gen = make_filler()
    for sl in todo:
        t0 = time.time()
        for side in ("L", "R"):
            v = preps[sl]["views"][side]
            raw = v["raw"]
            H, W = raw.shape[:2]
            mk_clean = _clean_flux_mask(v["mask"])
            ol = obj_layers[sl][side]
            # pass 1: background only. The objects are erased from the CONTEXT with LaMa (not turned into holes: an
            # object-shaped hole makes the generator paint something object-like into it), and only the real hole
            # is generated, so the generator sees a scene without any subject to continue.
            m1 = mk_clean | ndimage.binary_dilation(ol["obj"], iterations=5)
            ctx_u8 = L.inp.lama_inpaint(raw, m1, max_side=max(H, W))
            # the LaMa patch where an object was erased is blurry, and a blurry context gets continued as haze: give it
            # background texture first with a partial (strength 0.6) re-noise, too weak to draw a new object there
            erased = m1 & ~mk_clean
            if erased.sum() >= 160:
                ctx_u8 = gen.fill(np.ascontiguousarray(ctx_u8), erased, "bg", 0.6)
            bg = gen.fill(np.ascontiguousarray(ctx_u8), mk_clean, "bg", 1.0)
            res_np = np.where(mk_clean[..., None], bg, raw).astype(np.uint8)
            # pass 2: masked parts of existing objects + completion band of objects cut by the original frame
            # strictly inside the object bodies (or the cut-object band): never past an object's outline
            allowed = mk_clean & (ol["body"] | ol["cut_band"])
            m2 = _clean_flux_mask(allowed) & allowed if allowed.sum() >= 160 else np.zeros_like(allowed)
            if m2.any():
                ob = gen.fill(np.ascontiguousarray(res_np), m2, "obj", 1.0)
                res_np = np.where(m2[..., None], ob, res_np).astype(np.uint8)
            print(f"    {sl} {side}: hole {100 * mk_clean.mean():.1f}% | objects {100 * ol['obj'].mean():.1f}% "
                  f"| object pass {100 * m2.mean():.1f}% (cut band {100 * (ol['cut_band'] & mk_clean).mean():.1f}%)", flush=True)
            collar_ok = (~mk_clean) & (v["A"] >= 0.96)
            if collar_ok.sum() < 100:
                collar_ok = ~mk_clean
            out = V4.poisson_color_match_v4(res_np, raw, mk_clean, collar_ok, n_iters=260, max_delta=0.22)
            out = L19._match_collar_chroma_feathered(out, raw, mk_clean, collar_ok, v["A"], feather_px=20.0)
            reps[sl][side] = out
            Image.fromarray(out).save(out_root / sl / f"rep_{side}.jpg", quality=95)
        print(f"  [{label}] {sl} L+R done in {time.time() - t0:.1f}s", flush=True)
    gen.release()
    del gen
    gc.collect()
    torch.cuda.empty_cache()
    return reps




class _FluxFiller:
    """FLUX.1 Fill [dev] FP8 (src/core/flux1_fill.py) behind the generic fill() interface."""

    def __init__(self, steps: int, long_side: int, guidance: float):
        import flux1_fill as F1
        self.E = F1.embed({"bg": PROMPT_FLUX_BG, "obj": PROMPT_FLUX_OBJ})   # prompts are encoded once and cached
        self.gen = F1.Fill()
        self.steps, self.long_side, self.guidance = steps, long_side, guidance

    def fill(self, image, mask, kind, strength):
        steps = self.steps if kind == "bg" else max(20, self.steps * 2 // 3)
        return self.gen.fill(image, mask, self.E[kind], long=self.long_side, steps=steps, guidance=self.guidance,
                             seed=0, strength=strength)

    def release(self):
        self.gen.release()
        del self.gen


def gen_flux_hq_batch(preps: dict[str, dict], out_root: Path, steps: int = 48, long_side: int = 1408, guidance: float = 28.0) -> dict[str, dict[str, np.ndarray]]:
    """Default Stage 2: FLUX.1 Fill [dev] FP8, cleaned mask, object-aware two-pass fill."""
    return gen_object_aware_batch(preps, out_root, lambda: _FluxFiller(steps, long_side, guidance),
                                  f"FLUX.1 Fill HQ {steps} steps {long_side}px")


PROMPTS = {"bg": PROMPT_FLUX_BG, "obj": PROMPT_FLUX_OBJ}


def load_plugin(path: str):
    """A generator plugin is a .py file with NAME, load(), fill(model, image, mask, prompt, strength) and
    optionally unload(model); see examples/generators/ and the README."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for need in ("NAME", "load", "fill"):
        if not hasattr(mod, need):
            raise SystemExit(f"plugin {path} has no {need}")
    return mod


class _PluginFiller:
    def __init__(self, mod):
        self.mod, self.model = mod, mod.load()

    def fill(self, image, mask, kind, strength):
        out = np.asarray(self.mod.fill(self.model, image, mask, PROMPTS[kind], strength))
        if out.shape[:2] != image.shape[:2]:
            out = np.asarray(Image.fromarray(out.astype(np.uint8)).resize((image.shape[1], image.shape[0]), Image.LANCZOS))
        return out[..., :3].astype(np.uint8)

    def release(self):
        if hasattr(self.mod, "unload"):
            self.mod.unload(self.model)
        self.model = None


def run_stage345(slugs: list[str], preps: dict[str, dict], reps: dict[str, dict[str, np.ndarray]], out_root: Path, t_gen_per: float, tag: str):
    sharp = L.core.load_model()
    sam = L.Sam()
    for sl in slugs:
        t0 = time.time()
        c = preps[sl]
        F15._pivot_max[0] = c["pivot_max"]
        od = out_root / sl
        od.mkdir(parents=True, exist_ok=True)
        print(f"\n[{tag} Stage 3+4+5] {sl}", flush=True)

        img, _, _ = B.crop_work(c["info"])
        _, parse_js = L16._find_s1_and_parse(sl)
        objs = PA.objects(parse_js, img, sam, c["W"], c["H"]) if isinstance(parse_js, dict) and parse_js.get("things") else []
        valid0 = np.isfinite(c["Z0"]) & (c["Z0"] > 1e-3) & (c["A0"] > 0.5)
        z_min_anchor = float(np.percentile(c["Z0"][valid0], 1))

        seeds = []
        for side in ("L", "R"):
            v_seed = c["views"][side]
            if "obj_body" in v_seed:
                # pixels on the body of an object that already exists in 3D are not lifted again: they would get the
                # depth of the background behind them and show as a ghost copy at the in-between angles
                v_seed = dict(v_seed, mask=v_seed["mask"] & ~v_seed["obj_body"])
            sd = L19.seed_stage3_welded(sharp, sam, reps[sl][side], v_seed, c, objs, z_min_anchor)
            if sd is not None:
                seeds.append(sd)

        g0 = L19._feather_s0_outer_border(c["g0"].to("cuda"), c["Z0"], c["f_d"], c["cx"], c["cy"])

        novel_targets = []
        for side in ("L", "R"):
            v = c["views"][side]
            wm = L19._smooth_wm(v["mask"], feather_px=24.0)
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
        K0 = c["K0"].to("cuda")
        for yaw in L19.YAWS_EVAL:
            E = C12.cam_2d(c["P"], float(yaw), 0.0, 0.0)
            im, _, _ = L19.render_srgb_softbg(g_fused, K0, E, c["W"], c["H"])
            lbl = f"y_{'m' if yaw < 0 else 'p'}{abs(yaw):02d}" if yaw != 0 else "c_00"
            Image.fromarray(im).save(od / f"{lbl}.jpg", quality=94)

        save_ply(g_fused.to("cpu"), c["f_d"], (c["H"], c["W"]), od / "scene.ply")
        # drag-to-turn HTML viewer of this scene (frames rendered on a yaw x pitch grid)
        import viewer as VW
        VW.write_viewer(lambda E_: L19.render_srgb_softbg(g_fused, K0, E_, c["W"], c["H"])[0],
                        lambda y_, p_: C12.cam_2d(c["P"], y_, p_, 0.0), od / "viewer.html", title=sl)
        stats = dict(
            slug=sl,
            gen=tag,
            total_pts=int(g_fused.mean_vectors.shape[1]),
            psnr0=round(float(fstats.get("psnr0_final", 0.0)), 2),
            elapsed_s=round(time.time() - t0 + t_gen_per, 1),
        )
        (od / "stats.json").write_text(json.dumps(stats, indent=2))
        print(f"  DONE [{tag}] {sl} in {stats['elapsed_s']}s | PSNR0={stats['psnr0']} dB", flush=True)
        del g0, g_fused, seeds
        torch.cuda.empty_cache()
    sam.release()
    del sam, sharp
    gc.collect()
    torch.cuda.empty_cache()


def build_ab_html(slugs: list[str], preps: dict[str, dict]):
    """Build interactive self-contained model comparison HTML with selectable models (2-col / 3-col / 4-col / presets)."""
    def _b64(im_u8: np.ndarray, q: int = 86) -> str:
        buf = io.BytesIO()
        Image.fromarray(im_u8).save(buf, format="JPEG", quality=q)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    OUT_AB.mkdir(parents=True, exist_ok=True)
    # every model folder under outputs/ that has at least one of these photos (built-in or plugin)
    model_dirs = dict(OUT_DIRS)
    for d in sorted((L.ROOT / "outputs").iterdir()):
        if d.is_dir() and d != OUT_AB and d.name not in model_dirs:
            model_dirs[d.name] = d
    model_dirs = {k: d for k, d in model_dirs.items() if any((d / s_).is_dir() for s_ in slugs)}
    names = {"flux_hq": "FLUX.1 Fill HQ", "qwen2511": "Qwen-Image-Edit-2511"}
    palette = ["#fd6", "#6f9", "#8cf", "#f9a", "#c9f", "#fa8"]
    models_js = [{"id": "sharp", "name": "Apple SHARP 原版", "color": "#ddd"}] + [
        {"id": k, "name": names.get(k, k), "color": palette[i % len(palette)]} for i, k in enumerate(model_dirs)]
    sharp = L.core.load_model()
    data = {}
    for slug in slugs:
        c = preps[slug]
        F15._pivot_max[0] = c["pivot_max"]
        W, H, K0, P = c["W"], c["H"], c["K0"].to("cuda"), c["P"]
        img, cx, cy = B.crop_work(c["info"])
        g_raw = L.core.predict(sharp, img, c["f"], cx=cx, cy=cy)

        frames = {"sharp": []} | {k: [] for k in model_dirs}
        stats = {}
        for k, d in model_dirs.items():
            sp = d / slug / "stats.json"
            stats[k] = json.loads(sp.read_text()) if sp.exists() else {}

        for yaw in L19.YAWS_EVAL:
            E = C12.cam_2d(P, float(yaw), 0.0, 0.0)
            im_sh, _, _ = L16.render_srgb(g_raw, K0, E, W, H)
            frames["sharp"].append(_b64(im_sh))
            lbl = f"y_{'m' if yaw < 0 else 'p'}{abs(yaw):02d}" if yaw != 0 else "c_00"
            for k, d in model_dirs.items():
                p = d / slug / f"{lbl}.jpg"
                frames[k].append(_b64(np.asarray(Image.open(p).convert("RGB"))) if p.exists() else "")
        data[slug] = dict(frames=frames, stats=stats)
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
<title>模型對比</title>
<style>
  body {{ background:#111; color:#eee; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:16px; max-width:1680px; margin:auto; }}
  h1 {{ font-size:20px; margin:0 0 8px; }}
  .note {{ color:#bbb; font-size:13px; line-height:1.6; margin-bottom:12px; background:#191a1e; padding:10px 14px; border-radius:8px; border:1px solid #2d3038; }}
  .ctrl {{ position:sticky; top:0; z-index:10; background:#1c1c1e; padding:10px 14px; border-radius:10px;
           display:flex; flex-direction:column; gap:10px; margin-bottom:16px; border:1px solid #333; }}
  .row {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; }}
  input[type=range] {{ width:260px; }}
  button {{ background:#2d6cdf; color:#fff; border:0; border-radius:6px; padding:5px 12px; cursor:pointer; font-weight:600; font-size:12px; }}
  button.preset {{ background:#2c2f36; border:1px solid #444; color:#ddd; }}
  button.preset:hover {{ background:#3a404d; }}
  label.chk {{ display:inline-flex; align-items:center; gap:5px; background:#25272d; padding:4px 10px; border-radius:6px; border:1px solid #3a3d45; cursor:pointer; font-size:13px; }}
  .card {{ background:#1a1a1d; border:1px solid #2e2e32; border-radius:10px; padding:12px; margin-bottom:18px; }}
  .card h2 {{ font-size:15px; margin:0 0 8px; }}
  .grid {{ display:grid; gap:10px; }}
  .col {{ text-align:center; }}
  .col .lbl {{ font-size:13px; color:#ccc; margin-bottom:4px; font-weight:600; }}
  .col img {{ width:100%; border-radius:6px; background:#000; display:block; }}
</style>
</head>
<body>
<h1>SHARP 3D 補全 — 可自由勾選不同模型互動比較</h1>
<div class="note">
  勾選下方任意 2～5 個模型即可動態並排比較（全數使用相同 L19 3D 幾何與融合底座，僅替換生圖模型），或點擊快捷按鈕快速兩兩大圖比對。
</div>
<div class="ctrl">
  <div class="row">
    <label>視角 Yaw：<strong id="yawLbl">0°</strong></label>
    <input id="slider" type="range" min="0" max="{len(L19.YAWS_EVAL)-1}" value="{L19.YAWS_EVAL.index(0)}" step="1" />
    <button id="playBtn">自動來回播放</button>
    <span style="color:#666">|</span>
    <span style="font-size:12px;color:#aaa">快捷對比：</span>
    <button class="preset" onclick="setPreset(['sharp','flux_hq'])">SHARP 原版 vs FLUX HQ</button>
    <button class="preset" onclick="setPreset(['flux_hq','qwen2511'])">FLUX HQ vs Qwen-2511</button>
    <button class="preset" onclick="setPreset(['sharp','flux_hq','qwen2511'])">三欄並排</button>
  </div>
  <div class="row" id="modelChecks"></div>
</div>
<div id="root"></div>
<script>
const YAWS = {json.dumps(list(L19.YAWS_EVAL))};
const DATA = {json.dumps(data)};
const MODELS = {json.dumps(models_js, ensure_ascii=False)};
let selected = ["sharp", "flux_hq"];

const chkBox = document.getElementById("modelChecks");
function renderChecks() {{
  chkBox.innerHTML = "";
  for (const m of MODELS) {{
    const lb = document.createElement("label");
    lb.className = "chk";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = selected.includes(m.id);
    cb.onchange = () => {{
      if (cb.checked) {{ if (!selected.includes(m.id)) selected.push(m.id); }}
      else {{ selected = selected.filter(x => x !== m.id); }}
      if (selected.length === 0) {{ selected = ["flux_hq"]; renderChecks(); }}
      renderCards();
    }};
    const sp = document.createElement("span");
    sp.style.color = m.color;
    sp.textContent = m.name;
    lb.appendChild(cb);
    lb.appendChild(sp);
    chkBox.appendChild(lb);
  }}
}}

function setPreset(ids) {{
  selected = ids.slice();
  renderChecks();
  renderCards();
}}

const root = document.getElementById("root");
const slider = document.getElementById("slider");
const yawLbl = document.getElementById("yawLbl");

function renderCards() {{
  root.innerHTML = "";
  const cols = selected.length;
  for (const [slug, d] of Object.entries(DATA)) {{
    const card = document.createElement("div");
    card.className = "card";
    let colsHtml = "";
    for (const id of selected) {{
      const m = MODELS.find(x => x.id === id);
      const st = d.stats[id] || {{}};
      const meta = st.elapsed_s ? ` (${{st.elapsed_s}}s | ${{st.psnr0}}dB)` : "";
      colsHtml += `<div class="col"><div class="lbl" style="color:${{m.color}}">${{m.name}}${{meta}}</div><img id="img_${{slug}}_${{id}}" /></div>`;
    }}
    card.innerHTML = `<h2>${{slug}}</h2><div class="grid" style="grid-template-columns:repeat(${{cols}}, 1fr)">${{colsHtml}}</div>`;
    root.appendChild(card);
  }}
  update(parseInt(slider.value));
}}

function update(idx) {{
  yawLbl.textContent = (YAWS[idx] > 0 ? "+" : "") + YAWS[idx] + "°";
  for (const [slug, d] of Object.entries(DATA)) {{
    for (const id of selected) {{
      const el = document.getElementById(`img_${{slug}}_${{id}}`);
      if (el && d.frames[id] && d.frames[id][idx]) el.src = d.frames[id][idx];
    }}
  }}
}}

slider.addEventListener("input", () => update(parseInt(slider.value)));
renderChecks();
renderCards();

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

    out_html = OUT_AB / "model_comparison.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote interactive model comparison HTML ({out_html.stat().st_size / 1e6:.2f} MB) -> {out_html}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["flux_hq", "plugin", "html"], required=True)
    ap.add_argument("--plugin", help="path to a generator plugin .py (with --gen plugin)")
    ap.add_argument("slugs", nargs="*")
    args = ap.parse_args()
    if not args.slugs:
        ap.error("give at least one photo path (or the name of a photo that was already run)")
    slugs = [L.intake(a) or a for a in args.slugs]

    preps = {}
    for sl in slugs:
        F15._shadow_s1(L.intake(sl) or sl)
        c = B.prep(sl)
        c["pivot_max"] = F15._pivot_max[0]
        for side in ("L", "R"):
            v = c["views"][side]
            v["mask"] = L19._refine_mask_all_edges(v["mask"], v["A"])
        preps[sl] = c

    if args.gen == "html":
        build_ab_html(slugs, preps)
        return

    t_g0 = time.time()
    if args.gen == "plugin":
        if not args.plugin:
            ap.error("--gen plugin needs --plugin path/to/generator.py")
        mod = load_plugin(args.plugin)
        tag = str(mod.NAME)
        out_root = L.ROOT / "outputs" / tag
        out_root.mkdir(parents=True, exist_ok=True)
        reps = gen_object_aware_batch(preps, out_root, lambda: _PluginFiller(mod), f"plugin {tag}")
    else:
        tag = args.gen
        out_root = OUT_DIRS[tag]
        out_root.mkdir(parents=True, exist_ok=True)
        reps = gen_flux_hq_batch(preps, out_root, steps=44, long_side=1408, guidance=30.0)
    t_gen_per = (time.time() - t_g0) / max(len(slugs), 1)
    run_stage345(slugs, preps, reps, out_root, t_gen_per, tag)


if __name__ == "__main__":
    main()
