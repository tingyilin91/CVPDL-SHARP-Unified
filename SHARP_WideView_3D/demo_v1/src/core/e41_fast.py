"""E41 "Fast SHARP+": fix the depth BEFORE SHARP builds its Gaussians, in one extra SHARP pass, and judge 3D-only.

Goal: SHARP should be extended by its strengths (sub-second, sharp, real free-view 3D) or have its
weaknesses fixed; generation / VLM / merging only if they make automatic fixes easier, else keep it fast.

Why this test: since E37 the newest pipeline (tools/e36_split.py) applies the target depth D* AFTER SHARP predicted
its Gaussians (per-Gaussian scaling along the ray, `ls._scaled`).  SHARP's decoder chooses each Gaussian's size,
orientation and opacity from the depth it is given (initializer.prepare_feature_input: image + normalized disparity of
both layers), so Gaussians made for the old depth and then moved may no longer fit together.  E01 showed the other
door: a depth given to SHARP up front (DepthAlignment) let SHARP itself build a consistent scene (Middlebury LPIPS
0.359 -> 0.144 with GT depth).  Variants (all one photo, the same E38-C camera, renders straight from the 3D scene,
no per-frame 2D fixes):

  sharp      SHARP as is (1 pass)
  posthoc    D* applied after prediction: every Gaussian scaled along its ray by D*/z0 (what e36_split does to one
             pass; e36_split also adds per-object passes and a background plate, not done here)
  align      D* handed to SHARP's own learned DepthAlignment (local scale map) -> 2nd pass
  override   SHARP's monodepth (both layers) multiplied by D*/z0 before the initializer -> 2nd pass; the decoder
             sees the corrected depth
  override_dent  as override, D* additionally with the highlight-dent rule (dent_fill below)
  *_lb       letterbox bars cut off before SHARP (only photos with bars): SHARP sees only the picture

Outputs results/e41/<slug>/: frames (color + clay shading, N angles), metrics.json (time, 9-angle proxy metrics).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "fast_ext"))
import common as FC  # noqa: E402  (fast_ext: cameras, letterbox, 9-angle metrics)
import layered_scene as ls  # noqa: E402
import lift_fill as lf  # noqa: E402
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402

OUT = ROOT / "work" / "e41"
# 12/07: E41_AMP_AUX=fp16 runs only the hidden passes (behind-object plate layer, frame-edge layer) under autocast;
# the photo pass and the override pass stay fp32 (fp16 there costs ~1.4 dB at 0 deg, even for SHARP alone)
AUX_AMP = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("E41_AMP_AUX", ""))
OUT_AMP = AUX_AMP if os.environ.get("E41_AMP_OUT", "1") == "1" else None  # E41_AMP_OUT=0: frame-edge layer stays fp32
DUMP = OUT / "dump"

# highlight-dent rule (global constants, set once; see dent_fill)
DENT_K = float(os.environ.get("E41_DENT_K", "0.12"))  # closing window, fraction of the object's width
DENT_TAU = float(os.environ.get("E41_DENT_TAU", "0.02"))  # filled only where the envelope is this much nearer
DENT_BRIGHT = float(os.environ.get("E41_DENT_BRIGHT", "0.08"))  # luma above the object's median (0..1)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def grid_up(r: torch.Tensor, size: int = core.INTERNAL) -> torch.Tensor:
    """768 grid -> 1536 by nearest (SHARP pools the 1536 depth 2x2 back to the 768 grid, so values survive)."""
    return F.interpolate(r[None, None], size=(size, size), mode="nearest")[0, 0]


def ratio_smooth(D: torch.Tensor, z0: torch.Tensor, solids: dict, sig: float = 2.0, size: int = core.INTERNAL, up: bool = True) -> torch.Tensor:
    """Override ratio D*/z0 for SHARP's 1536 monodepth, smoothed inside each object (12/07 05:06, bgN).
    Measured on the two-girl illustration: with the raw ratio the rendered depth inside the people is 3x as noisy as
    SHARP's own (median |log d - median5| 0.0015 vs 0.0005: pebbly heads and hair in the clay); smoothing log(D*/z0)
    within each object mask (Gaussian sigma 2 cells, normalised by the mask so nothing leaks across an outline) brings
    it to 0.0009; Kumamon, the castle, the umbrella, NIKKE: unchanged (0.0002-0.0014).
    Cells outside every object keep the raw ratio."""
    lr = (D / z0).clamp(0.02, 50).log()
    out = lr.clone()
    k = int(3 * sig) * 2 + 1
    x = torch.arange(k, device=lr.device, dtype=lr.dtype) - k // 2
    g1 = torch.exp(-x ** 2 / (2 * sig ** 2))
    g1 = g1 / g1.sum()

    def blur(a):
        a = F.conv2d(a[None, None], g1.view(1, 1, 1, k), padding=(0, k // 2))
        return F.conv2d(a, g1.view(1, 1, k, 1), padding=(k // 2, 0))[0, 0]
    for m in solids.values():
        mt = (m if torch.is_tensor(m) else torch.from_numpy(np.asarray(m))).to(lr.device).bool()
        mf = mt.to(lr.dtype)
        out = torch.where(mt, blur(lr * mf) / blur(mf).clamp(min=1e-6), out)
    # nearest, as grid_up: bilinear also changed the ratio across every outline (sky x16 next to tree x1) and moved the
    # frame-edge layer's depth match on the castle (k 1.11 -> 1.27, a dark veil at -5 deg); nearest + smoothing gave
    # 0.0009 on the illustration (bilinear + smoothing 0.0008)
    return grid_up(out.exp(), size) if up else out.exp()


def inner_slide(go, g0, D, z0, solids, st, er=2, img=None, f_px=None, thr=0.02, grain=None):
    """Object interiors keep SHARP's own Gaussians (12/07 08:25, bgS).  The head grain left after ratio_smooth does not
    come from the ratio: with ONE constant ratio per object the override pass is as grainy (render-depth noise in the
    illustration's people 0.0009, SHARP 0.0005) while the Gaussian centres are as smooth as SHARP's (0.0003 both) --
    SHARP's second pass, fed a different depth, predicts different Gaussian sizes/shapes there.  So inside each object
    (mask eroded by er cells; the outline and everything outside stay with the override pass, whose edges are its point)
    SHARP's own Gaussians are used, slid along their rays by the same smoothed ratio: noise 0.0006, the photo view
    unchanged (13.63 vs 13.65 at 480 px; Kumamon 31.42-31.53 vs 31.50).  (scratchpad/noise2.py)"""
    r = ratio_smooth(D, z0, solids, up=False)
    gp = ls._scaled(g0, r.flatten().repeat(2))
    inner = np.zeros(tuple(z0.shape), dtype=bool)
    for m in solids.values():
        mm = (m.cpu().numpy() if torch.is_tensor(m) else np.asarray(m)).astype(bool)
        inner |= ndimage.binary_erosion(mm, iterations=er)
    dev = go.mean_vectors.device
    sw = lambda m_: type(go)(*[torch.where(m_.flatten().repeat(2).view(1, -1, *([1] * (a.dim() - 2))), b, a) for a, b in zip(go, gp)])  # noqa: E731
    inner_t = torch.from_numpy(inner).to(dev)
    st["inner_slide_%"] = round(100 * float(inner.mean()), 2)
    if grain is not None:
        # bgU (12/07 08:40): S/T swapped every interior cell, so NIKKE (no grain: render-depth noise 0.0002 both ways) paid
        # 1-2 dB at 0 deg for nothing.  Swap only where the override pass is visibly rougher than SHARP's own Gaussians:
        # per cell roughness = 5x5 mean of |log d - median5(log d)| of the 0 deg render depth at the grid; swap where
        # rough(override) > grain x rough(swapped), the gate smoothed over 7x7 (> 0.5) so the swap comes in patches.
        h, w = img.shape[:2]
        n = z0.shape[0]
        K = torch.tensor([[f_px * n / w, 0, n / 2], [0, f_px * n / h, n / 2], [0, 0, 1]], device=dev, dtype=torch.float32)
        Ey = torch.eye(4, device=dev)

        def rough(g_):
            ld = lf.render_full(g_, K, Ey, n, n)[2].clamp(min=1e-4).log().float().reshape(n, n)
            md = torch.from_numpy(ndimage.median_filter(ld.cpu().numpy(), 5)).to(dev)
            return F.avg_pool2d((ld - md).abs()[None, None], 5, 1, 2)[0, 0]
        ro, rs = rough(go), rough(sw(inner_t))
        gate = F.avg_pool2d(((ro > grain * rs) & inner_t).float()[None, None], 7, 1, 3)[0, 0] > 0.5
        st["inner_slide_grain"] = {"rough_ovr": round(float(ro[inner_t].median()), 5), "rough_sharp": round(float(rs[inner_t].median()), 5)}
        if os.environ.get("E41_GATE_PNG"):  # debug: inner cells (grey), swapped cells (white), roughness ratio
            vis = (inner_t.float() * 0.35 + (inner_t & gate).float() * 0.65).cpu().numpy()
            rr = (ro / rs.clamp(min=1e-6)).clamp(0, 4).cpu().numpy() / 4 * inner_t.float().cpu().numpy()
            Image.fromarray((np.concatenate([vis, rr], 1) * 255).astype(np.uint8)).save(os.environ["E41_GATE_PNG"] + f"_{grain}.png")
        inner_t = inner_t & gate
        st["inner_slide_gate_%"] = round(100 * float(inner_t.float().mean()), 2)
    if img is not None:
        # bgT (12/07 08:30): on the illustrations S lost 1-2 dB at 0 deg (thin bright hair strands darker: the slid SHARP
        # Gaussians and the override pass's mix at the hair) -> an interior cell keeps the override pass where its photo
        # view gets worse with SHARP's own Gaussians (3x3 mean abs error > override's + thr, dilated 1 cell)
        h, w = img.shape[:2]
        n = z0.shape[0]
        K = torch.tensor([[f_px * n / w, 0, n / 2], [0, f_px * n / h, n / 2], [0, 0, 1]], device=dev, dtype=torch.float32)
        Ey = torch.eye(4, device=dev)
        ph = torch.from_numpy(np.asarray(Image.fromarray(img).resize((n, n), Image.BOX))).to(dev).float().permute(2, 0, 1) / 255
        err = lambda g_: F.avg_pool2d((lf.render_full(g_, K, Ey, n, n)[0] - ph).abs().mean(0)[None, None], 3, 1, 1)[0, 0]  # noqa: E731
        worse = ls._gdilate(err(sw(inner_t)) > err(go) + thr, 1)
        inner_t = inner_t & ~worse
        st["inner_slide_kept_%"] = round(100 * float(inner_t.float().mean()), 2)
    return sw(inner_t)


class MonoCache:
    """12/07: the override pass feeds SHARP the same photo as pass 1 and only changes the depth AFTER the monodepth
    network (MonoOverride hooks DepthAlignment), so pass 1's monodepth output is reused: bit-identical Gaussians
    (max abs diff 0.0), the override pass 1.05 s -> 0.29 s (scratchpad/monocache_test.py).  Holds one image per photo
    (the first one after arm(), i.e. the photo); other images (LaMa plate, frame-edge canvas) run normally and do not
    replace it.  E41_MONOCACHE=0 turns it off."""

    def __init__(self, model):
        self.mm, self.orig, self.x, self.out, self.hits = model.monodepth_model, model.monodepth_model.forward, None, None, 0
        self.mm.forward = self._fwd

    def arm(self):
        self.x, self.out = None, None

    def _fwd(self, x, *a, **k):
        if self.x is not None and self.x.shape == x.shape and torch.equal(self.x, x):
            self.hits += 1
            return self.out
        out = self.orig(x, *a, **k)
        if self.x is None:
            self.x, self.out = x.detach().clone(), out
        return out


class MonoOverride:
    """Multiply SHARP's monodepth (both layers) by a ratio map right after DepthAlignment, before init_model."""

    def __init__(self, model):
        self.ratio = None
        self.h = model.depth_alignment.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        if self.ratio is None:
            return out
        mono, amap = out
        return mono * self.ratio.to(mono.dtype)[None, None], amap

    def remove(self):
        self.h.remove()


def load_solid_masks(stem: str, w: int, h: int, n: int) -> dict:
    """Named objects (not clutter 'thing*') from the mask cache, on SHARP's n x n grid of the photo."""
    d = ROOT / "work" / "layered_m2" / FC.cp.slug(stem)
    if not (d / "masks.npz").exists():
        return {}
    info = json.loads((d / "info.json").read_text())
    px, py, ws, hs = info["px"], info["py"], info["ws"], info["hs"]
    out = {}
    for k, m in np.load(d / "masks.npz").items():
        if k.startswith("thing"):
            continue
        mm = np.array(Image.fromarray(m[py:py + hs, px:px + ws].astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127
        if mm.sum() > 50:
            out[k] = mm
    return out


def load_all_masks(stem: str, w: int, h: int, exclude=()) -> np.ndarray | None:
    """Union of every cached object mask (incl. clutter) at the photo's resolution: what the plate removes."""
    d = ROOT / "work" / "layered_m2" / FC.cp.slug(stem)
    if not (d / "masks.npz").exists():
        return None
    info = json.loads((d / "info.json").read_text())
    px, py, ws, hs = info["px"], info["py"], info["ws"], info["hs"]
    u = None
    for k_, m in np.load(d / "masks.npz").items():
        if k_ in exclude:
            continue
        u = m if u is None else (u | m)
    if u is None or not u.any():  # no objects found: nothing to remove, no plate
        return None
    return np.array(Image.fromarray(u[py:py + hs, px:px + ws].astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127


# E42: generated 2D expansion (background and object sides, then depth) instead of LaMa.
# E41_GEN=plate,canvas: the behind-object plate from the cached SDXL clean plate C (LaMa layout + SDXL redraw, Florence-2
# subject check, text wipe; layered_scene.clean_plate) and the frame-edge canvas from the cached SDXL outpaint E
# (layered_scene.outpaint, auto caption); LaMa only where E does not reach.  E41_SAVE=1 stores the final scene
# (+ per-Gaussian object flag) for tools/e42_side.py.
GEN = set(x for x in os.environ.get("E41_GEN", "").split(",") if x)


def gen_assets(stem: str, w: int, h: int):
    """Cached generated canvas E and clean plate C (results/layered_m2), mapped to the photo's pixels:
    (C over the photo (h, w, 3), E scaled so its photo part is w x h, photo origin (ox, oy) inside it)."""
    d = ROOT / os.environ.get("E41_GEN_DIR", "results/layered_m2") / FC.cp.slug(stem)  # E43: results/e43/assets (FLUX)
    if not (d / "C.png").exists():
        return None
    info = json.loads((d / "info.json").read_text())
    px, py, ws, hs = info["px"], info["py"], info["ws"], info["hs"]
    E = Image.open(d / "E.png").convert("RGB")
    C = Image.open(d / "C.png").convert("RGB")
    Cp = np.asarray(C.crop((px, py, px + ws, py + hs)).resize((w, h), Image.LANCZOS))
    k = w / ws
    Es = np.asarray(E.resize((round(E.width * k), round(E.height * k)), Image.LANCZOS))
    return Cp, Es, round(px * k), round(py * k)


def tone_match(src: np.ndarray, region: np.ndarray, band_src: np.ndarray, ref: np.ndarray, band_ref: np.ndarray) -> np.ndarray:
    """E42: a generated region's colour level set to its surroundings (SDXL shifts the tone: the castle's outpainted sky came
    out darker than the photo's and showed as a dark band when the camera turned).  Per channel, the generated pixels
    just inside the seam (band_src) are matched to the photo pixels just outside it (band_ref): mean shift, gain clipped
    to 0.8-1.25.  The generated structure is kept."""
    if band_src.sum() < 50 or band_ref.sum() < 50:
        return src
    a, b = src[band_src].astype(np.float32), ref[band_ref].astype(np.float32)
    gain = np.clip(b.std(0) / np.maximum(a.std(0), 1e-3), 0.8, 1.25)
    out = src.astype(np.float32).copy()
    out[region] = (out[region] - a.mean(0)) * gain + b.mean(0)
    return np.clip(out, 0, 255).astype(np.uint8)


def gen_plate(C: np.ndarray, img: np.ndarray, grow: np.ndarray, h: int, w: int) -> np.ndarray:
    """E42: the generated plate inside `grow`, its tone matched across the seam (ring just inside vs just outside)."""
    if os.environ.get("E41_GEN_TONE", "1") != "1":
        return C
    r = max(3, round(0.015 * max(h, w)))
    inner = grow & ~ndimage.binary_erosion(grow, iterations=r)
    outer = ndimage.binary_dilation(grow, iterations=r) & ~grow
    return tone_match(C, grow, inner, img, outer)


def band_local(ut, D, Zbg, f_px, w, n, info, amax, cap):
    """Band width per outline position (12/07 04:05): the global median gap of the whole outline was 0 for Kumamon
    (his feet stand on the ground, gap 0 there) -> band 4 cells, while beside his head the fence is far behind him and
    turning shows a wide strip -> holes worse than SHARP's.  Here every outline cell gets its own reveal width: the
    camera moves t = 2 |P| sin(turn / 2) at the largest turn, an edge at depth D_edge in front of the background at
    Zbg (the visible background's depth filled in behind it) slides f_cells x t x (1 / D_edge - 1 / Zbg) cells over
    it.  An object cell is kept when its distance to the nearest outline cell is within 1.3 x that width + 4 cells."""
    P = np.asarray(info["P"], float)
    th = np.radians(amax * (float(P[3]) if len(P) > 3 else 1.0))
    t = 2.0 * float(np.linalg.norm(P[:3])) * abs(np.sin(th / 2))
    fc = f_px * n / w
    edge = ut & ls._gdilate(~ut, 1)
    shift = (fc * t * (1.0 / D.clamp(min=1e-4) - 1.0 / Zbg.clamp(min=1e-4))).clamp(min=0)
    e_np = edge.cpu().numpy()
    if not e_np.any():
        return ut & ~ut, 0.0
    dist, (iy, ix) = ndimage.distance_transform_edt(~e_np, return_indices=True)
    need = shift.cpu().numpy()[iy, ix] * 1.3 + 4
    keep = ut.cpu().numpy() & (dist <= np.minimum(need, cap))
    return torch.from_numpy(keep).to(ut.device), float(np.percentile(shift.cpu().numpy()[e_np], 90))


STRIPE_MAX = 15.0  # LaMa fill: strongest periodic peak / median of the high-passed fill spectrum (normal fills 4-11)


def stripe_score(fill_img: np.ndarray, mask: np.ndarray) -> float:
    """Periodic stripes in a LaMa fill (12/07 04:52): on a big smooth hole (the castle's sky behind the trees) LaMa at
    1024 px writes a regular stripe pattern (period ~7 px) that shows as line streaks when the plate is revealed.
    Score = for each axis, the fill's grey high-pass (minus a 15-px box mean) inside the eroded hole, FFT along that
    axis summed over the other, strongest bin (periods <= side/20) over the median bin; the larger of the two axes."""
    # fill_img / mask: LaMa's own output and hole at its working size (lama_inpaint(..., ret_small=True))
    a = np.asarray(Image.fromarray(fill_img).convert("L"), np.float32)
    m = ndimage.binary_erosion(mask, iterations=4)
    if int(m.sum()) < 2000:
        return 0.0
    best = 0.0
    for ax in (1, 0):
        hp = (a - ndimage.uniform_filter1d(a, 15, axis=ax)) * m
        spec = np.abs(np.fft.rfft(hp, axis=ax)).sum(axis=1 - ax)[20:]
        if spec.size > 8:
            best = max(best, float(spec.max() / max(np.median(spec), 1e-6)))
    return best


def lama_checked(img: np.ndarray, mask: np.ndarray, st: dict, key: str) -> np.ndarray:
    """LaMa at 1024 px; if the fill is striped (stripe_score > STRIPE_MAX) run it again at 768 px (measured on the
    castle: 49.6 -> 8.8, the stripes are gone) and keep the less striped one.  Costs one more LaMa call (~0.1 s) only
    when the check fires."""
    import inpaint as inp
    out, sm, sk = inp.lama_inpaint(img, mask, max_side=1024, ret_small=True)
    sc = stripe_score(sm, sk)
    st[key] = {"stripe": round(sc, 1)}
    if sc > STRIPE_MAX:
        o2, sm2, sk2 = inp.lama_inpaint(img, mask, max_side=768, ret_small=True)
        s2 = stripe_score(sm2, sk2)
        st[key]["stripe_768"] = round(s2, 1)
        if s2 < sc:
            out = o2
            st[key]["used"] = 768
    return out


def rim_adopt(D, z0, img, plate, union, grow, st, near=1.15, behind=1.3, dcol=0.10):
    """Thin parts just outside an object's mask (12/07 04:52): the masks miss leaf tips and twigs at a tree's outline,
    so D* gives them the background's depth -- far behind the tree -- and when the camera turns the tree moves away and
    they stay hanging in the sky as dark dots (castle, +5 deg; not in SHARP, not in the photo).  A cell outside every
    mask but inside the plate's hole is given back to the nearest object when all three hold:
      - the photo differs from the plate there (mean |photo - plate| > dcol): LaMa removed something, i.e. it is not
        plain background (where the photo shows sky next to the tree, LaMa's sky matches it),
      - SHARP put it about at the object's depth (z0 <= near x z0 of the nearest object cell),
      - D* put it clearly behind the object (D > behind x D of that object cell) -- otherwise nothing to fix;
    it then gets the object's target depth times SHARP's own small offset (z0 / z0_obj, clamped to [0.9, near]), and
    it must touch the object through other such cells (gaps up to 2 cells)."""
    n = D.shape[0]
    dev = D.device
    G = lambda m_: np.array(Image.fromarray(m_.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127  # noqa: E731
    ut, ug = G(union), G(grow)
    ph = np.asarray(Image.fromarray(img).resize((n, n), Image.BOX), np.float32) / 255
    pl = np.asarray(Image.fromarray(plate).resize((n, n), Image.BOX), np.float32) / 255
    diff = np.abs(ph - pl).mean(-1)
    _, (iy, ix) = ndimage.distance_transform_edt(~ut, return_indices=True)
    Dn, zn = D.cpu().numpy(), z0.cpu().numpy()
    Dp, zp = Dn[iy, ix], zn[iy, ix]
    cand = ug & ~ut & (diff > dcol) & (zn <= near * zp) & (Dn > behind * Dp)
    # touching: through other such cells, gaps of up to 2 cells allowed (a leaf on a thin stalk: the stalk's cells are
    # mostly sky and fail the colour test)
    lab, _ = ndimage.label(ndimage.binary_dilation(cand, iterations=2) | ut, structure=np.ones((3, 3)))
    touch = np.unique(lab[ut])
    cand &= np.isin(lab, touch[touch > 0])
    D2 = Dn.copy()
    D2[cand] = Dp[cand] * np.clip(zn[cand] / np.maximum(zp[cand], 1e-4), 0.9, near)
    st["rim_adopt"] = {"cells": int(cand.sum()), "of_ring_%": round(100 * float(cand.sum()) / max(1, int((ug & ~ut).sum())), 2)}
    return torch.from_numpy(D2).to(dev), torch.from_numpy(cand).to(dev)


def rim_pull(D, img, plate, union, st, band=6, far=1.3, dcol=0.10, win=15):
    """Soft depth edges inside an object's mask (12/07 05:15, bgP): tracing the castle's remaining +5 deg sky dots back to
    their cells (scratchpad/dot_trace.py) -- they sit on the tree's outline INSIDE its mask, where SHARP's depth is
    halfway between the tree and the sky and D* keeps it; D* pushes the sky far back, so these cells now float between
    the two and separate from both when turning.  Cells within 'band' cells of an object's outline whose photo differs
    from the plate (|photo - plate| > dcol: it is the object, not sky seen through a gap -- there LaMa's plate matches)
    and whose target depth is > far x the object's local depth (mean log D over the object's interior cells, eroded by
    2, in a win x win window) get that local depth."""
    n = D.shape[0]
    dev = D.device
    G = lambda m_: np.array(Image.fromarray(m_.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127  # noqa: E731
    ut = G(union)
    ph = np.asarray(Image.fromarray(img).resize((n, n), Image.BOX), np.float32) / 255
    pl = np.asarray(Image.fromarray(plate).resize((n, n), Image.BOX), np.float32) / 255
    diff = np.abs(ph - pl).mean(-1)
    core_ = ndimage.binary_erosion(ut, iterations=2).astype(np.float32)
    lD = np.log(np.maximum(D.cpu().numpy(), 1e-4))
    den = ndimage.uniform_filter(core_, win)
    loc = np.exp(ndimage.uniform_filter(lD * core_, win) / np.maximum(den, 1e-6))
    edge = ut & (ndimage.distance_transform_edt(ut) <= band)
    cand = edge & (diff > dcol) & (den > 0.05) & (np.exp(lD) > far * loc)
    D2 = np.exp(lD)
    D2[cand] = loc[cand]
    st["rim_pull"] = {"cells": int(cand.sum()), "of_edge_%": round(100 * float(cand.sum()) / max(1, int(edge.sum())), 2)}
    return torch.from_numpy(D2.astype(np.float32)).to(dev)


def slide_guard(r, g0, plate, union, grow, st, dcol=0.08, behind=1.3):
    """Photo-view guard's slide, per Gaussian (12/07 08:10, bgQ).  fix0p / fix0q put SHARP's own Gaussians back where
    the override pass shows the photo worse, slid along their rays to D*'s depth.  Tracing the castle's +5 deg sky dots
    (scratchpad/dot_src.py): all 25 dark Gaussians on them were such replacements, just outside the tree's mask, where
    SHARP has them at the tree's depth (z0 ~80) but D* has the sky's (x3-x15) -- the slide carried the tree's fringe
    colour into the sky.  A cell's own colours do not show it (the photo there is mostly sky: rim_adopt's colour test
    fails), the Gaussian's colour does: in the plate's ring (outside the masks, inside the LaMa hole), a Gaussian whose
    colour visibly differs from the plate's (mean |c - plate| > dcol in sRGB, the contrast of a visible dark dot) and whose slide would put it more than
    behind x the nearest object interior's own ratio D*/z0, slides by that object ratio instead (stays with the object)."""
    n = r.shape[0]
    dev = r.device
    G = lambda m_: np.array(Image.fromarray(m_.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127  # noqa: E731
    ut, ug = G(union), G(grow)
    core_ = ndimage.binary_erosion(ut, iterations=2)
    if not core_.any():
        core_ = ut
    _, (iy, ix) = ndimage.distance_transform_edt(~core_, return_indices=True)
    rn = r.cpu().numpy()
    ro = torch.from_numpy(rn[iy, ix]).to(dev, r.dtype).flatten().repeat(2)
    ring = torch.from_numpy(ug & ~ut).to(dev).flatten().repeat(2)
    pl = np.asarray(Image.fromarray(plate).resize((n, n), Image.BOX), np.float32) / 255
    c_ = g0.colors[0].float().clamp(0, 1)  # linear -> sRGB: compared as seen (the dots differ by 0.04-0.08 in linear)
    c_ = torch.where(c_ <= 0.0031308, 12.92 * c_, 1.055 * c_.clamp(min=1e-8) ** (1 / 2.4) - 0.055)
    dc = (c_ - torch.from_numpy(pl.reshape(-1, 3)).to(dev).repeat(2, 1)).abs().mean(-1)
    rr = r.flatten().repeat(2)
    bad = ring & (dc > dcol) & (rr > behind * ro)
    st["slide_guard"] = {"gaussians": int(bad.sum()), "of_ring_%": round(100 * float(bad.sum()) / max(1, int(ring.sum())), 2)}
    return torch.where(bad, ro, rr)


def bg_layer(model, img, f_px, union, D, z0, st, amax=12.0, go=None, info=None, plate=None, extra=None):
    """Cheap background behind objects (rule): LaMa removes the objects (one fill, ~1 s), SHARP builds the plate
    once; plate Gaussians are kept only in cells where the photo shows an object (its true outline, not grown: a
    plate Gaussian where the photo shows background sits at that background's depth and blends into it at 0 deg),
    within a band inside the outline as wide as turning can reveal there:
        band = n x (f / w) x sin(angle_max) x (1 - D_obj / D_behind) x 1.3 + 4 cells
    (D_obj = the object's depth just inside its outline, D_behind = the depth just outside, medians); scaled to the
    photo's background depth (median ratio over the visible background) and never nearer than 1.04 x the object's
    target depth there (they sit behind it)."""
    import inpaint as inp
    h, w = img.shape[:2]
    grow = ndimage.binary_dilation(union, iterations=max(2, int(0.01 * max(h, w))))
    if plate is None:
        t0 = sync()
        plate = inp.lama_inpaint(img, grow, max_side=1024)
        st["lama_s"] = round(sync() - t0, 3)
    gb = core.predict(model, plate, f_px, amp_dtype=AUX_AMP)
    hw = gb.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    zb = gb.mean_vectors[0, :hw, 2].view(n, n)
    G = lambda m_: torch.from_numpy(np.array(Image.fromarray(m_.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127).cuda()  # noqa: E731
    ug, ut = G(grow), G(union)
    if extra is not None:  # cells given back to an object by rim_adopt: they move with it, the plate goes behind them
        ut = ut | extra
    vis = ~ls._gdilate(ug, 3)
    k = float((z0[vis] / zb[vis]).median()) if int(vis.sum()) > 100 else 1.0
    rin = ut & ls._gdilate(~ut, 3)
    rout = ~ut & ls._gdilate(ut, 8) & ~ls._gdilate(ut, 3)
    gap = 0.0
    if int(rin.sum()) > 20 and int(rout.sum()) > 20:
        gap = max(0.0, 1.0 - float(D[rin].median()) / float(D[rout].median()))
    B = int(min(n // 4, n * (f_px / w) * np.sin(np.radians(amax)) * gap * 1.3 + 4))
    import depth_star as ds_
    Zbg = ds_.push_pull(D.log(), ~ug).exp()
    if info is not None:  # per-outline band (band_local)
        keep, p90 = band_local(ut, D, Zbg, f_px, w, n, info, amax, n // 4)
        st["band_local_p90"] = round(p90, 1)
    else:
        inner = ~ls._gdilate(~ut, B)
        keep = ut & ~inner
    # where: the background's own depth behind the object = the visible background's depth filled in under the
    # object (push-pull of log D* from the cells outside the grown outline), never nearer than 1.04 x the object, and
    # never in front of what the photo view already shows there (photo scene rendered at 0 deg, its depth max-pooled
    # over 5 cells: leaves let the sky through -- a plate Gaussian just behind a leaf would hide that sky)
    K = torch.tensor([[f_px * n / w, 0, n / 2], [0, f_px * n / h, n / 2], [0, 0, 1]], device=D.device, dtype=torch.float32)
    c0, a0, d0 = lf.render_full(go, K, torch.eye(4, device=D.device), n, n)
    zr = torch.where(a0 > 0.05, d0, torch.zeros_like(d0))
    zr = F.max_pool2d(zr[None, None], 5, 1, 2)[0, 0]
    znew = torch.maximum(torch.maximum(Zbg, 1.04 * D), 1.02 * zr)
    r = (znew / zb).flatten()
    idx = torch.nonzero(keep.flatten())[:, 0]
    sub = lf.subset(gb, idx)
    sub = ls._scaled(sub, r[idx])
    st["bg"] = {"k": round(k, 3), "cells": int(keep.sum()), "band": B, "gap": round(gap, 3)}
    if info is not None:  # 0-deg guard (bgL): a plate Gaussian must not change what the photo view shows -- cells where
        # adding the band makes the 0-deg render clearly worse (3x3 abs error +0.02, dilated 1) lose their plate Gaussians
        # repeated up to 4 times: a big plate splat from a neighbouring cell can cover a cell the first pass cleared
        ph = torch.from_numpy(np.asarray(Image.fromarray(img).resize((n, n), Image.BOX))).to(D.device).float().permute(2, 0, 1) / 255
        e0 = F.avg_pool2d((c0 - ph).abs().mean(0)[None, None], 3, 1, 1)[0, 0]
        cid, n0 = idx, idx.numel()
        for _it in range(4):
            c1, _, _ = lf.render_full(lf.concat(go, sub), K, torch.eye(4, device=D.device), n, n)
            e1 = F.avg_pool2d((c1 - ph).abs().mean(0)[None, None], 3, 1, 1)[0, 0]
            badc = e1 > e0 + 0.02
            if int(badc.sum()) == 0:
                break
            # a splat covers the cells within ~3 sigma of its centre: drop every plate Gaussian whose footprint reaches
            # a worsened cell (distance from its own cell to the nearest worsened cell <= its 3-sigma screen radius + 1)
            dist = torch.from_numpy(ndimage.distance_transform_edt(~badc.cpu().numpy())).to(D.device).flatten()[cid]
            rad = 3 * sub.singular_values[0].max(-1).values * (f_px * n / min(w, h)) / sub.mean_vectors[0, :, 2].clamp(min=1e-4)
            bad = dist <= rad + 1
            if not bool(bad.any()):
                break
            keep_i = torch.nonzero(~bad)[:, 0]
            sub, cid = lf.subset(sub, keep_i), cid[keep_i]
        st["bg"]["guard_drop_%"] = round(100 * (1 - cid.numel() / max(n0, 1)), 2)
        st["bg"]["guard_left_cells"] = int(badc.sum())
    return plate, sub


def dent_fill(D: torch.Tensor, img: np.ndarray, solids: dict, st: dict) -> torch.Tensor:
    """v2 (default E41_DENT_V=2): see dent_fill_v1 for the reason.  v1 only lifted the cells below the envelope, but a
    mirrored street leaves a ROUGH relief (up and down, s1_clay belly), not one dent.  v2: inside a named solid,
    cells that are brighter than the object's median AND rough in depth (local std of log disparity over 5x5 cells
    above ROUGH x the object's median roughness) take the object's smooth envelope there: grey closing (window
    DENT_K x width) then a masked Gaussian (sigma = window / 4).  The bright but smooth parts (a white face, a muzzle)
    are not rough and keep their relief."""
    if os.environ.get("E41_DENT_V", "2") == "1":
        return dent_fill_v1(D, img, solids, st)
    n = D.shape[0]
    q = (1.0 / D.clamp(min=1e-4)).cpu().numpy().astype(np.float64)
    lq = np.log(q)
    luma = np.asarray(Image.fromarray(img).convert("L").resize((n, n), Image.BILINEAR), np.float32) / 255.0
    m1 = ndimage.uniform_filter(lq, 5)
    rough = np.sqrt(np.maximum(ndimage.uniform_filter(lq * lq, 5) - m1 * m1, 0))
    ROUGH = float(os.environ.get("E41_ROUGH", "1.5"))
    qn = q.copy()
    for name, m in solids.items():
        if name.rstrip("0123456789") in ("tree", "building", "plant", "house", "tower", "castle"):
            continue  # porous / built: sky through leaves is a real hole, a roof's edge a real step
        mi = ndimage.binary_erosion(m, iterations=2)
        if mi.sum() < 200:
            continue
        cols = np.nonzero(mi.any(0))[0]
        k = max(9, int(DENT_K * (cols.max() - cols.min() + 1)) | 1)
        qd = ndimage.maximum_filter(np.where(mi, q, 0.0), size=k)
        qc = ndimage.minimum_filter(np.where(mi, qd, np.inf), size=k)
        qc = np.where(mi, qc, q)
        sig = k / 4.0
        qs = ndimage.gaussian_filter(qc * mi, sig) / np.maximum(ndimage.gaussian_filter(mi.astype(float), sig), 1e-6)
        med = float(np.median(luma[mi]))
        rmed = float(np.median(rough[mi]))
        gate = mi & (luma > med + DENT_BRIGHT) & (rough > ROUGH * rmed)
        gate = ndimage.binary_closing(ndimage.binary_opening(gate, iterations=1), iterations=2) & mi
        if gate.sum() == 0:
            continue
        wgt = np.clip(ndimage.gaussian_filter(gate.astype(np.float32), 2.0) * 1.5, 0, 1) * mi
        qn = qn * (1 - wgt) + np.maximum(qs, 1e-6) * wgt
        st.setdefault("dent", {})[name] = {"cells": int(gate.sum()), "pct_of_obj": round(100 * gate.sum() / mi.sum(), 1),
                                           "k": k, "change_med_%": round(100 * float(np.median(np.abs(qs / q - 1)[gate])), 1)}
    return torch.from_numpy(1.0 / np.maximum(qn, 1e-6)).to(D.device, D.dtype)


def dent_fill_v1(D: torch.Tensor, img: np.ndarray, solids: dict, st: dict) -> torch.Tensor:
    """Highlight / reflection dents on solid objects (rule, same constants for every photo).

    Physical reason: a gloss highlight or a mirrored scene is a property of the surface's colour, not of its shape,
    but a single-image depth model reads the mirrored street on a glossy statue (or a white streak on drawn hair) as
    something far away and digs a dent there (7C203576 belly, NIKKE hair; s1_clay).  Inside a named solid object
    (2 cells away from its outline), a cell that is BRIGHTER than the object's typical colour AND farther than the
    object's own envelope (grey closing of the disparity, window DENT_K x object width) is lifted to the envelope.
    Dark concave parts (the gap between an arm and the body) are not bright and keep their depth; bumps (nose,
    muzzle) are never lowered.  Depth only moves along each cell's ray: the photo view is unchanged."""
    n = D.shape[0]
    q = (1.0 / D.clamp(min=1e-4)).cpu().numpy()
    luma = np.asarray(Image.fromarray(img).convert("L").resize((n, n), Image.BILINEAR), np.float32) / 255.0
    qn = q.copy()
    tot = 0
    for name, m in solids.items():
        mi = ndimage.binary_erosion(m, iterations=2)
        if mi.sum() < 200:
            continue
        cols = np.nonzero(mi.any(0))[0]
        k = max(9, int(DENT_K * (cols.max() - cols.min() + 1)) | 1)
        qd = ndimage.maximum_filter(np.where(mi, q, 0.0), size=k)
        qc = ndimage.minimum_filter(np.where(mi, qd, np.inf), size=k)
        qc = np.where(mi, qc, q)
        med = float(np.median(luma[mi]))
        dent = mi & (qc > q * (1 + DENT_TAU)) & (luma > med + DENT_BRIGHT)
        dent = ndimage.binary_opening(dent, iterations=1)
        if dent.sum() == 0:
            continue
        wgt = ndimage.gaussian_filter(dent.astype(np.float32), 2.0) * mi
        wgt = np.clip(wgt * 1.5, 0, 1)
        qn = qn + wgt * (qc - q).clip(min=0)
        tot += int(dent.sum())
        st.setdefault("dent", {})[name] = {"cells": int(dent.sum()), "pct_of_obj": round(100 * dent.sum() / mi.sum(), 1),
                                           "k": k, "lift_med_%": round(100 * float(np.median((qc / q)[dent] - 1)), 1)}
    return torch.from_numpy(1.0 / np.maximum(qn, 1e-6)).to(D.device, D.dtype)


def fix0q(go, g0, img, f_px, st, D, thr=0.04, lb=None, guard=None):
    """Two-stage photo-view guard (*_fix0q, 12/07 04:50).  fix0p compares the override pass with the posthoc scene
    (SHARP's Gaussians slid to D*), which is itself clearly worse than SHARP at 0 deg in places (posthoc 0 deg
    -3.8 dB: neighbours slid by different ratios cover each other) -> the umbrella's rim and ribs stay blurred.
    Stage 1: cells worse than SHARP (+thr) take the slid SHARP Gaussians (depth kept).  Stage 2: cells STILL worse
    than SHARP (+thr) take SHARP's own Gaussians (photo kept, D* given back there).  Records how much of the depth
    change sum |log D*/z0| survives."""
    h, w = img.shape[:2]
    hw = go.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    dev = go.mean_vectors.device
    z0_ = g0.mean_vectors[0, :hw, 2].view(n, n)
    r_ = (D / z0_).clamp(0.02, 50)
    gp = ls._scaled(g0, slide_guard(r_, g0, *guard, st) if guard is not None else r_.flatten().repeat(2))
    K = torch.tensor([[f_px * n / w, 0, n / 2], [0, f_px * n / h, n / 2], [0, 0, 1]], device=dev, dtype=torch.float32)
    E = torch.eye(4, device=dev)
    ph = torch.from_numpy(np.asarray(Image.fromarray(img).resize((n, n), Image.BOX))).to(dev).float().permute(2, 0, 1) / 255
    err = lambda g_: F.avg_pool2d((lf.render_full(g_, K, E, n, n)[0] - ph).abs().mean(0)[None, None], 3, 1, 1)[0, 0]  # noqa: E731
    e0 = err(g0)
    sw = lambda g_, a_, m_: type(g_)(*[torch.where(m_.flatten().repeat(2).view(1, -1, *([1] * (x.dim() - 2))), y, x)  # noqa: E731
                                       for x, y in zip(g_, a_)])
    # letterbox bars are no surface (D* keeps them out of the way; SHARP put them nearer than the people): never
    # handed back to SHARP, and not counted in the depth bookkeeping
    lbg = torch.zeros((n, n), dtype=torch.bool, device=dev) if lb is None or not lb.any() else \
        torch.from_numpy(np.array(Image.fromarray(lb.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127).to(dev)
    b1 = ls._gdilate(err(go) > e0 + thr, 1) & ~lbg
    g1 = sw(go, gp, b1)
    b2 = ls._gdilate(err(g1) > e0 + thr, 1) & ~lbg
    g2 = sw(g1, g0, b2)
    zf = g2.mean_vectors[0, :hw, 2].view(n, n)
    D, z0_, zf = D[~lbg], z0_[~lbg], zf[~lbg]
    tot = float((D / z0_).log().abs().sum())
    st["fix0q"] = {"stage1_%": round(100 * float(b1.float().mean()), 2), "stage2_%": round(100 * float(b2.float().mean()), 2),
                   "depth_change_kept_%": round(100 * float((zf / z0_).log().abs().clamp(max=(D / z0_).log().abs()).sum()) / max(tot, 1e-9), 1)}
    return g2


def fix0(go, g0, img, f_px, st, thr=0.04, D=None, guard=None):
    """Photo-view guard (rule): where the depth-overridden scene shows the photo clearly worse than SHARP did
    (3x3-smoothed abs error at 0 deg, more than SHARP's by thr), use SHARP's own Gaussians for those cells (both
    layers, grid order kept, dilated 1 cell).  Two renders at the grid size, ~20 ms."""
    h, w = img.shape[:2]
    hw = go.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    dev = go.mean_vectors.device
    if D is not None:  # *_fix0p: the replacement keeps D*'s depth (SHARP's own Gaussians slid along their rays)
        z0_ = g0.mean_vectors[0, :hw, 2].view(n, n)
        r_ = (D / z0_).clamp(0.02, 50)
        g0 = ls._scaled(g0, slide_guard(r_, g0, *guard, st) if guard is not None else r_.flatten().repeat(2))
    K = torch.tensor([[f_px * n / w, 0, n / 2], [0, f_px * n / h, n / 2], [0, 0, 1]], device=dev, dtype=torch.float32)
    E = torch.eye(4, device=dev)
    ph = torch.from_numpy(np.asarray(Image.fromarray(img).resize((n, n), Image.BOX))).to(dev).float().permute(2, 0, 1) / 255
    c1, _, _ = lf.render_full(go, K, E, n, n)
    c0, _, _ = lf.render_full(g0, K, E, n, n)
    e1 = F.avg_pool2d((c1 - ph).abs().mean(0)[None, None], 3, 1, 1)[0, 0]
    e0 = F.avg_pool2d((c0 - ph).abs().mean(0)[None, None], 3, 1, 1)[0, 0]
    bad = ls._gdilate(e1 > e0 + thr, 1)
    sel = bad.flatten().repeat(2)
    st["fix0_cells_%"] = round(100 * float(bad.float().mean()), 2)
    return type(go)(*[torch.where(sel.view(1, -1, *([1] * (a.dim() - 2))), b, a) for a, b in zip(go, g0)])


def out_layer(model, img, f_px, g, info, st, cap=0.3, ggrid=None, lama_chk=False, local_k=False, clamp_z=False):
    """Frame-edge fill (rule, every photo): turning the camera shows what lies beyond the photo's edges, which no
    method has (SHARP leaves black there).  Measure how far that reaches on each side by rendering the scene at the
    two extreme angles (rows / columns of holes touching that border, 95th percentile, x1.3 + 2%), pad the photo by
    that much, fill the pad with LaMa (one pass, ~0.3 s), run SHARP once on the padded canvas with the photo's own
    principal point, and keep only the Gaussians whose pixel lies outside the photo.  Depth: the canvas pass scaled
    to the scene by the median ratio over a ring just inside the frame (both passes see the same pixels there)."""
    import inpaint as inp
    h, w = img.shape[:2]
    W4, H4 = max(64, info["W"] // 4), max(64, info["H"] // 4)
    K4 = core.intrinsics(f_px * W4 / w, W4 / 2.0, H4 / 2.0)
    need = {"l": 0.0, "r": 0.0, "t": 0.0, "b": 0.0}
    tm = sync()
    for d in (-info["angle_max"], info["angle_max"]):
        _, al, _ = lf.render_full(g, K4, FC.orbit_extrinsic(info["P"], d), W4, H4)
        hole = (al < 0.5).cpu().numpy()
        def run(m):  # consecutive holes from index 0 along axis 1, per row
            return np.where(m.all(1), m.shape[1], np.argmin(m, axis=1))
        for side, m, L in (("l", hole, W4), ("r", hole[:, ::-1], W4), ("t", hole.T, H4), ("b", hole.T[:, ::-1], H4)):
            need[side] = max(need[side], float(np.percentile(run(m), 95)) / L)
    pad = {k_: min(cap, 1.3 * v_ + 0.02) if v_ > 0.003 else 0.0 for k_, v_ in need.items()}
    pl, pr, pt, pb = (int(round(pad["l"] * w)), int(round(pad["r"] * w)), int(round(pad["t"] * h)), int(round(pad["b"] * h)))
    st["out"] = {"pad_%": {k_: round(100 * v_, 1) for k_, v_ in pad.items()}, "measure_s": round(sync() - tm, 3)}
    out_layer.last_pos = None
    if pl + pr + pt + pb == 0:
        return lf.subset(g, torch.zeros(0, dtype=torch.long, device=g.mean_vectors.device))
    Hc, Wc = h + pt + pb, w + pl + pr
    canvas = np.pad(img, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
    m = np.ones((Hc, Wc), bool)
    m[pt:pt + h, pl:pl + w] = False
    t0 = sync()
    ga = getattr(out_layer, "gen", None)
    if ga is not None:  # E42: the generated outpaint E where it reaches, LaMa beyond it
        _, Es, ox, oy = ga
        yy, xx = np.mgrid[0:Hc, 0:Wc]
        ey, ex = yy - pt + oy, xx - pl + ox
        cov = m & (ey >= 0) & (ey < Es.shape[0]) & (ex >= 0) & (ex < Es.shape[1])
        canvas[cov] = Es[ey[cov], ex[cov]]
        if os.environ.get("E41_GEN_TONE", "1") == "1":  # per side: the outpainted band's tone set to the photo's border
            bw, bh = max(4, round(0.03 * w)), max(4, round(0.03 * h))
            for side, n_ in (("l", pl), ("r", pr), ("t", pt), ("b", pb)):
                if n_ == 0:
                    continue
                reg, bs, br = (np.zeros((Hc, Wc), bool) for _ in range(3))
                if side == "l":
                    reg[:, :pl] = True; bs[pt:pt + h, max(0, pl - bw):pl] = True; br[pt:pt + h, pl:pl + bw] = True
                elif side == "r":
                    reg[:, pl + w:] = True; bs[pt:pt + h, pl + w:pl + w + bw] = True; br[pt:pt + h, pl + w - bw:pl + w] = True
                elif side == "t":
                    reg[:pt, :] = True; bs[max(0, pt - bh):pt, pl:pl + w] = True; br[pt:pt + bh, pl:pl + w] = True
                else:
                    reg[pt + h:, :] = True; bs[pt + h:pt + h + bh, pl:pl + w] = True; br[pt + h - bh:pt + h, pl:pl + w] = True
                reg, bs = reg & cov, bs & cov
                canvas = tone_match(canvas, reg, bs, canvas, br)
        rest = m & ~cov
        st["out"]["gen_cover_%"] = round(100 * float(cov.sum()) / max(1, int(m.sum())), 1)
        if rest.any():
            canvas = inp.lama_inpaint(canvas, rest, max_side=1024)
    else:
        canvas = lama_checked(canvas, m, st["out"], "lama") if lama_chk else inp.lama_inpaint(canvas, m, max_side=1024)
    st["out"]["lama_s"] = round(sync() - t0, 3)
    t0 = sync()
    gc = core.predict(model, canvas, f_px, w / 2 + pl, h / 2 + pt, amp_dtype=OUT_AMP)
    st["out"]["sharp_s"] = round(sync() - t0, 3)
    hw = gc.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    ys = (torch.arange(n, device=gc.mean_vectors.device) + 0.5) * Hc / n - pt  # cell centres in photo pixels
    xs = (torch.arange(n, device=gc.mean_vectors.device) + 0.5) * Wc / n - pl
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    inside = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    ring = inside & ((X < 0.03 * w) | (X >= 0.97 * w) | (Y < 0.03 * h) | (Y >= 0.97 * h))
    lbm = torch.from_numpy(np.ascontiguousarray(info["letterbox"])).to(X.device)  # black bars are not scene
    ring = ring & ~lbm[Y.long().clamp(0, h - 1), X.long().clamp(0, w - 1)]
    gg = g if ggrid is None else ggrid  # a plain SHARP grid scene (2 layers of n0 x n0) for the ring depths
    hw0 = gg.mean_vectors.shape[1] // 2
    n0 = int(round(hw0 ** 0.5))
    z_main = gg.mean_vectors[0, :hw0, 2].view(n0, n0)
    yi = (Y[ring] / h * n0).long().clamp(0, n0 - 1)
    xi = (X[ring] / w * n0).long().clamp(0, n0 - 1)
    zc = gc.mean_vectors[0, :hw, 2].view(n, n)
    k = float((z_main[yi, xi] / zc[ring]).median()) if int(ring.sum()) > 20 else 1.0
    st["out"]["k_raw"] = round(k, 3)
    k = min(2.0, max(0.5, k))  # the canvas pass sees the same pixels: a ratio far from 1 is a measuring error
    idx = torch.nonzero((~inside).flatten().repeat(2))[:, 0]
    if local_k and int(ring.sum()) > 20:
        # per-position scale (12/07 05:18): the main scene carries D* (sky pushed far back, trees and buildings kept), the
        # canvas pass is plain SHARP, so one median ratio cannot match both -- on the castle the out-of-frame trees came
        # in front of the castle at -5 deg (bgN: k 1.27).  Ratio per ring cell, median over 9 x 9 ring neighbours (depth
        # edges disagree between the passes), filled outwards by push-pull: what lies beyond the frame continues the
        # depth relation of what touches it inside.
        import depth_star as ds_
        lr = torch.full((n, n), float("nan"), device=zc.device)
        lr[ring] = (z_main[yi, xi] / zc[ring].clamp(min=1e-4)).clamp(min=1e-4).log()
        U = F.unfold(lr[None, None], 9, padding=4)[0]
        med = torch.nanmedian(U, dim=0).values.view(n, n)
        med = torch.where(ring, med, torch.zeros_like(med))
        kmap = ds_.push_pull(med, ring).exp().clamp(0.2, 20.0)
        kv = kmap.flatten().repeat(2)[idx]
        st["out"]["k_local_q"] = [round(float(kmap[~inside].quantile(q)), 3) for q in (0.05, 0.5, 0.95)] if int((~inside).sum()) else []
        sub = ls._scaled(lf.subset(gc, idx), kv)
    else:
        sub = ls._scaled(lf.subset(gc, idx), torch.full((len(idx),), k, device=idx.device))
    if clamp_z and int(ring.sum()) > 20:
        # depth sanity, lower bound only (12/07 07:25): beyond the frame lies the continuation of what touches the frame inside, so an
        # out-of-frame Gaussian may not be nearer than the nearest main-scene depth along the adjacent stretch of
        # border (15 x 15 ring cells, filled outwards by push-pull).  On the castle (bgN) some
        # canvas Gaussians came out at depth ~20-30 while the nearest tree inside is ~60: at -5 deg they swept across
        # the castle as a dark veil.
        # per layer: SHARP's second layer sits at its own depths (median ~0.5 x the first on the castle), so each out
        # Gaussian is held to the range of the same layer of the main scene
        import depth_star as ds_
        cell, lay = idx % (n * n), idx // (n * n)
        zs = sub.mean_vectors[0, :, 2]
        zt = zs.clone()
        for L in (0, 1):
            zmL = gg.mean_vectors[0, L * hw0:(L + 1) * hw0, 2].view(n0, n0)
            zr_ = torch.zeros(n, n, device=zc.device)
            zr_[ring] = zmL[yi, xi]
            big = torch.where(ring, zr_, torch.full_like(zr_, 1e9))
            lo = -F.max_pool2d(-big[None, None], 15, 1, 7)[0, 0]
            hi = F.max_pool2d(torch.where(ring, zr_, torch.zeros_like(zr_))[None, None], 15, 1, 7)[0, 0]
            okr = ring & (lo < 1e8)
            lo = ds_.push_pull(lo.clamp(max=1e8).log(), okr).exp()
            hi = ds_.push_pull(hi.clamp(min=1e-4).log(), okr).exp()
            mL = lay == L
            zt[mL] = torch.maximum(zs[mL], 0.95 * lo.flatten()[cell[mL]])  # never nearer (an upper bound clamped 81% of the castle's out Gaussians and opened holes)
        st["out"]["clamped_%"] = round(100 * float((zt != zs).float().mean()), 2)
        sub = ls._scaled(sub, zt / zs.clamp(min=1e-6))
    st["out"].update({"k": round(k, 3), "gaussians": int(len(idx))})
    out_layer.last_pos = torch.stack([X.flatten().repeat(2)[idx], Y.flatten().repeat(2)[idx]], 1)  # E42: photo-pixel position
    return sub


def clay(depth: torch.Tensor, alpha: torch.Tensor, K: torch.Tensor) -> np.ndarray:
    """Grey clay shading from a rendered depth map (camera space normals, one light from upper left)."""
    H, W = depth.shape
    # light smoothing (sigma ~1.2 px) so the shading shows the surface, not each Gaussian's jitter
    kk = torch.tensor([0.12, 0.23, 0.30, 0.23, 0.12], device=depth.device)
    a_ = (alpha > 0.5).float()
    num = F.conv2d(F.conv2d((depth * a_)[None, None], kk.view(1, 1, 1, 5), padding=(0, 2)), kk.view(1, 1, 5, 1), padding=(2, 0))
    den = F.conv2d(F.conv2d(a_[None, None], kk.view(1, 1, 1, 5), padding=(0, 2)), kk.view(1, 1, 5, 1), padding=(2, 0))
    depth = torch.where(a_ > 0, num[0, 0] / den[0, 0].clamp(min=1e-4), depth)
    ys, xs = torch.meshgrid(torch.arange(H, device=depth.device), torch.arange(W, device=depth.device), indexing="ij")
    z = depth.clamp(min=1e-4)
    X = (xs + 0.5 - K[0, 2]) / K[0, 0] * z
    Y = (ys + 0.5 - K[1, 2]) / K[1, 1] * z
    P = torch.stack([X, Y, z], -1)
    dx = torch.zeros_like(P); dy = torch.zeros_like(P)
    dx[:, 1:-1] = (P[:, 2:] - P[:, :-2]) * 0.5
    dy[1:-1] = (P[2:] - P[:-2]) * 0.5
    nrm = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    L = F.normalize(torch.tensor([-0.45, -0.55, -0.70], device=depth.device), dim=0)
    sh = (nrm * L).sum(-1).abs()
    v = (0.18 + 0.82 * sh) * (alpha > 0.5)
    return (v.clamp(0, 1) * 235).byte().cpu().numpy()


def render_set(g, info, degs_page, W2, H2, K2, outdir: Path, tag: str):
    """N page angles (color + clay) at W2 x H2, and the 9 metric angles at the cached frame size."""
    outdir.mkdir(parents=True, exist_ok=True)
    lb2 = np.asarray(Image.fromarray(info["letterbox"].astype(np.uint8) * 255).resize((W2, H2), Image.NEAREST)) > 127
    for i, d in enumerate(degs_page):
        E = FC.orbit_extrinsic(info["P"], d)
        col, al, dep = lf.render_full(g, K2, E, W2, H2)
        rgb = rf.to_u8(col)
        cl = clay(dep, al, K2)
        if lb2.any():
            rgb[lb2] = 0
            cl[lb2] = 0
        Image.fromarray(rgb).save(outdir / f"{tag}_c{i:02d}.jpg", quality=84)
        Image.fromarray(cl).save(outdir / f"{tag}_k{i:02d}.jpg", quality=80)
    frames, alphas, _ = FC.render_orbit_frames(g, info)
    return FC.evaluate_frames(frames, info, alphas=alphas)


def crop_letterbox(img, lb):
    rows = np.nonzero(~lb.all(1))[0]
    cols = np.nonzero(~lb.all(0))[0]
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def regrid(r: torch.Tensor, h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
    """A map on the n x n grid stretched over the full photo -> the n x n grid stretched over a crop of it."""
    n = r.shape[0]
    full = F.interpolate(r[None, None], size=(h, w), mode="nearest")[0, 0][y0:y1, x0:x1]
    return F.interpolate(full[None, None], size=(n, n), mode="nearest")[0, 0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--n", type=int, default=25, help="page angles from -max to +max")
    ap.add_argument("--long", type=int, default=640)
    ap.add_argument("--variants", nargs="+",
                    default=["sharp", "posthoc", "align", "override", "override_dent", "override_bg",
                             "override_dent_bg", "sharp_lb", "override_lb"])
    ap.add_argument("--split_ply", default=str(OUT / "split_ply"))
    a = ap.parse_args()
    stems = FC.resolve_stems(a.photos)
    model = core.load_model()
    if os.environ.get("E41_AMP"):  # 12/07: every SHARP pass under autocast (fp16 / bf16); fp32 is the default
        _amp, _pred = core.set_precision(os.environ["E41_AMP"]), core.predict
        core.predict = lambda *a_, **k_: _pred(*a_, **{**k_, "amp_dtype": k_.get("amp_dtype") or _amp})
    ovr = MonoOverride(model)
    mcache = MonoCache(model) if os.environ.get("E41_MONOCACHE", "1") == "1" else None
    store = core.capture_monodepth(model)
    # warm up outside every timing (first LaMa call at full size ~1.5 s, first SHARP pass, renderer)
    import inpaint as inp
    _d = np.full((768, 1024, 3), 128, np.uint8)
    _m = np.zeros((768, 1024), bool)
    _m[:, :96] = True
    inp.lama_inpaint(_d, _m, max_side=1024)
    for _ in range(2):
        core.predict(model, _d, 900.0)
    sync()
    main._lama_warm = True
    for stem in stems:
        info = FC.load_photo_and_camera(stem)
        slug, img, w, h, f_px = info["slug"], info["img"], info["w"], info["h"], info["f_px"]
        amax = info["angle_max"]
        degs_page = list(np.linspace(-amax, amax, a.n))
        sc = a.long / max(w, h)
        W2, H2 = round(w * sc), round(h * sc)
        K2 = core.intrinsics(f_px * sc, W2 / 2, H2 / 2)
        od = OUT / slug
        dump = DUMP / f"dump_{stem}_depth.npz"  # full stem (12/07); the first 6 photos were dumped as stem[:8]
        if not dump.exists():
            dump = DUMP / f"dump_{stem[:8]}_depth.npz"
        res = {"stem": stem, "slug": slug, "angle_max": amax, "page_degs": [round(float(x), 2) for x in degs_page],
               "variants": {}}
        Dstar = None
        if dump.exists():
            dz = np.load(dump)
            Dstar = torch.from_numpy(dz["dstar"]).cuda().float()
        lb = info["letterbox"]
        has_lb = bool(lb.any()) and lb.mean() > 0.01
        gas_ = gen_assets(stem, w, h) if GEN else None
        out_layer.gen = gas_ if ("canvas" in GEN and gas_ is not None) else None
        # pass 1: SHARP as is (also the z0 that D* was built from)
        ovr.ratio = None
        if mcache is not None:
            mcache.arm()
        t0 = sync()
        g0 = core.predict(model, img, f_px)
        t_sharp = sync() - t0
        hw = g0.mean_vectors.shape[1] // 2
        n = int(round(hw ** 0.5))
        z0 = g0.mean_vectors[0, :hw, 2].view(n, n)
        solids = load_solid_masks(stem, w, h, n)
        union = load_all_masks(stem, w, h)
        Dr_, drop_, ur_ = None, [], None
        if Dstar is not None and any(x.startswith(("override_bgR", "override_bgS", "override_bgT", "override_bgU")) for x in a.variants):  # bgR: D* rebuilt with the behind rule
            import e41_dstar as edst  # (outside the timing, like the dump; ~0.9 s, LOG E41 Q10)
            Dr_, tr_ = edst.dstar_fast(stem, img, w, h, f_px, z0, behind_drop=True)
            drop_ = tr_["st"].get("behind_dropped", [])
            ur_ = load_all_masks(stem, w, h, exclude=drop_)
        if union is not None and not getattr(main, "_lama_warm", False):  # load LaMa once, outside the timing
            import inpaint as inp
            inp.lama_inpaint(img, union, max_side=256)
            main._lama_warm = True
        for v in a.variants:
            st = {}
            flags_ = None
            if v.endswith("_lb") and not has_lb:
                continue
            if v not in ("sharp", "sharp_lb") and Dstar is None:
                continue
            try:
                t0 = sync()
                ggrid = None
                vb = v[:-4] if v.endswith("_out") else v  # *_out: the base variant + frame-edge layer
                fixQ = vb.endswith("_fix0q")  # two-stage guard (fix0q)
                fix = vb.endswith("_fix0") or vb.endswith("_fix0p") or fixQ  # photo-view guard on the override pass
                fixD = vb.endswith("_fix0p")  # ... whose replacement keeps D*'s depth
                vb = vb[:-6] if (fixD or fixQ) else (vb[:-5] if fix else vb)
                if vb == "sharp":
                    g, passes = g0, 1
                    dt = t_sharp
                elif vb == "posthoc":
                    r = (Dstar / z0).clamp(0.02, 50)
                    g = ls._scaled(g0, r.flatten().repeat(2))
                    passes, dt = 1, t_sharp + (sync() - t0)
                elif vb == "align":
                    g = core.predict(model, img, f_px, depth=Dstar)
                    passes, dt = 2, t_sharp + (sync() - t0)
                elif vb in ("override", "override_dent"):
                    D = Dstar
                    if vb == "override_dent":
                        D = dent_fill(Dstar, img, solids, st)
                    ovr.ratio = grid_up((D / z0).clamp(0.02, 50))
                    g = core.predict(model, img, f_px)
                    ovr.ratio = None
                    passes, dt = 2, t_sharp + (sync() - t0)
                    zf = g.mean_vectors[0, :hw, 2].view(n, n)
                    st["final_vs_target_abs_log_med_%"] = round(100 * float((zf / D).log().abs().median()), 2)
                    if fix:
                        g = fix0q(g, g0, img, f_px, st, D, lb=info["letterbox"]) if fixQ else fix0(g, g0, img, f_px, st, D=D if fixD else None)
                        dt = t_sharp + (sync() - t0)
                elif vb in ("override_bg", "override_dent_bg", "override_bgL", "override_bgM", "override_bgN", "override_bgP", "override_bgQ", "override_bgR", "override_bgS", "override_bgT", "override_bgU"):
                    solids_, union_, Dstar_ = solids, union, Dstar
                    if vb in ("override_bgR", "override_bgS", "override_bgT", "override_bgU"):  # bgQ + named objects clearly behind their surroundings are background
                        st["behind_dropped"] = drop_
                        solids_ = {k_: m_ for k_, m_ in solids.items() if k_ not in drop_}
                        union_, Dstar_ = ur_, Dr_
                    if union_ is None:
                        continue
                    D = dent_fill(Dstar_, img, solids_, st) if vb == "override_dent_bg" else Dstar_
                    plate_, extra_ = None, None
                    if vb in ("override_bgM", "override_bgN", "override_bgP", "override_bgQ", "override_bgR", "override_bgS", "override_bgT", "override_bgU"):  # bgL + LaMa stripe check + rim_adopt (the plate is made first)
                        grow_ = ndimage.binary_dilation(union_, iterations=max(2, int(0.01 * max(h, w))))
                        tl = sync()
                        plate_ = lama_checked(img, grow_, st, "plate") if not ("plate" in GEN and gas_ is not None) \
                            else np.where(grow_[..., None], gen_plate(gas_[0], img, grow_, h, w), img)  # E42: generated clean plate
                        st["lama_s"] = round(sync() - tl, 3)
                        tl = sync()
                        D, extra_ = rim_adopt(D, z0, img, plate_, union_, grow_, st)
                        st.setdefault("prof", {})["rim"] = round(sync() - tl, 3)
                        if vb == "override_bgP":  # + soft depth edges inside the masks
                            D = rim_pull(D, img, plate_, union_, st)
                    ovr.ratio = ratio_smooth(D, z0, solids_) if vb in ("override_bgN", "override_bgP", "override_bgQ", "override_bgR", "override_bgS", "override_bgT", "override_bgU") else grid_up((D / z0).clamp(0.02, 50))
                    tl = sync()
                    go = core.predict(model, img, f_px)
                    ovr.ratio = None
                    st.setdefault("prof", {})["pass2"] = round(sync() - tl, 3)
                    tl = sync()
                    if vb in ("override_bgS", "override_bgT", "override_bgU"):  # bgR + object interiors keep SHARP's own Gaussians (slid by the smoothed ratio)
                        go = inner_slide(go, g0, D, z0, solids_, st, **({"img": img, "f_px": f_px} if vb in ("override_bgT", "override_bgU") else {}),
                                         **({"grain": float(os.environ.get("E41_GRAIN", "1.3"))} if vb == "override_bgU" else {}))
                    gd_ = (plate_, union_, grow_) if vb in ("override_bgQ", "override_bgR", "override_bgS", "override_bgT", "override_bgU") else None  # bgQ: per-Gaussian slide guard
                    st["prof"]["inner"] = round(sync() - tl, 3)
                    tl = sync()
                    if fix:
                        go = fix0q(go, g0, img, f_px, st, D, lb=info["letterbox"], guard=gd_) if fixQ else fix0(go, g0, img, f_px, st, D=D if fixD else None, guard=gd_ if fixD else None)
                    st["prof"]["fix"] = round(sync() - tl, 3)
                    tl = sync()
                    _, sub = bg_layer(model, img, f_px, union_, D, z0, st, amax, go, info if vb in ("override_bgL", "override_bgM", "override_bgN", "override_bgP", "override_bgQ", "override_bgR", "override_bgS", "override_bgT", "override_bgU") else None,
                                      plate=plate_, extra=extra_)
                    g = lf.concat(go, sub)
                    flags_ = ls._grid(union_, n).flatten().repeat(2).float()  # E42: 1 = object Gaussian (input grid)
                    st["prof"]["bg"] = round(sync() - tl, 3)
                    ggrid = go
                    passes, dt = 3, t_sharp + (sync() - t0)
                elif vb in ("sharp_lb", "override_lb"):
                    y0, y1, x0, x1 = crop_letterbox(img, lb)
                    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
                    st["crop"] = [y0, y1, x0, x1]
                    cx, cy = w / 2 - x0, h / 2 - y0
                    gc = core.predict(model, crop, f_px, cx, cy)
                    passes = 1
                    if vb == "override_lb":
                        zc = gc.mean_vectors[0, :hw, 2].view(n, n)
                        Dc = regrid(Dstar, h, w, y0, y1, x0, x1)
                        ovr.ratio = grid_up((Dc / zc).clamp(0.02, 50))
                        gc = core.predict(model, crop, f_px, cx, cy)
                        ovr.ratio = None
                        passes = 2
                    g = gc
                    dt = sync() - t0
                else:
                    continue
                if v.endswith("_out"):
                    t1 = sync()
                    g = lf.concat(g, out_layer(model, img, f_px, g, info, st, ggrid=ggrid, lama_chk=v.startswith(("override_bgM", "override_bgN", "override_bgP", "override_bgQ", "override_bgR", "override_bgS", "override_bgT", "override_bgU")),
                                                clamp_z=False))  # clamp_z / local_k: tried on the castle, both worse (LOG E41 Q13)
                    passes, dt = passes + (1 if "lama_s" in st.get("out", {}) else 0), dt + (sync() - t1)
                    st.setdefault("prof", {})["out"] = round(sync() - t1, 3)
                st.update({"time_s": round(dt, 3), "sharp_passes": passes})
                vk = v + os.environ.get("E41_TAG", "")  # E41_TAG: store a re-run (e.g. another precision) beside the original
                if os.environ.get("E41_SAVE") == "1" and flags_ is not None:
                    (OUT / "scenes").mkdir(parents=True, exist_ok=True)
                    fl_ = torch.zeros(g.mean_vectors.shape[1], device=g.mean_vectors.device)
                    fl_[:len(flags_)] = flags_
                    lbf_ = torch.zeros_like(fl_)  # E42: letterbox bars (input grid): never regenerated
                    if lb.any():
                        lbf_[:len(flags_)] = ls._grid(lb, n).flatten().repeat(2).float()
                        lp_ = getattr(out_layer, "last_pos", None) if v.endswith("_out") else None
                        if lp_ is not None and len(lp_):  # frame-edge Gaussians beyond a letterbox bar: bar too
                            e_ = max(1, round(0.01 * min(h, w)))
                            xo, yo = lp_[:, 0], lp_[:, 1]
                            lbo = ((yo < 0) & bool(lb[:e_].mean() > 0.5)) | ((yo >= h) & bool(lb[-e_:].mean() > 0.5)) | \
                                  ((xo < 0) & bool(lb[:, :e_].mean() > 0.5)) | ((xo >= w) & bool(lb[:, -e_:].mean() > 0.5))
                            lbf_[-len(lp_):] = lbo.float()
                    torch.save({"g": {k_: getattr(g, k_).cpu() for k_ in ("mean_vectors", "singular_values", "quaternions", "colors", "opacities")},
                                "obj": fl_.cpu(), "lb": lbf_.cpu(), "stem": stem, "variant": vk}, OUT / "scenes" / f"{slug}_{vk}.pt")
                st["metrics"] = render_set(g, info, degs_page, W2, H2, K2, od / vk, vk)
                res["variants"][vk] = st
                print(slug, vk, json.dumps(st)[:300], flush=True)
                if v in ("override_bg", "override_dent_bg") and os.environ.get("E41_PLY", "1") == "1":
                    from sharp.utils.gaussians import save_ply
                    (OUT / "ply").mkdir(parents=True, exist_ok=True)
                    save_ply(g, f_px, (h, w), OUT / "ply" / f"{slug}_{v}.ply")
            except Exception as e:  # keep the night going
                import traceback
                traceback.print_exc()
                res["variants"][v] = {"error": repr(e)}
            finally:
                ovr.ratio = None
            del st
            torch.cuda.empty_cache()
        # the newest pipeline's merged 3D scene (12/06 night, e36_split --save), rendered 3D-only
        sp = Path(a.split_ply) / stem / f"{stem}_dstar.ply"
        if sp.exists():
            try:
                from sharp.utils.gaussians import load_ply
                gs, _ = load_ply(sp)
                gs = type(gs)(*[t.cuda() for t in gs])
                res["variants"]["split3d"] = {"metrics": render_set(gs, info, degs_page, W2, H2, K2, od / "split3d", "split3d"),
                                              "note": "12/06 night e36_split scene, rendered 3D-only (no Difix / reprojection per frame)"}
                print(slug, "split3d", json.dumps(res["variants"]["split3d"])[:300], flush=True)
                del gs
            except Exception as e:
                import traceback
                traceback.print_exc()
                res["variants"]["split3d"] = {"error": repr(e)}
        od.mkdir(parents=True, exist_ok=True)
        if (od / "metrics.json").exists():  # keep variants measured by earlier runs
            old_ = json.loads((od / "metrics.json").read_text())
            old_["variants"].update(res["variants"])
            res["variants"] = old_["variants"]
        (od / "metrics.json").write_text(json.dumps(res, indent=1))
        print("DONE", slug, flush=True)
        torch.cuda.empty_cache()
    print("ALLDONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
