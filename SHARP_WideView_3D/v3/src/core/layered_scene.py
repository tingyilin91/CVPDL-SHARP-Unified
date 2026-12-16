"""E20: layered scene, generated once: characters / background split, background completed, put back together.

Per-frame generation (E18) repaints every view separately, so the generated parts change from frame to frame and
look foreign next to the photo.  Here everything generative happens ONCE, on the photo itself, in places the
input view never shows; the input view stays the original photo:

    1. outpaint: the photo is put on a larger canvas (pad_x / pad_y of its size on each side) and SDXL fills
       only the new border with a whole-scene prompt, so objects cut by the frame (the person on the bench next
       to the bear) continue outside it.  The original pixels are kept.
    2. split: SAM 2.1 large segments the characters / main objects (data/seg_prompts/<photo>.json, a few
       clicks per object) on the extended canvas.
    3. clean plate: the characters are removed (mask grown by 1.5 %) and SDXL generates the background behind
       them (background-only prompt, the characters in the negative prompt) -> a complete, larger background.
    4. 3D: SHARP on the original photo (O), on the extended canvas (E) and on the clean plate (C).  E and C are
       scaled to O's depth (median ratio on background pixels inside the photo).
          characters  = O's Gaussians inside the masks (+ E's for the parts outside the photo), with per-object
                        side thickness (E16 extrude_sides)
          background  = O's Gaussians outside the masks + all of C, 1 % behind O and never in front of a
                        character, so whatever a character uncovers is C's clean, sharp background.
       Turning the camera now shows one consistent 3D scene; nothing is generated per frame.

    python src/core/layered_scene.py 7C203576            # steps + two extreme views -> results/demo/layered_*
    python src/core/regen_blur.py compare --kind layered # all compare-page frames (tile "layered")
Intermediate images are cached in results/layered/<photo>/ (delete them, or --regen, to generate again).
"""
from __future__ import annotations

import math
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sharp_core as core  # noqa: E402

ROOT = core.ROOT
CACHE = ROOT / "work" / "layered"
SEG = ROOT / "data" / "seg_prompts"
PROMPT_FILES = {"7C203576": "kumamon.json", "7C203685": "castle.json", "7C203584": "castle_far.json",
                "64898957": "rooftop.json", "976013": "umbrella.json", "NIKKE": "nikke.json"}
# whole-scene prompts for the outpainted border (characters allowed: they may continue outside the photo)
OUT = {
    "7C203576": ("photo of a paved stone sidewalk in front of a dark wooden slatted fence, a person in a light blue "
                 "shirt sitting on a dark wooden bench, black wooden boards, daylight, sharp focus, highly detailed",
                 0.2, 0.06),
    "7C203685": ("photo of a traditional Japanese castle with grey tiled roofs and white walls, blue sky with "
                 "white clouds, sharp focus, highly detailed", 0.2, 0.08),
    "7C203584": ("photo of a blue sky with soft white clouds above green trees and a traditional Japanese castle "
                 "roof, sharp focus, highly detailed", 0.2, 0.08),
    "64898957": ("anime illustration, city rooftop with a metal railing, distant white buildings, evening sky, "
                 "detailed digital painting, sharp", 0.2, 0.0),
    "976013": ("anime illustration, rainy neon city street at night, wet reflections, bokeh lights, detailed "
               "digital painting, sharp", 0.2, 0.06),
    "NIKKE": ("anime illustration, soft white and pale pink background, white fur, flowers, detailed digital "
              "painting, clean lines, sharp", 0.2, 0.06),
}
NEG_SCENE = ("blurry, out of focus, low quality, lowres, jpeg artifacts, smeared, distorted, deformed, duplicate, "
             "text, watermark, frame, border")
WORK_LONG = 2048       # generation / segmentation canvas (SHARP works at 1536 anyway)
SDXL_LONG = 1280
MASKS_ONLY = False  # --masks-only: outpaint + segment, save an overlay, stop (to check the clicks)
DEBUG = None  # (row, col) of a photo grid cell: print the layer decision there


def _key(stem: str, d: dict):
    return next((v for k, v in d.items() if stem.startswith(k)), None)


def spec_name(stem: str) -> str | None:
    """E34: the object-list file of a photo: the hand-written one of the six development photos, or (auto) the one
    tools/auto_analyze.py writes for any photo (<slug>.json) -- new photos need no entry in PROMPT_FILES."""
    k = _key(stem, PROMPT_FILES)
    if k is None and AUTO_SPEC:
        from compare_page import slug
        k = f"{slug(stem)}.json"
    return k


def _resize(img: np.ndarray, long: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, long / max(h, w))
    if s == 1.0:
        return img, 1.0
    return np.array(Image.fromarray(img).resize((round(w * s), round(h * s)), Image.LANCZOS)), s


def _dilate_np(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m
    t = torch.from_numpy(m).float()[None, None]
    return (F.max_pool2d(t, 2 * r + 1, 1, r)[0, 0] > 0.5).numpy()


def outpaint(img: np.ndarray, px: int, py: int, prompt: str, seed: int = 0, neg: str = "") -> np.ndarray:
    """img on a (h + 2py) x (w + 2px) canvas, SDXL fills only the border."""
    import render_fill as rf
    import sdxl_fill as sx
    h, w = img.shape[:2]
    if px == 0 and py == 0:
        return img
    base = np.pad(img, ((py, py), (px, px), (0, 0)), mode="reflect")
    m = np.ones(base.shape[:2], bool)
    m[py:py + h, px:px + w] = False
    if OUTPAINT in ("lama", "lamasd"):
        # E34: SDXL at 0.99 invents objects in the band (a sign on Shelves, a toy on Playtable, Middlebury 2014);
        # LaMa only continues what is there; "lamasd" = the clean plate's recipe (LaMa layout, SDXL detail 0.85)
        import inpaint
        base = inpaint.lama_inpaint(base, m)
        if OUTPAINT == "lama":
            base[py:py + h, px:px + w] = img
            return base
        out = sx.sdxl_raw(base, m, prompt, long=SDXL_LONG, strength=0.85, seed=seed, base_neg=NEG_SCENE + neg)
    else:
        out = sx.sdxl_raw(base, m, prompt, long=SDXL_LONG, strength=0.99, seed=seed, base_neg=NEG_SCENE + neg)
    E = rf.feather(base, out.astype(np.float32), m, r=max(2, round(max(h, w) / 500)))
    E[py:py + h, px:px + w] = img                   # the photo itself stays exact
    dark = img.reshape(h, -1).mean(1) < 6           # letterbox bars continue as bars
    if dark.any():
        E[py:py + h][dark] = 0
    return E


def segment(E: np.ndarray, objs: list[dict], ws: int, hs: int, px: int, py: int) -> dict:
    """Prompts are fractions of the photo: move them onto the extended canvas, SAM 2.1 large."""
    import auto_objects as ao
    import seg_layers as sl
    sl.SAM_DIR = ao.SAM_DIR
    H, W = E.shape[:2]
    mv = lambda p: [(p[0] * ws + px) / W, (p[1] * hs + py) / H]  # noqa: E731
    o2 = []
    for o in objs:
        q = dict(o)
        q["pos"] = [mv(p) for p in o["pos"]]
        q["neg"] = [mv(p) for p in o.get("neg", [])]
        if "box" in o:
            x0, y0, x1, y1 = o["box"]
            # a box touching the photo edge may continue into the outpainted border
            x0 = 0.0 if x0 <= 0.01 else (x0 * ws + px) / W
            y0 = 0.0 if y0 <= 0.01 else (y0 * hs + py) / H
            x1 = 1.0 if x1 >= 0.99 else (x1 * ws + px) / W
            y1 = 1.0 if y1 >= 0.99 else (y1 * hs + py) / H
            q["box"] = [min(max(v, 0.0), 1.0) for v in (x0, y0, x1, y1)]
        o2.append(q)
    given = {q["name"]: q.pop("mask_file") for q in o2 if q.get("mask_file")}
    masks, _ = sl.segment(E, [q for q in o2 if q["name"] not in given]) if len(given) < len(o2) else ({}, {})
    for k, p in given.items():  # E36 B2: an exact photo mask, pasted onto the canvas
        m = np.zeros((H, W), bool)
        m[py:py + hs, px:px + ws] = np.array(Image.open(p).convert("L").resize((ws, hs), Image.NEAREST)) > 127
        masks[k] = m
    return masks


# characters covering most of the picture (NIKKE: 80 %) leave LaMa nothing to continue (grey): generate freely
# E33: "clean lines" / "plain white wall" came out as giant peonies and the words "CLEAN PHOTO" written on the
# plate -> describe the picture's own sparse background, and forbid lettering
PLATE_FREE = {"NIKKE": ("soft white and very pale pink background, a few thin green vines with small leaves and small "
                        "white blossoms, airy pastel anime illustration, lots of empty white space, delicate",
                        "person, girl, woman, dress, character, face, animal, dog, fur, clothes, text, letters, words, "
                        "writing, caption, watermark, logo, signature, large flowers, peony, rose, bouquet")}


# E27: SCENE_SPEC=auto -> the object lists Florence-2 wrote (tools/auto_analyze.py), in their own cache, so the
# hand-written analysis and its results stay as they are
AUTO_SPEC = __import__("os").environ.get("SCENE_SPEC") == "auto"
if AUTO_SPEC:
    CACHE = ROOT / "work" / "layered_auto"
    SEG = ROOT / "data" / "seg_prompts" / "auto"
    PROMPT_FILES = {k: f"{k}.json" for k in PROMPT_FILES}
if __import__("os").environ.get("LAYER_CACHE"):  # E34: an experiment's own cache (e.g. another outpaint engine)
    CACHE = ROOT / __import__("os").environ["LAYER_CACHE"]
PLATE_ENGINE = __import__("os").environ.get("PLATE_ENGINE", "sdxl")  # E36-P: sdxl (LaMa+SDXL) | objectclear | objectclear_sdxl
OUTPAINT = __import__("os").environ.get("OUTPAINT", "sdxl")
OUT_SEED = int(__import__("os").environ.get("OUT_SEED", "0"))  # E34n: outpaint seed (noise floor of the comparison)
OUT_PROMPT = __import__("os").environ.get("OUT_PROMPT", "caption")  # E34m: caption | plate (background-only prompt, object words negative)  # E34: sdxl | lama | lamasd


SOFT = __import__("os").environ.get("SOFT_EDGES", "1") == "1"  # E29
RELIEF = __import__("os").environ.get("RELIEF", "1") == "1"  # E31: object fronts on their TRELLIS surface
RELIEF_SMOOTH = int(__import__("os").environ.get("RELIEF_SMOOTH", "61"))  # grid cells (768 grid)
HIDE_ALL = __import__("os").environ.get("HIDE_ALL", "0") == "1"  # E34: generated parts behind every visible surface
FLAT_TEST = __import__("os").environ.get("FLAT_TEST", "0") == "1"  # E34: objects without a depth step = prints
ORDER_GAP = float(__import__("os").environ.get("ORDER_GAP", "0.03"))  # E34 ablation: gap between ordered objects
BORDER_ALIGN = float(__import__("os").environ.get("BORDER_ALIGN", "0"))  # E34: outside depth glued to the photo edge (decay, 0 = off)
BORDER_CLASS = __import__("os").environ.get("BORDER_CLASS", "1") == "1"  # E34: border ratio per class
KEEP_BAND = __import__("os").environ.get("KEEP_BAND", "0") == "1"  # E34 ablation
OUT_BEHIND = float(__import__("os").environ.get("OUT_BEHIND", "0"))  # E34: plate strip outside behind the edge
FLAT_THRESH = float(__import__("os").environ.get("FLAT_THRESH", "0.25"))  # E34 (2 = every photo object flat)
# E36-3: relief only where SHARP measurably saw no volume.  thickness / lateral size of a round object (large-scale
# p5-p95 depth extent / smaller bbox side, both in scene units) below RELIEF_GATE_T -> that object gets a shape prior:
# "inflate" = the E21 circular bulge sized to RELIEF_TARGET x its size, "trellis" = its TRELLIS front.  Threshold from
# real data: plain SHARP on 35 Middlebury objects never below 0.43 (GT median 0.47), NIKKE dog 0.10 / girl 0.18.
# E36-0: input-view invariant.  Every Gaussian added to the photo's own (O) at the input camera must lie behind the
# surface O actually renders there (rendered expected depth, max over the Gaussian's footprint), not only behind the
# grid-cell depth used for the push above (Cloth2 / Bowling2: the plate still covered the object, -14 / -10 dB)
INVIEW_GUARD = __import__("os").environ.get("INVIEW_GUARD", "1") == "1"  # adopted 2026-12-05 (E36-0)
# E36-S: object sides by 2D generation on SHARP's own geometry: the camera orbits each object (pivot = its centre) to
# SIDE_DEG degrees, SDXL redraws only the pixels its back shell shows there, the shell colours are baked to match
SIDE_GEN = __import__("os").environ.get("SIDE_GEN", "0") == "1"
SIDE_DEG = tuple(float(x) for x in __import__("os").environ.get("SIDE_DEG", "6,-6,12,-12").split(","))  # in this order (progressive)
# E36-S2: the side's shape from estimated normals (tools/normals.py): "" (circle profile) | general | character
NORMAL_SRC = __import__("os").environ.get("NORMAL_SRC", "")
NORMAL_GAIN = float(__import__("os").environ.get("NORMAL_GAIN", "1"))  # E36-S3 "exaggerated": normal height x gain
NORMAL_CAP = float(__import__("os").environ.get("NORMAL_CAP", "0.35"))  # ... capped at this fraction of the depth
N_FRONT = __import__("os").environ.get("N_FRONT", "1") == "1"  # the front follows the normals too (along viewing rays)
# E36-L: characters as stacked part layers (See-through, tools/parts_layers.py): "" (off) | seethrough
PARTS_SRC = __import__("os").environ.get("PARTS_SRC", "")
PARTS_SPAN = float(__import__("os").environ.get("PARTS_SPAN", "0.5"))  # p5-p95 part depth span / object size
HIDDEN_REDRAW = float(__import__("os").environ.get("HIDDEN_REDRAW", "0"))  # E36-H: SDXL strength for the hidden parts (0 = off)
UNDERLAY = int(__import__("os").environ.get("UNDERLAY", "0"))  # E36-U: the object behind continues under the one in front (cells)
RING_FOLLOW = int(__import__("os").environ.get("RING_FOLLOW", "0"))  # E36-R: outline cells follow their object (radius, cells)
# E36-B: every photo Gaussian moves with the surface it is DRAWN on (where its centre projects in the photo), not with
# the grid cell that predicted it (SHARP offsets some edge Gaussians by 30-90 px: white background drawn beside the
# NIKKE girl's hair, predicted by her cells -> moved forward with her -> white clouds over the hair when turning)
DRAWN_AT = __import__("os").environ.get("DRAWN_AT", "1") == "1"
# E36-O: outline cells (in no mask, within OUTLINE_FOLLOW cells of an object) move with the object they outline: between
# two objects -> the front one (the line along an occluding edge is drawn by the occluder); next to one object and dark
# (line art, darker than the nearby background) -> that object.  0 = off.
OUTLINE_FOLLOW = int(__import__("os").environ.get("OUTLINE_FOLLOW", "0"))
# E36-X: objects and background each get their own SHARP prediction, merged cell by cell on the photo's grid:
# object k = SHARP on (object k's pixels over the clean plate), background ring = SHARP on (photo with every object
# replaced by the plate); both aligned to the photo's SHARP on the far background (no shared edge curtain).
SEPARATE = __import__("os").environ.get("SEPARATE", "0") == "1"
SEP_RING = __import__("os").environ.get("SEP_RING", "3")  # ring width (cells) outside the masks taken from the bg pass
SEP_RING_COLOR = __import__("os").environ.get("SEP_RING_COLOR", "photo")  # ring colours: photo (O) | plate
# E36-C: a relief no round body can have.  The normal-integrated height (x NORMAL_GAIN) is soft-capped at
# DT_CAP x the distance to the object's outline (metric): 1.0 = at most a hemisphere around every point, so a head
# cannot stick out further than it is wide (64898957: face dome 0.26 x depth for a head 0.22 x depth wide).
DT_CAP = float(__import__("os").environ.get("DT_CAP", "0"))
SIDE_STRENGTH = float(__import__("os").environ.get("SIDE_STRENGTH", "0.6"))
RELIEF_GATE = __import__("os").environ.get("RELIEF_GATE", "")  # "" (off) | inflate | trellis
RELIEF_GATE_T = float(__import__("os").environ.get("RELIEF_GATE_T", "0.3"))
RELIEF_TARGET = float(__import__("os").environ.get("RELIEF_TARGET", "0.47"))
FINE_GAMMA = float(__import__("os").environ.get("FINE_GAMMA", "0.3"))  # E33: fine depth inside objects ^ gamma


def _auto_spec(stem: str) -> dict:
    return json.loads((SEG / spec_name(stem)).read_text())


def segment_all(E: np.ndarray, objs: list[dict], ws: int, hs: int, px: int, py: int) -> dict:
    """Clicked objects, plus two helpers for scenes whose background is simple and the subject is not:
       "kind": "background"  segmented (e.g. the sky, clicked in many places) but not a character;
       "rest": true          everything that is neither background nor an earlier object (the whole castle with
                             every roof, wall and the neighbouring building: clicking a building never gets all
                             of it, cutting out the sky does)."""
    import seg_layers as sl
    seg = [o for o in objs if not o.get("rest")]
    masks = segment(E, seg, ws, hs, px, py) if seg else {}
    bgn = [o["name"] for o in objs if o.get("kind") == "background"]
    taken = np.zeros(E.shape[:2], bool)
    for k, m in masks.items():
        taken |= m
    for o in objs:
        if o.get("rest"):
            m = sl.clean(~taken, round(0.004 * max(E.shape[:2])))
            m &= ~taken
            from scipy import ndimage  # specks (holes in the sky mask) are not part of the rest
            lab, nl = ndimage.label(m)
            if nl:
                sz = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
                m = np.concatenate([[False], sz >= 0.003 * m.size])[lab]
            masks[o["name"]] = m
            taken |= m
    masks = {k: v for k, v in masks.items() if k not in bgn}
    import mask_v2 as mv2
    if mv2.ON:  # E36-M: glued things removed, outlines snapped to the drawn edges
        H, W = E.shape[:2]
        o3 = [{**o, "pos_canvas": [((p[0] * ws + px) / W, (p[1] * hs + py) / H) for p in o.get("pos", [])]}
              for o in objs if o["name"] in masks]
        ovl = {o["name"] for o in objs if o.get("kind") in ("overlay", "glass")}
        keep = {k: v for k, v in masks.items() if k in ovl}
        ref, st = mv2.refine(E, {k: v for k, v in masks.items() if k not in ovl}, [o for o in o3 if o["name"] not in ovl])
        for k in ref:
            ref[k] &= ~np.logical_or.reduce(list(keep.values())) if keep else ref[k]
        masks = {**keep, **ref}
        print("  mask_v2:", st, flush=True)
        segment_all.last = st
    return masks


def _mask_overlay(E: np.ndarray, masks: dict, path: Path):
    o = E.copy()
    cols = [(232, 37, 26), (30, 120, 255), (40, 180, 90), (240, 170, 0), (160, 60, 220)]
    for i, m in enumerate(masks.values()):
        o[m] = (0.45 * o[m] + 0.55 * np.array(cols[i % 5])).astype(np.uint8)
    im = Image.fromarray(o)
    im.thumbnail((1400, 1000))
    im.save(path, quality=85)


def clean_plate(E: np.ndarray, fg: np.ndarray, stem: str, seed: int = 1, strength: float = 0.85
                ) -> tuple[np.ndarray, np.ndarray]:
    """Characters removed.  Generating the hole freely (strength 0.99, grey conditioning) made SDXL put a new
    subject into the character-shaped hole (a building instead of the castle, a woman instead of the dog), so:
    LaMa lays out the background first, SDXL then redraws it with real detail at `strength`, conditioned on the
    LaMa layout (no grey) -> sharp, but it continues the surroundings."""
    import inpaint
    import render_fill as rf
    import sdxl_fill as sx
    r = max(3, round(0.015 * max(E.shape[:2])))
    m = _dilate_np(fg, r)
    free = None if AUTO_SPEC else _key(stem, PLATE_FREE)
    if free is None and AUTO_SPEC and fg.mean() > 0.5:  # E33: objects over half the canvas leave LaMa nothing to
        # continue (auto NIKKE plate came out a flat grey wall): generate freely from the plate description
        pr, ng = tuple(_auto_spec(stem)["plate"])
        free = (pr.replace("clean lines, ", ""), ", ".join(x for x in (ng, "text, letters, words, writing, caption, watermark, logo, signature")
                              if x))
    # E33: a character-shaped hole makes SDXL paint a new character into it (auto NIKKE plate: a whole new girl,
    # whatever the negative prompt) -> every plate is checked (Florence-2 OD: a person / animal / statue standing
    # mostly in the generated area) and regenerated with the next seed; the attempt with the least such area is kept
    if not free and PLATE_ENGINE.startswith("objectclear"):
        # E36-P: a dedicated removal model.  It removes the object's shadow / reflection too (outside the mask),
        # so the plate takes the region it changed; everything else stays the canvas pixels.  "+sdxl" redraws that
        # region at canvas resolution with SDXL at low strength (ObjectClear runs at 512 px on the short side).
        import removal_fill
        out, ch = removal_fill.objectclear(E, m)
        reg = _dilate_np(ch | m, max(2, r // 3))
        if PLATE_ENGINE == "objectclear_sdxl":
            pr, ng = tuple(_auto_spec(stem)["plate"]) if AUTO_SPEC else sx.bg_prompt(stem)
            out = sx.sdxl_raw(out, reg, pr, long=SDXL_LONG, strength=0.35, seed=seed, neg=ng, open_px=0)
            sx.release()
        print(f"  plate objectclear: region {reg.mean():.3f} (mask {m.mean():.3f})", flush=True)
        return rf.feather(E, out.astype(np.float32), reg, r=max(2, r // 3)), reg
    base = None if free else inpaint.lama_inpaint(E, m, max_side=512)
    if not free:  # LaMa at 512 keeps the large-scale layout (clouds) better than at 1024
        pr, ng = tuple(_auto_spec(stem)["plate"]) if AUTO_SPEC else sx.bg_prompt(stem)
    best = None
    for att in range(3):
        if free:
            out = sx.sdxl_raw(E, m, free[0] + ", scenery, background art, no humans, nobody", long=SDXL_LONG,
                              strength=0.99, seed=seed + att, neg=free[1])
        else:
            out = sx.sdxl_raw(base, m, pr, long=SDXL_LONG, strength=strength, seed=seed + att, neg=ng, open_px=0)
        bad = _subjects_in(out, m)
        print(f"  plate attempt {att}: subject area {bad:.3f}", flush=True)
        if best is None or bad < best[0]:
            best = (bad, out)
        if bad < 0.01:
            break
    out = best[1]
    sx.release()
    out = erase_generated_text(out, m)
    return rf.feather(E, out.astype(np.float32), m, r=max(2, r // 3)), m


def _subjects_in(img: np.ndarray, gen: np.ndarray) -> float:
    """Fraction of the picture covered by Florence-2 detections of a body class (person / animal / statue, the
    classes auto_analyze turns into objects) that lie mostly (> 60 %) in the generated area."""
    import auto_analyze as aa
    fl = aa.Florence()
    H, W = img.shape[:2]
    r = fl(Image.fromarray(img), "<OD>")
    area = np.zeros((H, W), bool)
    for b, lab in zip(r["bboxes"], r["labels"]):
        if aa._cls(lab) not in aa.BODY:
            continue
        x0, y0, x1, y1 = [int(v) for v in b]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 > x0 and y1 > y0 and gen[y0:y1, x0:x1].mean() > 0.6:
            area[y0:y1, x0:x1] = True
    del fl
    torch.cuda.empty_cache()
    return float(area.mean())


def _textlike(img: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """Pseudo-text: rows of >= 5 small dark strokes on a lighter ground, a flat band (width >= 3 x height, height
    0.4-3.5 % of the picture), inside the generated area.  A vine or a petal outline is one long stroke."""
    from scipy import ndimage
    H, W = img.shape[:2]
    L = img.astype(np.float32).mean(-1) / 255
    ink = (ndimage.grey_closing(L, size=(9, 9)) - L > 0.18) & gen
    row = ndimage.binary_closing(ink, structure=np.ones((3, max(9, round(0.006 * W)))))
    lab, _ = ndimage.label(row)
    out = np.zeros_like(ink)
    for i, sl in enumerate(ndimage.find_objects(lab)):
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hh < 0.004 * H or hh > 0.035 * H or ww < 3 * hh:
            continue
        comp = lab[sl] == i + 1
        if ndimage.label(ink[sl] & comp)[1] < 5 or ink[sl][comp].mean() < 0.15:
            continue
        out[sl] |= comp
    return out


def erase_generated_text(img: np.ndarray, gen: np.ndarray, rounds: int = 2) -> np.ndarray:
    """E33: SDXL writes made-up captions into a large free fill (NIKKE plate: "CLEAN PHOTO ...", "ICKHAMUNOYOY 6,212",
    copying the picture's signature) whatever the negative prompt says.  Florence-2 OCR on the result; text whose
    box lies mostly in the generated area `gen` is wiped with LaMa (its surroundings continue)."""
    import re
    import inpaint
    import auto_analyze as aa
    fl = aa.Florence()
    H, W = img.shape[:2]
    for _ in range(rounds):
        hole = np.zeros((H, W), bool)
        found = []
        T = 768  # tiles: Florence sees the whole picture at 768 px and misses small captions
        for ty in range(0, max(1, H - T // 2), T // 2):
            for tx in range(0, max(1, W - T // 2), T // 2):
                if gen[ty:ty + T, tx:tx + T].mean() < 0.2:
                    continue
                r = fl(Image.fromarray(img[ty:ty + T, tx:tx + T]), "<OCR_WITH_REGION>")
                for q, lab in zip(r["quad_boxes"], r["labels"]):
                    found.append(([v + (tx if i % 2 == 0 else ty) for i, v in enumerate(q)], lab))
        for q, lab in found:
            if len(re.findall(r"[A-Za-z0-9]", lab)) < 2:
                continue
            x0, y0, x1, y1 = int(min(q[0::2])), int(min(q[1::2])), int(max(q[0::2])) + 1, int(max(q[1::2])) + 1
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 <= x0 or y1 <= y0 or gen[y0:y1, x0:x1].mean() < 0.6:
                continue
            p = max(4, (y1 - y0) // 2)
            hole[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p] = True
        hole |= _dilate_np(_textlike(img, gen), 6)  # made-up lettering OCR cannot read
        if not hole.any():
            break
        img = inpaint.lama_inpaint(img, hole & _dilate_np(gen, 8))
    del fl
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return img


def prepare(stem: str, img: np.ndarray, regen: bool = False) -> dict:
    """Generation part (cached): extended canvas E, masks on E, clean plate C."""
    import sdxl_fill as sx
    from compare_page import slug
    cd = CACHE / slug(stem)
    cd.mkdir(parents=True, exist_ok=True)
    work, s = _resize(img, WORK_LONG)
    hs, ws = work.shape[:2]
    prompt, fx, fy = _auto_spec(stem)["outpaint"] if AUTO_SPEC else _key(stem, OUT)
    oneg = ""
    if AUTO_SPEC and OUT_PROMPT == "plate":
        # E34m: the full caption lists the scene's objects and SDXL draws copies of them in the band;
        # describe only the background (the clean plate's prompt) and keep the object words negative
        prompt, nouns = _auto_spec(stem)["plate"]
        prompt, oneg = prompt.replace("empty scene, ", ""), ", " + nouns
    px, py = round(fx * ws), round(fy * hs)
    if regen == "plate" and (cd / "info.json").exists():  # the kept canvas keeps its geometry
        px, py = (json.loads((cd / "info.json").read_text())[k] for k in ("px", "py"))
    info = {"px": px, "py": py, "ws": ws, "hs": hs, "s": s}
    if regen == "plate" and (cd / "E.png").exists():
        E0 = np.array(Image.open(cd / "E.png").convert("RGB"))
    else:
        E0 = None
    if not regen and (cd / "C.png").exists() and (cd / "info.json").exists():
        info = json.loads((cd / "info.json").read_text())
        E = np.array(Image.open(cd / "E.png").convert("RGB"))
        C = np.array(Image.open(cd / "C.png").convert("RGB"))
        z = np.load(cd / "masks.npz")
        return {**info, "E": E, "C": C, "masks": {k: z[k] for k in z.files}}
    t0 = time.time()
    objs = json.loads((SEG / spec_name(stem)).read_text())["objects"]
    # earlier objects win overlaps: solid characters before glass (the girl under the clear umbrella)
    objs = sorted(objs, key=lambda o: {"overlay": 0, "glass": 2}.get(o.get("kind"), 1))
    E = E0 if E0 is not None else outpaint(work, px, py, prompt, seed=OUT_SEED, neg=oneg)
    masks = segment_all(E, objs, ws, hs, px, py)
    if MASKS_ONLY:
        Image.fromarray(E).save(cd / "E.png")
        _mask_overlay(E, masks, ROOT / "work" / "demo" / f"layered_{slug(stem)}_masks.jpg")
        return None
    # E29: overlays (logo, signature) belong to no object: out of every mask, kept exactly in the plate
    ovn = [o["name"] for o in objs if o.get("kind") == "overlay"]
    ov = np.zeros(E.shape[:2], bool)
    for k in ovn:
        ov |= masks.pop(k, np.zeros_like(ov))
    glass = [o["name"] for o in objs if o.get("kind") == "glass"]
    # glass (the clear umbrellas): what is seen through it IS the background -> it stays in the plate
    masks = {k: v for k, v in masks.items() if k not in glass}
    fg = np.zeros(E.shape[:2], bool)
    for m in masks.values():
        fg |= m
    C, cm = clean_plate(E, fg, stem)
    C[ov] = E[ov]
    sx.release()
    Image.fromarray(E).save(cd / "E.png")
    Image.fromarray(C).save(cd / "C.png")
    np.savez_compressed(cd / "masks.npz", **masks)
    info.update({"objects": {k: round(100 * float(v.mean()), 2) for k, v in masks.items()},
                 "clean_mask_%": round(100 * float(cm.mean()), 2), "gen_secs": round(time.time() - t0, 1)})
    (cd / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return {**info, "E": E, "C": C, "masks": masks}


def _grid(m: np.ndarray, n: int) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(m)).float().cuda()[None, None]
    return F.interpolate(t, size=(n, n), mode="area")[0, 0] > 0.5


def _gdilate(m: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0.5


def stands_out(z: torch.Tensor, mg: torch.Tensor, r: int = 4, step: float = 0.03) -> float:
    """E34: share of an object's outline where SHARP's depth steps back by >= `step` from just inside to just outside
    (r grid cells).  A real object in front of something has that step along much of its outline; a picture of a
    dog printed on a blanket, a poster, a pattern have none (Middlebury Cloth3: six "dogs" on a fleece became TRELLIS
    bodies).  Cells on the frame border are not outline.  1.0 when the outline is empty (whole-frame mask)."""
    n = z.shape[0]
    inner = torch.zeros_like(mg)
    inner[1:-1, 1:-1] = True
    edge = mg & _gdilate(~mg, 1) & inner
    if int(edge.sum()) < 8:
        return 1.0
    # mean depth of the inside cells / of the outside cells within r (the extremes, max outside / min inside, step
    # by 3 % on any textured or tilted surface: every object of the test set "stood out", 0.7-1.0)
    mi, mo = mg.float()[None, None], (~mg).float()[None, None]
    pool = lambda x: F.avg_pool2d(x, 2 * r + 1, 1, r, count_include_pad=False)[0, 0]  # noqa: E731
    zin = pool(z[None, None] * mi) / pool(mi).clamp(min=1e-6)
    zout = pool(z[None, None] * mo) / pool(mo).clamp(min=1e-6)
    ok = edge & (pool(mo) > 0.1) & (pool(mi) > 0.1)
    if int(ok.sum()) < 8:
        return 1.0
    return float(((zout / zin.clamp(min=1e-6))[ok] > 1 + step).float().mean())


def _fill_rgb(col: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """n x n x 3 colours of the valid cells spread into the others (normalized convolution, growing windows)."""
    x = torch.where(valid[..., None], col, torch.zeros_like(col)).permute(2, 0, 1)[None]
    wv = valid.float()[None, None]
    res, done = x.clone(), valid.clone()
    for k in (5, 11, 23, 47, 95, 191, 383):
        num = F.avg_pool2d(x * wv, k, 1, k // 2, count_include_pad=False)
        den = F.avg_pool2d(wv, k, 1, k // 2, count_include_pad=False)
        new = (den[0, 0] > 1e-3) & ~done
        res[0][:, new] = (num / den.clamp(min=1e-6))[0][:, new]
        done |= new
        if bool(done.all()):
            break
    return res[0].permute(1, 2, 0)


def fill_depth(z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Log-depth of the valid cells spread into the invalid ones (normalized convolution, growing windows)."""
    lz = torch.where(valid, z.clamp(min=1e-6).log(), torch.zeros_like(z))[None, None]
    w = valid.float()[None, None]
    out = lz.clone()
    done = valid.clone()
    for k in (5, 11, 23, 47, 95, 191, 383):
        num = F.avg_pool2d(lz * w, k, 1, k // 2, count_include_pad=False)
        den = F.avg_pool2d(w, k, 1, k // 2, count_include_pad=False)
        new = (den[0, 0] > 1e-3) & ~done
        out[0, 0][new] = (num / den.clamp(min=1e-6))[0, 0][new]
        done |= new
        if bool(done.all()):
            break
    return out[0, 0].exp()


def _scaled(g, k: torch.Tensor):
    k3 = k[None, :, None]
    return type(g)(mean_vectors=g.mean_vectors * k3, singular_values=g.singular_values * k3,
                   quaternions=g.quaternions, colors=g.colors, opacities=g.opacities)


def _sep_maxpool(x: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return x
    x = F.max_pool2d(x, (1, 2 * r + 1), 1, (0, r))
    return F.max_pool2d(x, (2 * r + 1, 1), 1, (r, 0))


@torch.no_grad()
def inview_guard(base, gs: list, f_px: float, w: int, h: int, margin: float = 1.01) -> tuple[list, dict]:
    """E36-0: move every Gaussian of `gs` that is in front of `base`'s rendered surface at the input camera back
    along its ray (scaled with it: same footprint in the photo)."""
    import gsplat
    import lift_fill as lf
    dev = base.mean_vectors.device
    K = torch.tensor([[f_px, 0, w / 2], [0, f_px, h / 2], [0, 0, 1]], device=dev, dtype=torch.float32)
    E = torch.eye(4, device=dev)
    out, a, _ = gsplat.rendering.rasterization(
        means=base.mean_vectors[0], quats=base.quaternions[0], scales=base.singular_values[0],
        opacities=base.opacities[0], colors=base.colors[0], viewmats=E[None], Ks=K[None], width=w, height=h,
        render_mode="RGB+ED", rasterize_mode="classic", packed=False)
    D = torch.where(a[0, ..., 0] > 0.5, out[0, ..., 3], torch.zeros_like(out[0, ..., 3]))[None, None]
    wins = (1, 3, 9, 27, 81, 243)
    pools = [_sep_maxpool(D, r)[0, 0] for r in wins]
    res, n_push, n_all = [], 0, 0
    for g in gs:
        m = g.mean_vectors[0]
        if m.shape[0] == 0:
            res.append(g)
            continue
        z = m[:, 2].clamp(min=1e-6)
        u = f_px * m[:, 0] / z + w / 2
        v = f_px * m[:, 1] / z + h / 2
        r = 3 * g.singular_values[0].max(-1).values * f_px / z
        uc, vc = u.clamp(0, w - 1), v.clamp(0, h - 1)
        near = (torch.sqrt((u - uc) ** 2 + (v - vc) ** 2) <= r) & (m[:, 2] > 0)
        lvl = torch.zeros_like(r, dtype=torch.long)
        for rr in wins[:-1]:
            lvl += (r > rr).long()
        ui, vi = uc.long(), vc.long()
        dmax = torch.zeros_like(z)
        for j, P in enumerate(pools):
            sel = lvl == j
            dmax[sel] = P[vi[sel], ui[sel]]
        push = near & (dmax > 0) & (z < margin * dmax)
        k = torch.where(push, margin * dmax / z, torch.ones_like(z))
        n_push += int(push.sum())
        n_all += int(z.numel())
        res.append(_scaled(g, k))
    return res, {"pushed": n_push, "of": n_all}


def _sample_on_photo(zE: torch.Tensor, n: int, ws: int, hs: int, px: int, py: int) -> torch.Tensor:
    """E-grid (n x n over the extended canvas) values at the photo's own n x n grid cells."""
    W, H = ws + 2 * px, hs + 2 * py
    c = (torch.arange(n, device=zE.device) + 0.5) / n
    gx = (c * ws + px) / W * 2 - 1
    gy = (c * hs + py) / H * 2 - 1
    grid = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1)[None]
    return F.grid_sample(zE[None, None], grid, mode="bilinear", align_corners=False)[0, 0]


def _masked_smooth(z: torch.Tensor, m: torch.Tensor, k: int) -> torch.Tensor:
    num = F.avg_pool2d((z * m)[None, None], k, 1, k // 2, count_include_pad=False)
    den = F.avg_pool2d(m.float()[None, None], k, 1, k // 2, count_include_pad=False)
    return (num / den.clamp(min=1e-6))[0, 0]


def thickness_ratio(z1: torch.Tensor, mg: torch.Tensor, n: int, w: int, h: int, f_px: float) -> float:
    """E36-3: large-scale depth extent (p5-p95 of a 5-cell median of SHARP's front depth, mask eroded 2 cells) over
    the object's smaller bbox side, both in scene units -- the same measure as the E35 analysis (Middlebury GT)."""
    from scipy import ndimage
    m = ndimage.binary_erosion(mg.cpu().numpy(), iterations=2)
    if m.sum() < 30:
        m = mg.cpu().numpy()
    Zs = ndimage.median_filter(z1.float().cpu().numpy(), 5)
    a, med, c = np.percentile(Zs[m], [5, 50, 95])
    ys, xs = np.nonzero(m)
    size = min((xs.max() - xs.min() + 1) * w / n, (ys.max() - ys.min() + 1) * h / n)
    return float((c - a) / max(size * med / f_px, 1e-9))


def relief_ratio(z1, zrel, mg, n: int, w: int, h: int, f_px: float, st_t: dict) -> torch.Tensor:
    """E31-E33: per-cell factor along the viewing rays that gives the object's front the large-scale TRELLIS shape
    (input view unchanged).  Only its large-scale shape: SHARP's own fine depth (which splat lies over which -- line
    art, strands) is what makes the input view right; replacing it (steep TRELLIS depth) reordered overlapping
    neighbours (NIKKE input view 25.5 -> 23.7 dB).  newz = z_sharp * smooth(z_trellis) / smooth(z_sharp)."""
    kz = RELIEF_SMOOTH
    # a body is at most about half as deep as it is wide: TRELLIS cells that would move the front by
    # more than that are a mis-fit part (rooftop girl_r, posed at yaw 120: a block by her neck came
    # out at half its depth -> swung far sideways when turning = horizontal streaks) and are ignored
    zr = zrel.to(z1.dtype)
    r0 = zr / z1.clamp(min=1e-6)
    ys_, xs_ = torch.nonzero(mg, as_tuple=True)
    ext = min(float(xs_.max() - xs_.min() + 1) * w / n, float(ys_.max() - ys_.min() + 1) * h / n)
    tol = min(0.5 * ext / f_px, 0.5)
    med = float(r0[mg].median())
    ok = mg & ((r0 - med).abs() <= tol)
    ratio = _masked_smooth(zr, ok.float(), kz) / _masked_smooth(z1, ok.float(), kz).clamp(min=1e-6)
    cover = F.avg_pool2d(ok.float()[None, None], kz, 1, kz // 2, count_include_pad=False)[0, 0] > 1e-4
    ratio = torch.where(torch.isfinite(ratio) & cover, ratio, torch.full_like(ratio, med))
    ratio = ratio.clamp(med - tol, med + tol)
    if FINE_GAMMA < 1:  # E33: SHARP's fine depth inside the object (every fur stroke of a drawing at
        # its own depth: shards flying apart when turning) compressed, order kept (monotonic)
        zs_ = _masked_smooth(z1, mg.float(), 9).clamp(min=1e-6)
        z1f = torch.where(mg, zs_ * (z1 / zs_).clamp(min=1e-3) ** FINE_GAMMA, z1)
        ratio = ratio * z1f / z1.clamp(min=1e-6)
    st_t["relief_tol"] = round(tol, 3)
    st_t["relief_outlier_%"] = round(100 * (1 - float(ok.sum()) / max(int(mg.sum()), 1)), 1)
    return ratio


@torch.no_grad()
def shape_objects(g, masks_g: dict, specs: dict, n: int, w: int, h: int, f_px: float, zbg: torch.Tensor,
                  gap: float | None = None, trellis: dict | None = None, refine_ctx: dict | None = None,
                  normals: dict | None = None, parts: dict | None = None):
    """E21: give every object the 3D form that fits what it is, instead of one rule for all.

    Per object (data/seg_prompts/<photo>.json "shape": ..., defaults in brackets):
      shape   "round" [characters, animals, statues]: a body about as deep as it is wide.  The front surface
              bulges toward the camera with a circular profile across the object's width (distance to its own
              outline), height bulge x half-width (bulge 0.8, at most 25 % of the depth); SHARP's own surface is
              only moved where it is flatter than that, so its fine relief stays.  A back shell (the front's
              Gaussians, slightly darker) closes the body behind, so turning shows a rounded volume, not a card
              with streaky extruded sides.
              "planar" [the "rest" object, buildings]: SHARP's surface as it is (facades are already right).
      front_of  objects this one is in front of ([] = decided from SHARP's depth along the shared outline).
              The one behind is moved back (whole, along the viewing rays) until there is a `gap` between them,
              so two touching characters (the girl hugging the dog) part when the camera turns.
    Everything moves along viewing rays: the input view does not change.  Returns (scene, back shell, stats)."""
    from scipy import ndimage
    gap = ORDER_GAP if gap is None else gap
    hw = n * n
    z1 = g.mean_vectors[0, :hw, 2].view(n, n)
    newz = z1.clone()
    shells, st = {}, {}
    tsides, psides = {}, {}
    any_relief = RELIEF
    for name, mg in masks_g.items():
        sp = specs.get(name, {})
        if sp.get("shape", "round") != "round" or int(mg.sum()) < 50:
            st[name] = {"shape": "planar"}
            continue
        if parts and name in parts and int((mg & torch.isfinite(parts[name]["dv"])).sum()) > 50:
            # E36-L: the visible surface = the nearest See-through part, its relative depth mapped around the
            # object's SHARP median (span PARTS_SPAN x size between p5 and p95), SHARP's fine relief kept; the
            # second part behind it becomes Gaussians at its own depth (shown only when turning).  No shell.
            Pp = parts[name]
            dv = Pp["dv"]
            G = mg & torch.isfinite(dv)
            zmed = float(z1[mg].median())
            q = torch.quantile(dv[G].float(), torch.tensor([0.05, 0.5, 0.95], device=dv.device))
            d5, d50, d95 = (float(x) for x in q)
            span = PARTS_SPAN * (float(mg.sum()) * (w / n) * (h / n)) ** 0.5 * zmed / f_px
            zf = lambda d: (zmed + span * (d - d50) / max(d95 - d5, 1e-3)).clamp(min=0.3 * zmed)  # noqa: E731
            zt = fill_depth(torch.where(G, zf(dv), torch.ones_like(dv)), G)
            resid = (z1 - _masked_smooth(z1, mg.float(), 9)).clamp(-0.02 * zmed, 0.02 * zmed)
            newz = torch.where(mg, zt + resid, newz)
            psides[name] = _scaled(Pp["g"], zf(Pp["dh"]) / Pp["zH"].clamp(min=1e-6))
            st[name] = {"shape": "parts", "span_over_depth": round(span / zmed, 3),
                        "front_range_over_depth": round((float(zt[mg].quantile(0.95)) - float(zt[mg].quantile(0.05))) / zmed, 3),
                        **Pp["st"]}
            continue
        rel = RELIEF
        st_gate = {}
        if RELIEF_GATE:
            tr = thickness_ratio(z1, mg, n, w, h, f_px)
            rel = tr < RELIEF_GATE_T
            st_gate = {"thick_ratio": round(tr, 3), "gate": RELIEF_GATE if rel else "off"}
            any_relief |= rel
        if trellis and name in trellis and not SIDE_GEN and not (rel and RELIEF_GATE == "inflate"):  # E25: TRELLIS's own sides
            # (E36-S SIDE_GEN: SHARP's own shell + generated colours instead, no TRELLIS)
            import trellis_fit as tf
            gs, st_t = tf.sides(*trellis[name], zfront=z1, mg=mg, w=w, h=h, f_px=f_px, relief=rel)
            st_t.update(st_gate)
            zrel = st_t.pop("_zfront", None)
            _only = __import__("os").environ.get("RELIEF_ONLY")
            if _only and _only != name:
                zrel = None
            if zrel is not None and gs is not None:  # E31: the photo's front takes the TRELLIS shape
                # only its large-scale shape: SHARP's own fine depth (which splat lies over which -- line art,
                # strands) is what makes the input view right; replacing it (steep TRELLIS depth) reordered
                # overlapping neighbours (NIKKE input view 25.5 -> 23.7 dB).  newz = z_sharp * smooth(z_trellis) /
                # smooth(z_sharp)
                ratio = relief_ratio(z1, zrel, mg, n, w, h, f_px, st_t)
                newz = torch.where(mg, z1 * ratio, newz)
                # strands, necklace bits and outline cells SAM left outside the mask but at the object's depth
                # stayed where they were while the object moved: floating fragments, smeared sideways when turning
                # (rooftop).  Cells next to the mask at its depth go with it.
                zloc = _masked_smooth(z1, mg.float(), 17)
                rext = _masked_smooth(ratio, mg.float(), 17)
                near = ~mg & _gdilate(mg, 10) & (z1 <= 1.08 * zloc) & torch.isfinite(rext) & (zloc > 0)
                for other in masks_g.values():
                    near &= ~other
                newz = torch.where(near, z1 * rext, newz)
                st_t["relief_ring_cells"] = int(near.sum())
            st[name] = {"shape": "trellis", **st_t}
            if gs is not None and refine_ctx and name in refine_ctx["prompts"]:  # E29: sharpen the sides
                import side_refine as sr
                idx_f = torch.nonzero(mg.flatten())[:, 0]
                front = lf_subset(_scaled(g, (newz / z1.clamp(min=1e-6)).flatten().repeat(2)), idx_f)
                gs, st[name]["refine"] = sr.refine(front, gs, refine_ctx["focus"], refine_ctx["ang"], w, h, f_px,
                                                   *refine_ctx["prompts"][name],
                                                   cache=refine_ctx["cache"] / f"sides_{name}.npz",
                                                   debug=refine_ctx.get("debug", lambda k: None)(name))
            if gs is not None:
                tsides[name] = gs
                continue
        dt = ndimage.distance_transform_edt(mg.cpu().numpy(), sampling=(h / n, w / n))  # photo px
        dmax = float(dt.max())
        rho = torch.from_numpy(dt / dmax).float().to(z1.device)
        b = torch.sqrt((1 - (1 - rho) ** 2).clamp(min=0))
        ring = mg & (rho < 0.1)
        z_edge = float(z1[ring].median())
        zmed = float(z1[mg].median())
        hgt = min(float(sp.get("bulge", 0.8)) * dmax * zmed / f_px, 0.25 * zmed)
        if RELIEF_GATE and rel:  # E36-3 R1b: bulge sized to the real thickness / size distribution
            ys_, xs_ = torch.nonzero(mg, as_tuple=True)
            size = min(float(xs_.max() - xs_.min() + 1) * w / n, float(ys_.max() - ys_.min() + 1) * h / n)
            hgt = min(RELIEF_TARGET * size * zmed / f_px, 0.35 * zmed)
        prof, back_k, st_n = hgt * b, float(sp.get("back", 0.6)), {}
        if normals and name in normals:  # E36-S2: the visible surface integrated from its normals, mirrored behind
            import normals as nm
            prof = (NORMAL_GAIN * nm.height_from_normals(mg, normals[name], zmed, f_px, w, h)).clamp(max=NORMAL_CAP * zmed)
            back_k = 1.0
            if DT_CAP > 0:
                lim = DT_CAP * torch.from_numpy(dt).float().to(prof.device) * zmed / f_px
                prof = torch.where(lim > 0, lim * torch.tanh(prof / lim.clamp(min=1e-9)), prof * 0)
            st_n = {"normal_height_over_depth": round(float(prof.max()) / zmed, 3)}
            if __import__("os").environ.get("DUMP_PROF"):  # diagnosis: the relief map per object
                np.savez(f'{__import__("os").environ["DUMP_PROF"]}_{name}.npz', prof=prof.cpu().numpy(),
                         raw=nm.height_from_normals(mg, normals[name], zmed, f_px, w, h).cpu().numpy(),
                         z1=z1.cpu().numpy(), mg=mg.cpu().numpy(), zmed=zmed)
        S = z_edge - prof
        zs = _masked_smooth(z1, mg.float(), 15)
        if rel or (st_n and N_FRONT):  # E34: RELIEF=0 = never re-shape what the photo shows (the bulge is such an edit too)
            newz = torch.where(mg, newz - (zs - S).clamp(min=0), newz)
        zb = torch.minimum(z_edge + back_k * prof, 0.97 * zbg)
        # E34: a back is behind its own front.  zbg is the surrounding non-object depth, which can be NEARER than the
        # object (Middlebury Lampshade1: the box behind the lampshade -> its darker shell at 0.97 x the lampshade depth,
        # in front of the box, showed through the lampshade as dark speckles)
        zb = torch.where(mg, torch.maximum(zb, newz * 1.01), zb)
        shells[name] = zb
        st[name] = {"shape": "round", "bulge_over_depth": round(hgt / zmed, 3) if rel else 0.0, **st_gate, **st_n}
    # who is in front of whom
    names = list(masks_g)
    order = []
    for a in names:
        for b_ in specs.get(a, {}).get("front_of", []):
            if b_ in masks_g:
                order.append((a, b_))
    told = {frozenset(p) for p in order}
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            if frozenset((a, b_)) in told:
                continue
            A, B = masks_g[a], masks_g[b_]
            bA, bB = A & _gdilate(B, 3), B & _gdilate(A, 3)
            if int(bA.sum()) > 10 and int(bB.sum()) > 10:
                order.append((a, b_) if float(newz[bA].median()) < float(newz[bB].median()) else (b_, a))
    scale = {k: 1.0 for k in names}
    for a, b_ in order:  # one pass in the given order (front_of lists first)
        A, B = masks_g[a], masks_g[b_]
        bA, bB = A & _gdilate(B, 3), B & _gdilate(A, 3)
        if int(bA.sum()) <= 10 or int(bB.sum()) <= 10:
            continue
        zA, zB = float(newz[bA].median()), float(newz[bB].median())
        if zB < zA * (1 + gap):
            f = zA * (1 + gap) / zB
            newz = torch.where(B, newz * f, newz)
            scale[b_] *= f
            if b_ in shells:
                shells[b_] = shells[b_] * f
        st.setdefault(b_, {})["behind"] = st.get(b_, {}).get("behind", []) + [a]
    if any_relief:  # E31: with real relief the order can flip locally (the dog's muzzle came out in front of the
        # girl's face and its fur splats veiled her hair): near the one in front, the one behind is pushed back
        # cell by cell (smooth falloff), not only on the median of the shared outline
        for a, b_ in order:
            A, B = masks_g[a], masks_g[b_]
            req = F.max_pool2d(torch.where(A, newz, torch.zeros_like(newz))[None, None], 13, 1, 6)[0, 0] * (1 + gap)
            f = torch.where(B & (newz < req), req / newz.clamp(min=1e-6), torch.ones_like(newz))
            f = F.avg_pool2d(F.max_pool2d(f[None, None], 9, 1, 4), 9, 1, 4)[0, 0]
            f = torch.where(B, f.clamp(min=1.0), torch.ones_like(f))
            newz = newz * f
            st.setdefault(b_, {})["local_push_cells"] = int((f > 1.001).sum())
    # the occluder's back must not end up behind the occludee's front where they touch (seen from the side
    # the back shell of the girl in front smeared over the one behind)
    for a, b_ in order:
        if a in shells:
            A, B = masks_g[a], masks_g[b_]
            bB = B & _gdilate(A, 3)
            if int(bB.sum()) > 10:
                near = A & _gdilate(B, 12)
                shells[a] = torch.where(near, shells[a].clamp(max=float(newz[bB].median()) * 0.995), shells[a])
    st["moved_back"] = {k: round(v, 3) for k, v in scale.items() if v != 1.0}
    extra_parts = []
    fg_all = torch.zeros_like(z1, dtype=torch.bool)
    for mg in masks_g.values():
        fg_all |= mg
    for name, gs in tsides.items():  # the TRELLIS sides move with their object
        f = scale.get(name, 1.0)
        gs = type(gs)(mean_vectors=gs.mean_vectors * f, singular_values=gs.singular_values * f,
                      quaternions=gs.quaternions, colors=gs.colors, opacities=gs.opacities)
        if RELIEF or HIDE_ALL:
            gs, st[name]["hidden_pushed_%"] = _keep_hidden(gs, torch.where(fg_all, newz, torch.zeros_like(newz)),
                                                           n, w, h, f_px, zvis=newz if HIDE_ALL else None)
        extra_parts.append(gs)
    parts_extra = []
    if UNDERLAY > 0:  # E36-U: turning opens a gap between an object and the one behind it (more so once they are
        # pushed apart); nothing of the one behind existed there, so the generated plate (NIKKE: a garden) showed
        # through as streaks along the outline.  The one behind continues under the one in front for UNDERLAY cells:
        # its depth and its inner colours spread past its outline, as Gaussians kept behind the front.
        col1 = g.colors[0, :hw].view(n, n, 3)
        for a, b_ in order:
            A, B = masks_g[a], masks_g[b_]
            U = A & _gdilate(B, UNDERLAY) & ~B
            if int(U.sum()) < 20 or int(B.sum()) < 50:
                continue
            Bin = B & ~_gdilate(~B, 2)
            Bin = Bin if int(Bin.sum()) >= 20 else B
            zB = fill_depth(newz, Bin)
            cB = _fill_rgb(col1, Bin)
            idx = torch.nonzero(U.flatten())[:, 0]
            gu = lf_subset(g, idx)
            gu = _scaled(gu, zB.flatten()[idx] / gu.mean_vectors[0, :, 2].clamp(min=1e-6))
            sig = (0.6 * max(w, h) / n / f_px * gu.mean_vectors[0, :, 2:3]).expand(-1, 3)
            gu = type(gu)(mean_vectors=gu.mean_vectors, singular_values=sig[None].contiguous(), quaternions=gu.quaternions,
                          colors=cB.reshape(-1, 3)[idx][None], opacities=torch.ones_like(gu.opacities))
            gu, push = _keep_hidden(gu, torch.where(fg_all, newz, torch.zeros_like(newz)), n, w, h, f_px, zvis=newz)
            parts_extra.append(gu)
            st.setdefault(b_, {})["underlay"] = {"under": a, "cells": int(U.sum()), "pushed_%": push}
    for name, gs in psides.items():  # E36-L hidden part layers move with their object, stay behind what is seen
        f = scale.get(name, 1.0)
        gs = type(gs)(mean_vectors=gs.mean_vectors * f, singular_values=gs.singular_values * f,
                      quaternions=gs.quaternions, colors=gs.colors, opacities=gs.opacities)
        gs, st[name]["hidden_pushed_%"] = _keep_hidden(gs, torch.where(fg_all, newz, torch.zeros_like(newz)),
                                                       n, w, h, f_px, zvis=newz)
        parts_extra.append(gs)
    if RING_FOLLOW > 0:  # E36-R: what SAM left just outside a mask (hair wisps, outline cells, SHARP's edge curtain)
        # stayed at its old depth while the object moved (normals front, part layers, order push): doubled strands and
        # speckle along the outline when turning.  Every cell within RING_FOLLOW of a moved object and in no mask takes
        # the object's local depth ratio, weighted by how close it is to the object's depth (1) vs the background's (0).
        fg_any = torch.zeros_like(z1, dtype=torch.bool)
        for mg in masks_g.values():
            fg_any |= mg
        ratio = newz / z1.clamp(min=1e-6)
        best_t = torch.zeros_like(z1)
        best_r = torch.ones_like(z1)
        kw = 2 * RING_FOLLOW + 3
        for name, mg in masks_g.items():
            if int(mg.sum()) < 50 or float((ratio[mg] - 1).abs().max()) < 1e-3:
                continue
            rext = _masked_smooth(ratio, mg.float(), kw)
            zloc = _masked_smooth(z1, mg.float(), kw)
            near = ~fg_any & _gdilate(mg, RING_FOLLOW) & torch.isfinite(rext) & (zloc > 0) & (zbg > 1.01 * zloc)
            t = ((zbg - z1) / (zbg - zloc).clamp(min=1e-6)).clamp(0, 1)
            t = torch.where(near, t, torch.zeros_like(t))
            win = t > best_t
            best_t = torch.where(win, t, best_t)
            best_r = torch.where(win, rext, best_r)
        follow = best_t > 0
        newz = torch.where(follow, z1 * (1 + best_t * (best_r - 1)), newz)
        st["ring_follow_cells"] = int(follow.sum())
    if OUTLINE_FOLLOW > 0:  # E36-O
        R = OUTLINE_FOLLOW
        fg_any = torch.zeros_like(z1, dtype=torch.bool)
        for mg in masks_g.values():
            fg_any |= mg
        ratio = newz / z1.clamp(min=1e-6)
        col = g.colors[0, :hw].view(n, n, 3).mean(-1)
        bgm = ~_gdilate(fg_any, R + 2)
        lum_bg = _masked_smooth(col, bgm.float(), 4 * R + 9)
        dark = torch.isfinite(lum_bg) & (col < lum_bg - 0.12)
        ring = ~fg_any
        cnt = torch.zeros_like(z1)
        best_z = torch.full_like(z1, float("inf"))
        best_r = torch.ones_like(z1)
        for name, mg in masks_g.items():
            if int(mg.sum()) < 50:
                continue
            near = ring & _gdilate(mg, R)
            cnt += near.float()
            zl = _masked_smooth(newz, mg.float(), 2 * R + 3)
            rl = _masked_smooth(ratio, mg.float(), 2 * R + 3)
            win = near & torch.isfinite(zl) & (zl < best_z)
            best_z = torch.where(win, zl, best_z)
            best_r = torch.where(win, rl, best_r)
        take = ring & torch.isfinite(best_z) & ((cnt >= 2) | ((cnt == 1) & dark))
        newz = torch.where(take, z1 * best_r, newz)
        st["outline_follow_cells"] = int(take.sum())
    k = (newz / z1.clamp(min=1e-6)).flatten().repeat(2)
    if DRAWN_AT:  # E36-B: an object's Gaussian drawn outside every object's outline is background there
        mu = g.mean_vectors[0]
        zc = mu[:, 2].clamp(min=1e-6)
        gx = torch.floor((f_px * mu[:, 0] / zc + w / 2) * n / w).long()
        gy = torch.floor((f_px * mu[:, 1] / zc + h / 2) * n / h).long()
        inside = (mu[:, 2] > 1e-6) & (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n)
        kc = (newz / z1.clamp(min=1e-6)).flatten()
        dcell = gy.clamp(0, n - 1) * n + gx.clamp(0, n - 1)
        kd = kc[dcell]
        # only an object's own Gaussians drawn outside its outline (1 cell of slack): the rest keep their cell's move
        off = torch.zeros_like(inside)
        fg_draw = torch.zeros_like(z1, dtype=torch.bool)
        for mg in masks_g.values():
            fg_draw |= _gdilate(mg, 1)
        for mg in masks_g.values():
            own = mg.flatten().repeat(2)
            off |= own & ~_gdilate(mg, 1).flatten()[dcell]
        off &= inside
        # ... and drawn on the background there: they go to the background's depth at that pixel (only ever pushed
        # back, never pulled forward)
        bgd = ~fg_draw.flatten()[dcell]
        kb = zbg.flatten()[dcell] / zc
        push = off & bgd & (kb > k)
        k = torch.where(push, kb, k)
        st["drawn_at_changed"] = int(push.sum())
    g2 = _scaled(g, k)
    if any_relief:
        moved = torch.nonzero((k - 1).abs() > 1e-3)[:, 0]
        if moved.numel():
            g2, st["needles_cut"] = _flatten_needles(g2, moved)
    # the photo frame: grid border + letterbox bars (illustrations with black bands)
    col = g.colors[0, :n * n].view(n, n, 3).mean(-1)
    bars = torch.zeros(n, n, dtype=torch.bool, device=col.device)
    bars[(col < 0.03).float().mean(1) > 0.97, :] = True
    bars[:, (col < 0.03).float().mean(0) > 0.97] = True
    bars[:1] = bars[-1:] = True
    bars[:, :1] = bars[:, -1:] = True
    frame = _gdilate(bars, 10)
    back = None
    for name, zb in shells.items():
        mg = masks_g[name]
        # the back of the body only: thin protrusions (hair strands) have no inside and their outline colours are
        # mixed with the background -> grey smudges behind them
        body = F.max_pool2d((-F.max_pool2d(-mg.float()[None, None], 7, 1, 3)), 7, 1, 3)[0, 0] > 0.5
        body &= ~_gdilate(~mg, 2)
        # where the photo frame cuts the object there is no silhouette, only more body -> no shell there
        # (it slid out below the frame as a dark smear)
        body &= ~frame
        # a side view only uncovers a band along the true silhouette (not where the frame cuts the object, not
        # inside): the rest of the shell is never seen from the orbit and only smears when it is
        sil = mg & _gdilate(~mg & ~frame, 1)
        body &= _gdilate(sil, 16)
        idx = torch.nonzero(body.flatten())[:, 0]
        if idx.numel() == 0:
            continue
        gb = lf_subset(g, idx)
        kb = (zb.flatten()[idx] / z1.flatten()[idx].clamp(min=1e-6))
        gb = _scaled(gb, kb)
        # outline cells are mixed with the background (white around the hair -> grey patches once darkened):
        # the shell takes the colour of the object's inside, spread outwards, and is only slightly darker
        col = g.colors[0, :hw].view(n, n, 3)
        inner = mg & ~_gdilate(~mg, 3)
        if int(inner.sum()) > 20:
            cs = torch.stack([_masked_smooth(col[..., c], inner.float(), 9) for c in range(3)], -1)
            cs = torch.where(inner[..., None], col, cs)
            cs = torch.where(torch.isfinite(cs) & (F.avg_pool2d(inner.float()[None, None], 9, 1, 4)[0, 0, ..., None]
                                                   > 0), cs, col)
        else:
            cs = col
        # SHARP's soft / outline Gaussians are large; pushed back they smear far beyond the silhouette (seen from
        # the side) -> clamp every shell Gaussian to ~2 grid cells at its new depth
        cell = 2.0 * max(w, h) / n / f_px * gb.mean_vectors[0, :, 2:3]
        sv = torch.minimum(gb.singular_values, cell[None])
        gb = type(gb)(mean_vectors=gb.mean_vectors, singular_values=sv, quaternions=gb.quaternions,
                      colors=(cs.reshape(-1, 3)[idx] * 0.9)[None], opacities=gb.opacities)
        if SIDE_GEN and refine_ctx is not None and name in refine_ctx["prompts"]:
            import side_refine as sr
            idx_f = torch.nonzero(mg.flatten())[:, 0]
            front = lf_subset(_scaled(g, (newz / z1.clamp(min=1e-6)).flatten().repeat(2)), idx_f)
            tag = f"{'_'.join(f'{d:g}' for d in SIDE_DEG)}_s{SIDE_STRENGTH:g}_{NORMAL_SRC or 'circle'}_g{NORMAL_GAIN:g}"
            gb, st[name]["side_gen"] = sr.refine(
                front, gb, 0.0, 0.0, w, h, f_px, *refine_ctx["prompts"][name], strength=SIDE_STRENGTH,
                cams=sr.object_cams(front, SIDE_DEG), cache=refine_ctx["cache"] / f"shellside_{name}_{tag}.npz",
                debug=refine_ctx.get("debug", lambda k: None)(name))
        back = gb if back is None else lf_concat(back, gb)
    for gs in extra_parts:
        if __import__("os").environ.get("DEBUG_NO_SIDES") == "1":
            break
        back = gs if back is None else lf_concat(back, gs)
    for gs in parts_extra:
        back = gs if back is None else lf_concat(back, gs)
    if SIDE_GEN:
        g2, st["edge_streaks"] = _shrink_streaks(g2, fg_all, n, w, h, f_px)
    return g2, back, st


def _shrink_streaks(g, fg: torch.Tensor, n: int, w: int, h: int, f_px: float, band: int = 3):
    """E36-S2: at object outlines SHARP's Gaussians are long along the viewing ray (they bridge the depth jump to
    the background); seen from the side they are the streaky 'sides'.  Their axis along the ray is cut to ~2 grid
    cells: from the input camera that axis projects to almost a point, so the photo view barely changes, and the
    object's own back shell becomes its side."""
    from sharp.utils.linalg import rotation_matrices_from_quaternions as rq
    edge = (fg & _gdilate(~fg, band)) | (~fg & _gdilate(fg, band))
    idx = torch.nonzero(edge.flatten().repeat(g.mean_vectors.shape[1] // (n * n)))[:, 0]
    if idx.numel() == 0:
        return g, {}
    mu = g.mean_vectors[0, idx]
    R = rq(g.quaternions[0, idx])
    ray = mu / mu.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    al = (R * ray[:, :, None]).sum(1).abs()  # |cos| between each axis (column) and the ray
    j = al.argmax(-1, keepdim=True)
    sv = g.singular_values[0, idx]
    cur = sv.gather(1, j)
    cell = 2.0 * max(w, h) / n / f_px * mu[:, 2:3]
    hit = (al.gather(1, j) > 0.7) & (cur > cell)
    new = sv.scatter(1, j, torch.where(hit, cell, cur))
    svs = g.singular_values.clone()
    svs[0, idx] = new
    return type(g)(mean_vectors=g.mean_vectors, singular_values=svs, quaternions=g.quaternions, colors=g.colors,
                   opacities=g.opacities), {"cut": int(hit.sum()), "edge_gaussians": int(idx.numel())}


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(x[None, None], 2 * r + 1, 1, r, count_include_pad=False)[0, 0]


def soft_alpha(m: np.ndarray, img: np.ndarray, r: int, eps: float = 2e-3) -> torch.Tensor:
    """Guided filter (He et al.) of a hard mask with the picture as guide: SAM's masks come from a 256 x 256 map
    (stair-stepped, cut through hair and fur); the filtered alpha follows the picture's own edges and is
    fractional where hair / fur / line art blends into the background."""
    I = torch.from_numpy(img).float().cuda().mean(-1) / 255
    p = torch.from_numpy(np.ascontiguousarray(m)).float().cuda()
    mI, mp = _box(I, r), _box(p, r)
    a = (_box(I * p, r) - mI * mp) / (_box(I * I, r) - mI * mI + eps)
    b = mp - a * mI
    return (_box(a, r) * I + _box(b, r)).clamp(0, 1)


def soft_edges(g, fg: np.ndarray, img: np.ndarray, plate: np.ndarray, n: int, band: int = 2):
    """E29 soft matted edges for the photo's own object cells (both layers): near the outline opacity follows the
    filtered alpha and the colour has the background share taken out (c = (c_seen - (1-a) c_bg) / a), so the
    old background does not ride along as a light / dark rim when the object moves over a new one."""
    r = max(2, round(0.004 * max(fg.shape)))
    al = soft_alpha(fg, img, r)
    a = F.interpolate(al[None, None], size=(n, n), mode="area")[0, 0]
    fgg = _grid(fg, n)
    edge = fgg & _gdilate(~fgg, band)
    a = torch.where(edge, a.clamp(0.15, 1.0), torch.ones_like(a))
    src = img if plate is None else plate
    bg = torch.from_numpy(np.ascontiguousarray(src)).float().cuda().permute(2, 0, 1)[None] / 255
    bg = F.interpolate(bg, size=(n, n), mode="area")
    if plate is None:  # no clean plate (glass path): the colours just outside the object, spread inwards
        out = (~_gdilate(fgg, 1)).float()[None, None]
        acc, done = bg.clone(), out[0, 0] > 0.5
        for k in (5, 11, 23, 47):
            num = F.avg_pool2d(bg * out, k, 1, k // 2, count_include_pad=False)
            den = F.avg_pool2d(out, k, 1, k // 2, count_include_pad=False)
            new = (den[0, 0] > 1e-3) & ~done
            acc[0][:, new] = (num / den.clamp(min=1e-6))[0][:, new]
            done |= new
        bg = acc
    bg = bg[0].permute(1, 2, 0).reshape(-1, 3)
    bg = torch.where(bg <= 0.04045, bg / 12.92, ((bg + 0.055) / 1.055) ** 2.4)
    hw = n * n
    col, op = g.colors.clone(), g.opacities.clone()
    af = a.flatten()
    for sl_ in (slice(0, hw), slice(hw, 2 * hw)):
        c = col[0, sl_]
        col[0, sl_] = torch.where(af[:, None] < 1, ((c - (1 - af[:, None]) * bg) / af[:, None]).clamp(0, 1), c)
        op[0, sl_] = op[0, sl_] * af
    st = {"edge_cells": int(edge.sum()), "mean_alpha_on_edge": round(float(a[edge].mean()), 3) if bool(edge.any()) else None}
    return type(g)(mean_vectors=g.mean_vectors, singular_values=g.singular_values, quaternions=g.quaternions,
                   colors=col, opacities=op), st


def _flatten_needles(g, sel: torch.Tensor, ratio: float = 1.5):
    """E31: SHARP bridges depth steps inside an object (chin -> neck) with Gaussians stretched along the viewing
    ray.  Once relief moves the two sides of the step, those needles stick out of the surface and turn into
    horizontal smears when the view turns (rooftop).  For the selected Gaussians, any axis pointing mostly along the
    view (|z| > 0.7) is cut to `ratio` x the larger of the other two axes."""
    q = F.normalize(g.quaternions[0, sel], dim=-1)
    w_, x, y, z = q.unbind(-1)
    Rz = torch.stack([2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)], -1)  # row 2 of R
    s = g.singular_values[0, sel].clone()
    along = Rz.abs() > 0.7
    for i in range(3):
        others = torch.stack([s[:, j] for j in range(3) if j != i], -1).max(-1).values
        s[:, i] = torch.where(along[:, i], torch.minimum(s[:, i], ratio * others), s[:, i])
    sv = g.singular_values.clone()
    sv[0, sel] = s
    return type(g)(mean_vectors=g.mean_vectors, singular_values=sv, quaternions=g.quaternions, colors=g.colors,
                   opacities=g.opacities), int((along & (g.singular_values[0, sel] > s + 1e-9)).any(-1).sum())


def _keep_hidden(gs, zf: torch.Tensor, n: int, w: int, h: int, f_px: float, margin: float = 0.01,
                 zvis: torch.Tensor | None = None):
    """E31: a generated (hidden) Gaussian must be hidden with its whole footprint, not only its centre: with the
    real relief the front curves away and wide side splats showed through it as a white veil over the girl's
    hair and the dog's eye.  Size capped to 1.5 grid cells at its depth, then pushed (along its ray) behind the
    farthest front depth under its footprint."""
    m = gs.mean_vectors[0]
    Z = m[:, 2].clamp(min=1e-6)
    cellz = max(w, h) / n / f_px * Z
    sv = torch.minimum(gs.singular_values[0], 1.5 * cellz[:, None])
    u = f_px * m[:, 0] / Z + w / 2
    v = f_px * m[:, 1] / Z + h / 2
    j = (u / (w / n)).long().clamp(0, n - 1)
    i = (v / (h / n)).long().clamp(0, n - 1)
    r = (3 * sv.max(-1).values * f_px / Z / (min(w, h) / n)).ceil().clamp(1, 6).long()
    floor = torch.zeros_like(Z)
    for rr in range(1, 7):
        zm = F.max_pool2d(zf[None, None], 2 * rr + 1, 1, rr)[0, 0]
        sel = r == rr
        floor[sel] = zm[i[sel], j[sel]]
    if zvis is not None:  # E34: and behind whatever the photo shows at its centre (Middlebury Lampshade1: the box's
        # generated part came out in front of the lampshade that hides it, as dark speckles on the lampshade)
        floor = torch.maximum(floor, zvis[i, j])
    k = torch.where(Z < floor * (1 + margin), floor * (1 + margin) / Z, torch.ones_like(Z))
    return type(gs)(mean_vectors=gs.mean_vectors * k[None, :, None], singular_values=(sv * k[:, None])[None],
                    quaternions=gs.quaternions, colors=gs.colors, opacities=gs.opacities), \
        round(100 * float((k > 1).float().mean()), 1)


def push_background_behind(g, fg: torch.Tensor, n: int, w: int, h: int, f_px: float, margin: float = 0.01):
    """E31: the photo's own background cells (both layers) must stay behind every object cell their footprint
    covers.  Once objects get real depth (TRELLIS relief, moved back behind the one in front) their outlines go
    deeper than SHARP put the background next to them, and the wide soft background Gaussians then lay a white
    veil over the object (input view PSNR 27 -> 23 on NIKKE).  Moving along the viewing rays keeps the view."""
    hw = n * n
    z = g.mean_vectors[0, :2 * hw, 2].view(2, n, n)
    zobj = torch.where(fg, z.max(0).values, torch.zeros_like(z[0]))
    sig = g.singular_values[0, :2 * hw].max(-1).values.view(2, n, n)
    cell = min(w, h) / n
    r_cells = 3 * sig * f_px / z.clamp(min=1e-6) / cell
    wins = (1, 4, 13, 40)
    floor = torch.zeros_like(z)
    for j, rr in enumerate(wins):
        zm = F.max_pool2d(zobj[None, None], 2 * rr + 1, 1, rr)[0, 0]
        sel = (r_cells > (wins[j - 1] if j else -1)) if j < len(wins) - 1 else (r_cells > wins[j - 1])
        if j < len(wins) - 1:
            sel &= r_cells <= rr
        floor = torch.where(sel, zm[None].expand_as(z) * (1 + margin), floor)
    bg = ~fg[None].expand_as(z)
    k = torch.where(bg & (z < floor), floor / z.clamp(min=1e-6), torch.ones_like(z))
    kk = torch.ones(g.mean_vectors.shape[1], device=z.device)
    kk[:2 * hw] = k.flatten()
    return _scaled(g, kk), round(100 * float((k > 1).float().mean()), 2)


def lf_subset(g, idx):
    import lift_fill as lf
    return lf.subset(g, idx)


def lf_concat(a, b):
    import lift_fill as lf
    return lf.concat(a, b)


CAPTURE: dict | None = None  # set to {} to receive per-object depths from build()


@torch.no_grad()
def _redraw_hidden(stem: str, name: str, L2: np.ndarray, hid: np.ndarray, slug: str) -> tuple[np.ndarray, dict]:
    """E36-H: SDXL inpainting over the hidden part pixels of one object (crop around them, long side 1024), the
    composite as conditioning (open_px 0: refine, do not invent from grey); cached per object and strength."""
    import side_refine as sr
    import sdxl_fill as sx
    cp_ = CACHE / slug / f"hidden_{name}_s{HIDDEN_REDRAW:g}.png"
    Hk, Wk = hid.shape
    ys, xs = np.nonzero(hid)
    st = {"strength": HIDDEN_REDRAW, "hidden_px": int(hid.sum())}
    if len(xs) == 0:
        return L2, st
    if cp_.exists():
        R = np.array(Image.open(cp_).convert("RGB").resize((Wk, Hk), Image.LANCZOS))
        st["cached"] = True
    else:
        mg = round(0.04 * max(Wk, Hk))
        x0, x1 = max(0, xs.min() - mg), min(Wk, xs.max() + 1 + mg)
        y0, y1 = max(0, ys.min() - mg), min(Hk, ys.max() + 1 + mg)
        spec = json.loads((SEG / spec_name(stem)).read_text())
        o = next(o for o in spec["objects"] if o["name"] == name)
        pr, neg = sr.prompt_for(o, spec)
        m = sx.clean_mask(hid[y0:y1, x0:x1], grow=2) & _dilate_np(hid[y0:y1, x0:x1], 3)
        out = sx.sdxl_raw(L2[y0:y1, x0:x1], m, pr, long=1024, strength=HIDDEN_REDRAW, open_px=0, neg=neg)
        sx.release()
        R = L2.copy()
        R[y0:y1, x0:x1] = out
        cp_.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(R).save(cp_)
        st.update(prompt=pr, box=[int(x0), int(y0), int(x1), int(y1)])
    out = np.where(hid[..., None], R, L2).astype(np.uint8)
    Image.fromarray(np.concatenate([L2, out], 1)).resize((2 * 960, round(960 * Hk / Wk))).save(
        ROOT / "work" / "demo" / f"hiddenredraw_{slug}_{name}_s{HIDDEN_REDRAW:g}.jpg", quality=85)
    return out, st


def _part_layers(model, stem: str, img: np.ndarray, masks: dict, crop, n: int, w: int, h: int, f_px: float,
                 slug: str) -> tuple[dict, dict]:
    """E36-L: for every object with a See-through result -> {name: visible part depth grid, hidden-layer Gaussians
    (SHARP on the photo with the hidden parts drawn in) and their relative depth}.  tools/parts_layers.py."""
    import parts_layers as pl
    out, st = {}, {}
    sc = 1920 / max(w, h)
    Wk, Hk = round(w * sc), round(h * sc)
    rs = lambda m: np.array(Image.fromarray(crop(m)).resize((Wk, Hk), Image.NEAREST))  # noqa: E731

    def cell_mean(v: np.ndarray, valid: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.where(valid, v, 0).astype(np.float32)).cuda()[None, None]
        c = torch.from_numpy(valid.astype(np.float32)).cuda()[None, None]
        num, den = F.interpolate(t, size=(n, n), mode="area")[0, 0], F.interpolate(c, size=(n, n), mode="area")[0, 0]
        return torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.full_like(num, float("nan")))

    for name in masks:
        pp = pl.load(stem, name, Wk, Hk, (img.shape[1], img.shape[0]))
        if not pp:
            continue
        L = pl.stack(pp)
        gm = rs(masks[name])
        oth = np.zeros_like(gm)
        for k2, m2 in masks.items():
            if k2 != name:
                oth |= rs(m2)
        has1, has2 = np.isfinite(L["d1"]), np.isfinite(L["d2"])
        hidA = gm & has2                                                         # the part behind the visible one
        hidB = _dilate_np(gm, round(0.03 * max(Wk, Hk))) & oth & ~gm & has1      # own parts under another object
        hid = hidA | hidB
        dh = np.where(hidA, L["d2"], np.where(hidB, L["d1"], 0.0))
        ch = np.where(hidA[..., None], L["c2"], L["c1"])
        base = np.array(Image.fromarray(img).resize((Wk, Hk), Image.LANCZOS))
        L2 = np.where(hid[..., None], ch, base).astype(np.uint8)
        if HIDDEN_REDRAW > 0:  # E36-H: the hidden parts as See-through paints them are a pale low-res sketch (640 px
            # for the whole character); turning shows them in every gap between parts.  Redrawn by SDXL inside the
            # hidden region only, conditioned on the whole composite (layout and colours kept), photo pixels untouched.
            L2, s_r = _redraw_hidden(stem, name, L2, hid, slug)
            st.setdefault("redraw", {})[name] = s_r
        Image.fromarray(np.concatenate([base, L2], 1)).resize((2 * 960, round(960 * Hk / Wk))).save(
            ROOT / "work" / "demo" / f"parts_{slug}_{name}.jpg", quality=85)
        gH = core.predict(model, np.array(Image.fromarray(L2).resize((img.shape[1], img.shape[0]), Image.LANCZOS)), f_px)
        dv = cell_mean(L["d1"], gm & has1)
        dhg = cell_mean(dh, hid)
        idx = torch.nonzero(torch.isfinite(dhg).flatten())[:, 0]
        gs = lf_subset(gH, idx)
        s_ = {"tags": L["tags"], "hidden_cells": int(idx.numel()), "hidden_px_%": round(100 * float(hid.mean()), 1),
              "under_other_px_%": round(100 * float(hidB.mean()), 1)}
        out[name] = {"dv": dv, "dh": dhg.flatten()[idx], "g": gs, "zH": gs.mean_vectors[0, :, 2].clone(), "st": s_}
        st[name] = s_
        del gH, L
        torch.cuda.empty_cache()
    return out, st



_GF = ("mean_vectors", "singular_values", "quaternions", "colors", "opacities")


def _separate(model, g_O, img, Cc, masks, crop, n, w, h, f_px, fgO, bgO):
    """E36-X: per-object and background SHARP passes merged on the photo grid (see SEPARATE)."""
    hw = n * n
    plate = np.array(Image.fromarray(Cc).resize((w, h), Image.LANCZOS))
    zO = g_O.mean_vectors[0, :hw, 2].view(n, n)
    out = {f: getattr(g_O, f).clone() for f in _GF}
    st = {}

    def run(im, cells, name, keep_color=False):
        g = core.predict(model, im, f_px, w / 2, h / 2)
        z = g.mean_vectors[0, :hw, 2].view(n, n)
        k = float(torch.exp((zO.log() - z.log())[bgO].median()))
        g = _scaled(g, torch.full((g.mean_vectors.shape[1],), k, device=z.device))
        idx = torch.nonzero(torch.cat([cells.flatten(), cells.flatten()]))[:, 0]
        for f in _GF:
            if keep_color and f == "colors":
                continue
            out[f][0, idx] = getattr(g, f)[0, idx]
        st[name] = {"k": round(k, 4), "cells": int(cells.sum()),
                    "dz_med": round(float((z * k / zO)[cells].median()), 4) if cells.any() else None}
        del g
        torch.cuda.empty_cache()

    full = {}
    for name, m in masks.items():
        full[name] = np.array(Image.fromarray(crop(m)).resize((w, h), Image.NEAREST))
    union = np.zeros((h, w), bool)
    for m in full.values():
        union |= m
    r = int(SEP_RING)
    if r > 0:  # background alone: every object replaced by the plate
        ring = _gdilate(fgO, r) & ~fgO
        run(np.where(union[..., None], plate, img), ring, "_background", keep_color=SEP_RING_COLOR == "photo")
    for name, m in full.items():  # each object alone on the plate
        run(np.where(m[..., None], img, plate), _grid(crop(masks[name]), n), name)
    return type(g_O)(**out), st

def build(model, stem: str, img: np.ndarray, g_O, w: int, h: int, f_px: float, regen: bool = False,
          thick: bool = True, volume: bool = False, use_trellis: bool = False):
    """Returns (scene, surface centres for hole masks, stats)."""
    import lift_fill as lf
    P = prepare(stem, img, regen)
    E, C, masks = P["E"], P["C"], P["masks"]
    px, py, ws, hs, s = P["px"], P["py"], P["ws"], P["hs"], P["s"]
    fw = f_px * s
    g_E = core.predict(model, E, fw)
    g_C = core.predict(model, C, fw)
    N = g_O.mean_vectors.shape[1]
    hw = N // 2
    n = int(round(hw ** 0.5))
    zO = g_O.mean_vectors[0, :hw, 2].view(n, n)
    zE = g_E.mean_vectors[0, :hw, 2].view(n, n)
    zC = g_C.mean_vectors[0, :hw, 2].view(n, n)
    st_flat = {}
    _style = json.loads((SEG / spec_name(stem)).read_text()).get("style", "")
    if FLAT_TEST and _style.startswith("photo"):  # E34: objects with no depth step along their outline are flat
        # (prints, patterns): SHARP's surface.  Photos only: SHARP is trained on photos, its depth steps are evidence
        # there; on an illustration it often has none where the objects are real (NIKKE: white dog 0.007, girl 0.147)
        so = {k: round(stands_out(zO, _grid(m[py:py + hs, px:px + ws], n)), 3) for k, m in masks.items()}
        flat = [k for k, v in so.items() if v < FLAT_THRESH]
        masks = {k: v for k, v in masks.items() if k not in flat}
        st_flat = {"standout": so, "flat": flat}
    # masks on the photo's grid (crop of the extended canvas) and on the extended grid
    fg_E_img = np.zeros(E.shape[:2], bool)
    for m in masks.values():
        fg_E_img |= m
    crop = lambda m: m[py:py + hs, px:px + ws]  # noqa: E731
    fgO = _grid(crop(fg_E_img), n)
    fgE = _grid(fg_E_img, n)
    bgO = ~_gdilate(fgO, 3)
    if SEPARATE:  # E36-X
        g_O, st_sep = _separate(model, g_O, img, crop(C), masks, crop, n, w, h, f_px, fgO, bgO)
        zO = g_O.mean_vectors[0, :hw, 2].view(n, n)
        st_flat = {**st_flat, "separate": st_sep}
    # depth alignment of E and C to O on background cells inside the photo
    zE_on = _sample_on_photo(zE.log(), n, ws, hs, px, py)
    zC_on = _sample_on_photo(zC.log(), n, ws, hs, px, py)
    kE = float(torch.exp((zO.log() - zE_on)[bgO].median()))
    kC = float(torch.exp((zO.log() - zC_on)[bgO].median()))
    # ---- characters from O (both layers; layer 2 only where it hugs layer 1: farther = background guess)
    z2 = g_O.mean_vectors[0, hw:, 2].view(n, n)
    keep1 = fgO.clone()
    op1 = g_O.opacities[0, :hw].view(n, n)
    keep2 = fgO & ((z2 <= 1.15 * zO) | (op1 < 0.9))   # ...or where layer 1 lets it show (gap between legs)
    # background from O, and the edge band only where it sits at background depth (no mid-depth curtain)
    band = _gdilate(fgO, 3) & ~fgO
    zCa = torch.exp(zC_on) * kC
    keep1 |= bgO | (band & ((zO >= 0.9 * zCa) | KEEP_BAND))  # E34 KEEP_BAND: keep SHARP's edge curtain too
    keep2 |= bgO | (band & ((z2 >= 0.9 * zCa) | KEEP_BAND))
    st = {"kE": round(kE, 4), "kC": round(kC, 4), "fg_photo_%": round(100 * float(fgO.float().mean()), 2), **st_flat}
    g_src = g_O
    extra = None
    objs = json.loads((SEG / spec_name(stem)).read_text())["objects"]
    THICK = {o["name"]: float(o["thick"]) for o in objs if "thick" in o}  # per-object factor ("thick": 0 = none)
    zfill = fill_depth(torch.maximum(zO, z2), bgO)
    back = None
    if volume:  # E21: per-object form + order (replaces the extruded sides)
        specs = {o["name"]: {**({"shape": "planar"} if o.get("rest") else {}), **o.get("shape3d", {})} for o in objs}
        tr = None
        if use_trellis:  # E25: objects TRELLIS generated (tools/trellis_objects.py)
            from compare_page import slug
            cdir = CACHE / slug(stem)
            info = json.loads((cdir / "info.json").read_text())
            import trellis_fit as tf
            tr = {k: tf.inputs_for(cdir, k, m, E, info) for k, m in masks.items()
                  if (cdir / f"trellis_{k}.npz").exists()}
        rctx = None
        if use_trellis and tr:  # E29: refine the generated sides at the extreme views (tools/side_refine.py)
            import lift_fill as lf
            import side_refine as sr
            focus, ang = lf.orbit_params(g_O, w, h, f_px)
            spec_all = json.loads((SEG / spec_name(stem)).read_text())
            rctx = {"focus": focus, "ang": ang, "cache": cdir,
                    "prompts": {o["name"]: sr.prompt_for(o, spec_all) for o in objs if o["name"] in tr},
                    "debug": lambda k: ROOT / "work" / "demo" / f"siderefine_{slug(stem)}_{k}"}
        if SIDE_GEN and rctx is None:
            import side_refine as sr
            from compare_page import slug
            spec_all = json.loads((SEG / spec_name(stem)).read_text())
            rctx = {"cache": CACHE / slug(stem), "prompts": {o["name"]: sr.prompt_for(o, spec_all) for o in objs},
                    "debug": lambda k: ROOT / "work" / "demo" / f"sidegen_{slug(stem)}_{k}"}
        nrm = None
        if NORMAL_SRC:  # E36-S2
            import amodal
            import normals as nm
            from compare_page import slug
            mp = {k: np.array(Image.fromarray(crop(m)).resize((img.shape[1], img.shape[0]), Image.NEAREST))
                  for k, m in masks.items()}
            nmap, st["normals"] = nm.for_objects(img, mp, NORMAL_SRC, {o["name"] for o in objs if amodal.is_person(o)},
                                                 CACHE / slug(stem))
            nrm = {k: nm.to_grid(v, n) for k, v in nmap.items()}
        prt = None
        if PARTS_SRC:  # E36-L
            from compare_page import slug
            prt, st["parts"] = _part_layers(model, stem, img, masks, crop, n, w, h, f_px, slug(stem))
        g_O, back, st["shape"] = shape_objects(g_O, {k: _grid(crop(m), n) for k, m in masks.items()}, specs,
                                               n, w, h, f_px, zfill, trellis=tr, refine_ctx=rctx, normals=nrm,
                                               parts=prt)
        g_src = g_O
        thick = False
        if RELIEF and __import__("os").environ.get("BG_PUSH", "0") == "1":  # off: rooftop 31.6 -> 28.3 dB
            g_src, st["bg_pushed_%"] = push_background_behind(g_src, fgO, n, w, h, f_px)
        if SOFT:
            g_src, st["soft_edges"] = soft_edges(g_src, crop(fg_E_img), crop(E), crop(C), n)
    if thick:  # per-object side faces (E16) from the segmentation masks
        from thickness import extrude_sides
        obj_id = torch.full((n, n), -1, dtype=torch.long, device=zO.device)
        rel = []
        items = sorted(masks.items(), key=lambda kv: -kv[1].sum())
        for j, (name, m) in enumerate(items):
            mg = _grid(crop(m), n)
            obj_id[mg] = j
            ys, xs = np.nonzero(crop(m))
            size = min(np.ptp(xs) + 1, np.ptp(ys) + 1) / s if len(xs) else 0
            rel.append(min(0.25, 0.8 * size / f_px) * THICK.get(name, 1.0))
        g_src, side, st_t = extrude_sides(g_O, w, h, f_px, obj_id=obj_id,
                                          obj_rel_t=torch.tensor(rel, device=zO.device, dtype=torch.float32))
        extra = torch.arange(N, g_src.mean_vectors.shape[1], device=zO.device)
        st["sides"] = int(extra.numel())
    idx_O = torch.nonzero(torch.cat([keep1.flatten(), keep2.flatten()]))[:, 0]
    if extra is not None:
        idx_O = torch.cat([idx_O, extra])
    parts = [lf.subset(g_src, idx_O)]
    if back is not None:
        parts.append(back)
        st["back_shell"] = int(back.mean_vectors.shape[1])
    # ---- characters outside the photo: E's Gaussians in the masks, outside the photo rectangle
    W, H = ws + 2 * px, hs + 2 * py
    c = (torch.arange(n, device=zO.device) + 0.5) / n
    U, V = torch.meshgrid(c * W, c * H, indexing="xy")
    outF = (U < px) | (U >= px + ws) | (V < py) | (V >= py + hs)
    zE2 = g_E.mean_vectors[0, hw:, 2].view(n, n)
    selE = torch.cat([(fgE & outF).flatten(), (fgE & outF & (zE2 <= 1.15 * zE)).flatten()])
    # E34: one global ratio leaves a depth step where the photo ends (Bowling2: the ball continues outside the
    # frame nearer / farther than inside, and the background shows through the seam).  Outside the photo the
    # ratio is the local one at the nearest photo edge point, fading to the global one with the distance.
    fE = torch.ones((n, n), device=zO.device)
    fC = torch.ones((n, n), device=zO.device)
    if BORDER_ALIGN > 0:
        # per class: an object at the edge must not pull the background outside to its own depth
        cls = fgO if BORDER_CLASS else torch.ones_like(fgO)
        rE, rC = zO.log() - zE_on - math.log(kE), zO.log() - zC_on - math.log(kC)
        LE = torch.where(cls, _masked_smooth(rE, cls, 9), _masked_smooth(rE, ~cls, 9) if BORDER_CLASS else 0)
        LC = _masked_smooth(rC, bgO, 9) if BORDER_CLASS else _masked_smooth(rC, cls, 5)
        if not BORDER_CLASS:
            LE = _masked_smooth(rE, cls, 5)
        Ub = U.clamp(px + 0.5 * ws / n, px + ws - 0.5 * ws / n)
        Vb = V.clamp(py + 0.5 * hs / n, py + hs - 0.5 * hs / n)
        gb = torch.stack([(Ub - px) / ws * 2 - 1, (Vb - py) / hs * 2 - 1], -1)[None]
        dist = torch.sqrt((U - Ub) ** 2 + (V - Vb) ** 2) / max(ws, hs)
        wgt = torch.exp(-dist / BORDER_ALIGN) * outF
        for L, f in ((LE, fE), (LC, fC)):
            Lb = F.grid_sample(L[None, None], gb, mode="nearest" if BORDER_CLASS else "bilinear",
                               align_corners=False)[0, 0]
            if BORDER_CLASS and L is LE:  # outside an object -> the object's ratio, outside background -> background's
                Lfg = F.grid_sample(_masked_smooth(rE, fgO, 9)[None, None], gb, mode="nearest", align_corners=False)[0, 0]
                Lbg = F.grid_sample(_masked_smooth(rE, bgO, 9)[None, None], gb, mode="nearest", align_corners=False)[0, 0]
                Lb = torch.where(fgE, Lfg, Lbg)
            f.copy_(torch.exp((wgt * Lb).clamp(-0.4, 0.4)))
        st["border_fE"] = [round(float(fE[outF].min()), 3), round(float(fE[outF].max()), 3)]
    gE = _scaled(g_E, kE * fE.flatten().repeat(2))
    parts.append(lf.subset(gE, torch.nonzero(selE)[:, 0]))
    # ---- background plate: all of C, 1 % behind O, never in front of a character
    # a global ratio is not enough: locally C can come out in front of O (it was the generated person in
    # grey covering the photo's own).  Inside the photo C goes 1 % behind the farthest O depth of the
    # cells around (both layers); outside, behind the character depth of E where a character is.
    kc = kC * fC.flatten().repeat(2)
    zc_all = g_C.mean_vectors[0, :, 2] * kc
    gx = (U - px) / ws * 2 - 1
    gy = (V - py) / hs * 2 - 1
    grid = torch.stack([gx, gy], -1)[None]
    zO = g_src.mean_vectors[0, :hw, 2].view(n, n)   # after shape_objects moved characters
    z2 = g_src.mean_vectors[0, hw:2 * hw, 2].view(n, n)
    zOk = torch.maximum(zO, torch.where(keep2, z2, zO))
    if CAPTURE is not None:  # E23 depth-layer table (tools/depth_layers.py): final front depth per object
        lab = torch.full((n, n), -1, dtype=torch.long, device=zO.device)
        names = list(masks)
        for j in reversed(range(len(names))):  # earlier (solid, sorted first) objects win overlaps
            lab[_grid(crop(masks[names[j]]), n)] = j
        CAPTURE.update(names=names, labels={o["name"]: o.get("label", o["name"]) for o in objs},
                       lab=lab.cpu().numpy(), z=zO.cpu().numpy(), bg=bgO.cpu().numpy())
    # behind a character C's own depth is a guess about generated content (SHARP put the boards that replaced
    # the bear right behind it): there the floor is the surrounding real background depth, spread inwards
    # (zfill, computed from the background cells above)
    near_fg = _gdilate(fgO, 3)
    # C's Gaussians can be far wider than O's (up to ~60 px): each one must sit behind the farthest O depth
    # under its whole footprint, or it covers a deeper O surface next to it (the gap between the bear's legs)
    sig = g_C.singular_values[0].max(-1).values * kC
    cell = min(w, h) / n
    r_cells = (3 * sig * f_px / zc_all.clamp(min=1e-6) / cell)
    wins = (1, 4, 13, 40, 121)
    lvl = torch.zeros_like(r_cells, dtype=torch.long)
    for j, rr in enumerate(wins[:-1]):
        lvl += (r_cells > rr).long()
    floor = torch.zeros_like(zc_all)
    # E34 OUT_BEHIND: just outside the photo the plate goes behind the photo's edge depth, so where SHARP's own
    # stretched edge Gaussians reach (small moves) they win; the generated plate shows only beyond them
    out_floor = torch.zeros_like(zOk)
    if OUT_BEHIND > 0:
        Ub = U.clamp(px + 0.5 * ws / n, px + ws - 0.5 * ws / n)
        Vb = V.clamp(py + 0.5 * hs / n, py + hs - 0.5 * hs / n)
        gb = torch.stack([(Ub - px) / ws * 2 - 1, (Vb - py) / hs * 2 - 1], -1)[None]
        dist = torch.sqrt((U - Ub) ** 2 + (V - Vb) ** 2) / max(ws, hs)
        zb = F.grid_sample(F.max_pool2d(zOk[None, None], 5, 1, 2), gb, mode="nearest", align_corners=False)[0, 0]
        out_floor = torch.where(outF & (dist < OUT_BEHIND), 1.01 * zb, out_floor)
    for j, rr in enumerate(wins):
        zm = F.max_pool2d(zOk[None, None], 2 * rr + 1, 1, rr)[0, 0]
        zf = torch.where(near_fg, torch.maximum(1.01 * zm, zfill), 1.01 * zm)
        on = F.grid_sample(zf[None, None], grid, mode="nearest", align_corners=False)[0, 0]
        # outside the photo C never comes in front of E's own (aligned) surface; kC can be far off when the plate
        # is mostly featureless (NIKKE: white fur, kC 0.06)
        fl = torch.where(~outF, on, torch.where(_gdilate(fgE, 3), 1.05, 1.0) * zE * kE * fE)
        fl = torch.maximum(fl, out_floor)
        sel = lvl == j
        floor[sel] = fl.flatten().repeat(2)[sel]
    # inside the photo, away from the characters, the photo's own Gaussians are enough: drop C there
    need = (outF | _gdilate(fgE, 12)).flatten().repeat(2)
    push = torch.where(zc_all < floor, floor / zc_all.clamp(min=1e-6), torch.ones_like(zc_all))
    parts.append(lf.subset(_scaled(g_C, kc * push), torch.nonzero(need)[:, 0]))
    st["plate_pushed_%"] = round(100 * float((push > 1).float().mean()), 2)
    if INVIEW_GUARD:
        parts[1:], st["inview_guard"] = inview_guard(parts[0], parts[1:], f_px, w, h)
    g = parts[0]
    for p in parts[1:]:
        g = lf.concat(g, p)
    st.update({"n_O": int(idx_O.numel()), "n_E_out": int(selE.sum()), "n_C": int(need.sum()),
               "objects": P.get("objects"), "gen_secs": P.get("gen_secs")})
    del g_E, g_C, gE
    torch.cuda.empty_cache()
    return g, g.mean_vectors[0], st


@torch.no_grad()
def main() -> int:
    import argparse
    import types

    from PIL import ImageDraw

    import compare_page as cp
    import lift_fill as lf
    import render_fill as rf
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--regen", nargs="?", const="all", default="", choices=["", "all", "plate"],
                    help="all: outpaint again too; plate: keep the outpainted canvas, redo masks + clean plate")
    ap.add_argument("--masks-only", action="store_true")
    args = ap.parse_args()
    meta = json.loads((cp.PHOTOS / "intrinsics.json").read_text())
    model = None
    global MASKS_ONLY
    MASKS_ONLY = args.masks_only
    for stem in args.photos:
        stem = next(k for k in meta if k.startswith(stem))
        if MASKS_ONLY:
            prepare(stem, np.array(Image.open(cp.PHOTOS / f"{stem}.png").convert("RGB")), args.regen or "plate")
            print(stem, "masks ->", f"results/demo/layered_{cp.slug(stem)}_masks.jpg", flush=True)
            continue
        m = meta[stem]
        img = np.array(Image.open(cp.PHOTOS / f"{stem}.png").convert("RGB"))
        h, w, f_px = m["h"], m["w"], float(m["f_px"])
        P = prepare(stem, img, args.regen)   # SDXL / SAM first, SHARP afterwards (16 GB)
        if model is None:
            model = core.load_model()
        g_O = core.predict(model, img, f_px)
        g, _, st = build(model, stem, img, g_O, w, h, f_px)
        focus, ang = lf.orbit_params(g_O, w, h, f_px)
        sc = 640 / max(w, h)
        Wr, Hr = round(w * sc), round(h * sc)
        K = core.intrinsics(f_px * sc, Wr / 2, Hr / 2)
        I = torch.eye(4, device="cuda")
        c0 = core.render(g_O, K, I, Wr, Hr)[0]
        c1 = core.render(g, K, I, Wr, Hr)[0]
        st["input_view_psnr_vs_sharp"] = round(float(-10 * torch.log10(((c0 - c1) ** 2).mean())), 2)
        rows = []
        for lab, gg in (("SHARP", g_O), ("layered", g)):
            tiles = []
            for yi in (0, len(cp.YAWS) - 1):
                t = Image.fromarray(rf.to_u8(core.render(gg, K, cp.cam(focus, ang, cp.YAWS[yi], 0.0), Wr, Hr)[0]))
                ImageDraw.Draw(t).text((6, 6), f"{lab} yaw {cp.YAWS[yi]:+.2f}", fill=(255, 0, 0))
                tiles.append(np.asarray(t))
            rows.append(np.concatenate(tiles, 1))
        sl = cp.slug(stem)
        Image.fromarray(np.concatenate(rows, 0)).save(ROOT / "work" / "demo" / f"layered_{sl}.jpg", quality=88)
        # steps: extended canvas with masks | clean plate
        E, C = P["E"].copy(), P["C"]
        for i, mk in enumerate(P["masks"].values()):
            col = np.array([(232, 37, 26), (30, 120, 255), (40, 180, 90), (240, 170, 0), (160, 60, 220)][i % 5])
            E[mk] = (0.55 * E[mk] + 0.45 * col).astype(np.uint8)
        ImageDraw.Draw(im := Image.fromarray(E)).rectangle([P["px"], P["py"], P["px"] + P["ws"], P["py"] + P["hs"]],
                                                         outline=(255, 255, 0), width=4)
        steps = np.concatenate([np.asarray(im), C], 1)
        Image.fromarray(steps).thumbnail((1800, 1800))
        st_img = Image.fromarray(steps)
        st_img.thumbnail((1800, 1800))
        st_img.save(ROOT / "work" / "demo" / f"layered_{sl}_steps.jpg", quality=85)
        print(stem, json.dumps(st, ensure_ascii=False), flush=True)
        del g, g_O
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
