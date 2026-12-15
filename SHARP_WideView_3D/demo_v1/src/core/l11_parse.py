"""L11 S0': the VLM reads the picture FIRST (one question, cached) and every later rule keys on its answer:
objects vs background surfaces (a surface is never removed by the inpainter and never straightened), shape class,
upright (stands along gravity in the real world -> its 3D axis is made parallel to gravity), focus, and what continues
beyond each frame edge (prompt per side for the margin fill).
"""
from __future__ import annotations

import json

import numpy as np

import l8_layers as L
import l11_camera as CAM
import l11_geom as GEO

OUT = L.ROOT / "work" / "fast_ext" / "l11" / "parse"

PARSE_ASK = """This photo will be turned into 3D and the camera will move a little sideways around it.
Look at it carefully and describe its content. Reply with only compact JSON (no indentation, one line per thing) in this form:
{"style": "photo" or "illustration",
 "things": [{"name": "...", "box": [x0, y0, x1, y1], "role": "object" or "surface", "shape": "...", "upright": true or false, "sharp": true or false}],
 "sides": {"left": "...", "right": "...", "top": "...", "bottom": "..."},
 "background": "...",
 "background_blur": "sharp" or "soft" or "strong"}
Rules:
- box: x0,y0,x1,y1 on a 0-1000 scale of the image width and height.
- role "object": a separate solid thing in front of what is behind it: animal, person, statue, food, cup, bottle, fruit, plant in a pot, machine and its distinct parts (pipe, housing, handle), pole, post, lamp, sign, furniture, vehicle. Include thin vertical things such as poles and posts. Up to 10 objects, biggest first; one entry for a group of many similar small things (leaves, stones).
- role "surface": a large continuous area that objects stand on or in front of: sky, wall, floor, ground, road, water, table top, counter, a mass of leaves or bushes that fills the view, curtain, distant scenery. Up to 5 surfaces.
- shape (for objects): flat-round (wheel, plate, dish, lid, clock face), flat-rect (sign, board, book, panel, screen), box (box, crate, cabinet, housing with flat faces), cylinder (can, bottle, cup, jar, column, pipe, pole, post), round-solid (fruit, ball, egg), organic (animal, person, hand, plant, flower, food pile, cloth), thin (rope, wire, rein, strap, stick, spoke), architecture (building, gate, roof, bridge). For surfaces write "surface".
- upright: true if the thing stands vertically in the real world (pole, post, pipe, column, bottle, can, cup, standing person or animal, tree trunk, wall, building); otherwise false.
- sharp: true if in sharp focus, false if blurred or out of focus.
- sides: a few words for what continues just beyond each edge of the photo.
- background: one short phrase for the scene behind the objects (e.g. "kitchen counter and sink", "park with trees and a road").
"""


def ask(stems, load_info, crop):
    """Phase A: one VLM question per photo (cached). load_info(stem) -> info; crop(info) -> (img, cx, cy)."""
    todo = []
    for stem in stems:
        info = load_info(stem)
        if not (OUT / info["slug"] / "parse.json").exists():
            todo.append(info)
    if not todo:
        return
    from m2_vlm import VLM
    v = VLM()
    for info in todo:
        img, _, _ = crop(info)
        txt, _ = v.ask([img], PARSE_ASK, think=False, max_new=2500)
        js = L._json_any(txt)
        if not isinstance(js, dict) or not js.get("things"):
            js = salvage(txt)
        js["_raw"] = txt
        od = OUT / info["slug"]
        od.mkdir(parents=True, exist_ok=True)
        (od / "parse.json").write_text(json.dumps(js, indent=1, ensure_ascii=False))
    del v
    import torch
    torch.cuda.empty_cache()
    L._trim()


def salvage(txt):
    """Truncated / malformed answer: keep every complete flat {...} that has a name and a box."""
    import re
    things = []
    for m in re.finditer(r"\{[^{}]*\}", txt):
        try:
            t = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(t, dict) and "name" in t and isinstance(t.get("box"), list):
            things.append(t)
    sides = {}
    for k in ("left", "right", "top", "bottom"):
        mm = re.search(r'"%s"\s*:\s*"([^"]*)"' % k, txt)
        if mm:
            sides[k] = mm.group(1)
    st = re.search(r'"style"\s*:\s*"([^"]*)"', txt)
    return {"style": st.group(1) if st else "photo", "things": things, "sides": sides, "_salvaged": True}


def load(slug):
    p = OUT / slug / "parse.json"
    return json.loads(p.read_text()) if p.exists() else None


def objects(parse, img, sam, W, H):
    """Parse things -> SAM masks with role/shape/upright/sharp.  A thing whose mask covers > 50 % of the frame is a
    surface whatever the VLM said (an 'object' that big is the backdrop: removing it leaves nothing to fill from)."""
    things = [t for t in parse.get("things", []) if isinstance(t, dict) and isinstance(t.get("box"), list)]
    sc = {"objects": [{"name": t.get("name", "thing"), "box": t["box"]} for t in things]}
    objs = CAM.objects_from_vlm(sc, img, sam)
    from PIL import Image
    out = []
    for o in objs:
        t = next((t for t in things if str(t.get("name", "thing")) == o["name"] and not t.get("_used")), None)
        if t is None:
            continue
        t["_used"] = True
        o["m_s"] = np.asarray(Image.fromarray(o["m"].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        role = str(t.get("role", "object")).lower()
        shape = str(t.get("shape", "organic")).lower()
        surface = role == "surface" or shape == "surface" or float(o["m_s"].mean()) > 0.5
        o["support"] = bool(surface)        # the VLM's role decides (word lists misread 'water wheel')
        o["role"] = "surface" if o["support"] else "object"
        o["shape"] = shape if shape in GEO.SHAPES else ("organic" if not o["support"] else "surface")
        ys, xs = np.nonzero(o["m_s"])
        hh, ww_ = (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) if ys.size else (0, 1)
        Hm, Wm = o["m_s"].shape
        e_ = max(3, round(0.01 * max(Hm, Wm)))
        cut = int(xs.min() <= e_) + int(xs.max() >= Wm - 1 - e_) + int(ys.min() <= e_) + int(ys.max() >= Hm - 1 - e_) if ys.size else 4
        # straightening needs an axis that is visibly vertical: taller than wide in the picture (a lying box, a bowl,
        # a sofa called 'upright' tore apart when straightened), rigid or clearly elongated, not a frame-filling mass
        rigid = o["shape"] in ("cylinder", "box", "flat-rect", "architecture")
        o["upright"] = bool(bool(t.get("upright", False)) and not o["support"] and cut == 0 and
                            ((rigid and hh >= 1.2 * ww_) or hh >= 2.0 * ww_))
        o["sharp"] = bool(t.get("sharp", True))
        out.append(o)
    for t in things:
        t.pop("_used", None)
    return out


def side_prompt(parse, side, fallback):
    s = (parse or {}).get("sides", {}) if isinstance((parse or {}).get("sides"), dict) else {}
    return str(s.get(side) or fallback).strip(" .")


def as_scene(parse):
    """Parse -> the older vlm_scene dict (style, background, objects) for photos that never had a vlm_scene."""
    if not parse:
        return {}
    things = [t for t in parse.get("things", []) if isinstance(t, dict) and isinstance(t.get("box"), list)]
    bg = str(parse.get("background") or "").strip()
    if not bg:
        bg = ", ".join(str(t.get("name")) for t in things if t.get("role") == "surface") or "background"
    return {"style": parse.get("style", "photo"), "background": bg, "objects":
            [{"name": t.get("name", "thing"), "box": t["box"], "shape": t.get("shape", "")} for t in things if t.get("role") != "surface"]}
