"""E26: one rule set for every photo — what an object IS decides how it is turned into 3D.

Until E25 each photo went through whichever pipeline had been built for it (layered_scene for characters,
glass_layers for the umbrellas).  Here every object of data/seg_prompts/<photo>.json gets a type and the type
alone picks the processing; a photo with see-through objects simply has objects of that type.

  type    what (seg_prompts)                                  processing
  round   people, animals, statues (shape3d round, default)  photo's own front + TRELLIS sides (E25);
                                                              pose fit too poor / no TRELLIS -> bulge + back shell (E21)
  planar  buildings, trees, "rest", background               SHARP surface as it is
  glass   umbrellas, windows, bottles ("kind": "glass")      thin cone shell in front of what is under it (tip read
                                                              off the picture, or the most interior point), details
                                                              (ribs, drops) ride on it, a tinted film, what is behind
                                                              gets its own depth (E17/E22/E24)
  order   front_of in seg_prompts, else from SHARP's depth along the shared outline; the one behind moves back
          along the viewing rays (input view unchanged)

What is still per photo: the object list itself (names, SAM clicks, type) — SHARP does not recognise anything.
Missing TRELLIS models are generated on the fly (./trellis.sh, own env).

    python src/core/unified_scene.py [photo prefixes] [--baseline]
      -> output/compare/<photo>/regen_unified_y*_p*.jpg (+ baseline_*), manifest entry "regen_unified"
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compare_page as cp  # noqa: E402
import lift_fill as lf  # noqa: E402
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402

AUTO_SPEC = __import__("os").environ.get("SCENE_SPEC") == "auto"
KEY = "regen_auto" if AUTO_SPEC else "regen_unified"
LABEL = ("統一規則（最終）",
         "每個物件依「是什麼」自動決定處理：圓的角色（人、動物、塑像）用原照片的正面＋TRELLIS 生成的側面；"
         "平的（建築、樹、背景）保持 SHARP 表面；透明物（傘、玻璃）做成薄薄的錐面殼＋半透明膜，後面的東西照自己的深度動。"
         "誰在前面由分析或深度決定，後面的整個往後移。")
if AUTO_SPEC:
    LABEL = ("全自動（Florence-2 辨識）", "物件清單不再由人寫：Florence-2 先描述照片、再把描述裡的東西框出來，依類別表自動分成"
             "圓的（人、動物、塑像）／平的（建築、樹）／透明的（描述說是透明的傘、玻璃），交給 SAM 切割，之後走同一套統一規則。")


# E34: render the same scene under another page key (e.g. the switches chosen on the held-out test set)
if __import__("os").environ.get("UNIFIED_KEY"):
    KEY = __import__("os").environ["UNIFIED_KEY"]
    LABEL = (__import__("os").environ.get("UNIFIED_LABEL", KEY), __import__("os").environ.get("UNIFIED_DESC", ""))


def object_type(o: dict) -> str:
    if o.get("kind") == "overlay":
        return "overlay"
    if o.get("kind") == "glass":
        return "glass"
    if o.get("kind") == "background" or o.get("rest") or o.get("shape3d", {}).get("shape") == "planar":
        return "planar"
    return "round"


def ensure_trellis(stem: str, objs: list[dict]) -> None:
    import layered_scene as ls
    cd = ls.CACHE / cp.slug(stem)
    def stale(nm):  # E29: missing, or older than its completed (amodal) input
        t, a = cd / f"trellis_{nm}.npz", cd / f"amodal_{nm}.json"
        return not t.exists() or (a.exists() and a.stat().st_mtime > t.stat().st_mtime)
    need = [o["name"] for o in objs if object_type(o) == "round" and o.get("shape3d", {}).get("shape") == "round"
            and stale(o["name"])]
    if need and (cd / "masks.npz").exists():
        print(f"  TRELLIS for {need}", flush=True)
        subprocess.run([str(ROOT / "trellis.sh"), "tools/trellis_objects.py", cp.slug(stem)], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL)


def trellis_inputs(stem: str, names: list[str]) -> dict:
    import layered_scene as ls
    cd = ls.CACHE / cp.slug(stem)
    if not (cd / "masks.npz").exists():
        return {}
    E = np.array(Image.open(cd / "E.png").convert("RGB"))
    info = json.loads((cd / "info.json").read_text())
    mk = np.load(cd / "masks.npz")
    import trellis_fit as tf
    return {k: tf.inputs_for(cd, k, mk[k], E, info) for k in names
            if k in mk.files and (cd / f"trellis_{k}.npz").exists()}


@torch.no_grad()
def build(model, stem: str, img: np.ndarray, w: int, h: int, f_px: float):
    """-> (scene, plain SHARP scene, stats) following the rules above."""
    import layered_scene as ls
    objs = json.loads((ls.SEG / ls.spec_name(stem)).read_text())["objects"]
    types_ = {o["name"]: object_type(o) for o in objs}
    ls.prepare(stem, img)  # E34: canvas + masks first (cached): amodal / TRELLIS need them, a new photo has none yet
    import amodal
    amodal.ensure(stem, json.loads((ls.SEG / ls.spec_name(stem)).read_text()))
    ensure_trellis(stem, objs)
    cfg = types.SimpleNamespace(amp=None, precision="fp32", extra={})
    s = types.SimpleNamespace(name=stem, left=img, f_px=f_px, cx0=w / 2, cy0=h / 2)
    st = {"types": types_}
    if "glass" in types_.values() and __import__("os").environ.get("GLASS_PATH", "0") == "1":  # E36-2: off by default (B2)
        import glass_layers as gl
        import seg_layers as sl
        masks, ov = {}, np.zeros(img.shape[:2], bool)
        for o in objs:  # one at a time: masks may overlap (a person seen through the umbrella)
            m, _ = sl.segment(img, [o])
            if o.get("kind") == "overlay":
                ov |= m[o["name"]]
            else:
                masks.update(m)
        masks = {k: v & ~ov for k, v in masks.items()}
        objs = [o for o in objs if o.get("kind") != "overlay"]
        sides = trellis_inputs(stem, [k for k, t in types_.items() if t == "round"])
        plate = None  # E33: layered_scene's clean plate (people removed), cropped back to the photo
        cd = ls.CACHE / cp.slug(stem)
        if (cd / "C.png").exists():
            info = json.loads((cd / "info.json").read_text())
            C = Image.open(cd / "C.png").convert("RGB")
            C = C.crop((info["px"], info["py"], info["px"] + info["ws"], info["py"] + info["hs"]))
            plate = np.array(C.resize((w, h), Image.LANCZOS))
        scene, g0, _, _, _, st_g = gl.build(model, cfg, s, masks, objs, sides=sides, plate=plate)
        st.update(path="glass_layers", **st_g)
    else:
        from methods import predict_with_depth
        g0, _ = predict_with_depth(model, s, cfg)
        scene, _, st_l = ls.build(model, stem, img, g0, w, h, f_px, volume=True, use_trellis=True)
        st.update(path="layered_scene", **st_l)
    # E36-0: from the photo's own camera the scene must look like plain SHARP (colours only, see inview_refit)
    rf = __import__("os").environ.get("INVIEW_REFIT", "")
    if rf == "all" or (rf == "glass" and st["path"] == "glass_layers"):
        import inview_refit as ir
        scene, st["refit"] = ir.refit(scene, g0, f_px, w, h)
    return scene, g0, st


def render_key(g, key: str, od: Path, focus: float, ang: float, w: int, h: int, f_px: float) -> None:
    sc = 640 / max(w, h)
    W, H = round(w * sc), round(h * sc)
    K = core.intrinsics(f_px * sc, W / 2, H / 2)
    for yi, fy in enumerate(cp.YAWS):
        for pi, fp in enumerate(cp.PITCHES):
            col, _ = core.render(g, K, cp.cam(focus, ang, fy, fp), W, H)
            Image.fromarray(rf.to_u8(col)).save(od / f"{key}_y{yi}_p{pi}.jpg", quality=86)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--baseline", action="store_true", help="also re-render plain SHARP (after a camera change)")
    args = ap.parse_args()
    meta = json.loads((cp.PHOTOS / "intrinsics.json").read_text())
    stems = [k for k in meta if not args.photos or any(k.startswith(p) for p in args.photos)]
    model = core.load_model()
    man_path = cp.OUT / "manifest.json"
    log = {}
    for stem in stems:
        t0 = time.time()
        m = meta[stem]
        img = np.array(Image.open(cp.PHOTOS / f"{stem}.png").convert("RGB"))
        h, w, f_px = m["h"], m["w"], float(m["f_px"])
        scene, g0, st = build(model, stem, img, w, h, f_px)
        focus, ang = lf.orbit_params(g0, w, h, f_px)
        od = cp.OUT / cp.slug(stem)
        render_key(scene, KEY, od, focus, ang, w, h, f_px)
        if args.baseline:
            render_key(g0, "baseline", od, focus, ang, w, h, f_px)
        manifest = json.loads(man_path.read_text())
        manifest["yaws"] = cp.YAWS
        entry = manifest["photos"][cp.slug(stem)]
        entry["methods"] = [x for x in entry["methods"] if x["key"] != KEY]
        entry["methods"].append({"key": KEY, "label": LABEL[0], "desc": LABEL[1], "scale": 1.0})
        man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        log[cp.slug(stem) + ("" if KEY in ("regen_auto", "regen_unified") else "@" + KEY)] = {**st, "secs": round(time.time() - t0, 1)}
        print(f"[{stem}] {st['path']} types {st['types']} {time.time() - t0:.0f}s", flush=True)
        del scene, g0
        gc.collect()
        torch.cuda.empty_cache()
    out = ROOT / "work" / "unified_scene.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **log}, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
