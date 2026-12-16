"""L11 Step 2 (DESIGN_1212_L11.md section 8): geometry per surface (S2a + occluder compression of S2b), no fill.

Uses the Step-1 plan (results/fast_ext/l11/s1/<slug>/stats.json, plan_world) and renders the same trajectory, so
l11s1_w (raw SHARP) vs l11s2 (geometry) compare one to one.
Usage: python src/core/l11_step2.py input/A.JPG ...
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("L8_AUTOCAM", "1")
import numpy as np
import torch
from PIL import Image, ImageDraw

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402
import l11_camera as CAM  # noqa: E402
import l11_geom as GEO  # noqa: E402
from l11_step1 import vlm_scene  # noqa: E402

OUT = L.ROOT / "work" / "fast_ext" / "l11" / "s2"
S1 = L.ROOT / "work" / "fast_ext" / "l11" / "s1"
TAG = os.environ.get("L11_TAG", "l11s2")


def crop_work(info):
    lb = info["letterbox"].astype(bool)
    if lb.any():
        ry, rx = np.nonzero(~lb)
        y0, y1, x0, x1 = int(ry.min()), int(ry.max()) + 1, int(rx.min()), int(rx.max()) + 1
    else:
        y0, y1, x0, x1 = 0, info["h"], 0, info["w"]
    return np.ascontiguousarray(info["img"][y0:y1, x0:x1]), info["w"] / 2.0 - x0, info["h"] / 2.0 - y0


def ask_shapes(stems):
    """Phase A: one VLM question per photo (cached)."""
    todo = []
    for stem in stems:
        info = L.load_photo_auto(stem)
        od = OUT / info["slug"]
        if not (od / "vlm_shape.json").exists():
            todo.append((stem, info))
    if not todo:
        return
    from m2_vlm import VLM
    v = VLM()
    for stem, info in todo:
        sc = vlm_scene(info["slug"])
        objs = [o for o in sc.get("objects", []) if isinstance(o, dict) and isinstance(o.get("box"), list)]
        lst = "\n".join(f"  {i}: {o.get('name', 'object')}  box={o['box']}" for i, o in enumerate(objs))
        img, _, _ = crop_work(info)
        txt, _ = v.ask([img], GEO.SHAPE_ASK.format(lst=lst), think=False, max_new=600)
        js = L._json_any(txt)
        res = {}
        if isinstance(js, dict):
            js = js.get("objects", [js])
        for r in js or []:
            try:
                i = int(r.get("i"))
                shp = str(r.get("shape", "organic")).strip().lower()
                res[i] = {"shape": shp if shp in GEO.SHAPES else "organic", "sharp": bool(r.get("sharp", True))}
            except Exception:
                continue
        od = OUT / info["slug"]
        od.mkdir(parents=True, exist_ok=True)
        (od / "vlm_shape.json").write_text(json.dumps({"raw": txt, "shapes": {str(k): v_ for k, v_ in res.items()},
                                                       "names": [o.get("name") for o in objs]}, indent=1, ensure_ascii=False))
        print(f"shapes {info['slug']}: " + ", ".join(f"{objs[k].get('name')}={v_['shape']}" for k, v_ in res.items() if k < len(objs)), flush=True)
    del v
    torch.cuda.empty_cache()


def main():
    stems = [L.intake(a) or a for a in sys.argv[1:]]
    ask_shapes(stems)
    model = L.core.load_model()
    sam = L.Sam()
    for stem in stems:
        t0 = time.time()
        info = L.load_photo_auto(stem)
        slug = info["slug"]
        s1 = json.loads((S1 / slug / "stats.json").read_text())
        pw = s1["plan_world"]
        img, cx, cy = crop_work(info)
        hw, ww = img.shape[:2]
        f = float(info["f_px"])
        gw = L.core.predict(model, img, f, cx=cx, cy=cy)
        S = CAM.LONG / max(ww, hw)
        W, H = round(ww * S), round(hw * S)
        f_d, cxd, cyd = f * S, cx * S, cy * S
        K = L.core.intrinsics(f_d, cxd, cyd)
        _, a0, z0 = L.lf.render_full(gw, K, torch.eye(4, device="cuda"), W, H)
        z0, a0 = z0.cpu().numpy(), a0.cpu().numpy()
        valid = (a0 > 0.5) & np.isfinite(z0) & (z0 > 0)
        z0 = np.where(valid, z0, np.nanmax(np.where(valid, z0, np.nan)))
        D = 1.0 / z0
        img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
        # objects (same as step 1) + shapes
        sc = vlm_scene(slug)
        objs = CAM.objects_from_vlm(sc, img, sam)
        shp = json.loads((OUT / slug / "vlm_shape.json").read_text())
        names = shp["names"]
        for o in objs:
            o["m_s"] = np.asarray(Image.fromarray(o["m"].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        # map objects -> VLM indices by name order (objects_from_vlm keeps VLM order, skips tiny ones)
        used = set()
        for o in objs:
            for i, nm in enumerate(names):
                if i not in used and nm == o["name"]:
                    used.add(i)
                    r = shp["shapes"].get(str(i), {})
                    o["shape"], o["sharp"] = r.get("shape", "organic"), r.get("sharp", True)
                    break
        subj = CAM.pick_subject(objs, D)
        D_s = 1.0 / pw["z_s"]
        CAM.flag_occluders(objs, D, D_s)
        b = float(pw["b"])
        logs = []
        Dn, dbg = GEO.geometry(D, valid, img_s, objs, f_d, cxd, cyd, b, D_s, lambda s: (logs.append(s), print(s, flush=True)))
        g2, frac = GEO.apply_ratio(gw, z0, D, Dn, f_d, cxd, cyd, dbg["snaps"])
        g2, occ = GEO.compress_occluders(g2, objs, Dn, b, f_d, cxd, cyd)
        P = np.asarray(pw["P"], float)
        th = float(pw["theta_deg"])
        Es = [L.X.P1.so.cam(P, s * th).cpu().numpy().astype(np.float64) for s in (-1.0, 1.0)]
        m1 = GEO.m1_shapes(dbg, D, Dn, f_d, cxd, cyd, Es)
        degs = [float(x) for x in np.linspace(-th, th, 29)]
        L.render_crop(g2, info, P, f, degs, L.Z1 / slug / TAG, TAG)
        od = OUT / slug
        od.mkdir(parents=True, exist_ok=True)
        # debug overlay
        ov = img_s.astype(np.float32).copy()
        cols = {1: (255, 60, 200), 2: (60, 140, 255), 3: (80, 220, 80), 4: (240, 200, 40), 5: (255, 80, 40)}
        for k, c in cols.items():
            m = dbg["ov"] == k
            ov[m] = 0.55 * ov[m] + 0.45 * np.asarray(c, np.float32)
        im = Image.fromarray(ov.astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for ln in dbg["lines"]:
            dr.line(ln["seg"], fill=(255, 0, 0) if ln["applied"] else (255, 255, 255), width=2 if ln["applied"] else 1)
        for e in dbg["ellipses"]:
            xc, yc, A, B, ang = e["e"]
            import cv2
            arr = np.asarray(im).copy()
            cv2.ellipse(arr, ((xc, yc), (A, B), ang), (255, 0, 255), 2)
            im = Image.fromarray(arr)
            dr = ImageDraw.Draw(im)
        im.save(od / "geom.jpg", quality=85)
        np.savez_compressed(od / "geom.npz", D=D.astype(np.float32), Dn=Dn.astype(np.float32), ov=dbg["ov"])
        st = {"slug": slug, "tolD": dbg["tolD"], "b": b, "theta": th, "moved_splats_frac": round(frac, 3),
              "objects": [{"name": o["name"], "shape": o.get("shape"), "sharp": o.get("sharp"), "occluder": o.get("occluder")} for o in objs],
              "ellipses": [{k: v for k, v in e.items() if k != "rim"} for e in dbg["ellipses"]], "planes": dbg["planes"],
              "backdrop": dbg["backdrop"], "lines_total": len(dbg["lines"]),
              "lines_applied": int(sum(l_["applied"] for l_ in dbg["lines"])), "occluders": occ, "M1": m1,
              "log": logs, "seconds": round(time.time() - t0, 1)}
        (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
        print(f"DONE {slug} shapes={[(o['name'], o.get('shape')) for o in objs]} ell={len(dbg['ellipses'])} "
              f"planes={len(dbg['planes'])} bd={len(dbg['backdrop'])} lines={st['lines_applied']}/{st['lines_total']} "
              f"moved={frac:.2f} M1 lines {m1['lines_before']['median']}->{m1['lines_after']['median']} "
              f"(max {m1['lines_before']['max']}->{m1['lines_after']['max']}) ell {m1['ell_before']['median']}->{m1['ell_after']['median']} "
              f"| {st['seconds']}s", flush=True)
        del gw, g2
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
