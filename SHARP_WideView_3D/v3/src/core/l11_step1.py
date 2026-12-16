"""L11 Step 1 (DESIGN_1212_L11.md section 8): camera planner only, on raw SHARP, no fill.

For each photo renders 29 frames for three trajectories:
  l11s1_old : the old fixed +-14 deg orbit (v9 pivot, or the L10 centre pivot when v9 rectified the photo)
  l11s1_w   : planned arc about the world vertical (support plane / clamped GeoCalib / camera y)
  l11s1_c   : planned arc about the camera's own y axis (the rule)
Usage: python src/core/l11_step1.py input/A.JPG input/B.JPG ...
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
from PIL import Image

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402
import l11_camera as CAM  # noqa: E402

OUT = L.ROOT / "work" / "fast_ext" / "l11" / "s1"


def vlm_scene(slug: str) -> dict:
    for d in (L.OUT_L8 / "v9i" / slug, L.OUT_L8 / "base" / slug, L.ROOT / "work" / "fast_ext" / "l7" / slug):
        p = d / "vlm_scene.json"
        if p.exists():
            return json.loads(p.read_text())
    import l11_parse as PA
    return PA.as_scene(PA.load(slug))


def old_P(slug: str, D: np.ndarray, f_d: float) -> list[float]:
    sp = L.OUT_L8 / "v9i" / slug / "stats.json"
    if sp.exists():
        js = json.loads(sp.read_text())
        if not js.get("rectified"):
            return list(js["P"])
    H, W = D.shape
    zc = 1.0 / float(np.median(D[H // 3:2 * H // 3, W // 3:2 * W // 3]))
    zc = min(zc, 2.0 / float(np.percentile(D, 75)))
    return [0.0, 0.0, zc, 1.0, 0.0, 1.0, 0.0]


def main():
    args = [L.intake(a) or a for a in sys.argv[1:]]
    import l11_parse as PA
    from l11_step2 import crop_work
    PA.ask(args, L.load_photo_auto, crop_work)
    model = L.core.load_model()
    sam = None
    for stem in args:
        t0 = time.time()
        info = L.load_photo_auto(stem)
        slug = info["slug"]
        lb = info["letterbox"].astype(bool)
        if lb.any():
            ry, rx = np.nonzero(~lb)
            y0, y1, x0, x1 = int(ry.min()), int(ry.max()) + 1, int(rx.min()), int(rx.max()) + 1
        else:
            y0, y1, x0, x1 = 0, info["h"], 0, info["w"]
        img = np.ascontiguousarray(info["img"][y0:y1, x0:x1])
        hw, ww = img.shape[:2]
        f = float(info["f_px"])
        cx, cy = info["w"] / 2.0 - x0, info["h"] / 2.0 - y0
        gw = L.core.predict(model, img, f, cx=cx, cy=cy)
        S = CAM.LONG / max(ww, hw)
        W, H = round(ww * S), round(hw * S)
        f_d = f * S
        K = L.core.intrinsics(f_d, cx * S, cy * S)
        _, a0, z0 = L.lf.render_full(gw, K, torch.eye(4, device="cuda"), W, H)
        z0 = z0.cpu().numpy()
        a0 = a0.cpu().numpy()
        ok = (a0 > 0.5) & np.isfinite(z0) & (z0 > 0)
        z0 = np.where(ok, z0, np.nanmax(np.where(ok, z0, np.nan)))
        D = 1.0 / z0
        img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
        # S1: objects + subject + occluders
        if sam is None:
            sam = L.Sam()
        objs = CAM.objects_from_vlm(vlm_scene(slug), img, sam)
        for o in objs:
            o["m_s"] = np.asarray(Image.fromarray(o["m"].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        subj = CAM.pick_subject(objs, D)
        D_s = float(np.median(D[subj["m_s"]])) if subj is not None else float(np.median(D[H // 3:2 * H // 3, W // 3:2 * W // 3]))
        CAM.flag_occluders(objs, D, D_s)
        # S0: gravity
        gc = L.run_geocalib(img, prior_focal=(f if info.get("exif_focal", True) else None))
        grav = CAM.gravity_axis(z0, f_d, cx * S, cy * S, objs, gc, img)
        # S3: plans
        pw = CAM.plan_roll_capped(D, f_d, cx * S, cy * S, objs, subj, grav["axis"])
        pc = CAM.plan_sim(D, f_d, cx * S, cy * S, objs, subj, [0.0, 1.0, 0.0])
        Po = old_P(slug, D, f_d)
        ob = CAM.old_budget(D, f_d, Po)
        # renders
        for tag, P, th in (("l11s1_old", Po, 14.0), ("l11s1_w", pw["P"], pw["theta_deg"]), ("l11s1_c", pc["P"], pc["theta_deg"])):
            degs = [float(x) for x in np.linspace(-th, th, 29)]
            L.render_crop(gw, info, np.asarray(P, float), f, degs, L.Z1 / slug / tag, tag)
        od = OUT / slug
        od.mkdir(parents=True, exist_ok=True)
        # mask overlay: subject green, occluders red, support blue
        ov = img_s.astype(np.float32).copy()
        for o in objs:
            col = (60, 120, 255) if o["support"] else (255, 60, 60) if o.get("occluder") else (60, 255, 60) if o is subj else (255, 220, 60)
            ov[o["m_s"]] = 0.55 * ov[o["m_s"]] + 0.45 * np.asarray(col, np.float32)
        Image.fromarray(ov.astype(np.uint8)).save(od / "masks.jpg", quality=85)
        st = {"slug": slug, "f_d": f_d, "gravity": grav, "geocalib": gc, "plan_world": pw, "plan_cam": pc,
              "old": {"P": Po, **ob}, "objects": [{"name": o["name"], "support": o["support"], "occluder": o.get("occluder", False),
                                                  "area_%": round(100 * float(o["m_s"].mean()), 2)} for o in objs],
              "seconds": round(time.time() - t0, 1)}
        (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
        print(f"DONE {slug} old14: turn_p99={ob['max_object_turn_deg_p99']} reveal={ob['reveal_%']}% | "
              f"W: th={pw['theta_deg']} by={pw['limited_by']} subj={pw['subject_turn_deg']} obj={pw['max_object_turn_deg']} "
              f"rev={pw['reveal_%']}% bord={pw['border_%']}% zQ/zs={pw['z_Q'] / pw['z_s']:.2f} g={grav['source']} | "
              f"C: th={pc['theta_deg']} by={pc['limited_by']} | {st['seconds']}s", flush=True)
        del gw
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
