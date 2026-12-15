"""L19 Stage 0: per-photo scene parse + camera plan, run once before the L19 pipeline (l19_gen_ab.py / l19_final.py).

For each photo it writes work/fast_ext/l11/parse/<photo>/parse.json and work/fast_ext/l11/s1/<photo>/stats.json:
  1. VLM parse (Qwen3.5-4B): objects vs surfaces, shape class, upright, focus, what continues beyond each edge.
  2. SAM 2.1 masks for the parsed objects -> subject + occluders.
  3. Gravity axis (support plane / GeoCalib / camera y).
  4. Camera arc plan about the world vertical (plan_world), used by the L19 pipeline for its +-16 deg views.
Photos whose stats.json already exists are skipped.

Usage (from the project root):
  python src/stage0_prepare.py input_photos/a.jpg input_photos/b.jpg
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
sys.path[:0] = [str(SELF), str(SELF / "core")]
import l8_layers as L  # noqa: E402
import l11_camera as CAM  # noqa: E402
import l11_parse as PA  # noqa: E402
from l11_step2 import crop_work  # noqa: E402

OUT = L.ROOT / "work" / "fast_ext" / "l11" / "s1"


def old_budget_P(D: np.ndarray) -> list[float]:
    """Reference fixed orbit (pivot at the central depth), kept in stats.json for diagnostics."""
    H, W = D.shape
    zc = 1.0 / float(np.median(D[H // 3:2 * H // 3, W // 3:2 * W // 3]))
    zc = min(zc, 2.0 / float(np.percentile(D, 75)))
    return [0.0, 0.0, zc, 1.0, 0.0, 1.0, 0.0]


def main() -> int:
    if not sys.argv[1:]:
        sys.exit("usage: python src/stage0_prepare.py <photo path or name> [...]")
    stems = [L.intake(a) or a for a in sys.argv[1:]]
    todo = [s for s in stems if not (OUT / L.load_photo_auto(s)["slug"] / "stats.json").exists()]
    if not todo:
        print("[Stage 0] all photos already prepared", flush=True)
        return 0
    PA.ask(todo, L.load_photo_auto, crop_work)
    model = L.core.load_model()
    sam = None
    for stem in todo:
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
        # objects + subject + occluders (VLM boxes -> SAM masks)
        if sam is None:
            sam = L.Sam()
        objs = CAM.objects_from_vlm(PA.as_scene(PA.load(slug)), img, sam)
        for o in objs:
            o["m_s"] = np.asarray(Image.fromarray(o["m"].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        subj = CAM.pick_subject(objs, D)
        D_s = float(np.median(D[subj["m_s"]])) if subj is not None else float(np.median(D[H // 3:2 * H // 3, W // 3:2 * W // 3]))
        CAM.flag_occluders(objs, D, D_s)
        # gravity
        gc = L.run_geocalib(img, prior_focal=(f if info.get("exif_focal", True) else None))
        grav = CAM.gravity_axis(z0, f_d, cx * S, cy * S, objs, gc, img)
        # camera plans
        pw = CAM.plan_roll_capped(D, f_d, cx * S, cy * S, objs, subj, grav["axis"])
        pc = CAM.plan_sim(D, f_d, cx * S, cy * S, objs, subj, [0.0, 1.0, 0.0])
        Po = old_budget_P(D)
        ob = CAM.old_budget(D, f_d, Po)
        od = OUT / slug
        od.mkdir(parents=True, exist_ok=True)
        # mask overlay for inspection: subject green, occluders red, support blue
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
        print(f"[Stage 0] {slug}: arc {pw['theta_deg']} deg (limited by {pw['limited_by']}), gravity from {grav['source']}, "
              f"{len(objs)} objects, {st['seconds']}s", flush=True)
        del gw
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
