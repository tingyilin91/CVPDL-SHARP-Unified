"""R16 S3 : one process from a new photo to its 3D scene.
VLM parse (minified JSON) -> camera plan (plan_world + gravity only: no diagnostic renders, no old/camera-axis plans)
-> L20 full (SHARP loaded once for plan and L20; production outputs only unless L20_DIAG=1).
Usage: python l20_one.py <stem> ...   (env L20_TAG). Same result files as l11_parse + l11_step1 + l20_full.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

T0 = time.time()
SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
os.environ.setdefault("L8_AUTOCAM", "1")
os.environ.setdefault("L20_DIAG", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import l8_layers as L  # noqa: E402
import l11_camera as CAM  # noqa: E402
import l11_parse as PA  # noqa: E402
import l11_step1 as S1  # noqa: E402
from l11_step2 import crop_work  # noqa: E402

# R16 try 1 (rejected): asking for minified JSON made the VLM switch to its grounding format ("bbox_2d", no names)
# -> no objects parsed (cat, motorcycle). The original question is kept.


@torch.no_grad()
def plan(stem, model, sam):
    """l11_step1 without the 3 x 29 diagnostic renders and the two plans L20 never reads."""
    info = L.load_photo_auto(stem)
    slug = info["slug"]
    od = S1.OUT / slug
    if (od / "stats.json").exists():
        return slug, sam
    t0 = time.time()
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
    z0, a0 = z0.cpu().numpy(), a0.cpu().numpy()
    ok = (a0 > 0.5) & np.isfinite(z0) & (z0 > 0)
    z0 = np.where(ok, z0, np.nanmax(np.where(ok, z0, np.nan)))
    D = 1.0 / z0
    if sam is None:
        sam = L.Sam()
    objs = CAM.objects_from_vlm(S1.vlm_scene(slug), img, sam)
    for o in objs:
        o["m_s"] = np.asarray(Image.fromarray(o["m"].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    subj = CAM.pick_subject(objs, D)
    D_s = float(np.median(D[subj["m_s"]])) if subj is not None else float(np.median(D[H // 3:2 * H // 3, W // 3:2 * W // 3]))
    CAM.flag_occluders(objs, D, D_s)
    gc_ = L.run_geocalib(img, prior_focal=(f if info.get("exif_focal", True) else None))
    grav = CAM.gravity_axis(z0, f_d, cx * S, cy * S, objs, gc_, img)
    pw = CAM.plan_roll_capped(D, f_d, cx * S, cy * S, objs, subj, grav["axis"])
    od.mkdir(parents=True, exist_ok=True)
    st = {"slug": slug, "f_d": f_d, "gravity": grav, "geocalib": gc_, "plan_world": pw, "lean": True,
          "objects": [{"name": o["name"], "support": o["support"], "occluder": o.get("occluder", False),
                       "area_%": round(100 * float(o["m_s"].mean()), 2)} for o in objs],
          "seconds": round(time.time() - t0, 1)}
    (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, default=float))
    del gw
    torch.cuda.empty_cache()
    print(f"plan {slug}: th={pw['theta_deg']} g={grav['source']} {st['seconds']}s", flush=True)
    return slug, sam


def main():
    stems = [L.intake(a) or a for a in sys.argv[1:]]
    import l20_full as F
    flags = {L.load_photo_auto(s)["slug"]: F.cache_flags(L.load_photo_auto(s)["slug"]) for s in stems}
    t = time.time()
    PA.ask(stems, L.load_photo_auto, crop_work)
    t_parse = time.time() - t
    t = time.time()
    model = L.core.load_model()
    sam, slugs = None, []
    for s in stems:
        slug, sam = plan(s, model, sam)
        slugs.append(slug)
    if sam is not None:
        sam.release() if hasattr(sam, "release") else None
        del sam
    torch.cuda.empty_cache()
    t_plan = time.time() - t
    F.T_START = T0
    F.cache_flags = lambda s: flags[s]           # what existed before this process                               # wall time per photo counts from process start
    L.core.load_model = lambda *a, **k: model    # SHARP loaded once
    sys.argv = ["l20_full.py"] + slugs
    F.main()
    print(f"[one] parse {t_parse:.1f}s plan {t_plan:.1f}s total {time.time() - T0:.1f}s for {len(slugs)} photo(s)", flush=True)


if __name__ == "__main__":
    main()
