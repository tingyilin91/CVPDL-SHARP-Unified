"""Part 1 (night, depth rethink): SHARP run at the corrected focal length (p1_focal.py), nothing else changed.

Only pictures without EXIF change (illustrations).  SHARP's depth scales with the focal it is told (its
disparity factor is f / width), while X, Y stay put: a longer focal makes the whole scene deeper relative to its
width -- the relief of each object AND the gaps between objects grow together (no cardboard), a shorter one
(the station) makes it shallower.  The orbit turns about the same E38-C subject, re-planned on the new depth (cache
in results/fast_ext/p1/cam, the old e38 cache is untouched); same page angles as SHARP 原版 so they compare 1:1.
    python src/core/p1_run.py <prefixes...>
-> results/fast_ext/p1/<slug>/p1/p1_{c,k}NN.jpg, results/fast_ext/p1/scenes/<slug>.pt, results/fast_ext/p1/runs.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
sys.path[:0] = [str(SELF), str(ROOT / "tools")]
import common as FC  # noqa: E402
import e36_side_orbit as so  # noqa: E402
import e38_camera as ec  # noqa: E402
import e41_fast as ef  # noqa: E402
import lift_fill as lf  # noqa: E402
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402

OUT = ROOT / "work" / "fast_ext" / "p1"
ec.OUT = OUT / "cam"  # new camera plans go here (never overwrite results/e38/cam)


def sync():
    torch.cuda.synchronize()
    return time.time()


def render(g, info, P, f_px, degs, od: Path, tag: str, long: int = 640):
    w, h = info["w"], info["h"]
    sc = long / max(w, h)
    W2, H2 = round(w * sc), round(h * sc)
    K2 = core.intrinsics(f_px * sc, W2 / 2, H2 / 2)
    lb2 = np.asarray(Image.fromarray(info["letterbox"].astype(np.uint8) * 255).resize((W2, H2), Image.NEAREST)) > 127
    od.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(degs):
        E = so.cam(P, d)
        col, al, dep = lf.render_full(g, K2, E, W2, H2)
        rgb = rf.to_u8(col)
        cl = ef.clay(dep, al, K2)
        if lb2.any():
            rgb[lb2] = 0
            cl[lb2] = 0
        Image.fromarray(rgb).save(od / f"{tag}_c{i:02d}.jpg", quality=84)
        Image.fromarray(cl).save(od / f"{tag}_k{i:02d}.jpg", quality=80)


def main() -> int:
    foc = json.loads((OUT / "focal.json").read_text())
    stems = FC.resolve_stems(sys.argv[1:])
    model = core.load_model()
    core.predict(model, np.full((512, 512, 3), 128, np.uint8), 500.0)
    runs_f = OUT / "runs.json"
    runs = json.loads(runs_f.read_text()) if runs_f.exists() else {}
    (OUT / "scenes").mkdir(parents=True, exist_ok=True)
    for stem in stems:
        info = FC.load_photo_and_camera(stem)
        slug, img, w, h = info["slug"], info["img"], info["w"], info["h"]
        fz = foc[stem]
        f_new = float(fz["f_new"])
        degs = json.loads((ROOT / "work" / "e41" / slug / "metrics.json").read_text())["page_degs"]
        t0 = sync()
        g = core.predict(model, img, f_new)
        t_sharp = sync() - t0
        if fz["source"] == "exif":
            P = info["P"]
        else:
            P = so.pivot(stem, img, g, f_new, w, h)
            P = np.array([*P[:3], info["P"][3], *P[4:7]])  # same angle scale as SHARP 原版: 1:1 page angles
        render(g, info, P, f_new, degs, OUT / slug / "p1", "p1")
        torch.save({"g": {k: getattr(g, k).cpu() for k in ("mean_vectors", "singular_values", "quaternions", "colors", "opacities")},
                    "f_px": f_new, "P": [float(x) for x in P], "stem": stem}, OUT / "scenes" / f"{slug}.pt")
        runs[slug] = {"stem": stem, "f_old": fz["f_old"], "f_new": f_new, "fov_old": fz["fov_old"], "fov_new": fz["fov_new"],
                      "source": fz["source"], "t_sharp_s": round(t_sharp, 3), "t_focal_s": fz.get("t_s", 0.0),
                      "P_old": [round(float(x), 4) for x in info["P"]], "P_new": [round(float(x), 4) for x in P],
                      "cam_new": {k: so.pivot.info.get(k) for k in ("subject", "angle_max")} if (fz["source"] != "exif" and so.pivot.info) else None}
        print(slug, json.dumps(runs[slug], ensure_ascii=False), flush=True)
        del g
        torch.cuda.empty_cache()
    runs_f.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
