"""Demo version pipeline: one photo -> SHARP 3D Gaussians + generated background, turnable to +-12 deg.

Steps (README, section on demo v1):
  Stage 1  src/core/l11_step1.py  scene parse (Qwen3.5-4B + SAM 2.1), gravity axis, camera arc plan  (run before this)
  Stage 2  this script            SHARP, shape-based depth fixes, rubber-sheet cut, reveal prediction, FLUX.1 Fill
                                  (outward extension + objects-removed background), Depth Anything V2 margin depth,
                                  direct Gaussian placement, merge, rendering
For every photo it writes outputs/<photo>/:
  frames/yaw_<deg>.jpg   29 frames from -12 to +12 deg along the planned arc
  viewer.html            drag-to-turn page (no server needed)
  scene.ply              the merged 3D Gaussian scene
  fill_canvas.jpg        the generated 2D canvas (photo in the middle, generated margins and holes around it)
  stats.json             timings and per-step statistics

Usage (from the project root; run_demo.sh runs Stage 1 first):
  python src/pipeline.py input_photos/a.jpg input_photos/b.jpg
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

# the settings of this version: fixed +-12 deg arc, no extra behind-object zone, no step-guess removal
for k, v in {"L8_AUTOCAM": "1", "L11_THETA": "12", "L11_ZONE": "0", "L11_GSTEP": "0", "L11_SAVE": "1",
             "L11_TAG": "frames"}.items():
    os.environ.setdefault(k, v)

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF / "core")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import l11_step4 as S4  # noqa: E402
import viewer as VW  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, save_ply  # noqa: E402

L = S4.L
ROOT = SELF.parent
OUT = ROOT / "outputs"


def export(slug: str) -> None:
    """Copy the frames, the scene and the statistics of one photo from work/ into outputs/<photo>/."""
    od = OUT / slug
    (od / "frames").mkdir(parents=True, exist_ok=True)
    src = S4.OUT / slug
    zdir = L.Z1 / slug / S4.TAG
    fs = sorted(zdir.glob(f"{S4.TAG}_c*.jpg"))
    th = float(os.environ["L11_THETA"])
    yaws = np.linspace(-th, th, len(fs))
    by_yaw = {}
    for f, y in zip(fs, yaws):
        shutil.copy(f, od / "frames" / f"yaw_{y:+05.1f}.jpg")
        if abs(y - round(y)) < 1e-6 and round(y) in VW.YAWS:
            by_yaw[int(round(y))] = np.asarray(Image.open(f).convert("RGB"))
    # 29 frames over +-12 deg are 6/7 deg apart: the whole degrees in between take the nearest frame
    for y in VW.YAWS:
        if y not in by_yaw:
            by_yaw[y] = np.asarray(Image.open(fs[int(np.argmin(np.abs(yaws - y)))]).convert("RGB"))
    VW.write_viewer(by_yaw, od / "viewer.html", slug)
    sp = torch.load(src / "splats.pt", weights_only=False)
    parts = [Gaussians3D(*sp["obs"])] + ([Gaussians3D(*sp["add"])] if sp["add"] is not None else [])
    g = Gaussians3D(*[torch.cat([getattr(p, n) for p in parts], 1) for n in Gaussians3D._fields])
    save_ply(g, float(sp["f_d"]), (int(sp["H"]), int(sp["W"])), od / "scene.ply")
    for n_src, n_dst in (("completed.jpg", "fill_canvas.jpg"), ("stats.json", "stats.json")):
        if (src / n_src).exists():
            shutil.copy(src / n_src, od / n_dst)
    print(f"  -> outputs/{slug}/ (viewer.html, scene.ply, {len(fs)} frames)", flush=True)


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 1
    S4.OUT = ROOT / "work" / "fast_ext" / "l11" / "s4"
    sys.argv = [sys.argv[0]] + args
    S4.main()
    for a in args:
        export(L.load_photo_auto(L.intake(a) or a)["slug"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
