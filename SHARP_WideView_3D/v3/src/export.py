"""Copy finished scenes from work/ to outputs/ and build the drag-to-rotate comparison page.

outputs/<photo>/scene.ply   3DGS scene (standard PLY, opens in SuperSplat and other 3DGS viewers)
outputs/<photo>/stats.json  timing and per-stage counts
outputs/<photo>/plate.png   object-removed background plate
outputs/viewer/index.html   SHARP vs v3, drag to turn (15 yaw x 7 pitch views per version)

Usage (from the project root):  python src/export.py input_photos/a.jpg [...]   (same arguments as run_v3.py)
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
os.environ.setdefault("L20_TAG", "v3")
sys.path[:0] = [str(SRC / "core"), str(SRC)]

import l8_layers as L  # noqa: E402
import l20_base as Bz  # noqa: E402


def main():
    tag = os.environ["L20_TAG"]
    slugs = []
    for a in sys.argv[1:]:
        stem = L.intake(a) or a
        slug = L.load_photo_auto(stem)["slug"]
        src = Bz.OUT / tag / slug
        if not (src / "g_final.pt").exists():
            print(f"[export] no result for {a} ({src.relative_to(ROOT)})", flush=True)
            continue
        dst = ROOT / "outputs" / slug
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("scene.ply", "stats.json", "plate.png"):
            if (src / f).exists():
                shutil.copy(src / f, dst / f)
        slugs.append(slug)
        print(f"[export] {slug} -> outputs/{slug}/", flush=True)
    if not slugs:
        return
    subprocess.run([sys.executable, str(SRC / "core" / "l20_viewer.py"), tag, *slugs], check=True, cwd=ROOT)
    vsrc, vdst = Bz.OUT / tag / "viewer", ROOT / "outputs" / "viewer"
    if vdst.exists():
        shutil.rmtree(vdst)
    shutil.copytree(vsrc, vdst)
    print("[export] outputs/viewer/index.html", flush=True)


if __name__ == "__main__":
    main()
