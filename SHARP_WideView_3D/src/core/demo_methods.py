"""Qualitative comparison of methods on arbitrary photos (no ground truth needed).

Renders each method's Gaussians at the input view and at left/right orbit positions (the HTML
viewer's default maximum angle), one row per method:

    python tools/demo_methods.py finish/7C203576.JPG --methods baseline outpaint_lama8 l2fill_lama

Output: results/demo/<photo>__<methods>.jpg
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sharp_core as core  # noqa: E402
from methods import METHODS  # noqa: E402
from sharp.utils import io  # noqa: E402


def look_at(c, t):
    f = (t - c) / np.linalg.norm(t - c)
    x = np.cross([0, 1, 0], f)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    R = np.stack([x, y, f])
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ c
    return torch.tensor(E, dtype=torch.float32, device="cuda")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--methods", nargs="+", default=["baseline"])
    ap.add_argument("--size", type=int, default=768, help="long side of each tile")
    ap.add_argument("--angle-scale", type=float, default=1.0, help="multiply the viewer's max orbit angle")
    ap.add_argument("--shared-orbit", action="store_true",
                    help="use the first method's orbit for every row (same metric camera motion); default is "
                         "a per-method orbit scaled to that method's own depth, as the HTML viewer does")
    args = ap.parse_args()

    model = core.load_model()
    cfg = types.SimpleNamespace(amp=None, precision="fp32", extra={})
    out_dir = core.ROOT / "work" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for photo in args.photos:
        img, _, f_px = io.load_rgb(photo)
        h, w = img.shape[:2]
        s = types.SimpleNamespace(name=photo.stem, left=img, f_px=float(f_px), cx0=w / 2, cy0=h / 2)
        sc = args.size / max(w, h)
        W, H = round(w * sc), round(h * sc)
        K = core.intrinsics(f_px * sc, W / 2, H / 2)
        rows = []
        ref = None
        for m in args.methods:
            g = METHODS[m](model, s, cfg)
            if ref is None or not args.shared_orbit:  # orbit scaled to this method's scene depth
                z = g.mean_vectors[0, :, 2]
                zs = z[torch.randperm(len(z), device="cuda")[:200000]]
                near, focus = float(zs.quantile(0.05)), float(zs.quantile(0.25))
                wig = 0.08 * np.hypot(w, h) / f_px * near
                ang = min(0.35, 1.8 * wig / focus) * args.angle_scale
                t = np.array([0, 0, focus])
                ref = [("left", look_at(np.array([-focus * np.sin(ang), 0, focus - focus * np.cos(ang)]), t)),
                       ("input view", look_at(np.zeros(3), t)),
                       ("right", look_at(np.array([focus * np.sin(ang), 0, focus - focus * np.cos(ang)]), t))]
            tiles = []
            for name, E in ref:
                col, _ = core.render(g, K, E, W, H)
                im = Image.fromarray((col.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8))
                ImageDraw.Draw(im).text((8, 8), f"{m} | {name}", fill=(255, 255, 0))
                tiles.append(im)
            rows.append(tiles)
            del g
            torch.cuda.empty_cache()
        grid = Image.new("RGB", (W * 3, H * len(rows)))
        for r, tiles in enumerate(rows):
            for c, im in enumerate(tiles):
                grid.paste(im, (c * W, r * H))
        out = out_dir / f"{photo.stem}__{'+'.join(args.methods)}.jpg"
        grid.save(out, quality=88)
        print(out.relative_to(core.ROOT), cfg.extra.get(photo.stem, ""))


if __name__ == "__main__":
    main()
