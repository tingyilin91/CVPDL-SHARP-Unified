"""L20 baseline: SHARP (original) rendered on a yaw x pitch grid around the L11 orbit pivot, plus object masks.
Caches the raw SHARP Gaussians and the parse objects for later L20 experiments.
Usage: python l20_base.py <slug> [...]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

SELF = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF))
import l14_genab as B  # noqa: E402
from l14_genab import L, PA, C12, CAM, Gaussians3D  # noqa: E402
from l13_mvfix import crop_work  # noqa: E402

OUT = L.ROOT / "work" / "fast_ext" / "l20"
YAWS = (-20, 0, 20)
PITCHES = (10, 0, -10)


def clamp_pivot(d):
    """R07: orbit pivot no farther than 1.5x the nearest content (5th pct depth). Otherwise the camera translates past
    near surfaces (indoor walls, crowd shoulders) and they sweep over the view. Outdoor subject photos: ratio ~1.1."""
    if os.environ.get("L20_PIVOT", "1") != "1" or "P_orig" in d:
        return d
    P = np.asarray(d["P"], float).copy()
    mv = d["g"].mean_vectors[0]
    op = d["g"].opacities[0].reshape(-1)
    z = mv[op > 0.3, 2].float()
    z5 = float(torch.quantile(z[torch.randperm(z.numel(), device=z.device)[:200000]], 0.05))
    q = float(np.linalg.norm(P[:3]))
    k = min(1.0, 1.5 * z5 / max(q, 1e-6))
    d["P_orig"] = P.tolist()
    P[:3] *= k
    d["P"] = P.tolist()
    d["pivot_scale"] = k
    return d


def load_scene(slug: str, sharp=None, sam=None) -> dict:
    """Raw SHARP + camera + parse objects, cached in OUT/cache/<slug>.pt."""
    cp = OUT / "cache" / f"{slug}.pt"
    if cp.exists():
        d = torch.load(cp, weights_only=False)
        d["g"] = Gaussians3D(*[t.cuda() for t in d["g"]])
        return clamp_pivot(d)
    info = L.load_photo_auto(slug)
    img, cx, cy = crop_work(info)
    hw, ww = img.shape[:2]
    f = float(info["f_px"])
    s = CAM.LONG / max(hw, ww)
    H, W = round(hw * s), round(ww * s)
    img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
    f_d, cxd, cyd = f * s, cx * s, cy * s
    own = sharp is None
    if own:
        sharp = L.core.load_model()
    g = L.core.predict(sharp, img, f, cx=cx, cy=cy)
    if own:
        del sharp
    st1 = json.loads((B.M.S1_OUT / slug / "stats.json").read_text())
    pp = L.ROOT / "work" / "fast_ext" / "l11" / "parse" / slug / "parse.json"
    parse_js = json.loads(pp.read_text()) if pp.exists() else {}
    objs = []
    if parse_js.get("things"):
        own_sam = sam is None
        if own_sam:
            sam = L.Sam()
        for o in PA.objects(parse_js, img, sam, W, H):
            objs.append({k: o[k] for k in ("name", "m_s", "role", "shape", "upright", "sharp") if k in o})
        if own_sam:
            sam.release()
    d = dict(slug=slug, img_s=img_s, W=W, H=H, f_d=f_d, cx=cxd, cy=cyd, f=f, P=st1["plan_world"]["P"],
             gravity=st1["gravity"], parse=parse_js, objs=objs)
    cp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**d, "g": [t.detach().cpu() for t in (g.mean_vectors, g.singular_values, g.quaternions, g.colors, g.opacities)]}, cp)
    d["g"] = g
    return clamp_pivot(d)


def K_of(d):
    return L.core.intrinsics(d["f_d"], d["cx"], d["cy"]).cuda()


def render(g, d, yaw, pitch, bg=(0, 0, 0)):
    E = C12.cam_2d(d["P"], float(yaw), float(pitch), 0.0)
    col, al, dep = L.lf.render_full(g, K_of(d), E, d["W"], d["H"])
    bgt = torch.tensor(bg, device=col.device, dtype=col.dtype).view(3, 1, 1) / 255.0
    col = col + (1 - al[None]) * bgt
    rgb = (col.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return rgb, al.cpu().numpy(), dep.cpu().numpy()


def grid(ims, labels, cols, tw):
    th = None
    tiles = []
    for im in ims:
        im = Image.fromarray(im) if isinstance(im, np.ndarray) else im
        im = im.resize((tw, round(im.height * tw / im.width)), Image.LANCZOS)
        th = im.height
        tiles.append(im)
    rows = (len(tiles) + cols - 1) // cols
    G = Image.new("RGB", (cols * tw, rows * (th + 16)), "white")
    for i, (t, lb) in enumerate(zip(tiles, labels)):
        x, y = (i % cols) * tw, (i // cols) * (th + 16)
        G.paste(t, (x, y + 16))
        ImageDraw.Draw(G).text((x + 4, y + 2), lb, fill="black")
    return G


def main():
    slugs = sys.argv[1:]
    sharp = L.core.load_model()
    sam = L.Sam()
    for slug in slugs:
        t0 = time.time()
        d = load_scene(slug, sharp, sam)
        od = OUT / "base" / slug
        od.mkdir(parents=True, exist_ok=True)
        ims, lbs = [], []
        for p in PITCHES:
            for y in YAWS:
                im, al, _ = render(d["g"], d, y, p)
                ims.append(im)
                lbs.append(f"SHARP yaw {y:+d} pitch {p:+d}  holes {100 * (al < 0.5).mean():.1f}%")
        grid(ims, lbs, 3, 520).save(od / "grid.jpg", quality=88)
        ov = d["img_s"].copy()
        rng = np.random.default_rng(0)
        for o in d["objs"]:
            c = rng.integers(60, 255, 3)
            ov[o["m_s"]] = (0.5 * ov[o["m_s"]] + 0.5 * c).astype(np.uint8)
        Image.fromarray(ov).save(od / "objects.jpg", quality=85)
        (od / "objects.json").write_text(json.dumps([{k: o[k] for k in ("name", "role", "shape", "upright")} for o in d["objs"]], ensure_ascii=False))
        print(f"[L20 base] {slug} {time.time() - t0:.1f}s objs={[(o['name'], o['role'], o['shape']) for o in d['objs']]}", flush=True)
    sam.release()


if __name__ == "__main__":
    main()
