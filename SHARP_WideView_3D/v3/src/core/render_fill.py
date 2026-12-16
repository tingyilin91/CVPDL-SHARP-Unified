"""E10: render-space generative hole filling for SHARP (no retraining, no GT at test time).

SHARP -> render the novel view -> find the pixels SHARP never saw (disocclusions + out-of-view)
by forward-splatting the centres of its front Gaussian layer (one per input pixel) into the target
camera -> inpaint only those pixels of the render with
    lama   LaMa (big-lama TorchScript, 200 MB, checkpoints/big-lama.pt)
    sd     Stable Diffusion 1.5 inpainting fp16 (2 GB, checkpoints/sd15-inpaint), strength 1.0
    sdref  same model, strength 0.6: starts from SHARP's smear in the hole (refine, not invent)
    sdg2   SD1.5 with guidance 2 instead of 5 (fewer invented objects?)
    lamasd LaMa fill, then SD1.5 at strength 0.5 on top (LaMa's layout + SD's texture)
    none   SHARP render unchanged (control)

Runs in envs/genfill (venv on top of the sharp conda env, adds diffusers/transformers only):

    envs/genfill/bin/python tools/render_fill.py bench --fills none lama sd sdref [--scenes Adirondack]
    envs/genfill/bin/python tools/render_fill.py demo finish/7C203685.JPG --fills none lama sd

bench -> results/rfill_<method>_<fill>_fp32/{renders/, metrics.csv, summary.json} + leaderboard rows,
         and results/rfill_<method>_masks.json (predicted hole mask vs GT occluded+outside regions)
demo  -> results/demo/rfill_<photo>.jpg (rows: SHARP, hole mask, each fill; cols: left / right orbit)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sharp_core as core  # noqa: E402
from methods import METHODS  # noqa: E402

ROOT = core.ROOT
SD_DIR = ROOT / "checkpoints" / "sd15-inpaint"
PROMPT = "a photo, natural continuation of the background, seamless, detailed"
NEG = "person, animal, object, text, watermark, logo, frame, border, blurry, distorted"
FILL_LABEL = {"none": "SHARP", "lama": "SHARP + LaMa", "sd": "SHARP + SD1.5", "sdref": "SHARP + SD1.5 refine",
              "sdg2": "SHARP + SD1.5 cfg2", "lamasd": "SHARP + LaMa -> SD1.5 0.5"}


# --------------------------------------------------------------------------------------------- masks
@torch.no_grad()
def hole_mask(g, K, E, W: int, H: int, cell: float = 1.25, close: int = 1, grow: float = 1.0,
              win: int = 2, thr: float = 0.25, pts: torch.Tensor | None = None, n: int | None = None) -> torch.Tensor:
    """HxW bool: target pixels no front-layer Gaussian centre lands near (content SHARP never saw).

    Splat the n*n front-layer centres onto a grid of cells about one input-pixel spacing wide
    (cell * long side / n px; pts/n override the point set, e.g. for merged scenes), mark cells whose (2*win+1)^2 neighbourhood has < thr hits, clean the
    mask with an opening + closing, upsample and grow by
    `grow` cells so the mask also covers the smeared boundary Gaussians."""
    if pts is None:  # SHARP layout: 2 layers of n x n, front layer first
        hw = g.mean_vectors.shape[1] // 2
        n = int(round(hw ** 0.5))
        pts = g.mean_vectors[0, :hw]
    X = pts
    Xc = X @ E[:3, :3].T + E[:3, 3]
    z = Xc[:, 2]
    u = K[0, 0] * Xc[:, 0] / z.clamp(min=1e-6) + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / z.clamp(min=1e-6) + K[1, 2]
    c = cell * max(W, H) / n
    gw, gh = int(np.ceil(W / c)), int(np.ceil(H / c))
    gu, gv = torch.floor(u / c).long(), torch.floor(v / c).long()
    ok = (z > 1e-4) & (gu >= 0) & (gu < gw) & (gv >= 0) & (gv < gh)
    hit = torch.zeros(gh * gw, device=X.device)
    hit[gv[ok] * gw + gu[ok]] = 1.0
    hit = hit.view(1, 1, gh, gw)
    # density, not single cells: a cell is a hole when < `thr` of the cells around it got a point
    # (noisy far depths, e.g. sky, scatter points sparsely but SHARP's large Gaussians still cover them)
    dens = F.avg_pool2d(hit, 2 * win + 1, 1, win, count_include_pad=False)
    hole = (dens < thr).float()
    k = 2 * close + 1
    hole = F.max_pool2d(-F.max_pool2d(-hole, k, 1, close), k, 1, close)  # open: drop specks
    hole = -F.max_pool2d(-F.max_pool2d(hole, k, 1, close), k, 1, close)  # close: fill pinholes
    hole = F.interpolate(hole, size=(H, W), mode="nearest")
    r = max(1, int(round(grow * c)))
    hole = F.max_pool2d(hole, 2 * r + 1, 1, r)
    return hole[0, 0] > 0.5


# --------------------------------------------------------------------------------------------- fills
_SD = None


def sd_pipe():
    global _SD
    if _SD is None:
        from diffusers import StableDiffusionInpaintPipeline
        _SD = StableDiffusionInpaintPipeline.from_pretrained(
            str(SD_DIR), torch_dtype=torch.float16, variant="fp16",
            safety_checker=None, requires_safety_checker=False).to("cuda")
        _SD.set_progress_bar_config(disable=True)
    return _SD


@torch.no_grad()
def sd_inpaint(img: np.ndarray, mask: np.ndarray, long: int = 1024, strength: float = 1.0, steps: int = 25,
               guidance: float = 5.0, seed: int = 0) -> np.ndarray:
    """SD1.5-inpainting at <= `long` px (multiples of 64), pasted back only inside the mask."""
    h, w = img.shape[:2]
    s = min(long, max(h, w)) / max(h, w)
    ww, hh = max(64, round(w * s / 64) * 64), max(64, round(h * s / 64) * 64)
    im = Image.fromarray(img).resize((ww, hh), Image.BICUBIC)
    mk = Image.fromarray(mask.astype(np.uint8) * 255).resize((ww, hh), Image.BILINEAR).point(lambda p: 255 if p else 0)
    out = sd_pipe()(prompt=PROMPT, negative_prompt=NEG, image=im, mask_image=mk, height=hh, width=ww,
                    strength=strength, num_inference_steps=steps, guidance_scale=guidance,
                    generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    out = np.array(out.resize((w, h), Image.BICUBIC)).astype(np.float32)
    return feather(img, out, mask)


def feather(img: np.ndarray, out: np.ndarray, mask: np.ndarray, r: int = 3) -> np.ndarray:
    """Blend `out` into `img`: 1 inside the mask, Gaussian fall-off over ~r px outside (hides seams)."""
    m = torch.from_numpy(mask).float()[None, None]
    k = 4 * r + 1
    xs = torch.arange(k, dtype=torch.float32) - 2 * r
    g1 = torch.exp(-xs ** 2 / (2 * r * r)); g1 = g1 / g1.sum()
    a = F.conv2d(F.max_pool2d(m, 2 * r + 1, 1, r), g1.view(1, 1, 1, k), padding=(0, 2 * r))
    a = F.conv2d(a, g1.view(1, 1, k, 1), padding=(2 * r, 0))
    a = torch.maximum(a, m)[0, 0].numpy()[..., None]
    return (a * out + (1 - a) * img.astype(np.float32) + 0.5).clip(0, 255).astype(np.uint8)


def fill(kind: str, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if kind == "none" or not mask.any():
        return img
    if kind == "lama":
        import inpaint
        return inpaint.lama_inpaint(img, mask)
    if kind == "sd":
        return sd_inpaint(img, mask)
    if kind == "sdref":
        return sd_inpaint(img, mask, strength=0.6)
    if kind == "sdg2":
        return sd_inpaint(img, mask, guidance=2.0)
    if kind == "lamasd":  # LaMa lays out the structure, SD (half strength) only adds texture on top
        import inpaint
        return sd_inpaint(inpaint.lama_inpaint(img, mask), mask, strength=0.5)
    raise ValueError(kind)


def to_u8(color: torch.Tensor) -> np.ndarray:
    return (color.permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()


# --------------------------------------------------------------------------------------------- bench
def bench(args) -> int:
    from eval_stereo import load_middlebury
    from analyze_regions import region_masks

    samples = load_middlebury(ROOT / "data" / "middlebury2014", args.scenes)
    model = core.load_model()
    cfg = argparse.Namespace(amp=core.set_precision("fp32"), precision="fp32", extra={})
    renders, masks, regions, t_sharp, mstats = {}, {}, {}, {}, []
    for s in samples:  # phase 1: SHARP + hole masks
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = METHODS[args.method](model, s, cfg)
        h, w = s.right.shape[:2]
        K1 = core.intrinsics(s.f_px, s.cx1, s.cy1)
        E = torch.eye(4, device="cuda")
        E[0, 3] = -s.baseline_m
        color, alpha = core.render(g, K1, E, w, h)
        m = hole_mask(g, K1, E, w, h, cell=args.cell, grow=args.grow, thr=args.thr) | (alpha[0] < 0.5)
        torch.cuda.synchronize()
        t_sharp[s.name] = time.perf_counter() - t0
        renders[s.name], masks[s.name] = to_u8(color), m.cpu().numpy()
        rg = region_masks(s.scene_dir)
        regions[s.name] = rg
        gt_fill = rg["occluded"] | rg["outside"]
        known = ~rg["unknown"]
        pm = masks[s.name] & known
        tp = float((pm & gt_fill).sum())
        mstats.append({"scene": s.name, "mask_%": round(100 * masks[s.name].mean(), 2),
                       "gt_fill_%": round(100 * gt_fill.mean(), 2),
                       "precision": round(tp / max(1.0, pm.sum()), 3), "recall": round(tp / max(1.0, gt_fill.sum()), 3)})
        print(f"  {s.name:<12} mask {mstats[-1]['mask_%']:5.1f}%  gt {mstats[-1]['gt_fill_%']:5.1f}%  "
              f"P {mstats[-1]['precision']:.2f} R {mstats[-1]['recall']:.2f}", flush=True)
        del g
    del model
    gc.collect()
    torch.cuda.empty_cache()
    mean_ms = {k: float(np.mean([r[k] for r in mstats])) for k in ("mask_%", "gt_fill_%", "precision", "recall")}
    (ROOT / "work" / f"rfill_{args.method}_masks.json").write_text(
        json.dumps({"cell": args.cell, "grow": args.grow, "thr": args.thr, "mean": mean_ms, "scenes": mstats}, indent=2))
    print("mask vs GT occluded+outside:", {k: round(v, 3) for k, v in mean_ms.items()}, flush=True)

    outs, t_fill = {}, {}
    for kind in args.fills:  # phase 2: fills
        run = f"rfill_{args.method}_{kind}_fp32"
        (ROOT / "work" / run / "renders").mkdir(parents=True, exist_ok=True)
        outs[kind], t_fill[kind] = {}, {}
        for s in samples:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = fill(kind, renders[s.name], masks[s.name])
            torch.cuda.synchronize()
            t_fill[kind][s.name] = time.perf_counter() - t0
            outs[kind][s.name] = res
            Image.fromarray(res).save(ROOT / "work" / run / "renders" / f"{s.name}.png")
        print(f"  fill {kind}: {np.mean(list(t_fill[kind].values())):.2f}s/scene", flush=True)
    global _SD
    _SD = None
    gc.collect()
    torch.cuda.empty_cache()

    import lpips  # phase 3: metrics
    from DISTS_pytorch import DISTS
    lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    lp_sp = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda().eval()
    dists = DISTS().cuda().eval()
    board = ROOT / "work" / "leaderboard.csv"
    print(f"\n{'fill':<8}{'DISTS':>8}{'LPIPS':>8}{'PSNR':>8}{'occ':>8}{'out':>8}{'vis':>8}{'mask':>8}   (region LPIPS maps)")
    with torch.no_grad():
        for kind in args.fills:
            run = f"rfill_{args.method}_{kind}_fp32"
            rows = []
            for s in samples:
                x = core.image_to_tensor(outs[kind][s.name])
                y = core.image_to_tensor(s.right)
                lmap = lp_sp(x, y, normalize=True)[0, 0].cpu().numpy()
                rg = regions[s.name]
                row = {"scene": s.name, "DISTS": float(dists(x, y)), "LPIPS": float(lp(x, y, normalize=True)),
                       "PSNR": float(10 * torch.log10(1 / torch.mean((x - y) ** 2))),
                       "occluded_lpips": float(lmap[rg["occluded"]].mean()) if rg["occluded"].any() else np.nan,
                       "outside_lpips": float(lmap[rg["outside"]].mean()) if rg["outside"].any() else np.nan,
                       "visible_lpips": float(lmap[rg["visible"]].mean()),
                       "mask_lpips": float(lmap[masks[s.name]].mean()) if masks[s.name].any() else np.nan,
                       "predict_s": round(t_sharp[s.name] + t_fill[kind][s.name], 3)}
                rows.append(row)
                torch.cuda.empty_cache()
            with open(ROOT / "work" / run / "metrics.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            mean = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k != "scene"}
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            (ROOT / "work" / run / "summary.json").write_text(json.dumps(
                {"run": run, "method": f"rfill_{kind}", "base": args.method, "num_scenes": len(rows),
                 **{k: round(v, 4) for k, v in mean.items()}, "timestamp": ts}, indent=2))
            if not args.no_board:
                with open(board, "a", newline="") as f:
                    csv.writer(f).writerow([ts, run, f"rfill_{kind}", "fp32", len(rows), f"{mean['DISTS']:.4f}",
                                            f"{mean['LPIPS']:.4f}", f"{mean['PSNR']:.2f}", f"{mean['predict_s']:.2f}"])
            print(f"{kind:<8}{mean['DISTS']:>8.4f}{mean['LPIPS']:>8.4f}{mean['PSNR']:>8.2f}{mean['occluded_lpips']:>8.3f}"
                  f"{mean['outside_lpips']:>8.3f}{mean['visible_lpips']:>8.3f}{mean['mask_lpips']:>8.3f}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------- demo
def demo(args) -> int:
    from demo_methods import look_at
    from sharp.utils import io

    model = core.load_model()
    cfg = types.SimpleNamespace(amp=None, precision="fp32", extra={})
    out_dir = ROOT / "work" / "demo"
    jobs = []
    for photo in args.photos:  # phase 1: SHARP renders + masks
        img, _, f_px = io.load_rgb(photo)
        h, w = img.shape[:2]
        s = types.SimpleNamespace(name=photo.stem, left=img, f_px=float(f_px), cx0=w / 2, cy0=h / 2)
        sc = args.size / max(w, h)
        W, H = round(w * sc), round(h * sc)
        K = core.intrinsics(f_px * sc, W / 2, H / 2)
        g = METHODS[args.method](model, s, cfg)
        z = g.mean_vectors[0, :, 2]
        zs = z[torch.randperm(len(z), device="cuda")[:200000]]
        near, focus = float(zs.quantile(0.05)), float(zs.quantile(0.25))
        wig = 0.08 * np.hypot(w, h) / f_px * near
        ang = min(0.35, 1.8 * wig / focus) * args.angle_scale
        t = np.array([0, 0, focus])
        views = []
        for name, sgn in (("left", -1), ("right", 1)):
            E = look_at(np.array([sgn * focus * np.sin(ang), 0, focus - focus * np.cos(ang)]), t)
            col, alpha = core.render(g, K, E, W, H)
            m = hole_mask(g, K, E, W, H, cell=args.cell, grow=args.grow, thr=args.thr) | (alpha[0] < 0.5)
            views.append((name, to_u8(col), m.cpu().numpy()))
        jobs.append((photo, views))
        del g
        torch.cuda.empty_cache()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    for photo, views in jobs:  # phase 2: fills + grid
        rows = []
        for name, im, m in views:
            col = [("SHARP", im)]
            ov = im.copy()
            ov[m] = (0.45 * ov[m] + 0.55 * np.array([255, 0, 160])).astype(np.uint8)
            col.append((f"hole mask {100 * m.mean():.1f}%", ov))
            for kind in args.fills:
                if kind != "none":
                    col.append((FILL_LABEL[kind], fill(kind, im, m)))
            rows.append((name, col))
        H, W = views[0][1].shape[:2]
        nr = len(rows[0][1])
        grid = Image.new("RGB", (W * len(rows), H * nr))
        for c, (name, col) in enumerate(rows):
            for r, (lab, im) in enumerate(col):
                tile = Image.fromarray(im)
                ImageDraw.Draw(tile).text((8, 8), f"{lab} | {name}", fill=(255, 255, 0))
                grid.paste(tile, (c * W, r * H))
        out = out_dir / f"rfill_{photo.stem}{args.tag}.jpg"
        grid.save(out, quality=90)
        print(out.relative_to(ROOT), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--scenes", nargs="*", default=None)
    b.add_argument("--no-board", action="store_true")
    d = sub.add_parser("demo")
    d.add_argument("photos", nargs="+", type=Path)
    d.add_argument("--size", type=int, default=768)
    d.add_argument("--angle-scale", type=float, default=1.0)
    d.add_argument("--tag", default="")
    for p in (b, d):
        p.add_argument("--method", default="baseline", choices=sorted(METHODS))
        p.add_argument("--fills", nargs="+", default=["none", "lama", "sd"], choices=list(FILL_LABEL))
        p.add_argument("--cell", type=float, default=1.25)
        p.add_argument("--grow", type=float, default=1.0)
        p.add_argument("--thr", type=float, default=0.25, help="hole if < thr of nearby cells got a point")
    args = ap.parse_args()
    return bench(args) if args.mode == "bench" else demo(args)


if __name__ == "__main__":
    sys.exit(main())
