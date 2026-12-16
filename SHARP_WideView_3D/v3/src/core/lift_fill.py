"""E11: lift generative hole fills back into 3D, so the fill is one consistent scene (no per-frame flicker).

    photo -> SHARP -> for each anchor view (left / right orbit at the viewer's max angle):
        render colour + depth -> hole mask (render_fill.hole_mask, no GT)
        -> fill the holes (LaMa -> SD1.5 at strength 0.5, render_fill "lamasd")
        -> SHARP on the filled image with the anchor camera's intrinsics
        -> align its depth to the rendered depth of the known pixels (edge-aware ratio map, E09)
        -> move it into the input frame, keep only front-layer Gaussians predicted from hole pixels
           that the input view cannot see (outside its image or behind its surface)
        -> drop SHARP's mid-depth "curtain" Gaussians whose centres land inside the anchor's hole
           (they are the smear seen when the camera moves, and can hide the fill; opt-in with --cull)
        -> append them to the scene (the next anchor already sees this fill)

    python src/core/lift_fill.py finish/7C203685.JPG finish/7C203576.JPG [--viewer]

Outputs results/demo/lift_<photo>.jpg (rows: SHARP / SHARP + 3D fill, cols: orbit -1 .. +1),
results/demo/lift_<photo>.json (hole % per view before/after, input-view PSNR before vs after),
and with --viewer results/viewers/<photo>__lift_lamasd.html.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402
from demo_methods import look_at  # noqa: E402
from methods import _guided_logratio, predict_with_depth  # noqa: E402
from sharp.utils import io  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, apply_transform  # noqa: E402

ROOT = core.ROOT


def render_full(g, K, E, W, H):
    out = core.GSplatRenderer(color_space="linearRGB")(
        g, extrinsics=E[None], intrinsics=K[None], image_width=W, image_height=H)
    return out.color[0].clamp(0, 1), out.alpha[0, 0], out.depth[0, 0]


def concat(a: Gaussians3D, b: Gaussians3D) -> Gaussians3D:
    return Gaussians3D(*[torch.cat([x, y], 1) for x, y in zip(a, b)])


def subset(g: Gaussians3D, idx: torch.Tensor) -> Gaussians3D:
    return Gaussians3D(*[x[:, idx] for x in g])


def sd_to(device: str):
    if rf._SD is not None:
        import logging
        logging.getLogger("diffusers.pipelines.pipeline_utils").setLevel(logging.ERROR)
        rf._SD.to(device)
    torch.cuda.empty_cache()


def orbit(focus: float, ang: float, frac: float) -> torch.Tensor:
    a = ang * frac
    return look_at(np.array([focus * np.sin(a), 0, focus - focus * np.cos(a)]), np.array([0, 0, focus]))


@torch.no_grad()
def lift_anchor(model, cfg, g, front, K0, W0, H0, D0, A0, E, fill_kind="lamasd", tol=0.03, sigma_d=0.1,
                regen_blur=False):
    """One anchor view. Returns (new Gaussians in the input frame, stats). `front` = front-layer centres
    of the current scene (for the hole mask), D0/A0 = depth/alpha of the scene seen from the input view.
    fill_kind: a render_fill kind, or a callable (img, hole, region) -> filled image (E14: Difix).
    regen_blur (E14): the regenerated region is hole | blurry (regen_blur.regen_mask), not only the hole."""
    W, H = W0, H0
    K = K0
    col, alpha, depth = render_full(g, K, E, W, H)
    n0 = 768
    hole = rf.hole_mask(g, K, E, W, H, pts=front, n=n0) | (alpha < 0.5)
    gen = hole
    if regen_blur:
        import regen_blur as rb
        st_, sz_, _ = rb.blur_maps(g, K, E, W, H)
        gen = rb.regen_mask(st_, sz_, hole, rb.size_threshold(g, K, W, H))
    img = rf.to_u8(col)
    if callable(fill_kind):
        filled = fill_kind(img, hole.cpu().numpy(), gen.cpu().numpy())
    else:
        sd_to("cuda")
        filled = rf.fill(fill_kind, img, gen.cpu().numpy())
        sd_to("cpu")
    # SHARP on the filled anchor image, depth aligned to the rendered depth where the scene is known
    s2 = types.SimpleNamespace(name="anchor", left=filled, f_px=float(K[0, 0]), cx0=float(K[0, 2]), cy0=float(K[1, 2]))
    _, d0 = predict_with_depth(model, s2, cfg)
    d0 = d0.clone()
    ext = torch.where(gen | (alpha < 0.95), torch.full_like(depth, float("nan")), depth)[None, None]
    ext = F.interpolate(ext, size=d0.shape[-2:], mode="nearest")
    lr, med = _guided_logratio(d0, ext, sigma_d=sigma_d)
    g2, _ = predict_with_depth(model, s2, cfg, depth=d0 * torch.exp(lr))
    # front-layer Gaussians predicted from hole pixels
    hw = g2.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    idx = torch.arange(hw, device="cuda")
    px = ((idx % n).float() + 0.5) / n * W
    py = ((idx // n).float() + 0.5) / n * H
    in_hole = gen[py.long().clamp(0, H - 1), px.long().clamp(0, W - 1)]
    sel = idx[in_hole]
    g2s = apply_transform(subset(g2, sel), torch.linalg.inv(E)[:3, :4])
    # drop what the input view would see (keeps the input view unchanged)
    p = g2s.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-6)
    u = K0[0, 0] * p[:, 0] / z + K0[0, 2]
    v = K0[1, 1] * p[:, 1] / z + K0[1, 2]
    inside = (u >= 0) & (u < W0) & (v >= 0) & (v < H0) & (p[:, 2] > 0)
    ui, vi = u.long().clamp(0, W0 - 1), v.long().clamp(0, H0 - 1)
    hidden = (p[:, 2] > D0[vi, ui] * (1 + tol)) & (A0[vi, ui] > 0.5)
    keep = ~inside | hidden
    # "curtain": SHARP's mid-depth Gaussians at depth edges sit sparsely inside the hole seen from the
    # anchor (the density mask ignores them) and would hide the fill; flag every scene Gaussian whose
    # centre lands in the hole (mask not grown, so the foreground silhouette is kept)
    core_hole = rf.hole_mask(g, K, E, W, H, pts=front, n=n0, grow=0.0)
    q = g.mean_vectors[0] @ E[:3, :3].T + E[:3, 3]
    qz = q[:, 2].clamp(min=1e-6)
    qu = (K[0, 0] * q[:, 0] / qz + K[0, 2]).long()
    qv = (K[1, 1] * q[:, 1] / qz + K[1, 2]).long()
    qin = (qu >= 0) & (qu < W) & (qv >= 0) & (qv < H) & (q[:, 2] > 0)
    curtain = qin & core_hole[qv.clamp(0, H - 1), qu.clamp(0, W - 1)]
    st = {"hole_%": round(100 * float(hole.float().mean()), 2), "gen_%": round(100 * float(gen.float().mean()), 2),
          "ratio_med": round(med, 4),
          "from_hole": int(sel.numel()), "kept": int(keep.sum()), "curtain": int(curtain.sum())}
    return subset(g2s, torch.nonzero(keep)[:, 0]), st, filled, gen.cpu().numpy(), curtain


def orbit_params(g, w: int, h: int, f_px: float, angle_scale: float = 1.0):
    """(focus depth, max orbit angle) exactly as the HTML viewer and demo_methods.py choose them."""
    z = g.mean_vectors[0, :, 2]
    zs = z[torch.randperm(len(z), device=z.device)[:200000]]
    near, focus = float(zs.quantile(0.05)), float(zs.quantile(0.25))
    wig = 0.08 * np.hypot(w, h) / f_px * near
    return focus, min(0.35, 1.8 * wig / focus) * angle_scale


@torch.no_grad()
def build_lift(model, cfg, g, w, h, f_px, focus, ang, anchors=(-1.0, 1.0), fill="lamasd", cull=False,
               anchor_size=1536, tag="", regen_blur=False, n_front=None, extra_front=None):
    """SHARP scene g (input frame) -> scene with the anchor-view fills lifted into 3D.
    Returns (lifted Gaussians, their front-layer centres, stats, [(anchor, filled image, hole mask)]).
    n_front / extra_front: when g is not a plain SHARP output (E15 side faces appended), the number of its
    front-layer Gaussians and extra centres that count as surface for the hole mask."""
    hw = g.mean_vectors.shape[1] // 2 if n_front is None else n_front
    sa = anchor_size / max(w, h)
    Wa, Ha = round(w * sa), round(h * sa)
    Ka = core.intrinsics(f_px * sa, Wa / 2, Ha / 2)
    I = torch.eye(4, device="cuda")
    _, A0, D0 = render_full(g, Ka, I, Wa, Ha)
    alive = torch.ones(g.mean_vectors.shape[1], dtype=torch.bool, device="cuda")
    fills = []

    def scene():
        out = subset(g, torch.nonzero(alive)[:, 0])
        for f_ in fills:
            out = concat(out, f_)
        fr = [g.mean_vectors[0, :hw][alive[:hw]]] + ([] if extra_front is None else [extra_front]) \
            + [f_.mean_vectors[0] for f_ in fills]
        return out, torch.cat(fr, 0)

    stats = {"angle_rad": round(ang, 4), "cull": cull, "anchors": []}
    anchor_imgs = []
    g_lift, front = scene()
    for a in anchors:
        new, st, filled, hole, curtain = lift_anchor(model, cfg, g_lift, front, Ka, Wa, Ha, D0, A0,
                                                     orbit(focus, ang, a), fill, regen_blur=regen_blur)
        if cull:  # curtain flags index the current scene: map back to the original Gaussians
            orig_idx = torch.nonzero(alive)[:, 0]
            alive[orig_idx[curtain[:orig_idx.numel()]]] = False
        st["anchor"] = a
        stats["anchors"].append(st)
        anchor_imgs.append((a, filled, hole))
        fills.append(new)
        g_lift, front = scene()
        print(f"  {tag} anchor {a:+.2f}: {st}", flush=True)
    stats["culled"] = int((~alive).sum())
    return g_lift, front, stats, anchor_imgs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--fill", default="lamasd", choices=list(rf.FILL_LABEL))
    ap.add_argument("--anchors", nargs="+", type=float, default=[-1.0, 1.0], help="orbit fractions to fill at")
    ap.add_argument("--views", nargs="+", type=float, default=[-1.0, -0.5, 0.0, 0.5, 1.0])
    ap.add_argument("--size", type=int, default=768, help="long side of the demo tiles")
    ap.add_argument("--anchor-size", type=int, default=1536, help="long side of the anchor renders")
    ap.add_argument("--angle-scale", type=float, default=1.0)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--cull", action="store_true",
                    help="also drop SHARP's mid-depth 'curtain' Gaussians that land inside the anchor holes "
                         "(mixed in E11: cleaner castle sky, a small dark blob on kumamon; off by default)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model = core.load_model()
    cfg = types.SimpleNamespace(amp=None, precision="fp32", extra={})
    for photo in args.photos:
        img, _, f_px = io.load_rgb(photo)
        h, w = img.shape[:2]
        s = types.SimpleNamespace(name=photo.stem, left=img, f_px=float(f_px), cx0=w / 2, cy0=h / 2)
        g, _ = predict_with_depth(model, s, cfg)
        hw = g.mean_vectors.shape[1] // 2
        focus, ang = orbit_params(g, w, h, f_px, args.angle_scale)
        I = torch.eye(4, device="cuda")
        g_lift, front, stats, anchor_imgs = build_lift(model, cfg, g, w, h, f_px, focus, ang, args.anchors,
                                                       args.fill, args.cull, args.anchor_size, tag=photo.stem)
        stats["photo"] = photo.name

        # compare SHARP vs lifted scene at every view (tiles at --size), hole % before/after (no GT)
        sc = args.size / max(w, h)
        W, H = round(w * sc), round(h * sc)
        K = core.intrinsics(f_px * sc, W / 2, H / 2)
        rows = {"SHARP": [], f"SHARP + 3D fill ({args.fill})": []}
        stats["views"] = []
        for v in args.views:
            E = orbit(focus, ang, v)
            rec = {"view": v}
            for (lab, gg, pts) in (("SHARP", g, g.mean_vectors[0, :hw]),
                                   (f"SHARP + 3D fill ({args.fill})", g_lift, front)):
                col, alpha, _ = render_full(gg, K, E, W, H)
                hole = rf.hole_mask(gg, K, E, W, H, pts=pts, n=768) | (alpha < 0.5)
                rec["hole_%" if lab == "SHARP" else "hole_lift_%"] = round(100 * float(hole.float().mean()), 2)
                tile = Image.fromarray(rf.to_u8(col))
                ImageDraw.Draw(tile).text((8, 8), f"{lab} | orbit {v:+.1f}", fill=(255, 255, 0))
                rows[lab].append(tile)
            stats["views"].append(rec)
        c0 = rf.to_u8(render_full(g, K, I, W, H)[0]).astype(np.float32)
        c1 = rf.to_u8(render_full(g_lift, K, I, W, H)[0]).astype(np.float32)
        stats["input_view_psnr_vs_sharp"] = round(float(10 * np.log10(255 ** 2 / max(1e-6, ((c0 - c1) ** 2).mean()))), 2)
        stats["gaussians"] = {"sharp": int(g.mean_vectors.shape[1]), "lift": int(g_lift.mean_vectors.shape[1])}
        grid = Image.new("RGB", (W * len(args.views), H * len(rows)))
        for r, tiles in enumerate(rows.values()):
            for c, t in enumerate(tiles):
                grid.paste(t, (c * W, r * H))
        out = ROOT / "work" / "demo" / f"lift_{photo.stem}{args.tag}.jpg"
        grid.save(out, quality=90)
        for a, filled, hole in anchor_imgs:  # what the generator saw at each anchor
            ov = filled.copy()
            ov[hole] = (0.6 * ov[hole] + 0.4 * np.array([255, 0, 160])).astype(np.uint8)
            Image.fromarray(np.concatenate([filled, ov], 1)).resize((2 * W, H)).save(
                ROOT / "work" / "demo" / f"lift_{photo.stem}{args.tag}_anchor{a:+.1f}.jpg", quality=88)
        (ROOT / "work" / "demo" / f"lift_{photo.stem}{args.tag}.json").write_text(json.dumps(stats, indent=2))
        print(out.relative_to(ROOT), json.dumps(stats["views"]), "input PSNR", stats["input_view_psnr_vs_sharp"], flush=True)
        if args.viewer:
            from export_viewer import export_html
            from export_method_viewer import write_index
            vo = ROOT / "work" / "viewers" / f"{photo.stem}__lift_{args.fill}{args.tag}.html"
            export_html(g_lift, float(f_px), (w, h), vo, f"{photo.stem} — SHARP + 3D fill ({args.fill})",
                        {"method": f"lift_{args.fill}"})
            write_index(vo.parent)
            print(vo.relative_to(ROOT), flush=True)
        del g, g_lift
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
