"""Depth rethink, first complete version (night): part 1 (camera) + part 2 (heads), SHARP 原版 otherwise.

Part 1 -- camera.  A picture without EXIF used the 30 mm default focal; it now gets Depth Pro's focal estimate
(p1_focal.py).  SHARP runs once at that focal (its depth scales with the focal, X / Y stay: relief and gaps grow
or shrink together).  The orbit is re-planned on the new depth by the unchanged E38-C rule, including its angle
budget (how far the camera may turn before too much unseen area shows): a deeper scene may turn less.
Part 2 -- heads (familiar-shape prior).  A head seen from any side has its silhouette roughly in one plane facing
the camera, and the visible half bulges toward the camera by about 0.4 x its silhouette width.  SHARP often makes
a head a flat card, sometimes tilted (插畫雙人: face 10 cm behind the hair side, bulge 0.08 x width).  Each head
(results/e38/heads masks: hair + face) gets: silhouette plane at the median SHARP depth of its inner outline band,
shape a dome sqrt(d(2R-d)) on the silhouette's distance-to-outline d (V1_HEAD_SHAPE=normals: Marigold normals
integrated instead), scaled so its top 2 % stands K_HEAD x width in front.
The change spreads onto whatever is joined to the head in SHARP's depth (neck, hair, a dog the cheek presses on),
fading over FEATHER x head width, and stops at depth steps (occlusion edges); nothing else moves.
The change spreads by screened diffusion over cells whose SHARP depth is continuous with the head (|dz|/z < 5 %).
The scene is deformed, not re-predicted: p_transport (Jacobian of the per-cell depth ratio).  SHARP's second layer
(what it put behind a surface to fill disocclusions) stays put, only kept behind the moved surface.
    python src/core/v1_run.py <prefixes...>
-> results/fast_ext/v1/<slug>/{p1,v1}/{tag}_{c,k}NN.jpg, results/fast_ext/v1/runs.json, heads_<slug>.jpg (check)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
sys.path[:0] = [str(SELF), str(ROOT / "tools")]
import common as FC  # noqa: E402
import e36_side_orbit as so  # noqa: E402
import e38_camera as ec  # noqa: E402
import m1_dn as M1  # noqa: E402
import normals as NR  # noqa: E402
import p1_run as P1  # noqa: E402
import p_transport as T  # noqa: E402
import sharp_core as core  # noqa: E402

OUT = Path(__import__("os").environ.get("V1_OUT", str(ROOT / "work" / "fast_ext" / "v1")))
ec.OUT = ROOT / "work" / "fast_ext" / "p1" / "cam"
K_HEAD = 0.4
HEAD_SHAPE = __import__("os").environ.get("V1_HEAD_SHAPE", "dome")  # dome | normals (Marigold, Poisson)
FEATHER = 0.35
SMOOTH_CELLS = float(__import__("os").environ.get("V1_SMOOTH", "3"))  # SHARP fine-offset scale kept under the new head shape
K_BODY = 0.5  # body: minimum relief = K_BODY x distance to the outline (round limbs / torso: bulge ~ K_BODY/2 x chord)
BODY = __import__("os").environ.get("V1_BODY", "0") == "1"  # off: on 6 test photos it flattened bodies SHARP already made round (see LOG)


def sync():
    torch.cuda.synchronize()
    return time.time()


def grid_mask(m: np.ndarray, n: int) -> torch.Tensor:
    t = torch.from_numpy(m.astype(np.float32)).cuda()[None, None]
    return F.interpolate(t, size=(n, n), mode="area")[0, 0] > 0.5


def person_masks(slug: str, w: int, h: int) -> dict:
    d = ROOT / "work" / "layered_m2" / slug
    if not (d / "masks.npz").exists():
        return {}
    info = json.loads((d / "info.json").read_text())
    px, py, ws, hs = info["px"], info["py"], info["ws"], info["hs"]
    out = {}
    for k, m in np.load(d / "masks.npz").items():
        if k.startswith("person"):
            out[k] = np.array(Image.fromarray(m[py:py + hs, px:px + ws].astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
    return out


def heads(slug: str):
    j = ROOT / "work" / "e38" / "heads" / f"{slug}.json"
    if not j.exists():
        return []
    hj = json.loads(j.read_text())
    z = np.load(ROOT / "work" / "e38" / "heads" / f"{slug}.npz")
    return [(hd["person"], z[f"head_{i}"]) for i, hd in enumerate(hj.get("heads", [])) if f"head_{i}" in z]


def head_ratio(z0: torch.Tensor, nrm: torch.Tensor, hs: list, pms: dict, f: float, w: int, h: int, st: dict):
    n = z0.shape[0]
    fixed = torch.zeros(n, n, dtype=torch.bool, device=z0.device)
    dfix = torch.zeros_like(z0)
    wcs = []
    st["heads"] = []
    for person, hm in hs:
        Hm = grid_mask(hm, n)
        if int(Hm.sum()) < 60:
            continue
        Hn = Hm.cpu().numpy()
        ring = Hn & ~ndimage.binary_erosion(Hn, iterations=6) & ndimage.binary_erosion(Hn, iterations=2)
        Zc = float(z0[torch.from_numpy(ring).cuda()].median()) if ring.any() else float(z0[Hm].median())
        if HEAD_SHAPE == "normals":
            hgt = NR.height_from_normals(Hm, nrm, Zc, f, w, h)
        else:  # smooth dome: a round cross-section over the silhouette (height ~ sqrt(d (2R - d)), d = distance to the edge)
            dd = ndimage.distance_transform_edt(Hn)
            R = max(float(dd.max()), 1.0)
            hh = np.clip(dd * (2 * R - dd), 0, None)
            hgt = torch.from_numpy((hh if HEAD_SHAPE == "para" else np.sqrt(hh)).astype(np.float32)).cuda()
        cols = np.nonzero(Hn)[1]
        width = float(np.percentile(cols, 98) - np.percentile(cols, 2)) * (w / n) * Zc / f
        pk = float(torch.quantile(hgt[Hm], 0.98))
        if pk <= 1e-9:
            continue
        hgt = hgt * (K_HEAD * width / pk)
        Zt = Zc - hgt
        # cells of the head mask whose SHARP depth is clearly behind the head (sky / wall seen between hair strands,
        # edge blends) are what is behind it: they stay where they are
        behind = Hm & (z0 > Zc + 0.75 * width)
        Hm = Hm & ~behind
        Hn = Hm.cpu().numpy()
        # move SHARP's surface, not each Gaussian onto the dome: SHARP orders overlapping Gaussians (an eyelash over
        # the skin) by tiny depth offsets; setting every cell exactly onto the smooth dome erased them and blurred the
        # face even in the front view.  The change is measured from SHARP's locally smoothed depth, so those offsets
        # (and SHARP's fine relief) ride on top of the new shape.
        Hs = Hn.astype(np.float32)
        zs = ndimage.gaussian_filter(z0.cpu().numpy() * Hs, SMOOTH_CELLS) / np.maximum(ndimage.gaussian_filter(Hs, SMOOTH_CELLS), 1e-6)
        dH = torch.where(Hm, Zt - torch.from_numpy(zs.astype(np.float32)).cuda(), torch.zeros_like(z0))
        fixed = fixed | Hm
        dfix = torch.where(Hm, dH, dfix)
        wcs.append(float(np.percentile(cols, 98) - np.percentile(cols, 2)))
        # before / after numbers (top-down bulge and tilt from the d0 rule, on SHARP's grid)
        P_ = {"wv": w, "hv": h, "cx": w / 2, "cy": h / 2, "f": f}
        import d0_diag as D0
        b0 = D0.relief_stats(Hn, z0, P_)
        b1 = D0.relief_stats(Hn, z0 + torch.where(Hm, dH, torch.zeros_like(dH)), P_)
        st["heads"].append({"person": person, "Zc": round(Zc, 3), "width_m": round(width, 3), "behind_cells": int(behind.sum()),
                            "before": {k: b0.get(k) for k in ("bulge", "tilt_deg")}, "after": {k: b1.get(k) for k in ("bulge", "tilt_deg")}})
    delta = spread(dfix, fixed, z0, FEATHER * float(np.median(wcs))) if wcs else torch.zeros_like(z0)
    # bodies: added on top of the heads' result (the lift fades to 0 at the body's outline, which includes the neck
    # line next to the head, so the two join without a step)
    st["bodies"] = []
    if BODY:
        hmask = ndimage.binary_dilation(fixed.cpu().numpy(), iterations=2)
        for person, pm in pms.items():
            dz = body_fix(z0 + delta, grid_mask(pm, n).cpu().numpy() & ~hmask, f, w, h, st, person)
            if dz is not None:
                delta = delta + dz
    if not (fixed.any() or (delta != 0).any()):
        return torch.ones_like(z0), torch.zeros(n, n, dtype=torch.long, device=z0.device)
    lab = ((delta.abs() > 1e-4 * z0) | fixed).long()
    return ((z0 + delta) / z0).clamp(0.5, 2.0), lab


def body_fix(z0: torch.Tensor, B: np.ndarray, f: float, w: int, h: int, st: dict, person: str):
    """Minimum roundness for a body (person minus head).  SHARP's own relief is kept wherever it is already round
    enough; where the body is flatter than a round limb / torso of its thickness (a cardboard cut-out), it is lifted to
    K_BODY x (distance to the outline) in front of the body's silhouette plane.  The plane is fitted (robustly, with
    tilt) to SHARP's depth on the inner outline band, so a body turned away from the camera stays turned; only the
    bulge is added.  The picture frame is not an outline (a body cut by the frame continues beyond it)."""
    n = z0.shape[0]
    if B.sum() < 150:
        return None
    B = ndimage.binary_opening(B, iterations=1)
    ring = B & ~ndimage.binary_erosion(B, iterations=6, border_value=1) & ndimage.binary_erosion(B, iterations=2, border_value=1)
    if ring.sum() < 30:
        return None
    z = z0.cpu().numpy()
    vv, uu = np.nonzero(ring)
    A = np.stack([np.ones_like(uu), uu, vv], 1).astype(np.float64)
    zz = z[vv, uu].astype(np.float64)
    wt = np.ones_like(zz)
    for _ in range(6):  # IRLS (Cauchy): the band mixes body, edge blends and things in front
        c = np.linalg.lstsq(A * wt[:, None], zz * wt, rcond=None)[0]
        res = zz - A @ c
        s_ = 1.4826 * np.median(np.abs(res)) + 1e-6
        wt = 1.0 / np.sqrt(1 + (res / (2.5 * s_)) ** 2)
    V, U = np.mgrid[0:n, 0:n]
    plane = c[0] + c[1] * U + c[2] * V
    zc = float(np.median(z[B]))
    cols = np.nonzero(B)[1]
    width = float(np.percentile(cols, 98) - np.percentile(cols, 2)) * (w / n) * zc / f
    R0 = plane - z  # SHARP relief, front positive
    behind = B & (R0 < -0.3 * width)  # what is seen through gaps (between arm and body) stays
    Bf = B & ~behind
    dd = ndimage.distance_transform_edt(np.pad(Bf, 1, mode="edge"))[1:-1, 1:-1]
    dd = ndimage.gaussian_filter(dd, 1.5) * Bf
    Tm = K_BODY * dd * (w / n) * plane / f  # target relief in metres
    lift = np.where(Bf, np.maximum(Tm - R0, 0.0), 0.0)
    if not (lift > 0).any():
        return None
    dz = torch.from_numpy((-lift).astype(np.float32)).cuda()
    P_ = {"wv": w, "hv": h, "cx": w / 2, "cy": h / 2, "f": f}
    import d0_diag as D0
    b0 = D0.relief_stats(Bf, z0, P_)
    b1 = D0.relief_stats(Bf, z0 + dz, P_)
    st["bodies"].append({"person": person, "width_m": round(width, 3), "lifted_frac": round(float((lift > 1e-4 * zc).sum() / Bf.sum()), 3),
                         "before": {k: b0.get(k) for k in ("bulge", "tilt_deg")}, "after": {k: b1.get(k) for k in ("bulge", "tilt_deg")}})
    return dz


def spread(dfix: torch.Tensor, fixed: torch.Tensor, z0: torch.Tensor, L: float, thr: float = 0.05, iters: int = 2500):
    """The heads' change carried onto everything joined to them, fading over ~L cells (screened diffusion).
    Two neighbouring cells are joined when SHARP's depths differ by < thr (same surface or touching); across a
    depth step (an occlusion edge: hair against the sky, one person in front of another) nothing flows.  So the
    neck, the hair around the head, and whatever the head presses on follow smoothly -- no crack opens -- while
    things behind stay where they are."""
    lam = 1.0 / max(L, 1.0) ** 2
    cs = []
    for dim, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        zn = torch.roll(z0, sh, dim)
        c = ((zn - z0).abs() / z0.clamp(min=1e-6) < thr).float()
        idx = torch.arange(z0.shape[dim], device=z0.device)
        edge = (idx == 0) if sh == 1 else (idx == z0.shape[dim] - 1)
        c = c * (~(edge[:, None] if dim == 0 else edge[None, :])).float()
        cs.append((dim, sh, c))
    den = sum(c for _, _, c in cs) + lam
    d = dfix.clone()
    for _ in range(iters):
        num = sum(c * torch.roll(d, sh, dim) for dim, sh, c in cs)
        d = torch.where(fixed, dfix, num / den)
    return d


def main() -> int:
    foc = json.loads((ROOT / "work" / "fast_ext" / "p1" / "focal.json").read_text())
    stems = FC.resolve_stems(sys.argv[1:])
    model = core.load_model()
    core.predict(model, np.full((512, 512, 3), 128, np.uint8), 500.0)
    mg = M1.Marigold()
    mg(np.full((256, 256, 3), 128, np.uint8))
    runs_f = OUT / "runs.json"
    OUT.mkdir(parents=True, exist_ok=True)
    runs = json.loads(runs_f.read_text()) if runs_f.exists() else {}
    for stem in stems:
        info = FC.load_photo_and_camera(stem)
        slug, img, w, h = info["slug"], info["img"], info["w"], info["h"]
        fz = foc[stem]
        f = float(fz["f_new"])
        degs = json.loads((ROOT / "work" / "e41" / slug / "metrics.json").read_text())["page_degs"]
        st = {"f_old": fz["f_old"], "f_new": f, "fov_old": fz["fov_old"], "fov_new": fz["fov_new"], "focal_source": fz["source"]}
        t0 = sync()
        g = core.predict(model, img, f)
        st["t_sharp_s"] = round(sync() - t0, 3)
        if fz["source"] == "exif":
            P = np.asarray(info["P"], float)
        else:
            Pn = so.pivot(stem, img, g, f, w, h)
            a_old, a_new = float(info["angle_max"]), float(so.pivot.info.get("angle_max") or info["angle_max"])
            P = np.array([*Pn[:3], info["P"][3] * a_new / a_old, *Pn[4:7]])
            st["angle_max_old"], st["angle_max_new"] = a_old, a_new
        st["turn_max_deg"] = round(float(max(abs(x) for x in degs) * P[3]), 2)
        st["turn_max_deg_sharp"] = round(float(max(abs(x) for x in degs) * info["P"][3]), 2)
        P1.render(g, info, P, f, degs, OUT / slug / "p1", "p1")
        # part 2
        hs = heads(slug)
        pms = person_masks(slug, w, h) if BODY else {}
        if hs or pms:
            t1 = sync()
            hw = g.mean_vectors.shape[1] // 2
            n = int(round(hw ** 0.5))
            z0 = g.mean_vectors[0, :hw, 2].view(n, n).float()
            nm = F.normalize(M1.to_grid(mg(img), n), dim=-1)
            nm = F.normalize(nm * torch.tensor([1.0, -1.0, -1.0], device=nm.device), dim=-1)
            nm[..., 2] = -nm[..., 2].abs()
            nm = F.normalize(nm, dim=-1)
            r, lab = head_ratio(z0, nm, hs, pms, f, w, h, st)
            g2 = T.transport(g, r, lab, f, w, h, slope_max=1.0)
            st["t_heads_s"] = round(sync() - t1, 3)
        else:
            g2 = g
            st["heads"], st["bodies"] = [], []
        P1.render(g2, info, P, f, degs, OUT / slug / "v1", "v1")
        if st["heads"] or st.get("bodies"):  # kept for the head check views (heads_check.py)
            (OUT / "scenes").mkdir(parents=True, exist_ok=True)
            torch.save({"g": {k: getattr(g2, k).cpu() for k in ("mean_vectors", "singular_values", "quaternions", "colors", "opacities")},
                        "f": f, "P": [float(x) for x in P]}, OUT / "scenes" / f"{slug}.pt")
        st["P"] = [round(float(x), 4) for x in P]
        runs[slug] = st
        print(slug, json.dumps(st, ensure_ascii=False), flush=True)
        del g, g2
        torch.cuda.empty_cache()
        runs_f.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
