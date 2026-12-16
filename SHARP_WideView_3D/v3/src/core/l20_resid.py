"""Residual-hole fill (optional, off by default). Adapted from an iterative-inpainting design (residual mask ->
2D inpaint -> SHARP lift at the exact focal length -> keep only new Gaussians in the mask frustum).

After the scene is assembled, render the extreme views; whatever is still uncovered (outer corners the border did
not reach, disocclusion holes behind depth steps that are not selected objects) is generated with FLUX Fill in that
view and lifted with SHARP, depth injected from the far side of the hole rim. Nothing visible at 0 deg changes.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l20_base as Bz  # noqa: E402
import l20_obj as O  # noqa: E402
import l16_ldi as L16  # noqa: E402
from l14_genab import L, C12  # noqa: E402

ROUNDS = (((-28.0, 12.0), (28.0, -12.0)),
          ((28.0, 0.0), (-28.0, 0.0), (-28.0, -12.0), (28.0, 12.0)))
A_TH = 0.6
MIN_FR = float(os.environ.get("L20_RESID_MIN", "0.0005"))


def hole_view(c, g, yaw, pitch):
    d = c["d"]
    H, W = d["H"], d["W"]
    E = C12.cam_2d(d["P"], yaw, pitch, 0.0)
    im, A, Z = Bz.render(g, d, yaw, pitch)
    hole = ndimage.binary_opening(A < A_TH, iterations=1)
    lab, n = ndimage.label(hole)
    if n == 0:
        return None
    sz = ndimage.sum(hole, lab, range(1, n + 1))
    keep_ids = np.nonzero(sz >= MIN_FR * H * W)[0] + 1
    if keep_ids.size == 0:
        return None
    hole = ndimage.binary_dilation(np.isin(lab, keep_ids), iterations=3)
    # depth: far side of each component's rim (a disocclusion shows background, never the occluder)
    solid = (A >= A_TH) & np.isfinite(Z) & (Z > 1e-3)
    known = np.zeros_like(hole)
    lab2, n2 = ndimage.label(hole)
    for i in range(1, n2 + 1):
        comp = lab2 == i
        rim = ndimage.binary_dilation(comp, iterations=6) & ~comp & solid
        if rim.sum() < 5:
            continue
        thr = np.percentile(Z[rim], 60)
        known |= rim & (Z >= thr)
    if known.sum() < 5:
        return None
    Zi = O.harmonic(np.where(solid, Z, 1.0).astype(np.float32), known, hole)
    Zi = np.where(hole, Zi, np.where(solid, Z, np.nan))
    bad = ~np.isfinite(Zi) | (Zi <= 1e-3)
    if bad.any():
        ii = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        Zi = Zi[ii[0], ii[1]]
    return dict(yaw=yaw, pitch=pitch, E=E, im=im, mask=hole, Zi=Zi.astype(np.float32), frac=float(hole.mean()))


def masks(c, views):
    c["resid"] = []
    for (y, p) in views:
        v = hole_view(c, c["gfin"], y, p)
        if v is not None:
            c["resid"].append(v)


def gen(cs):
    jobs = [(s, k) for s, c in cs.items() for k in range(len(c.get("resid", [])))]
    if not jobs:
        return
    embs = L.F1.embed({s: c["can"]["prompt"] for s, c in cs.items() if c.get("resid")})
    fl = __import__("l20_fp4").get()
    for s, k in jobs:
        t0 = time.time()
        v = cs[s]["resid"][k]
        v["gen"] = fl.fill(np.ascontiguousarray(v["im"]), v["mask"], embs[s], long=1024, steps=20, guidance=30.0,
                           seed=k)
        cs[s]["t_resid"] = cs[s].get("t_resid", 0.0) + time.time() - t0
    fl.release()
    del fl
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def lift(c, sharp):
    d = c["d"]
    adds, info = [], c.setdefault("info", {}).setdefault("resid", [])
    za = c.get("zanchor") or float(np.percentile(c["Z0"][np.isfinite(c["Z0"]) & (c["Z0"] > 1e-3)], 1))
    for v in c.get("resid", []):
        if "gen" not in v:
            continue
        gk = L16.predict_injected_snapped(sharp, v["gen"], d["f_d"], d["cx"], d["cy"], v["Zi"], z_min_anchor=za)
        gw = L16.extract_masked_stratum(gk, ndimage.binary_erosion(v["mask"], iterations=1), None, v["E"], d["f_d"],
                                        d["cx"], d["cy"])
        gw = L16.filter_world_visibility(gw, c["Z0"], c["A0"], d["f_d"], d["cx"], d["cy"])
        # never in front of what 0 deg shows (strict: hidden-at-0 only)
        u, vv, z, inb = O.proj(gw, d)
        Z0t = torch.from_numpy(np.nan_to_num(c["Z0"], nan=1e9).astype(np.float32)).cuda()
        A0t = torch.from_numpy(c["A0"].astype(np.float32)).cuda()
        vis0 = inb & (A0t[vv, u] > 0.5) & (z < Z0t[vv, u] * 1.02)
        gw = O.sub(gw, ~vis0)
        adds.append(gw)
        info.append(dict(view=[v["yaw"], v["pitch"]], hole=round(v["frac"] * 100, 2), pts=int(gw.mean_vectors.shape[1])))
    if adds:
        c["gfin"] = O.cat(c["gfin"], *adds)
    c["resid"] = []
