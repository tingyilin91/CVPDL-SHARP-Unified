"""L15 (12/14 night): L14 pipeline (tools/fast_ext/l14_genab.py, imported, unchanged) + generic fixes found by eye on
the L14 runs.  One generator at a time (they replace each other).
  F6  side surfaces kept: a lifted splat counts as 'poking' only when it is IN FRONT of the observed surface
      (z < POKE x Z0, POKE 0.985); L14 also dropped splats 0-4 % behind it = the object's own sides.
  F7  in-between consistency: the fusion also sees views at +-CONS_YAWS rendered from the pre-seed model, weighted only
      where that view had no error (outside its error mask): a generated splat lifted to a wrong depth (floating specks
      in the sky, double outlines at +6) now covers pixels that were right there and is penalised.  No generation.
  F8  SHARP baseline rendered on the SAME arc (l15_sh) -- blind photos' arc comes from the s1 plan.
  F10 the outer EDGE_BAND of every view is always regenerated (frame-edge swirls escaped the 10 px margin).
  F11 poking seeds dropped by neighbourhood (no isolated specks).
  F12 splats in the outer 2 % of the 0-deg frame removed (frame-edge curtain).
  F13 layer-1 opacity learnable in fusion (wrong frozen splats inside the mask fade).
  F14 F11 limited to seeds within 15 % of the occluder depth.
  F15 a seed is dropped only if its pixel stays covered (no see-through holes).
  F16 see-through pixels of the generated views filled with that view's lifted splats.
  F17 coverage loss in fusion: no see-through pixels at 0 deg or the generated views.
  F18 mid-air seeds on generated-view depth edges snapped to the nearer surface.
  F19 F7 targets un-premultiplied, alpha<0.98 excluded.
  F20 F7 targets ignore what comes from the outer 6 % of the 0-deg frame.
  F21 SHARP splat colours learnable in fusion (0-deg anchor pins visible ones).
  F22 orbit pivot clamped to 2x the near-scene depth.
  F34 straight image lines keep a straight 3D depth profile (LSD + robust line fit).
  F47 attached thin parts (VLM: connected?) move as one straight piece onto their contact depth.
  F46 base depth = median of SHARP on the photo, its mirror and +-4 deg re-renders, rebuilt by SHARP.
  F45 revealed content = smooth quadratic surfaces per depth piece, continuing the adjacent visible surface.
  F44 thin occluders over a rigid flat object: the object continues behind them (SHARP layer 2 on its plane).
  F40 SHARP-native lift: generated views run through SHARP with the base depth as its alignment target.
  F42 SHARP's own splats may only fade in the fusion, never gain opacity.
  F36 every seed slides along its generating ray to the nearest depth hidden at 0 deg (else dropped).
  F35 multi-view depth vote on the base from the 4 generated views' own SHARP passes.
  F33 two more generated views at +-8 deg (4 generated views in all).
  F24 rigid shapes: flat objects -> one 3D plane, cylinders -> straight axis (VLM label checked geometrically).
  F26 VLM parse loaded from l11/parse (L13/L14 never found it).
  F32 poking seeds that differ in colour from the 0-deg pixel, where SHARP's layer 2 has a hidden surface, are
      moved onto it instead of dropped (revealed body behind a head was thrown away -> crumbly ghost).
  F31 seeds 0-15 % behind a surface visible at 0 deg, away from its depth edges = repainted duplicates -> dropped.
  F29 seed depth pulled onto its view's 7x7 median surface when within 6 % (texture read as relief -> speckle).
  F30 coverage kept at -12/-8/8/12 where the pre-fusion model was opaque.
  F28 F27 only where the kept seeds alone cover the generated view (F27 left see-through cracks).
  F27 base splats hidden at 0 deg inside a generated mask are dropped (replace, not overlay).
  F9  seam colour harmonisation of every generated view (see harmonize).
Generated views are reused from results/fast_ext/l14/<slug>/<gen>/ when they exist (prep is identical).

"""
from __future__ import annotations

import gc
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
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l14_genab as B  # noqa: E402
from l14_genab import L, M, C12, Gaussians3D, apply_transform, save_ply  # noqa: E402
from l13_mvfix import _linear_to_srgb_diff, _ssim_loss  # noqa: E402

OUT_ROOT = L.ROOT / "work" / "fast_ext" / "l15"
import os  # noqa: E402
if os.environ.get("L15_DET", "1") == "1":
    # reproducible runs: the same inputs must give the same 3D, otherwise every A/B shows random breakage
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
FL = set(os.environ.get("L15_FIX", "6,7,9,11,12,13,14,17,19,22,24,26").split(","))  # which fixes are on (A/B)
POKE = 0.985 if "6" in FL else 1.04
# F50: in-between angles keep SHARP's own look where SHARP was right there (all splats, not only seeds): fusion
# matched +-16 by fading/recolouring SHARP splats that were clean at +-8..12 -> crumbs on a wheel SHARP drew cleanly
CONS_YAWS = tuple(float(x) for x in os.environ.get("L15_CONS", "-12,-8,-4,4,8,12" if "50" in FL else "-6,-3,3,6").split(",")) if "7" in FL else ()
CONS_W = 1.0
POKE_NBR = 0.35 if "11" in FL else 9.0
NBR_Z = 1.15
COV_W = 20.0
EDGE_BAND = 0.03  # F10: the outer 3 % of every rendered view counts as error (SHARP's frame-edge swirl splats)
_mask0 = M.compute_error_mask_fb


def _mask_edge(Z0, A0, Zk, Ak, E_k, f_d, cx, cy, margin_in=10, occ_ratio=1.07):
    return _mask0(Z0, A0, Zk, Ak, E_k, f_d, cx, cy, margin_in=max(margin_in, round(EDGE_BAND * Zk.shape[1])), occ_ratio=occ_ratio)


if "10" in FL:
    M.compute_error_mask_fb = _mask_edge  # used by B.prep (generated views) and by the F7 consistency views
BORDER_BAND = 0.02  # F12
_fly0 = B.flying


def _flying_border(g, Z0, A0, f_d, cx, cy):
    """F12: splats seen in the outer BORDER_BAND of the 0-deg frame are SHARP's frame-edge curtain (the white swirl /
    dark bark dots that swing into the picture at +-11..16 deg); removed like flying splats.  The evaluated frames crop
    2.5 % per side, so the 0-deg view does not change."""
    fly = _fly0(g, Z0, A0, f_d, cx, cy)
    H, W = Z0.shape
    p = g.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-4)
    u = p[:, 0] / z * f_d + cx
    v = p[:, 1] / z * f_d + cy
    bu, bv = BORDER_BAND * W, BORDER_BAND * H  # per axis: stays inside the 2.5 % eval crop on both axes
    return fly | (u < bu) | (u > W - 1 - bu) | (v < bv) | (v > H - 1 - bv)


if "12" in FL:
    B.flying = _flying_border

# F22: the orbit pivot may sit at most PIVOT_NEAR x the near-scene depth (5th percentile of the 0-deg depth). A pivot
# on far content (example: 8.9 m pivot, tree at 1.2 m) moves the camera metres sideways and sweeps near objects
# across the frame; photos whose pivot is already on the subject are unchanged.
PIVOT_NEAR = 2.0
_pivot_max = [None]
_fly_prev = B.flying


def _flying_pivot(g, Z0, A0, f_d, cx, cy):
    z = Z0[np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)]
    _pivot_max[0] = PIVOT_NEAR * float(np.percentile(z, 5)) if z.size else None
    return _fly_prev(g, Z0, A0, f_d, cx, cy)


_cam0 = C12.cam_2d


def _cam_pivot(P, yaw_deg, pitch_deg=0.0, dolly_frac=0.0):
    P = np.asarray(P, dtype=np.float64).copy()
    if _pivot_max[0] is not None and P[2] > _pivot_max[0]:
        P[:3] *= _pivot_max[0] / P[2]  # slide the pivot along its own ray toward the camera
    return _cam0(P, yaw_deg, pitch_deg, dolly_frac)


if "22" in FL:
    B.flying = _flying_pivot
    C12.cam_2d = _cam_pivot

# F52: SHARP's layer 2 starts from the FOREGROUND colour (initializer color_option "all_layers", colour delta x0.1),
# so the layer-2 splat behind a head is a head-coloured, half-transparent ghost that shows at -8..-16; but it also
# carries 15-30 % of the head's own 0-deg opacity (removing layer 2 made the face see-through).  Where layer 2 sits
# clearly behind layer 1 (> GHOST_Z) inside a smooth surface (no depth edge within GHOST_WIN cells), its 0-deg
# contribution is merged into layer 1 exactly (front-to-back over-operator in linear colour) and the ghost removed:
# 0 deg unchanged, nothing head-coloured left behind the head -> that area becomes a hole the generator fills.
GHOST_Z, GHOST_WIN = 1.05, 7
_F52 = {}
_fly_prev52 = B.flying


def _flying_merge(g, Z0, A0, f_d, cx, cy):
    fly = _fly_prev52(g, Z0, A0, f_d, cx, cy)
    N = g.mean_vectors.shape[1]
    n1 = N // 2
    n = int(round(n1 ** 0.5))
    if n * n != n1:
        return fly
    with torch.no_grad():
        p = g.mean_vectors[0]
        z1, z2 = p[:n1, 2], p[n1:, 2]
        zg = z1.clamp(min=1e-4).reshape(1, 1, n, n)
        mx = torch.nn.functional.max_pool2d(zg, GHOST_WIN, 1, GHOST_WIN // 2)
        mn = -torch.nn.functional.max_pool2d(-zg, GHOST_WIN, 1, GHOST_WIN // 2)
        smooth = (mx / mn < GHOST_Z).reshape(-1)
        ghost = (z2 > GHOST_Z * z1) & smooth & ~fly[:n1] & ~fly[n1:] & (z1 > 1e-4)
        u = (p[:n1, 0] / z1.clamp(min=1e-4)).reshape(n, n)
        _F52["grid_rowmajor"] = round(float((u[:, 1:] > u[:, :-1]).float().mean()), 3)
        op = g.opacities[0]
        col = g.colors[0]
        a1, a2 = op[:n1][ghost], op[n1:][ghost]
        c1, c2 = col[:n1][ghost], col[n1:][ghost]
        an = 1.0 - (1.0 - a1) * (1.0 - a2)
        cn = (a1[:, None] * c1 + ((1.0 - a1) * a2)[:, None] * c2) / an.clamp(min=1e-4)[:, None]
        idx = torch.nonzero(ghost)[:, 0]
        op[idx] = an
        col[idx] = cn
        fly = fly.clone()
        fly[n1 + idx] = True
        _F52["merged"] = int(idx.numel())
        _F52["frac_l2"] = round(idx.numel() / n1, 3)
    print(f"[F52] layer-2 ghosts merged into layer 1: {_F52}", flush=True)
    return fly


if "52" in FL:
    B.flying = _flying_merge

# F55: SHARP bends every frame edge into a "curtain": in the outer few % of a frame its depth runs away from the
# interior (the white swirl / dark wall that swings into view at +-8..16 deg).  F12 deletes the outer 2 %, F20 only
# distrusts it; neither helps where the curtain is wider, and the seeds lifted from each generated view carry their
# own curtain at THEIR frame edges (a dark wall at the far side at +16 once the other side's seeds are in the scene).
# Rule: inside the outer EDGE55 band, a depth that departs from the interior depth of the same row / column by more
# than 8 % is replaced by that interior depth (moved along its own camera ray -> the 0-deg image is unchanged).
EDGE55, EDGE55_REF, EDGE55_TOL = 0.07, 0.03, math.log(1.08)


def edge_flatten_map(D, ok):
    H, W = D.shape
    out = D.copy()
    lD = np.log(np.maximum(D, 1e-4))
    for axis in (1, 0):
        n = W if axis == 1 else H
        b, r = max(2, int(EDGE55 * n)), max(2, int(EDGE55_REF * n))
        for side in (0, 1):
            sl = slice(b, b + r) if side == 0 else slice(n - b - r, n - b)
            band = slice(0, b) if side == 0 else slice(n - b, n)
            ref_l = lD[:, sl] if axis == 1 else lD[sl, :].T
            ref_ok = ok[:, sl] if axis == 1 else ok[sl, :].T
            vals = np.where(ref_ok, ref_l, np.nan)
            good = ref_ok.any(1)
            if good.sum() < 4:
                continue
            ref = np.zeros(vals.shape[0])
            ref[good] = np.nanmedian(vals[good], axis=1)
            idx = np.arange(len(ref))
            ref = np.interp(idx, idx[good], ref[good])
            ref = ndimage.median_filter(ref, 9, mode="nearest")
            cur = lD[:, band] if axis == 1 else lD[band, :].T
            okb = ok[:, band] if axis == 1 else ok[band, :].T
            prev = out[:, band] if axis == 1 else out[band, :].T
            hit = okb & (np.abs(cur - ref[:, None]) > EDGE55_TOL)
            if "69" in FL:
                # F69: a curtain drifts away GRADUALLY from the interior; a step at the band's inner border means the
                # band shows a different object (sky above an ear) -> leave that row/column alone.  Also only the run
                # of band pixels that stays connected to the border inside the tolerance band... -> use the border
                # pixel itself (3-px median) against the reference.
                inner = cur[:, -3:] if side == 0 else cur[:, :3]
                inb = np.nanmedian(np.where(okb[:, -3:] if side == 0 else okb[:, :3], inner, np.nan), axis=1)
                cont = np.isfinite(inb) & (np.abs(inb - ref) < 0.5 * EDGE55_TOL)
                hit &= cont[:, None]
            new = np.where(hit, np.exp(ref)[:, None], prev)
            if axis == 1:
                out[:, band] = new
            else:
                out[band, :] = new.T
    return out


_F55 = {}
_fly_prev55 = B.flying


def _flying_edge55(g, Z0, A0, f_d, cx, cy):
    fly = _fly_prev55(g, Z0, A0, f_d, cx, cy)
    H, W = Z0.shape
    ok = np.isfinite(Z0) & (A0 > 0.5) & (Z0 > 1e-4)
    Zs = np.where(ok, Z0, 1.0).astype(np.float64)
    ratio = np.where(ok, edge_flatten_map(Zs, ok) / Zs, 1.0).astype(np.float32)
    with torch.no_grad():
        p = g.mean_vectors[0]
        z = p[:, 2].clamp(min=1e-4)
        u = (p[:, 0] / z * f_d + cx).round().long().clamp(0, W - 1)
        v = (p[:, 1] / z * f_d + cy).round().long().clamp(0, H - 1)
        rt = torch.from_numpy(ratio).to(p.device)[v, u]
        z0 = torch.from_numpy(np.where(ok, Z0, 0).astype(np.float32)).to(p.device)[v, u]
        near = (z < 1.15 * z0) & (z0 > 0)  # only splats on the visible surface move
        rt = torch.where(near & ~fly, rt, torch.ones_like(rt))
        g.mean_vectors[0] *= rt[:, None]
        g.singular_values[0] *= rt[:, None]
        _F55["g0_moved"] = int((rt != 1).sum())
        if "58" in FL:
            # F58: the part of the curtain BEHIND the visible surface (hidden at 0 deg, edge-on) is what swings in as
            # the white seam line at +8..16; F55 only moved the surface splats.  In the outer band, splats more than
            # 15 % behind the surface are removed (invisible at 0 deg; the generated views cover that region).
            pu = (p[:, 0] / z * f_d + cx); pv = (p[:, 1] / z * f_d + cy)
            bu, bv = EDGE55 * W, EDGE55 * H
            inband = (pu < bu) | (pu > W - 1 - bu) | (pv < bv) | (pv > H - 1 - bv)
            behind = inband & (z0 > 0) & (z > 1.15 * z0) & ~fly
            fly = fly | behind
            _F55["behind_removed"] = int(behind.sum())
    print("[F55] frame-edge curtain flattened (base):", _F55, flush=True)
    return fly


if "55" in FL:
    B.flying = _flying_edge55



# ---------------------------------------------------------------------------------------------- F24 / F26 / F27
# F26: the VLM parse lives in results/fast_ext/l11/parse/<slug>/ (l11_parse.py); L13/L14 looked for it in s1/ and so
# never got object masks -> no shape rule ever ran.  A shadow s1 dir holds stats.json + parse.json together.
def _shadow_s1(slug: str) -> None:
    import shutil
    src = B.M.S1_OUT if not str(B.M.S1_OUT).endswith("l15/s1") else L.ROOT / "work" / "fast_ext" / "l11" / "s1"
    dst = OUT_ROOT / "s1" / slug
    dst.mkdir(parents=True, exist_ok=True)
    if (src / slug / "stats.json").exists():
        shutil.copy(src / slug / "stats.json", dst / "stats.json")
    for p in (L.ROOT / "work" / "fast_ext" / "l11" / "parse" / slug / "parse.json",
              L.ROOT / "work" / "fast_ext" / "l12" / "parse" / slug / "parse.json"):
        if p.exists():
            shutil.copy(p, dst / "parse.json")
            break
    B.M.S1_OUT = OUT_ROOT / "s1"
    _CUR["slug"] = slug


RIGID_BAND = 0.25   # object splats within 25 % depth of the fitted shape go onto it (mixed edge splats included)
RIGID_PROT = 0.06   # smoothed depth further than 6 % off the shape = a real protrusion, kept
RIGID_INL = 0.55    # geometric check of the VLM label: >= 55 % of the interior already on the shape within 3 %
_OBJS: list = []
_CUR: dict = {}
_ATT: list = []
_OCC: list = []
_rigid_log: list = []


def _irls(A, y, it=6):
    w = np.ones(len(y))
    for _ in range(it):
        p = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        r = y - A @ p
        s = 1.4826 * np.median(np.abs(r)) + 1e-12
        w = np.sqrt(np.clip(1.345 * s / np.maximum(np.abs(r), 1e-12), 0, 1))
    return p


# F60 'skeleton by geometry': F24 only handled VLM labels flat/cylinder (a lamp labelled "box" was skipped) and
# treated every > 6 % deviation as a real protrusion (so a bend stayed bent).  Any non-organic object whose SAM mask is
# elongated AND straight in the photo becomes one straight 3D axis + cross-section profile; along-axis bends up to
# RIGID_BAND are pulled onto the axis.  The 2D photo is the evidence of straightness, not SHARP's depth.
F60_ELONG, F60_BEND, F60_INL, F60_WMAX = 4.0, 0.02, 0.6, 0.05   # thin only: wide objects (a pillar with text) keep
# SHARP's depth, which is reliable there; the axis model bent the letters on a 184-px pillar


def _straight2d(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return 0.0, 1.0, 0.0
    P2 = np.stack([xs, ys], 1).astype(np.float64)
    mu = P2.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P2 - mu).T))
    ax, pr = evec[:, 1], evec[:, 0]
    t = (P2 - mu) @ ax
    sv = (P2 - mu) @ pr
    tb = np.floor((t - t.min()) / 4).astype(int)
    cnt = np.bincount(tb)
    ok = cnt >= 3
    cen = np.bincount(tb, sv)[ok] / cnt[ok]
    lo = np.bincount(tb)[ok]
    tc = (np.nonzero(ok)[0] * 4 + 2).astype(np.float64)
    wid = np.array([np.ptp(sv[tb == k]) for k in np.nonzero(ok)[0]])
    if len(tc) < 5:
        return float(ev[1] / max(ev[0], 1e-9)), 1.0, float(np.median(wid)) if len(wid) else 0.0
    A = np.stack([np.ones_like(tc), tc], 1)
    p = _irls(A, cen)
    bend = float(np.sqrt(np.mean((cen - A @ p) ** 2)) / max(np.ptp(t), 1.0))
    return float(ev[1] / max(ev[0], 1e-9)), bend, float(np.median(wid))


def rigid_geometry(D, valid, img_s, objs, f_d, cx, cy, b, D_s, log):
    """F24 'keep the skeleton': an object turns as ONE rigid shape.  SHARP's per-pixel depth on thin parts (spokes,
    rims, poles) and on mixed edge pixels wanders by several px of parallax at 16 deg -> straight parts bend, circles
    turn into eggs.  Per VLM object (shape label checked geometrically, else untouched):
      flat-round / flat-rect -> one 3D plane for the WHOLE object (not a rim ring: partial snaps tore the 12/13 wheel)
      cylinder               -> straight axis: depth = plane along the axis + one cross-section profile
    Splats move only along their 0-deg rays, so the photo at 0 deg is unchanged."""
    _ATT.clear()   # attached-part moves of the previous photo must not carry over
    _OBJS[:] = [o for o in objs if not o.get("support")]
    H, W = D.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays = np.stack([(uu - cx) / f_d, (vv - cy) / f_d, np.ones_like(uu)], -1)
    Dn = D.copy()
    snaps = []
    rng = np.random.default_rng(0)
    for o in objs:
        shp = o.get("shape", "organic")
        straight60 = False
        if "60" in FL and not o.get("support") and shp not in ("flat-round", "flat-rect", "organic", "thin", "surface"):
            el60, bend60, wid60 = _straight2d(o["m_s"])
            if el60 >= F60_ELONG and bend60 <= F60_BEND and wid60 <= F60_WMAX * max(H, W):
                shp, straight60 = "cylinder", True
            _rigid_log.append((o["name"], o.get("shape"), f"f60 elong {el60:.1f} bend {bend60:.3f} width {wid60:.0f} -> {'axis' if straight60 else 'skip'}"))
        if o.get("support") or shp not in ("flat-round", "flat-rect", "cylinder"):
            continue
        m = o["m_s"] & valid
        inner = m & (ndimage.distance_transform_edt(o["m_s"]) >= 2.5)
        if inner.sum() < 150:
            continue
        Dm = None
        if shp in ("flat-round", "flat-rect"):
            X = rays[inner] / D[inner][:, None]
            zmed = float(np.median(X[:, 2]))
            best = None
            for _ in range(500):
                i = rng.choice(len(X), 3, replace=False)
                n = np.cross(X[i[1]] - X[i[0]], X[i[2]] - X[i[0]])
                if np.linalg.norm(n) < 1e-12:
                    continue
                n = n / np.linalg.norm(n)
                d = float(X[i[0]] @ n)
                s = int((np.abs(X @ n - d) < 0.012 * zmed).sum())
                if best is None or s > best[0]:
                    best = (s, n, d)
            if best is None:
                continue
            _, n, d = best
            inl = np.abs(X @ n - d) < 0.012 * zmed
            c0 = X[inl].mean(0)
            n = np.linalg.svd(X[inl] - c0, full_matrices=False)[2][-1]
            d = float(c0 @ n)
            Dm = (rays @ n) / d
        else:
            ys, xs = np.nonzero(inner)
            P2 = np.stack([xs, ys], 1).astype(np.float64)
            mu = P2.mean(0)
            ev, evec = np.linalg.eigh(np.cov((P2 - mu).T))
            if ev[1] < 4.0 * max(ev[0], 1e-9):      # not elongated -> not a cylinder whatever the label says
                _rigid_log.append((o["name"], shp, "not elongated"))
                continue
            ax, pr = evec[:, 1], evec[:, 0]
            T = (uu - mu[0]) * ax[0] + (vv - mu[1]) * ax[1]
            S = (uu - mu[0]) * pr[0] + (vv - mu[1]) * pr[1]
            A = np.stack([np.ones(inner.sum()), T[inner], S[inner]], 1)
            p = _irls(A, D[inner])
            plane = p[0] + p[1] * T + p[2] * S
            r = D[inner] - plane[inner]
            sb = np.round(S[inner]).astype(int)
            s0 = sb.min()
            prof = np.zeros(sb.max() - s0 + 1)
            cnt = np.bincount(sb - s0)
            for k in np.nonzero(cnt >= 5)[0]:
                prof[k] = np.median(r[sb - s0 == k])
            prof = ndimage.gaussian_filter1d(prof, 1.5)
            si = np.clip(np.round(S).astype(int) - s0, 0, len(prof) - 1)
            Dm = plane + prof[si]
        ok_frac = float((np.abs(D[inner] - Dm[inner]) <= 0.03 * D[inner]).mean())
        if straight60:
            # F60: the photo itself says the object is straight (2D check above); SHARP's depth along it is what is
            # wrong, so the depth inlier test only rejects a gross mismatch (mask leaking onto a wall far behind)
            ok_frac = float((np.abs(D[inner] - Dm[inner]) <= RIGID_BAND * D[inner]).mean())
        if not np.all(Dm[m] > 0) or ok_frac < (F60_INL if straight60 else RIGID_INL):
            _rigid_log.append((o["name"], shp, f"rejected inl {ok_frac:.2f}"))
            continue
        # low-frequency warp only: the object's SMOOTHED depth is pulled onto the shape, every splat keeps its offset
        # from its neighbours (layer order, fine relief).  Exact per-splat snapping (first try) broke SHARP's layer
        # order -> sprayed speckle.  Real protrusions (hub, handle: > RIGID_PROT off the shape) keep their depth.
        reg = ndimage.binary_dilation(o["m_s"], iterations=2) & valid
        wi = inner.astype(np.float64)
        Ds = ndimage.gaussian_filter(D * wi, 4.0) / np.maximum(ndimage.gaussian_filter(wi, 4.0), 1e-6)
        Ds = np.where(ndimage.gaussian_filter(wi, 4.0) > 0.05, Ds, D)
        q = Dm / np.maximum(Ds, 1e-9)
        okq = reg & (np.abs(q - 1) <= (RIGID_BAND if straight60 else RIGID_PROT))
        lq = np.where(okq, np.log(q), 0.0)
        wq = ndimage.gaussian_filter(okq.astype(np.float64), 3.0)
        lq = ndimage.gaussian_filter(lq, 3.0) / np.maximum(wq, 1e-6)
        on = reg & (wq > 0.2) & (np.abs(D - Ds) <= RIGID_BAND * Ds)
        if "44" in FL and shp in ("flat-round", "flat-rect"):
            # F44: thin occluders crossing a rigid flat object (a light streak over the wheel, a wire over a sign): the
            # object continues BEHIND them.  Thin = removed by a 3-px opening; nearer = inverse depth > 4 % above the
            # object's plane, inside the object's closed outline (SAM often leaves the occluder out of the mask).
            hull = ndimage.binary_closing(o["m_s"], iterations=6) | o["m_s"]
            near = hull & valid & (D > 1.04 * Dm)
            thin = near & ~ndimage.binary_opening(near, structure=np.ones((7, 7), bool))
            thin = ndimage.binary_dilation(thin, iterations=1) & hull
            if thin.sum() > 20:
                _OCC.append((thin, (1.0 / np.maximum(Dm, 1e-9)).astype(np.float32)))
                _rigid_log.append((o["name"], "occluder", f"behind thin occluder px {int(thin.sum())}"))
        Dn[on] = D[on] * np.exp(lq[on])
        rms = float(f_d * b * np.sqrt(np.mean((D[inner] - Dm[inner]) ** 2)))
        _rigid_log.append((o["name"], shp, f"applied inl {ok_frac:.2f} px {int(on.sum())} rms_px {rms:.1f}"))
    if "47" in FL:
        Dn, _ = attach_parts(D, Dn, valid, img_s, objs)
    if "34" in FL:
        Dn, n_line = straight_lines(D, Dn, valid, img_s)
        _rigid_log.append(("straight lines", "lsd", f"applied {n_line}"))
    return Dn, {"snaps": snaps}


# F47: attached parts.  A thin part (pipe on a housing, handle on a wheel, post on a box) seen against the sky gives
# SHARP almost nothing to measure: its depth comes out far and speckled (7C200563 pipe ~9 m over a housing at 1.5 m,
# the junction at sky depth) and every turn tears it off its base.  In 2D "attached" and "a far thing whose foot is
# hidden behind the near one" look the same, so the VLM decides (cached), and geometry checks its answer.
#   candidates: an elongated object whose END touches another object, depth there disagreeing by > ATT_GAP
#   connected  -> the thin part becomes one straight piece anchored at the contact depth (upright: constant depth along
#                 its axis; two contacts: the line through both), fine relief kept within +-3 %, speckle removed
#   check      -> the moved part must still be in front of the background beside it, move <= x10
ATT_GAP, ATT_END = 0.15, 0.10


def _ends(m):
    ys, xs = np.nonzero(m)
    P2 = np.stack([xs, ys], 1).astype(np.float64)
    mu = P2.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P2 - mu).T))
    if ev[1] < 4.0 * max(ev[0], 1e-9):
        return None
    ax = evec[:, 1]
    t = (P2 - mu) @ ax
    L_ = t.max() - t.min()
    hw = max(2.0 * math.sqrt(max(ev[0], 1e-9)), 2.0)
    return mu, ax, t, L_, hw, ys, xs


def attach_parts(D, Dn, valid, img_s, objs):
    H, W = D.shape
    _ATT.clear()   # per photo: entries from the previous photo have another image size
    obj = [o for o in objs if not o.get("support") and o["m_s"].sum() >= 80]
    cand = []
    for a in obj:
        e = _ends(a["m_s"])
        if e is None:
            continue
        mu, ax, t, L_, hw, ys, xs = e
        r = int(max(6, 2 * hw))
        ends = []
        for sgn in (-1, 1):
            te = t.max() if sgn > 0 else t.min()
            sel = (t >= te - ATT_END * L_) if sgn > 0 else (t <= te + ATT_END * L_)
            endm = np.zeros((H, W), bool)
            endm[ys[sel], xs[sel]] = True
            ok_a = endm & valid
            if ok_a.sum() < 5:
                continue
            dA = float(np.median(Dn[ok_a]))
            # what the part runs INTO: its axis continued past the end
            ce = mu + ax * te
            pr = np.array([-ax[1], ax[0]])
            ss, oo = np.meshgrid(np.arange(0, 3 * r + 1), np.arange(-hw, hw + 1))
            ex = np.round(ce[0] + sgn * ax[0] * ss + pr[0] * oo).astype(int).ravel()
            ey = np.round(ce[1] + sgn * ax[1] * ss + pr[1] * oo).astype(int).ravel()
            inb = (ex >= 0) & (ex < W) & (ey >= 0) & (ey < H)
            ext = np.zeros((H, W), bool)
            ext[ey[inb], ex[inb]] = True
            bs = []
            for b in obj:
                if b is a or b["m_s"].sum() <= a["m_s"].sum():
                    continue
                if int((ext & b["m_s"]).sum()) < 4:
                    continue
                # the contact itself: B where the part's axis enters it (not B's whole neighbourhood: the housing's
                # nearer base flange pulled the pipe in front of the housing)
                bi = ndimage.binary_erosion(b["m_s"], iterations=2) & valid
                near_b = ext & bi
                if near_b.sum() < 10:
                    near_b = ndimage.binary_dilation(ext, iterations=r) & bi
                if near_b.sum() < 10:
                    continue
                bs.append((b, float(np.median(Dn[near_b]))))
            if not bs:
                continue
            dvec = ax * sgn
            side = ("bottom" if dvec[1] > 0 else "top") if abs(dvec[1]) >= abs(dvec[0]) else ("right" if dvec[0] > 0 else "left")
            ends.append((side, te, dA, bs))
        if ends:
            cand.append((a, e, ends))
    if not cand:
        return Dn, 0
    slug = _CUR.get("slug", "_")
    cache_p = OUT_ROOT / "s1" / slug / "attach.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    key = lambda a, side: f'{a["name"]}|{side}'  # noqa: E731
    need = [(a, side, bs) for a, _, ends in cand for side, _, _, bs in ends if key(a, side) not in cache]
    if need:
        from m2_vlm import VLM
        v = VLM()
        js = json.loads((OUT_ROOT / "s1" / slug / "parse.json").read_text())
        box = {t_["name"]: t_.get("box") for t_ in js.get("things", [])}
        img8 = img_s if img_s.dtype == np.uint8 else np.clip(img_s * (255.0 if img_s.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        for a, side, bs in need:
            opts = "; ".join(f'"{b["name"]}" (box {box.get(b["name"])})' for b, _ in bs)
            q = (f'Look at the {a["name"]} (box {box.get(a["name"])}; boxes are x0,y0,x1,y1 on a 0-1000 scale of this photo) '
                 f'and its {side} end. In 2D that end touches: {opts}. Is that end physically attached to one of them - '
                 f'mounted on it, standing on it, or going into it, so they form one structure at the same distance? '
                 f'Things that only overlap in the picture (one passing in front of the other) do not count. '
                 f'Answer with the exact name of that thing, or "none".')
            txt, _ = v.ask([img8], q, think=False, max_new=16)
            cache[key(a, side)] = txt.strip().strip('".').lower()
        del v
        gc.collect()
        torch.cuda.empty_cache()
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    n_ok = 0
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    for a, (mu, ax, t, L_, hw, ys, xs), ends in cand:
        anchors = []
        for side, te, dA, bs in ends:
            ans = cache.get(key(a, side), "none")
            hit = [(b, dB) for b, dB in bs if b["name"].lower() == ans or (ans != "none" and b["name"].lower() in ans)]
            if not hit:
                continue
            b, dB = hit[0]
            if abs(math.log(dA / dB)) > math.log(1 + ATT_GAP):
                anchors.append((side, b, dB, te))
        if not anchors:
            _rigid_log.append((a["name"], "attach", "none needed / vlm: none"))
            continue
        T = (uu - mu[0]) * ax[0] + (vv - mu[1]) * ax[1]
        inner = a["m_s"] & valid & (ndimage.distance_transform_edt(a["m_s"]) >= 1.5)
        if inner.sum() < 20:
            inner = a["m_s"] & valid
        pa = _irls(np.stack([np.ones(inner.sum()), T[inner]], 1), np.log(Dn[inner]))
        own = np.exp(pa[0] + pa[1] * T)                       # the part's own smooth line (inverse depth)
        if len(anchors) >= 2:
            (_, _, d1, t1), (_, _, d2, t2) = anchors[:2]
            k = (math.log(d2) - math.log(d1)) / (t2 - t1 if abs(t2 - t1) > 1e-6 else 1e-6)
            tgt = np.exp(math.log(d1) + k * (T - t1))
        else:
            _, b, dB, te = anchors[0]
            k = 0.0 if a.get("upright") else float(np.clip(pa[1], -math.log(1.3) / max(L_, 1), math.log(1.3) / max(L_, 1)))
            tgt = np.exp(math.log(dB) + k * (T - te))
        R = ndimage.binary_dilation(a["m_s"], iterations=1) & valid
        mv = float(np.median(tgt[R] / own[R]))
        ring = ndimage.binary_dilation(a["m_s"], iterations=int(3 * hw) + 4) & ~ndimage.binary_dilation(a["m_s"], iterations=3) & valid
        bgD = float(np.median(Dn[ring])) if ring.sum() > 10 else 0.0
        if not (0.1 <= mv <= 10.0) or float(np.median(tgt[R])) <= 1.02 * bgD:
            _rigid_log.append((a["name"], "attach", f"rejected move x{mv:.2f} bg {bgD:.3f}"))
            continue
        dev = np.clip(np.log(np.maximum(Dn, 1e-9) / np.maximum(own, 1e-9)), -0.03, 0.03)
        # splat-level (the per-pixel ratio would keep the part's speckle: its splats sit anywhere from 3 m to sky)
        # hidden continuation: where a nearer thing covers the part's axis between its end and the object it is
        # attached to (pipe foot behind the wheel rim), the part continues straight behind it -- built from the
        # layer-2 splats there (what is behind the cover), coloured from the part's last rows
        sx, sy, cx_, cy_ = [], [], [], []
        hwp = max(1, int(round(0.87 * hw)))
        pr = np.array([-ax[1], ax[0]])
        for side, b, dB, te in anchors:
            sgn = 1.0 if te > 0 else -1.0
            ce = mu + ax * te
            yb_, xb_ = np.nonzero(b["m_s"])
            tb = (xb_ - mu[0]) * ax[0] + (yb_ - mu[1]) * ax[1]
            ob = (xb_ - mu[0]) * pr[0] + (yb_ - mu[1]) * pr[1]
            dl = sgn * (tb - te)
            okb = (dl > 0) & (np.abs(ob) <= 3 * hw + 20)
            if not okb.any():
                continue
            smax = int(min(np.percentile(dl[okb], 2) + hwp, 0.5 * L_))
            for s_ in range(1, smax + 1):
                for o_ in range(-hwp, hwp + 1):
                    px, py = ce + sgn * ax * s_ + pr * o_
                    qx, qy = ce - sgn * ax * (1 + (s_ - 1) % 6) + pr * o_
                    px, py, qx, qy = int(round(px)), int(round(py)), int(round(qx)), int(round(qy))
                    if not (0 <= px < W and 0 <= py < H and 0 <= qx < W and 0 <= qy < H):
                        continue
                    if a["m_s"][qy, qx] and valid[py, px] and Dn[py, px] > 1.05 * tgt[py, px]:
                        sx.append(px); sy.append(py); cx_.append(qx); cy_.append(qy)
        _ATT.append((R, np.where(R, tgt * np.exp(dev), 0.0).astype(np.float32), bgD, ring,
                     tgt.astype(np.float32), np.array([sy, sx, cy_, cx_], dtype=np.int64).reshape(4, -1)))
        n_ok += 1
        _rigid_log.append((a["name"], "attach", f"{'+'.join(an[0] + ' end to ' + an[1]['name'] for an in anchors)} inv-depth x{mv:.2f} z_contact {1 / anchors[0][2]:.2f} px {int(R.sum())} hidden {len(sx)}"))
    return Dn, n_ok

_apply_ratio0 = B.GEO.apply_ratio


def apply_ratio_att(g, z0, D_old, D_new, f_d, cx, cy, snaps=()):
    """F47 apply: after the usual ratio move, every layer-1 splat of an attached part goes exactly onto the part's
    corrected depth; layer-2 splats there go just behind it unless they are the background behind the part (kept: the
    sky revealed when the part now shifts more)."""
    g, frac = _apply_ratio0(g, z0, D_old, D_new, f_d, cx, cy, snaps)
    if not _ATT:
        return g, frac
    H, W = D_old.shape
    u, v, ok, z = B.GEO.splat_pixels(g, f_d, cx, cy, W, H)
    N = z.shape[0]
    l1 = torch.arange(N, device=z.device) < N // 2
    r = torch.ones_like(z)
    col = g.colors[0]
    op_boost = []
    for R, tgt, bgD, ring, _, _ in _ATT:
        if R.shape != (H, W):
            continue
        Rt = torch.from_numpy(R).cuda()[v, u] & ok
        zt = 1.0 / torch.from_numpy(np.maximum(tgt, 1e-9)).cuda()[v, u]
        zbg = 1.0 / max(bgD, 1e-9)
        # which splats ARE the part: colour nearer the part's own front splats than the background's splats (SHARP
        # also keeps sky-coloured splats between the pipe and the sky; pulled onto the pipe they whiten it)
        front = Rt & l1 & ((z * (1.0 / zt) - 1).abs() < 0.25)
        bgs = torch.from_numpy(ring).cuda()[v, u] & ok & l1
        if front.sum() < 20 or bgs.sum() < 20:
            continue
        c_p = col[front].median(0).values
        c_b = col[bgs].median(0).values
        is_part = (col - c_p).norm(dim=1) < (col - c_b).norm(dim=1)
        # layer 1 of the part's colour goes onto the part wherever SHARP put it (its foot was at sky depth); layer 2 only
        # when it is not the background behind the part
        r = torch.where(Rt & is_part & l1, zt / z, r)
        # a solid part: its splats were spread over metres of depth and covered each other; on one surface the gaps
        # between them let the sky through (whitish, see-through pipe at 16 deg) -> interior part splats opaque
        inner = torch.from_numpy(ndimage.binary_erosion(R, iterations=2)).cuda()[v, u] & ok & is_part & l1
        op_boost.append(inner)
        r = torch.where(Rt & is_part & ~l1 & (z < 0.6 * zbg), 1.02 * zt / z, r)
    r = torch.nan_to_num(r, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.05, 20.0)
    from sharp.utils.gaussians import Gaussians3D
    means = g.mean_vectors[0] * r[:, None]
    sv = g.singular_values[0] * r[:, None]
    q, colr, op = g.quaternions[0].clone(), g.colors[0].clone(), g.opacities[0].clone()
    for m_ in op_boost:
        op[m_] = op[m_].clamp(min=0.9)
    zn = means[:, 2]
    n1 = N // 2
    pix = torch.where(ok & l1, v * W + u, torch.full_like(u, -1))
    idx = torch.full((H * W,), -1, dtype=torch.long, device=z.device)
    sel1 = torch.nonzero(pix >= 0)[:, 0]
    idx[pix[sel1]] = sel1
    n_hid = 0
    for *_, tgt_full, hid in _ATT:
        if hid.shape[1] == 0 or tgt_full.shape != (H, W):
            continue
        hid_t = torch.from_numpy(hid).to(z.device)
        dst = idx[hid_t[0] * W + hid_t[1]]
        src = idx[hid_t[2] * W + hid_t[3]]
        okh = (dst >= 0) & (src >= 0)
        dst, src, hy, hx = dst[okh] + n1, src[okh], hid_t[0][okh], hid_t[1][okh]
        zt = 1.0 / torch.from_numpy(np.maximum(tgt_full, 1e-9)).to(z.device)[hy, hx]
        ray = torch.stack([(hx.float() - cx) / f_d, (hy.float() - cy) / f_d, torch.ones_like(zt)], 1)
        means[dst] = ray * zt[:, None]
        sv[dst] = sv[src] * (zt / zn[src].clamp(min=1e-4))[:, None]
        q[dst], colr[dst], op[dst] = q[src], colr[src], op[src]
        n_hid += int(dst.numel())
    if n_hid:
        print(f"[F47] hidden continuation splats: {n_hid}", flush=True)
    return Gaussians3D(mean_vectors=means[None], singular_values=sv[None], quaternions=q[None], colors=colr[None],
                       opacities=op[None]), frac


if "47" in FL:
    B.GEO.apply_ratio = apply_ratio_att


# F34: straight image lines stay straight when turned.  A long straight 2D edge almost always is a straight 3D edge
# (a curve projects straight only if it lies in a plane through the camera) and along a 3D line inverse depth is affine
# in the image.  SHARP's per-pixel depth wanders along thin poles / rails / pillar edges -> they snake at 16 deg (lamp
# post), whether or not the VLM listed the object.  Per LSD segment: the nearer side's inverse-depth profile is fitted
# by a robust line; if most of it fits, the smoothed correction (<= LINE_CAP) is spread a few px into that side.
LINE_MIN, LINE_OFF, LINE_INL, LINE_CAP, LINE_TOL = 0.10, 4, 0.6, 0.20, 0.10


def straight_lines(D, Dn, valid, img_s):
    import cv2
    H, W = D.shape
    g8 = img_s if img_s.dtype == np.uint8 else np.clip(img_s * (255.0 if img_s.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(g8, cv2.COLOR_RGB2GRAY)
    segs = cv2.createLineSegmentDetector().detect(gray)[0]
    if segs is None:
        return Dn, 0
    acc = np.zeros((H, W))
    wac = np.zeros((H, W))
    n_ok = 0
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        Ls = math.hypot(x2 - x1, y2 - y1)
        if Ls < LINE_MIN * max(H, W):
            continue
        d = np.array([x2 - x1, y2 - y1]) / Ls
        nrm = np.array([-d[1], d[0]])
        t = np.arange(3.0, Ls - 3.0)
        prof_side = {}
        for sg in (-1, 1):
            rows = []
            for o in range(1, LINE_OFF + 1):
                xs = np.round(x1 + d[0] * t + nrm[0] * o * sg).astype(int)
                ys = np.round(y1 + d[1] * t + nrm[1] * o * sg).astype(int)
                ins = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                xs, ys = np.clip(xs, 0, W - 1), np.clip(ys, 0, H - 1)
                rows.append((xs, ys, np.where(ins & valid[ys, xs], D[ys, xs], np.nan)))
            prof_side[sg] = rows
        med = {sg: np.nanmedian(np.stack([r[2] for r in rows])) for sg, rows in prof_side.items()}
        sg = max(med, key=lambda k: med[k] if np.isfinite(med[k]) else -1)  # inverse depth: larger = nearer side
        rows = prof_side[sg]
        prof = np.nanmedian(np.stack([r[2] for r in rows]), 0)
        okp = np.isfinite(prof)
        if okp.sum() < 0.6 * len(t) or okp.sum() < 20:
            continue
        A = np.stack([np.ones(okp.sum()), t[okp]], 1)
        pfit = _irls(A, prof[okp])
        fit = pfit[0] + pfit[1] * t
        if np.any(fit <= 0):
            continue
        inl = float((np.abs(prof[okp] - fit[okp]) <= LINE_TOL * fit[okp]).mean())
        if inl < LINE_INL:
            continue
        lq = np.where(okp, np.log(np.clip(fit / np.where(okp, prof, fit), 1 - LINE_CAP, 1 + LINE_CAP)), 0.0)
        wq = ndimage.gaussian_filter1d(okp.astype(np.float64), 2.0)
        lq = ndimage.gaussian_filter1d(lq, 2.0) / np.maximum(wq, 1e-6)
        n_ok += 1
        for xs, ys, dv in rows:
            same = np.isfinite(dv) & (np.abs(dv - fit) <= 0.25 * fit)
            np.add.at(acc, (ys[same], xs[same]), lq[same])
            np.add.at(wac, (ys[same], xs[same]), 1.0)
    if n_ok == 0:
        return Dn, 0
    num = ndimage.gaussian_filter(acc, 1.5)
    den = ndimage.gaussian_filter(wac, 1.5)
    on = (den > 0.15) & valid
    Dn = Dn.copy()
    Dn[on] = Dn[on] * np.exp(num[on] / den[on])
    return Dn, n_ok


if "70" in FL and "24" not in FL:
    # F70: object list for the seed-side object alignment (F63) WITHOUT F24's reshaping of the photo's own depth:
    # the original L11 geometry runs unchanged, the VLM object masks are only recorded.
    _geo70 = B.GEO.geometry

    def _geometry70(D, valid, img_s, objs, *a, **k):
        _OBJS[:] = [o for o in objs if not o.get("support")]
        return _geo70(D, valid, img_s, [], *a, **k)  # photo depth as in v1 (no parse there)
    B.GEO.geometry = _geometry70

if "24" in FL:
    B.GEO.geometry = rigid_geometry
    if "61" not in FL:
        # F61 keeps L11's upright straightening (lean about the base along gravity) after the F24/F60 shapes: switching
        # it off with F24 made the 7C204234 lamp lean and wobble at +-16
        B.GEO.straighten_upright = lambda Dn, *a, **k: (Dn, None)


# F33: extra generated views at +-MID_YAW (besides +-16): the in-between angles got only interpolated seeds from 16 deg
MID_YAW = float(os.environ.get("L15_MID", "8"))
MID_SEQ = os.environ.get("L15_MIDSEQ", "1") == "1"


def add_mid_views(c: dict) -> None:
    g0 = c["g0"].to("cuda")
    W, H = c["W"], c["H"]
    for side, yaw in (("L8", -MID_YAW), ("R8", MID_YAW)):
        E = C12.cam_2d(c["P"], yaw, 0.0, 0.0)
        with torch.no_grad():
            col, al, dep = L.lf.render_full(g0, c["K0"], E, W, H)
        un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
        col = torch.where((al > 0.3)[None], un, col)
        im = (col.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        A, Z = al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)
        mk, mst = M.compute_error_mask_fb(c["Z0"], c["A0"], Z, A, E, c["f_d"], c["cx"], c["cy"])
        mk = ndimage.binary_closing(mk, iterations=4) | mk
        mk = (ndimage.gaussian_filter(mk.astype(np.float32), 3.0, mode="nearest") > 0.4) | ndimage.binary_erosion(mk, iterations=3, border_value=1)
        mk |= A < 0.9
        c["views"][side] = dict(E=E, raw=im, A=A, Z=Z, mask=mk, stats=mst)
    del g0
    torch.cuda.empty_cache()


# F35: multi-view depth vote.  The base's shape (wheel rim, pole, neck) came from ONE SHARP pass at 0 deg; each
# generated view (+-8, +-16) is run through SHARP again, which gives an independent depth for everything visible in
# it.  A base point moves along its 0-deg ray only where >= MV_MIN views see it and agree with each other within
# MV_AGREE; the median of the views and the 0-deg vote decides, capped at MV_CAP, median-smoothed on the SHARP grid.
MV_MIN, MV_AGREE, MV_CAP = 2, 0.03, 0.08


def mv_vote(g0, f_d: float, cx: float, cy: float, W: int, H: int):
    mv = _CTX.pop("mv", [])
    if len(mv) < MV_MIN:
        return g0, {"mv_views": len(mv)}
    P = g0.mean_vectors[0]
    N = P.shape[0]
    nl1 = N // 2
    p1 = P[:nl1]
    votes = []
    for E, Dk, ok, Zr in mv:
        Et = E.float().to(P.device)
        pk = p1 @ Et[:3, :3].T + Et[:3, 3]
        zk = pk[:, 2]
        u = (pk[:, 0] / zk.clamp(min=1e-4) * f_d + cx).round().long()
        v = (pk[:, 1] / zk.clamp(min=1e-4) * f_d + cy).round().long()
        inside = (zk > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
        D_t = torch.from_numpy(Dk).to(P.device)[vc, uc]
        ok_t = torch.from_numpy(ok).to(P.device)[vc, uc]
        Zr_t = torch.from_numpy(Zr).to(P.device)[vc, uc]
        vis = inside & ok_t & (D_t > 1e-4) & (zk <= 1.03 * Zr_t)
        lr = torch.where(vis, torch.log(D_t.clamp(min=1e-4) / zk.clamp(min=1e-4)), torch.full_like(zk, float("nan")))
        votes.append(lr)
    V = torch.stack(votes, 1)  # (nl1, K)
    nv = torch.isfinite(V).sum(1)
    hi = torch.where(torch.isfinite(V), V, torch.full_like(V, -1e9)).max(1).values
    lo = torch.where(torch.isfinite(V), V, torch.full_like(V, 1e9)).min(1).values
    agree = (nv >= MV_MIN) & ((hi - lo) <= math.log(1 + MV_AGREE))
    med = torch.nanmedian(torch.cat([V, torch.zeros_like(V[:, :1])], 1), 1).values  # the 0-deg pass votes "no change"
    ls = torch.where(agree, med.clamp(-math.log(1 + MV_CAP), math.log(1 + MV_CAP)), torch.zeros_like(med))
    n = int(round(nl1 ** 0.5))
    if n * n == nl1:  # median-smooth on the SHARP grid among accepted points (isolated votes do not make speckle)
        a = agree.view(n, n).cpu().numpy()
        l = ls.view(n, n).cpu().numpy()
        num = ndimage.uniform_filter(np.where(a, l, 0.0), 5)
        den = ndimage.uniform_filter(a.astype(np.float64), 5)
        sm = np.where(den > 0.5, num / np.maximum(den, 1e-6), 0.0)
        ls = torch.from_numpy(sm.astype(np.float32)).to(P.device).view(-1)
    s = torch.exp(torch.cat([ls, ls]))[:, None]
    g = Gaussians3D(mean_vectors=(P * s)[None], singular_values=g0.singular_values * s[None],
                    quaternions=g0.quaternions, colors=g0.colors, opacities=g0.opacities)
    moved = (ls.abs() > math.log(1.005))
    st = {"mv_views": len(mv), "mv_agree": int(agree.sum()), "mv_moved": int(moved.sum()),
          "mv_abs_med_pct": round(float((torch.exp(ls[moved].abs()) - 1).median() * 100) if moved.any() else 0.0, 2)}
    print("[F35]", st, flush=True)
    return g, st


def drop_hidden_ghosts(g0, c, seeds=None) -> int:
    """F27 replace, don't overlay: inside each generated view's mask, the base splats that are hidden at 0 deg (behind
    the 0-deg surface) are SHARP's stretched guess of the occluded part.  The generated content replaces it; keeping
    both left two surfaces at slightly different depths that interleave into crumbly speckle at in-between angles
    (horse neck at -12).  Visible-at-0 splats are never touched."""
    p = g0.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-4)
    H, W = c["H"], c["W"]
    u0 = (p[:, 0] / z * c["f_d"] + c["cx"]).round().long()
    v0 = (p[:, 1] / z * c["f_d"] + c["cy"]).round().long()
    in0 = (u0 >= 0) & (u0 < W) & (v0 >= 0) & (v0 < H)
    Z0 = torch.from_numpy(np.where(np.isfinite(c["Z0"]) & (c["A0"] > 0.5), c["Z0"], 1e9).astype(np.float32)).cuda()
    hidden = ~in0 | (z > 1.05 * Z0[v0.clamp(0, H - 1), u0.clamp(0, W - 1)])
    kill = torch.zeros_like(hidden)
    for v in c["views"].values():
        mk = torch.from_numpy(ndimage.binary_erosion(v["mask"], iterations=3)).cuda()
        pk = apply_transform(g0, v["E"][:3, :4].float().to(p.device)).mean_vectors[0]
        zk = pk[:, 2].clamp(min=1e-4)
        uk = (pk[:, 0] / zk * c["f_d"] + c["cx"]).round().long()
        vk = (pk[:, 1] / zk * c["f_d"] + c["cy"]).round().long()
        ink = (pk[:, 2] > 1e-3) & (uk >= 0) & (uk < W) & (vk >= 0) & (vk < H)
        if seeds is not None:   # F28: only where the kept seeds alone already cover the pixel (no see-through cracks)
            gs = seeds[0]
            for sd in seeds[1:]:
                gs = L.lf.concat(gs, sd)
            _, a_s, z_sd = L.lf.render_full(gs, c["K0"], v["E"], W, H)
            mk = mk & (a_s > 0.97)
            mk = torch.from_numpy(ndimage.binary_erosion(mk.cpu().numpy(), iterations=2)).cuda()
        hit = ink & mk[vk.clamp(0, H - 1), uk.clamp(0, W - 1)] & hidden
        if seeds is not None and "67" in FL:
            # F67: replace only the competing guess.  A hidden base splat is removed only when it sits at the depth of
            # the generated surface there (within 15 %): two surfaces at nearly one depth interleave into crumbs.  Base
            # splats well behind it (the field behind the flank) stay: removing them opened see-through holes (white
            # streaks beside the horse at -12..-8).
            zq = z_sd[vk.clamp(0, H - 1), uk.clamp(0, W - 1)]
            if "68" in FL:   # F68: also the guesses in FRONT of the generated surface (they cover it); keep only the field behind
                hit &= (zq > 1e-4) & (zk < 1.15 * zq)
            else:
                hit &= (zq > 1e-4) & (torch.log(zk / zq.clamp(min=1e-4)).abs() < math.log(1.15))
        kill |= hit
    kill &= g0.opacities[0] > 0
    op = g0.opacities.clone()
    op[0, kill] = 0.0
    mv = g0.mean_vectors.clone()
    mv[0, kill] = torch.tensor([0.0, 0.0, -1.0], device=mv.device)
    return Gaussians3D(mv, g0.singular_values, g0.quaternions, g0.colors, op), int(kill.sum().item())
DUP_Z, DUP_EDGE = 1.15, 8   # F31 band behind the visible surface / min px from a 0-deg depth edge
PUSH_COL = 0.06   # F32: mean |linear RGB| difference that makes a poking seed NOT a copy of the occluder
PUSH_IN = 4       # F32: px inside the generated view's mask
PUSH_Z = 1.10    # F32: pushed seeds sit just behind the occluder
_CTX: dict = {}
COV_EXTRA: list = []   # F30 cameras (filled in run)
L2OWN_A, L2OWN_FRONT = float(os.environ.get("L15_L2A", "0.6")), 0.9  # F49: layer-2 coverage; seeds clearly nearer stay
N_GEN_VIEWS = 2  # the first two novel targets are the generated views; the rest are F7 consistency views


# F36: visibility-consistent depth for every lifted seed.  A generated pixel shows something the photo does NOT show at
# 0 deg, so its 3D point must be hidden at 0 deg (behind the photo's surface there, or outside the frame).  SHARP on the
# generated view often puts the revealed body behind the head IN FRONT of the head; F4 then dropped it and the fusion
# painted the body onto SHARP's translucent ghost splats -> right at 16 deg, crumbs in between.  Now each seed slides
# along its generating ray to the nearest depth (in log, within VIS_RANGE) that is hidden at 0 deg; seeds with no such
# depth contradict the photo and are dropped.  The chosen factors are mean-smoothed over the view so a surface stays
# one surface (where the smoothed depth is still hidden).
VIS_RANGE, VIS_N, VIS_EPS = (0.75, 1.6), 48, 1.02


def visible_consistent(g_world, Ck, Z0_t, f_d, cx, cy, W, H, u_k, v_k):
    P = g_world.mean_vectors[0]
    d = P - Ck

    def hidden_at(fac):
        X = Ck + d * fac[:, None]
        z = X[:, 2]
        u = (X[:, 0] / z.clamp(min=1e-4) * f_d + cx).round().long()
        v = (X[:, 1] / z.clamp(min=1e-4) * f_d + cy).round().long()
        inf = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        zq = Z0_t[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        return (~inf) | (zq <= 1e-4) | (z > VIS_EPS * zq)

    fs = torch.exp(torch.linspace(math.log(VIS_RANGE[0]), math.log(VIS_RANGE[1]), VIS_N, device=P.device))
    best = torch.full((P.shape[0],), float("nan"), device=P.device)
    bestd = torch.full((P.shape[0],), 1e9, device=P.device)
    for f in fs:
        hid = hidden_at(torch.full((P.shape[0],), float(f), device=P.device))
        dist = abs(math.log(float(f)))
        upd = hid & (dist < bestd)
        best = torch.where(upd, torch.full_like(best, float(f)), best)
        bestd = torch.where(upd, torch.full_like(bestd, dist), bestd)
    ok = torch.isfinite(best)
    lf = torch.where(ok, torch.log(best.nan_to_num(1.0)), torch.zeros_like(best))
    pix = v_k * W + u_k
    num = torch.zeros(H * W, device=P.device).index_add_(0, pix, lf).view(1, 1, H, W)
    den = torch.zeros(H * W, device=P.device).index_add_(0, pix, ok.float()).view(1, 1, H, W)
    num, den = F.avg_pool2d(num, 5, 1, 2).view(-1), F.avg_pool2d(den, 5, 1, 2).view(-1)
    fac = torch.exp(num[pix] / den[pix].clamp(min=1e-6))
    fac = torch.where(hidden_at(fac), fac, best.nan_to_num(1.0))
    return fac, ok


# gen "fillp": FLUX.1 Fill with a prompt written from the VLM parse instead of the generic "seamless background" one.
# Per generated view: the parse objects whose box (widened by 10 % of the frame for the turn) overlaps the view's mask
# are named, largest overlap first (max 3), plus the parse's background -> Fill knows WHAT continues in the hole
# (the horse's body), not only that something should.
_FILLP: dict = {}


def fillp_prompts(c: dict, slug: str) -> dict:
    pj = OUT_ROOT / "s1" / slug / "parse.json"
    if not pj.exists():
        pj = B.M.S1_OUT / slug / "parse.json"
    js = json.loads(pj.read_text()) if pj.exists() else {}
    W, H = c["W"], c["H"]
    out = {}
    for k, v in c["views"].items():
        m = v["mask"]
        tot = max(int(m.sum()), 1)
        cand = []
        for t in js.get("things", []):
            if t.get("role") == "support":
                continue
            x0, y0, x1, y1 = t["box"]
            pad = 0.10 * W
            X0, X1 = int(max(0, x0 / 998 * W - pad)), int(min(W, x1 / 998 * W + pad))
            Y0, Y1 = int(max(0, y0 / 998 * H)), int(min(H, y1 / 998 * H))
            ov = int(m[Y0:Y1, X0:X1].sum())
            if ov > 0.03 * tot:
                cand.append((ov, t["name"]))
        names = []
        for _, n in sorted(cand, reverse=True):
            if n not in names:
                names.append(n)
        names = names[:3]
        bg = js.get("background", "the surrounding scene")
        if names:
            txt = ("natural realistic photograph. The hidden and cut-off parts of the " + ", the ".join(names) +
                   " continue naturally and completely where they were covered, in front of " + bg + ". ")
        else:
            txt = "natural realistic photograph of " + bg + ", seamless continuous background and structure. "
        out[k] = txt + "Exact matching lighting, natural depth of field and focus, crisp realistic textures"
    return out


def gen_fillp(views):
    import flux1_fill as F1
    embs = F1.embed({k: _FILLP[k] for k in views})
    gen = F1.Fill()
    out = {k: M.flux_repair_view(gen, v["raw"], v["mask"], embs[k], seed=0, steps=24) for k, v in views.items()}
    gen.release()
    return out


B.GENS["fillp"] = gen_fillp


# gen "hyb": Qwen-Image-Edit for the objects' hidden sides (it understands what the occluded object is), FLUX.1 Fill
# for the plain background (2x sharper there).  Each pixel is owned by ONE generator:
#   object-side zone = mask pixels inside or beside a non-support object's silhouette at this view, as wide as the
#                      object would turn (bbox width x sin(turn) + 8 px) -> Qwen (prompt names the objects)
#   the rest of the mask (open background)                                  -> FLUX.1 Fill, seeded with Qwen's result
QIE_OBJ = ("Repair this photo: the smeared, blurry, streaked and empty areas are missing content. {obj}Fill them with a "
           "realistic, sharp continuation of the scene with the same lighting, colours and focus. Keep the framing and "
           "all existing objects exactly the same.")


def side_zones(c: dict) -> dict:
    g0 = c["g0"].to("cuda")
    W, H = c["W"], c["H"]
    P = g0.mean_vectors[0]
    z = P[:, 2].clamp(min=1e-4)
    u = (P[:, 0] / z * c["f_d"] + c["cx"]).round().long().clamp(0, W - 1)
    v = (P[:, 1] / z * c["f_d"] + c["cy"]).round().long().clamp(0, H - 1)
    out = {}
    for k, vw in c["views"].items():
        yaw = abs(math.degrees(math.atan2(float(vw["E"][0, 2]), float(vw["E"][2, 2]))))
        zone = np.zeros((H, W), bool)
        names = []
        for o in _OBJS:
            ms = torch.from_numpy(o["m_s"]).cuda()
            lab = ms[v, u].float()
            if lab.sum() < 50:
                continue
            col = lab[None, :, None].expand(1, -1, 3).contiguous()
            gi = Gaussians3D(mean_vectors=g0.mean_vectors, singular_values=g0.singular_values, quaternions=g0.quaternions,
                             colors=col, opacities=g0.opacities)
            with torch.no_grad():
                ci, _, _ = L.lf.render_full(gi, c["K0"], vw["E"], W, H)
            sil = ci[0].cpu().numpy() > 0.5
            if not sil.any():
                continue
            xs = np.nonzero(sil.any(0))[0]
            r = int(round((xs.max() - xs.min() + 1) * math.sin(math.radians(max(yaw, 8.0))))) + 8
            z_o = ndimage.binary_dilation(sil, iterations=max(r, 1)) & vw["mask"]
            if z_o.sum() > 0.01 * vw["mask"].sum():
                names.append(o["name"])
            zone |= z_o
        out[k] = (zone, names)
    del g0
    torch.cuda.empty_cache()
    return out


def gen_qie_prompts(views, prompts):
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions
    CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
    LORA = L.ROOT / "checkpoints" / "qwen-image-edit-2511-lightning" / "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
    pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16)
    ins = {}
    for k, v in views.items():
        pre = L.inp.lama_inpaint(v["raw"], v["mask"], max_side=max(v["mask"].shape))
        pil = Image.fromarray(pre)
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
        cond = pipe.image_processor.resize(pil, ch, cw)
        with torch.no_grad():
            pe, pm = pipe.encode_prompt(prompt=prompts[k], image=[cond], device="cuda")
        ins[k] = (pil, pe, pm)
    pipe.text_encoder = None
    gc.collect(); torch.cuda.empty_cache()
    pipe.transformer = QwenImageTransformer2DModel.from_pretrained(CK / "transformer", torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(str(LORA))
    pipe.vae.to("cuda"); pipe.vae.enable_tiling(); pipe.set_progress_bar_config(disable=True)
    out = {}
    for k, (pil, pe, pm) in ins.items():
        vw_, vh_ = calculate_dimensions(VAE_IMAGE_SIZE, pil.width / pil.height)
        res = pipe(image=[pil], prompt_embeds=pe, prompt_embeds_mask=pm, height=vh_, width=vw_, num_inference_steps=8,
                   true_cfg_scale=1.0, generator=torch.Generator(device="cuda").manual_seed(0)).images[0]
        raw = views[k]["raw"]
        res = np.asarray(res.convert("RGB").resize((raw.shape[1], raw.shape[0]), Image.LANCZOS))
        out[k] = B.paste(res, raw, views[k]["mask"])
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    return out


def gen_hybrid(c: dict, od: Path) -> dict:
    import flux1_fill as F1
    zones = side_zones(c)
    js = {}
    pj = OUT_ROOT / "s1" / c["slug"] / "parse.json"
    if pj.exists():
        js = json.loads(pj.read_text())
    bg = js.get("background", "the surrounding scene")
    pq = {}
    for k, (zone, names) in zones.items():
        obj = ("The hidden and cut-off parts of the " + ", the ".join(names) + " continue naturally and completely "
               "where they were covered; show their real sides as seen from this angle. ") if names else ""
        pq[k] = QIE_OBJ.format(obj=obj)
    _FILLP.update({f"qie_{k}": p for k, p in pq.items()})
    reps_q = gen_qie_prompts(c["views"], pq)
    bgv, emb_key = {}, {}
    for k, v in c["views"].items():
        zone = zones[k][0]
        bgm = v["mask"] & ~zone
        bgm = ndimage.binary_opening(bgm, iterations=2)
        Image.fromarray((zone * 255).astype(np.uint8)).save(od / f"zone_obj_{k}.png")
        Image.fromarray(reps_q[k]).save(od / f"rep_qie_{k}.jpg", quality=94)
        if bgm.sum() > 400:
            bgv[k] = dict(raw=reps_q[k], mask=bgm)
    out = dict(reps_q)
    if bgv:
        ptxt = ("natural realistic photograph of " + bg + ", seamless continuous background and structure, exact matching "
                "lighting, natural depth of field and focus, crisp realistic textures")
        _FILLP["fill_bg"] = ptxt
        emb = F1.embed({"g": ptxt})["g"]
        gen = F1.Fill()
        for k, v in bgv.items():
            rf = M.flux_repair_view(gen, v["raw"], v["mask"], emb, seed=0, steps=24)
            # feather 6 px into the background zone so the two generators meet without a seam
            dist = ndimage.distance_transform_edt(v["mask"])
            w = np.clip(dist / 6.0, 0, 1)[..., None]
            out[k] = (w * rf + (1 - w) * reps_q[k]).round().astype(np.uint8)
        gen.release()
    gc.collect(); torch.cuda.empty_cache()
    return out


def restore_behind_occluders(c: dict, g0):
    """F44 apply: for each 0-deg pixel of a thin occluder over a rigid flat object, SHARP's layer-2 splat of that pixel
    becomes the object's surface behind it (on the fitted plane, colour inpainted from the object around it)."""
    if not _OCC:
        return g0, 0
    W, H = c["W"], c["H"]
    occ_all = np.zeros((H, W), bool)
    zpl = np.zeros((H, W), np.float32)
    for m, zp in _OCC:
        occ_all |= m
        zpl = np.where(m, zp, zpl)
    img = c["img_s"]
    fill = L.inp.lama_inpaint(img, ndimage.binary_dilation(occ_all, iterations=2), max_side=max(H, W))
    P = g0.mean_vectors[0]
    N = P.shape[0]
    n1 = N // 2
    p1 = P[:n1]
    z = p1[:, 2].clamp(min=1e-4)
    u = (p1[:, 0] / z * c["f_d"] + c["cx"]).round().long().clamp(0, W - 1)
    v = (p1[:, 1] / z * c["f_d"] + c["cy"]).round().long().clamp(0, H - 1)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(P.device)  # noqa: E731
    sel = T(occ_all)[v, u]
    if not sel.any():
        return g0, 0
    idx1 = torch.nonzero(sel)[:, 0]
    idx2 = idx1 + n1
    # colour representation of the splats vs the sRGB photo (fit on the layer-1 splats themselves)
    lin = T(B._lin(img.astype(np.float64)).astype(np.float32))
    ref = lin[v, u]
    col1 = g0.colors[0, :n1]
    a = float((col1 * ref).sum() / (ref * ref).sum().clamp(min=1e-6))
    newc = (T(B._lin(fill.astype(np.float64)).astype(np.float32))[v[idx1], u[idx1]] * a).clamp(1e-4, 1 - 1e-4)
    zt = T(zpl)[v[idx1], u[idx1]]
    ray = torch.stack([(u[idx1].float() - c["cx"]) / c["f_d"], (v[idx1].float() - c["cy"]) / c["f_d"], torch.ones_like(zt)], 1)
    means = P.clone()
    means[idx2] = ray * zt[:, None]
    sv = g0.singular_values[0].clone()
    sv[idx2] = sv[idx1] * (zt / z[idx1]).clamp(0.5, 3.0)[:, None]
    q = g0.quaternions[0].clone()
    q[idx2] = g0.quaternions[0][idx1]
    col = g0.colors[0].clone()
    col[idx2] = newc
    op = g0.opacities[0].clone()
    op[idx2] = op[idx2].clamp(min=0.95)
    g = Gaussians3D(mean_vectors=means[None], singular_values=sv[None], quaternions=q[None], colors=col[None], opacities=op[None])
    return g, int(idx1.numel())


# F46: test-time ensemble of SHARP for the BASE.  SHARP takes < 1 s, so the photo also goes through it mirrored and
# re-rendered at +-TTA_YAW deg (near-identical images, no holes to speak of): independent depth estimates of the same
# pixels.  Per 0-deg pixel the median log-ratio of {0-deg pass (0), mirror, +yaw, -yaw} (>= 2 independent agreeing
# with it) gives the ensembled depth; SHARP then rebuilds the base itself with that depth as its learned alignment
# target (no splats moved afterwards).  Only the first SHARP call of the run (the photo, inside prep) is wrapped.
TTA_YAW, TTA_RES, TTA_CAP = 4.0, 768, 0.10
_TTA = {"done": False, "stats": {}}
_predict0 = L.core.predict


def _depth_l1(g, K, E, w, h):
    N = g.mean_vectors.shape[1]
    g1 = L.lf.subset(g, torch.arange(N // 2, device=g.mean_vectors.device))
    col, al, dep = L.lf.render_full(g1, K, E, w, h)
    return col, al, dep


def tta_predict(model, image, f_px, cx=None, cy=None, amp_dtype=None, depth=None):
    if depth is not None or _TTA["done"]:
        return _predict0(model, image, f_px, cx=cx, cy=cy, amp_dtype=amp_dtype, depth=depth)
    _TTA["done"] = True
    h, w = image.shape[:2]
    cx = w / 2 if cx is None else cx
    cy = h / 2 if cy is None else cy
    g = _predict0(model, image, f_px, cx=cx, cy=cy)
    sc = TTA_RES / max(h, w)
    ws, hs = round(w * sc), round(h * sc)
    K = L.core.intrinsics(f_px * sc, cx * sc, cy * sc)
    I4 = torch.eye(4, device="cuda")
    with torch.no_grad():
        _, a0, z0 = _depth_l1(g, K, I4, ws, hs)
    a0, z0 = a0.cpu().numpy(), z0.cpu().numpy().astype(np.float64)
    ok0 = (a0 > 0.9) & np.isfinite(z0) & (z0 > 1e-4)
    votes = []
    # mirror
    gf = _predict0(model, np.ascontiguousarray(image[:, ::-1]), f_px, cx=w - 1 - cx, cy=cy)
    Kf = L.core.intrinsics(f_px * sc, (w - 1 - cx) * sc, cy * sc)
    with torch.no_grad():
        _, af, zf = _depth_l1(gf, Kf, I4, ws, hs)
    af, zf = af.cpu().numpy()[:, ::-1], zf.cpu().numpy()[:, ::-1].astype(np.float64)
    okf = ok0 & (af > 0.9) & np.isfinite(zf) & (zf > 1e-4)
    lf_ = np.where(okf, np.log(np.maximum(zf, 1e-4) / np.maximum(z0, 1e-4)), np.nan)
    lf_ -= np.nanmedian(lf_)
    votes.append(lf_)
    del gf
    # small turns around the scene's median depth
    zp = float(np.median(z0[ok0]))
    P = g.mean_vectors[0]
    n1 = P.shape[0] // 2
    p1 = P[:n1]
    zz = p1[:, 2].clamp(min=1e-4)
    u0 = (p1[:, 0] / zz * f_px * sc + cx * sc).round().long()
    v0 = (p1[:, 1] / zz * f_px * sc + cy * sc).round().long()
    in0 = (u0 >= 0) & (u0 < ws) & (v0 >= 0) & (v0 < hs)
    for yaw in (-TTA_YAW, TTA_YAW):
        t = math.radians(yaw)
        R = torch.tensor([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]], device="cuda")
        cvec = torch.tensor([0.0, 0.0, zp], device="cuda")
        E = torch.eye(4, device="cuda")
        E[:3, :3] = R
        E[:3, 3] = cvec - R @ cvec
        with torch.no_grad():
            col, al, zr = L.lf.render_full(g, K, E, ws, hs)
            un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
        im = (un.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        gk = _predict0(model, im, f_px * sc, cx=cx * sc, cy=cy * sc)
        with torch.no_grad():
            _, ak, dk = _depth_l1(gk, K, I4, ws, hs)
        del gk
        alr = al.cpu().numpy()
        zr_np = zr.cpu().numpy().astype(np.float64)
        dk_np = dk.cpu().numpy().astype(np.float64)
        okk = (alr > 0.97) & (ak.cpu().numpy() > 0.9) & np.isfinite(dk_np) & (dk_np > 1e-4) & np.isfinite(zr_np)
        okk = ndimage.binary_erosion(okk, iterations=3)
        if okk.sum() < 500:
            continue
        dk_np *= float(np.median(zr_np[okk] / dk_np[okk]))
        pk = p1 @ R.T + E[:3, 3]
        zk = pk[:, 2].clamp(min=1e-4)
        uk = (pk[:, 0] / zk * f_px * sc + cx * sc).round().long().clamp(0, ws - 1)
        vk = (pk[:, 1] / zk * f_px * sc + cy * sc).round().long().clamp(0, hs - 1)
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda()  # noqa: E731
        vis = in0 & T(okk)[vk, uk] & (zk <= 1.03 * T(zr_np.astype(np.float32))[vk, uk])
        lr = torch.log(T(dk_np.astype(np.float32))[vk, uk] / zk)
        pix = v0.clamp(0, hs - 1) * ws + u0.clamp(0, ws - 1)
        sm_ = torch.zeros(hs * ws, device="cuda").index_add_(0, pix[vis], lr[vis])
        cn_ = torch.zeros(hs * ws, device="cuda").index_add_(0, pix[vis], torch.ones_like(lr[vis]))
        m_ = (sm_ / cn_.clamp(min=1)).view(hs, ws).cpu().numpy().astype(np.float64)
        votes.append(np.where((cn_ > 0).view(hs, ws).cpu().numpy() & ok0, m_, np.nan))
    V = np.stack(votes + [np.where(ok0, 0.0, np.nan)], 0)
    nv = np.isfinite(V[:-1]).sum(0)
    med = np.nanmedian(V, 0)
    med = np.where((nv >= 2) & ok0, np.clip(np.nan_to_num(med), -math.log(1 + TTA_CAP), math.log(1 + TTA_CAP)), 0.0)
    z0f = np.where(ok0, z0, np.nan)
    z0f = np.where(np.isfinite(z0f), z0f, ndimage.maximum_filter(np.nan_to_num(z0f), 5))
    z0f = np.where(z0f > 1e-4, z0f, float(np.nanmedian(z0[ok0])))
    Z = (z0f * np.exp(med)).astype(np.float32)
    _TTA["stats"] = {"views": len(votes), "changed_pct": round(float((np.abs(med) > 0.01).mean() * 100), 1),
                     "abs_med_pct": round(float(np.median(np.abs(med[np.abs(med) > 0.01])) * 100) if (np.abs(med) > 0.01).any() else 0.0, 2)}
    print("[F46]", _TTA["stats"], flush=True)
    del g
    torch.cuda.empty_cache()
    return _predict0(model, image, f_px, cx=cx, cy=cy, depth=Z)


if "46" in FL:
    L.core.predict = tta_predict


# F53: boundary-aware depth for generated regions (depth-fusion theory, method 3, plus top-view checks).  The old
# alignment spread the known log-ratio log(Z_ref / Z_sharp) into the mask with plain Gaussian smoothing, so the body
# revealed behind a head took a blend of the HEAD's ratio (1.2 m) and the FIELD's ratio (60 m): a rubber sheet ramping
# from the head edge to 3.5 m.  Now the ratio diffuses only between pixels whose own SHARP depth (on the generated
# view) is continuous (edge-stopping weights): continuous boundaries pin the depth (Dirichlet), depth cliffs (an
# occluding head, a body silhouette against the field) let go (Neumann).  Pieces with no continuous boundary take the
# ratio that known pixels AT THE SAME DEPTH need (depth-binned median), not a neighbour's.
F53_SIG, F53_LAM, F53_IT = math.log(1.05), 2e-3, (3000, 300)


def f53_ratio(log_r_raw, known, zs, as_, med_lr):
    H, W = zs.shape
    lz = np.log(np.maximum(zs, 1e-4))
    okz = as_ > 0.3
    lr_k = ndimage.median_filter(np.where(known, log_r_raw, med_lr), 5)
    kz, kr = lz[known], lr_k[known]
    qs = np.quantile(kz, np.linspace(0, 1, 21))
    cen, val = [], []
    for a, b in zip(qs[:-1], qs[1:]):
        sel = (kz >= a) & (kz <= b)
        if sel.sum() > 30:
            cen.append(float(np.median(kz[sel]))); val.append(float(np.median(kr[sel])))
    r_fb = np.interp(lz, cen, val) if len(cen) >= 2 else np.full_like(lz, med_lr)
    r_fb = np.where(okz, r_fb, med_lr)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()  # noqa: E731

    def solve(lz_t, kn_t, lk_t, fb_t, r, iters):
        def w(a, b):
            return torch.exp(-((a - b) / F53_SIG) ** 2)
        P = torch.nn.functional.pad
        lzp = P(lz_t[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        c = lzp[1:-1, 1:-1]
        nb = [(lzp[:-2, 1:-1], (slice(None, -2), slice(1, -1))), (lzp[2:, 1:-1], (slice(2, None), slice(1, -1))),
              (lzp[1:-1, :-2], (slice(1, -1), slice(None, -2))), (lzp[1:-1, 2:], (slice(1, -1), slice(2, None)))]
        ws = [w(c, a) for a, _ in nb]
        ws[0][0, :] = 0; ws[1][-1, :] = 0; ws[2][:, 0] = 0; ws[3][:, -1] = 0
        den = sum(ws) + F53_LAM
        for _ in range(iters):
            rp = P(r[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            num = sum(wk * rp[sl] for wk, (_, sl) in zip(ws, nb)) + F53_LAM * fb_t
            r = torch.where(kn_t, lk_t, num / den)
        return r

    with torch.no_grad():
        lz_t, kn_t, lk_t, fb_t = T(lz), torch.from_numpy(known).cuda(), T(lr_k), T(r_fb)
        sub = lambda a: a[::2, ::2].contiguous()  # noqa: E731
        r = solve(sub(lz_t), sub(kn_t), sub(lk_t), sub(fb_t), sub(fb_t).clone(), F53_IT[0])
        r = torch.nn.functional.interpolate(r[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        r = solve(lz_t, kn_t, lk_t, fb_t, r, F53_IT[1])
    return r.cpu().numpy().astype(np.float64)


def f53_push(g_seed, lr_map, u, v, f_d, cx, cy):
    """Method 2: X' = r X with the full Jacobian J = r I + X (grad_X r)^T applied to each covariance, so a splat moved
    onto a new slope also tilts with it (scaling only the centres left the old tilt: venetian-blind slits in between)."""
    from sharp.utils.gaussians import compose_covariance_matrices
    sys.path.insert(0, str(SELF.parent))
    import fast_decompose as FD
    H, W = lr_map.shape
    fwdx = np.diff(lr_map, axis=1, append=lr_map[:, -1:]); bwdx = np.diff(lr_map, axis=1, prepend=lr_map[:, :1])
    fwdy = np.diff(lr_map, axis=0, append=lr_map[-1:]); bwdy = np.diff(lr_map, axis=0, prepend=lr_map[:1])
    gx = np.where(np.abs(fwdx) < np.abs(bwdx), fwdx, bwdx)
    gy = np.where(np.abs(fwdy) < np.abs(bwdy), fwdy, bwdy)
    cliff = math.log(1.05)
    gx = np.where(np.abs(gx) > cliff, 0.0, gx); gy = np.where(np.abs(gy) > cliff, 0.0, gy)
    with torch.no_grad():
        X = g_seed.mean_vectors[0].double()
        z = X[:, 2].clamp(min=1e-4)
        r = torch.from_numpy(np.exp(lr_map)).cuda()[v, u]
        ru = r * torch.from_numpy(gx).cuda()[v, u]
        rv = r * torch.from_numpy(gy).cuda()[v, u]
        uu = X[:, 0] / z * f_d + cx
        vv = X[:, 1] / z * f_d + cy
        gX = torch.stack([f_d * ru, f_d * rv, -((uu - cx) * ru + (vv - cy) * rv)], 1) / z[:, None]
        sh = X.norm(dim=1) * gX.norm(dim=1)
        gX = gX * torch.clamp(3.0 * r / sh.clamp(min=1e-12), max=1.0)[:, None]
        J = r[:, None, None] * torch.eye(3, device=X.device, dtype=X.dtype)[None] + X[:, :, None] * gX[:, None, :]
        S = compose_covariance_matrices(g_seed.quaternions[0].float(), g_seed.singular_values[0].float()).double()
        S2 = J @ S @ J.transpose(1, 2)
        q2, s2 = FD.decompose_gpu(S2)
        dt = g_seed.mean_vectors.dtype
        return Gaussians3D(mean_vectors=(X * r[:, None]).to(dt)[None], singular_values=s2.to(dt)[None],
                           quaternions=q2.to(dt)[None], colors=g_seed.colors, opacities=g_seed.opacities)


# F63 'whole object, one alignment': the revealed side of an object came from SHARP on the generated view, but its
# depth was then bent pixel by pixel (smoothed log-ratio field, sigma 12-96 px) toward whatever the base had nearby, so
# the side did not continue the object's own front and popped in at a different depth between the angles (horse body:
# 73-82 % of side pixels > 10 % off).  Now every parsed object is found in the generated view (its 0-deg pixels
# projected there + SAM on the generated image for the newly visible part), and the WHOLE object gets ONE depth scale
# (about the generated camera, so the generated picture is unchanged) fitted on its pixels that the base also sees.
# Front and side then come from the same SHARP pass with their relative shape intact.
F63_MINPX, F63_MAD = 300, math.log(1.25)
_F63: dict = {}


def _sam63():
    if "sam" not in _CTX:
        _CTX["sam"] = L.Sam()
    return _CTX["sam"]


def f63_object_scale(img, mask, scale_map, zs_np, Zk_ref, known, Z0, A0, E_k, f_d, cx, cy):
    H, W = mask.shape
    E = E_k.detach().double().cpu().numpy()
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    sm = scale_map.copy()
    taken = np.zeros((H, W), bool)
    for o in sorted(_OBJS, key=lambda o_: -int(o_["m_s"].sum())):
        m0 = o["m_s"] & (A0 > 0.5) & np.isfinite(Z0) & (Z0 > 1e-4)
        if m0.sum() < F63_MINPX or m0.mean() > 0.6:
            continue
        z0 = Z0[m0].astype(np.float64)
        X = np.stack([(uu[m0] - cx) / f_d * z0, (vv[m0] - cy) / f_d * z0, z0], 1)
        Xk = X @ E[:3, :3].T + E[:3, 3]
        ok = Xk[:, 2] > 1e-4
        uk = np.round(Xk[ok, 0] / Xk[ok, 2] * f_d + cx).astype(int)
        vk = np.round(Xk[ok, 1] / Xk[ok, 2] * f_d + cy).astype(int)
        inb = (uk >= 0) & (uk < W) & (vk >= 0) & (vk < H)
        proj = np.zeros((H, W), bool)
        proj[vk[inb], uk[inb]] = True
        proj = ndimage.binary_closing(proj, iterations=2)
        seen = proj & known
        if seen.sum() < F63_MINPX:
            continue
        ys, xs = np.nonzero(proj)
        bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
        box = [max(0, xs.min() - 0.25 * bw), max(0, ys.min() - 0.05 * bh), min(W - 1, xs.max() + 0.25 * bw), min(H - 1, ys.max() + 0.05 * bh)]
        inner = ndimage.binary_erosion(seen, iterations=4)
        py, px = np.nonzero(inner if inner.sum() >= 8 else seen)
        pick = np.linspace(0, len(px) - 1, 8).astype(int)
        sam_m, _ = _sam63().seg(img, box, pts=[(int(px[i]), int(py[i])) for i in pick])
        if (sam_m & seen).sum() < 0.6 * seen.sum():
            _F63.setdefault("skip", []).append(o["name"])
            continue
        region = (proj | (sam_m & mask)) & ~taken      # SAM may only add newly visible pixels, never steal known ones
        fit = region & known & (zs_np > 1e-4) & np.isfinite(Zk_ref) & (Zk_ref > 1e-4)
        if fit.sum() < F63_MINPX:
            continue
        lr = np.log(Zk_ref[fit] / zs_np[fit])
        med = float(np.median(lr))
        mad = float(np.median(np.abs(lr - med)))
        rec = _F63.setdefault("obj", [])
        if os.environ.get("F63_DBG"):
            dd = Path(os.environ["F63_DBG"]); dd.mkdir(parents=True, exist_ok=True)
            yy_, xx_ = np.nonzero(fit)
            A1 = np.stack([np.ones(len(xx_)), xx_ / W, yy_ / H], 1)
            A2 = np.concatenate([A1, np.stack([(xx_ / W) ** 2, xx_ * yy_ / W / H, (yy_ / H) ** 2], 1)], 1)
            m1 = float(np.median(np.abs(lr - A1 @ _irls(A1, lr))))
            m2 = float(np.median(np.abs(lr - A2 @ _irls(A2, lr))))
            print(f"[F63dbg] {o['name']} n={int(fit.sum())} mad const {mad:.3f} affine {m1:.3f} quad {m2:.3f} med {med:.3f}", flush=True)
            res = np.zeros((H, W, 3), np.uint8)
            rr = np.zeros((H, W)); rr[fit] = lr - med
            res[..., 0] = np.clip(rr / 0.4, 0, 1) * 255
            res[..., 2] = np.clip(-rr / 0.4, 0, 1) * 255
            res[region & ~fit] = (0, 160, 0)
            k_ = len(list(dd.glob("*.jpg")))
            np.savez_compressed(dd / f"{k_:02d}_{o['name'].replace(' ', '_')}.npz", zs=zs_np.astype(np.float32), zr=np.nan_to_num(Zk_ref).astype(np.float32),
                                region=region, fit=fit, mask=mask, img=img, f=f_d, cx=cx, cy=cy)
            Image.fromarray(np.concatenate([img, res], 1)).save(dd / f"{k_:02d}_{o['name'].replace(' ', '_')}.jpg", quality=88)
        if "72" in FL:
            # F72: SHARP on the generated view can put whole stretches of an object far behind it (horse -16 view: the
            # trunk's newly visible left part at 8..26 m while its visible right part is 1.5 m; those trunk-coloured
            # splats swing away as a ghost trunk at -14..-4).  The object's depth across the generated view is
            # extrapolated from what the base sees of it (robust plane in log depth over x, y); a generated pixel of the
            # object more than x1.5 off that plane is put on it.  Pixels within x1.5 keep SHARP's own relief.
            fz = region & np.isfinite(Zk_ref) & (Zk_ref > 1e-4) & (~mask)
            if fz.sum() >= F63_MINPX:
                yy_, xx_ = np.nonzero(fz)
                A1 = np.stack([np.ones(len(xx_)), xx_ / W, yy_ / H], 1)
                lz = np.log(Zk_ref[fz].astype(np.float64))
                cpl = _irls(A1, lz)
                pmad = float(np.median(np.abs(lz - A1 @ cpl)))
                side72 = region & mask & sam_m & (zs_np > 1e-4)  # SAM on the generated image: the object itself only
                if pmad < math.log(1.10) and side72.any():
                    ys2, xs2 = np.nonzero(side72)
                    pl = np.exp(np.stack([np.ones(len(xs2)), xs2 / W, ys2 / H], 1) @ cpl)
                    cur = zs_np[side72] * sm[side72]
                    off = np.abs(np.log(cur / pl)) > math.log(1.5)
                    sm_side = sm[side72]
                    sm_side[off] = (pl / zs_np[side72])[off]
                    sm[side72] = sm_side
                    _F63.setdefault("f72", []).append((o["name"], int(off.sum()), int(side72.sum()), round(pmad, 3)))
        if mad > F63_MAD:
            rec.append((o["name"], "rejected mad", round(mad, 3)))
            continue
        side = region & mask
        sm[region] = math.exp(med)
        taken |= region
        rec.append((o["name"], "applied", round(math.exp(med), 3), "mad", round(mad, 3), "side_px", int(side.sum())))
    return sm.astype(np.float32)


# F64 'front layer first': SHARP gives two Gaussians per pixel (index i and i + N/2, same pixel).  The whole pipeline
# (seed lift, alignment, fusion freezing, ghost pruning) assumed the FIRST half is the visible surface.  Measured: where
# the two differ, the SECOND one is the nearer in 32 % of the pairs of a generated view and the first in 1.3 %; on the
# base, the first half sits > 10 % behind the second on 56 % (horse) / 50 % (wheel) / 24 % (lamp) of the pixels.  So
# object sides were lifted from the layer BEHIND the object, aligned to a blended depth, and the fusion faded the real
# front as "ghosts".  Fix: per pixel pair, put the nearer Gaussian first.  Every existing rule then holds as written.
_F64: dict = {}


def swap_front(g):
    P = g.mean_vectors[0]
    N = P.shape[0]
    n1 = N // 2
    z1, z2 = P[:n1, 2], P[n1:2 * n1, 2]
    op = g.opacities[0].reshape(-1)
    sw = (z2 > 1e-3) & (op[n1:2 * n1] > 0.05) & ((z1 <= 1e-3) | (z2 < z1 / 1.02))
    idx = torch.arange(N, device=P.device)
    i = torch.nonzero(sw)[:, 0]
    idx[i], idx[i + n1] = i + n1, i
    def pm(t):
        return t[:, idx] if t.dim() >= 2 else t
    g2 = Gaussians3D(mean_vectors=pm(g.mean_vectors), singular_values=pm(g.singular_values), quaternions=pm(g.quaternions),
                     colors=pm(g.colors), opacities=g.opacities[:, idx] if g.opacities.dim() >= 2 else g.opacities[idx])
    return g2, int(sw.sum().item())


# A/B harness: L15_REUSE=<tag> takes the generated views of an earlier run of the same photo (same generator) so a
# geometry/lift/fusion change is judged on the SAME generated content (Qwen redraws everything when its input moves
# by a few px).  Inside the current mask the old generation is used; outside it the current render (raw), so the fusion
# never supervises against the old geometry.
REUSE = os.environ.get("L15_REUSE", "")


def _reuse_ok(slug, views):
    return bool(REUSE) and all((OUT_ROOT / slug / REUSE / f"rep_{k}.jpg").exists() for k in views)


def _reuse(slug, views):
    out = {}
    for k, v in views.items():
        pp = OUT_ROOT / slug / REUSE / f"rep_{k}.png"
        old = np.asarray(Image.open(pp if pp.exists() else pp.with_suffix(".jpg")).convert("RGB"))
        if old.shape[:2] != v["raw"].shape[:2]:
            old = np.asarray(Image.fromarray(old).resize((v["raw"].shape[1], v["raw"].shape[0]), Image.LANCZOS))
        out[k] = np.where(v["mask"][..., None], old, v["raw"]).astype(np.uint8)
    print(f"[reuse] generated views {list(views)} taken from {REUSE}", flush=True)
    return out


@torch.no_grad()
def seed(
    sharp_model,
    repaired_u8: np.ndarray,
    mask: np.ndarray,
    Zk_ref: np.ndarray,
    Ak_ref: np.ndarray,
    Z0: np.ndarray,
    A0: np.ndarray,
    E_k: torch.Tensor,
    f_d: float,
    cx: float,
    cy: float,
) -> tuple | None:
    """Run single-pass Apple SHARP on repaired novel view, smoothly align its depth to known pixels (~mask),
    keep ONLY Layer-1 splats inside `mask`, clamp strictly behind Z0 if inside camera-0 frustum, and transform to world.
    """
    if not mask.any():
        return None
    H, W = mask.shape
    K = L.core.intrinsics(f_d, cx, cy)
    g_cam = L.core.predict(sharp_model, repaired_u8, f_d, cx=cx, cy=cy)
    if "64" in FL:
        g_cam, n64 = swap_front(g_cam)
        _F64["gen_swapped"] = _F64.get("gen_swapped", 0) + n64

    # Render g_cam's Layer-1 depth to get per-pixel depth alignment ratio against Zk_ref on (~mask)
    N = g_cam.mean_vectors.shape[1]
    n = int(round((N // 2) ** 0.5))
    # F65: SHARP's two Gaussians per pixel are NOT front/back layers on a generated view: on the horse side both
    # halves have the same depth spread (quartiles 0.78/0.84/0.93/1.5/3.0 vs 0.78/0.84/0.93/1.5/2.9) and are
    # sub-pixel (0.6 px).  Lifting only the first half left the side half-covered (background speckle through it)
    # and its rendered depth (1.75) mixed the horse (0.9) with the field behind, so alignment to the base (0.85)
    # was off by ~20 % and the side was pulled forward.  Keep both halves; drop only splats hidden > 20 % behind
    # the surface the view itself shows (F59 rule, always on with F65).
    lay1_idx = torch.arange(N if "65" in FL else n * n, device="cuda")
    g_l1 = L.lf.subset(g_cam, lay1_idx)
    _, a_s, z_s = L.lf.render_full(g_l1, K, torch.eye(4, device="cuda"), W, H)
    zs_np = z_s.cpu().numpy().astype(np.float64)
    as_np = a_s.cpu().numpy().astype(np.float64)

    known = (~mask) & (Ak_ref > 0.90) & (as_np > 0.5) & np.isfinite(Zk_ref) & (Zk_ref > 1e-4) & (zs_np > 1e-4)
    if known.sum() < 200:
        return None

    # Smooth log-ratio field r(u,v) = log(Zk_ref / zs_np) on known pixels, smoothly propagated across mask!
    # First compute robust global median scale, then smooth residual via normalized Gaussian convolution
    log_r_raw = np.log(np.clip(Zk_ref.astype(np.float64) / np.maximum(zs_np, 1e-4), 0.1, 10.0))
    med_lr = float(np.median(log_r_raw[known]))
    res = np.where(known, log_r_raw - med_lr, 0.0)
    wt = known.astype(np.float64)

    # Multi-scale normalized convolution fills across even wide masks smoothly without sharp jumps
    num = np.zeros_like(res)
    den = np.zeros_like(wt)
    for sig, w_s in ((12.0, 1.0), (36.0, 0.35), (96.0, 0.12)):
        num += w_s * ndimage.gaussian_filter(res, sig)
        den += w_s * ndimage.gaussian_filter(wt, sig)
    smooth_lr = med_lr + num / np.maximum(den, 1e-6)
    scale_map = np.exp(np.clip(smooth_lr, med_lr - 0.85, med_lr + 0.85)).astype(np.float32)
    if "40" in FL:
        # F40: SHARP-native lift.  SHARP has a learned depth-alignment module (a UNet that turns a target depth into
        # a local scale map for its monodepth BEFORE the Gaussians are built).  Feed it the base scene's depth at this
        # view on known pixels and our aligned estimate inside the mask: SHARP then builds the generated content's
        # Gaussians (layers, sizes, opacities) on the base geometry itself instead of us rescaling them afterwards.
        Dt = np.where(known, Zk_ref, zs_np * scale_map).astype(np.float32)
        Dt = np.where(np.isfinite(Dt) & (Dt > 1e-4), Dt, float(np.median(Dt[known])))
        del g_cam, g_l1
        g_cam = L.core.predict(sharp_model, repaired_u8, f_d, cx=cx, cy=cy, depth=Dt)
        g_l1 = L.lf.subset(g_cam, lay1_idx)
        _, a_s, z_s = L.lf.render_full(g_l1, K, torch.eye(4, device="cuda"), W, H)
        zs_np = z_s.cpu().numpy().astype(np.float64)
        as_np = a_s.cpu().numpy().astype(np.float64)
        known = (~mask) & (Ak_ref > 0.90) & (as_np > 0.5) & np.isfinite(Zk_ref) & (Zk_ref > 1e-4) & (zs_np > 1e-4)
        if known.sum() < 200:
            return None
        log_r_raw = np.log(np.clip(Zk_ref.astype(np.float64) / np.maximum(zs_np, 1e-4), 0.1, 10.0))
        med_lr = float(np.median(log_r_raw[known]))
        res = np.where(known, log_r_raw - med_lr, 0.0)
        wt = known.astype(np.float64)
        num = np.zeros_like(res)
        den = np.zeros_like(wt)
        for sig, w_s in ((12.0, 1.0), (36.0, 0.35), (96.0, 0.12)):
            num += w_s * ndimage.gaussian_filter(res, sig)
            den += w_s * ndimage.gaussian_filter(wt, sig)
        smooth_lr = med_lr + num / np.maximum(den, 1e-6)
        scale_map = np.exp(np.clip(smooth_lr, med_lr - 0.85, med_lr + 0.85)).astype(np.float32)
        seed.f40_res = getattr(seed, "f40_res", []) + [round(float(np.median(np.abs(log_r_raw[known]))) * 100, 2)]

    if "53" in FL:
        lr53 = np.clip(f53_ratio(log_r_raw, known, zs_np, as_np, med_lr), med_lr - 0.85, med_lr + 0.85)
        scale_map = np.exp(lr53).astype(np.float32)
    if "55" in FL:
        okk = as_np > 0.3
        Dm = zs_np * scale_map
        Df = edge_flatten_map(np.where(okk, Dm, 1.0), okk)
        chg = okk & (Df != Dm)
        scale_map = np.where(chg, Df / np.maximum(zs_np, 1e-4), scale_map).astype(np.float32)
        _F55["seed_px"] = _F55.get("seed_px", 0) + int(chg.sum())
    if "35" in FL:
        # F35 support: this view's own SHARP depth (aligned to the base at low frequency only) -> an independent
        # high-frequency depth estimate of everything the view shows, used for the multi-view vote on the base
        _CTX.setdefault("mv", []).append((E_k, (zs_np * scale_map).astype(np.float32),
                                          ((as_np > 0.7) & (~ndimage.binary_dilation(mask, iterations=6))).astype(bool),
                                          np.nan_to_num(Zk_ref).astype(np.float32)))
    if "63" in FL and _OBJS:
        scale_map = f63_object_scale(repaired_u8, mask, scale_map, zs_np, Zk_ref, known, Z0, A0, E_k, f_d, cx, cy)
    if os.environ.get("L15_SEEDDBG"):
        _k = getattr(seed, "_dbg_i", 0); seed._dbg_i = _k + 1
        np.savez_compressed(f"{os.environ['L15_SEEDDBG']}_{_k}.npz", zs=zs_np, scale=scale_map, mask=mask, known=known,
                            zref=np.nan_to_num(Zk_ref), img=repaired_u8)
    # Select Layer-1 splats whose projected pixel lands inside (dilated) mask
    p = g_l1.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-4)
    u = (p[:, 0] / z * f_d + cx).round().long().clamp(0, W - 1)
    v = (p[:, 1] / z * f_d + cy).round().long().clamp(0, H - 1)
    # F57: the generated region and SHARP's region only touched (2 px); at oblique angles the two edges part and the
    # far background shows through as a bright seam line (wheel +8..12: depth jumps x1.5 along the junction).  Seeds
    # now overlap 8 px into the known side, hidden behind SHARP at 0 deg (the poke rule drops any that sit in front).
    m_dil = ndimage.binary_dilation(mask, iterations=8 if "57" in FL else 2)
    m_t = torch.from_numpy(m_dil).cuda()
    keep = m_t[v, u]
    if "59" in FL or "65" in FL:
        # F59: a lifted splat more than 20 % behind the surface its own generated view shows is hidden in every view
        # that supervises it (its own view and 0 deg) -> fusion has no say over it, raises it to fill coverage, and at
        # in-between angles it peeks through gaps (white seam line at +8..12: sky-coloured seeds 2x behind the water)
        zs_t = torch.from_numpy(zs_np.astype(np.float32)).cuda()[v, u]
        hid = (zs_t > 1e-4) & (z > 1.2 * zs_t)
        seed.n_hid = getattr(seed, "n_hid", 0) + int((keep & hid).sum().item())
        keep = keep & ~hid
    if not keep.any():
        return None

    g_seed = L.lf.subset(g_l1, torch.nonzero(keep)[:, 0])
    sc_t = torch.from_numpy(scale_map).cuda()[v[keep], u[keep]]
    if "45" in FL:
        # F45: revealed content = a few smooth surfaces continuing the visible ones, not per-pixel guesses.  SHARP's
        # depth on the generated image carries texture-driven bumps of a few %; each seen only from its own view,
        # those scatter into crumbs at in-between angles.  The mask is split at real depth jumps (> 6 %), each piece
        # gets one robust quadratic inverse-depth surface fitted to its own pixels AND to the adjacent visible pixels
        # at a similar depth (so it continues the surface it is revealed from); SHARP keeps +-2 % of fine relief.
        zl_all = torch.log((z * torch.from_numpy(scale_map).cuda()[v, u]).clamp(min=1e-4))
        pix_all = v * W + u
        sm_ = torch.zeros(H * W, device=zl_all.device).index_add_(0, pix_all, zl_all)
        cn_ = torch.zeros(H * W, device=zl_all.device).index_add_(0, pix_all, torch.ones_like(zl_all))
        dmap = (sm_ / cn_.clamp(min=1)).view(H, W).cpu().numpy().astype(np.float64)
        has = (cn_ > 0).view(H, W).cpu().numpy()
        dmap = np.where(has, dmap, ndimage.grey_closing(np.where(has, dmap, -1e3), size=3))
        msk = mask & has & (dmap > -1e2)
        ds = ndimage.median_filter(dmap, 3)
        gy, gx = np.gradient(ds)
        jump = np.hypot(gx, gy) > math.log(1.06) / 2
        lab, nl = ndimage.label(msk & ~jump)
        tgt = dmap.copy()
        Zl = np.log(np.where(np.isfinite(Zk_ref) & (Zk_ref > 1e-4), Zk_ref, 1.0))
        okref = (~mask) & (Ak_ref > 0.9) & np.isfinite(Zk_ref) & (Zk_ref > 1e-4)
        yy, xx = np.mgrid[0:H, 0:W]
        un, vn = xx / W, yy / H
        n_fit = 0
        for li in range(1, nl + 1):
            comp = lab == li
            if comp.sum() < 150:
                continue
            med = float(np.median(dmap[comp]))
            ring = ndimage.binary_dilation(comp, iterations=4) & okref & (np.abs(Zl - med) < math.log(1.12))
            ys = np.concatenate([yy[comp], yy[ring]])
            xs = np.concatenate([xx[comp], xx[ring]])
            val = np.concatenate([np.exp(-dmap[comp]), np.exp(-Zl[ring])])
            wgt = np.concatenate([np.ones(int(comp.sum())), np.full(int(ring.sum()), 3.0)])
            uu_, vv_ = xs / W, ys / H
            A = np.stack([np.ones_like(uu_), uu_, vv_, uu_ * uu_, uu_ * vv_, vv_ * vv_], 1)
            sw = np.sqrt(wgt)
            prm = _irls(A * sw[:, None], val * sw)
            fit = (prm[0] + prm[1] * un + prm[2] * vn + prm[3] * un * un + prm[4] * un * vn + prm[5] * vn * vn)[comp]
            if np.any(fit <= 0):
                continue
            t_ = -np.log(fit)
            tgt[comp] = t_ + np.clip(dmap[comp] - t_, -0.02, 0.02)
            n_fit += 1
        dl = torch.from_numpy((tgt - dmap).astype(np.float32)).cuda()[v[keep], u[keep]]
        sc_t = sc_t * torch.exp(dl.clamp(-0.4, 0.4))
        seed.n_surf = getattr(seed, "n_surf", 0) + n_fit
    if "29" in FL:
        # F29: SHARP reads the generated texture (spotted coat, grass) as depth relief; those few-% bumps scatter the
        # seeds into crumbly speckle as soon as the view leaves the generated angle.  Each seed moves onto the 7x7
        # median surface of its own view when it is within 6 % of it (real depth edges are further and stay).
        zl_all = torch.log((z * torch.from_numpy(scale_map).cuda()[v, u]).clamp(min=1e-4))
        pix_all = (v * W + u)
        sm = torch.zeros(H * W, device=zl_all.device).index_add_(0, pix_all, zl_all)
        cn = torch.zeros(H * W, device=zl_all.device).index_add_(0, pix_all, torch.ones_like(zl_all))
        zmap = (sm / cn.clamp(min=1)).view(H, W).cpu().numpy()
        has = (cn > 0).view(H, W).cpu().numpy()
        zmap = np.where(has, zmap, ndimage.grey_closing(np.where(has, zmap, -1e3), size=3))
        zmed = torch.from_numpy(ndimage.median_filter(zmap, size=7).astype(np.float32)).cuda()
        zk_ = zl_all[keep]
        dz = zmed[v[keep], u[keep]] - zk_
        sm_ok = dz.abs() < math.log(1.06)
        sc_t = sc_t * torch.where(sm_ok, torch.exp(dz), torch.ones_like(dz))
    if "18" in FL:
        # F18: seeds on a depth edge of the generated view whose depth lies between the near and the far surface
        # (SHARP's soft edge + the smooth scale field) float in mid-air at intermediate angles -> snap each one to
        # the nearer of the two surfaces (in log depth), like F1 does for SHARP's own flying splats
        zl = torch.log((z * torch.from_numpy(scale_map).cuda()[v, u]).clamp(min=1e-4))
        pix_all = v * W + u
        D = torch.full((H * W,), 1e4, device=zl.device).scatter_reduce(0, pix_all, zl, "amin")
        D = D.view(1, 1, H, W)
        hole = D > 1e3
        Dmax = torch.where(hole, torch.full_like(D, -1e4), D)
        zmax = F.max_pool2d(Dmax, 9, 1, 4).view(-1)
        zmin = (-F.max_pool2d(-D, 9, 1, 4)).view(-1)
        zk_ = zl[keep]
        pk_ = pix_all[keep]
        lo, hi = zmin[pk_], zmax[pk_]
        fly = ((hi - lo) > math.log(1.10)) & (zk_ > lo + math.log(1.04)) & (zk_ < hi - math.log(1.04))
        tgt = torch.where((zk_ - lo) < (hi - zk_), lo, hi)
        sc_t = sc_t * torch.where(fly, torch.exp(tgt - zk_), torch.ones_like(zk_))
        seed.n_snap = getattr(seed, "n_snap", 0) + int(fly.sum().item())
    if "71" in FL:
        # F71: SHARP on a generated view reads strong texture (bark cracks, coat spots) as single far-away pixels:
        # on the horse's -16 view the trunk is near (1.6) but every few pixels a splat sits at 14..60 -> those
        # trunk-coloured far splats form a second 'ghost trunk' that swings away from the real one at -14..-4.
        # A seed far BEHIND the 7x7 median surface of its own view (> x1.5) whose colour matches its neighbourhood
        # (so not a real edge onto the background) moves along its ray onto that median surface.
        zl_all = torch.log((z * torch.from_numpy(scale_map).cuda()[v, u]).clamp(min=1e-4)) + torch.log(sc_t.new_ones(1))
        pix_all = (v * W + u)
        sm = torch.zeros(H * W, device=zl_all.device).index_add_(0, pix_all, zl_all)
        cn = torch.zeros(H * W, device=zl_all.device).index_add_(0, pix_all, torch.ones_like(zl_all))
        zmap = (sm / cn.clamp(min=1)).view(H, W).cpu().numpy()
        has = (cn > 0).view(H, W).cpu().numpy()
        zmap = np.where(has, zmap, ndimage.grey_closing(np.where(has, zmap, -1e3), size=3))
        zmed = torch.from_numpy(ndimage.median_filter(zmap, size=7).astype(np.float32)).cuda()
        imf = repaired_u8.astype(np.float32)
        cmean = np.stack([ndimage.uniform_filter(imf[..., ch], 7) for ch in range(3)], -1)
        cok = torch.from_numpy(np.abs(imf - cmean).max(-1) < 40).cuda()
        zk_ = torch.log(z[keep] * sc_t)
        dz = zmed[v[keep], u[keep]] - zk_
        out71 = (dz < -math.log(1.5)) & cok[v[keep], u[keep]]
        sc_t = sc_t * torch.where(out71, torch.exp(dz), torch.ones_like(dz))
        seed.n71 = getattr(seed, "n71", 0) + int(out71.sum().item())
        print(f"[F71] far texture splats moved onto their surface: {int(out71.sum().item())} / {int(keep.sum().item())}", flush=True)
    if "74" in FL:
        # F74 'continue the surface you touch': next to an occluder, SHARP on the generated view put the newly shown
        # strip of that occluder (bark at the trunk's left edge, horse -16 view) at 8..27 m instead of the trunk's 1.5 m;
        # from in-between angles those trunk-coloured splats float as a ghost trunk.  For each generated pixel within
        # 40 px of known content, the best colour match among known pixels along 8 directions is found; if it matches
        # (max channel diff < 24) and SHARP's depth is > x1.5 off that known pixel's depth, the seed moves onto it.
        imf = repaired_u8.astype(np.float32)
        okr = known & np.isfinite(Zk_ref) & (Zk_ref > 1e-4)
        lzr = np.log(np.where(okr, Zk_ref, 1.0)).astype(np.float32)
        best = np.full((H, W), 1e9, np.float32); tgt = np.full((H, W), np.nan, np.float32)
        def _sh(a, dy, dx, fill):
            o = np.full_like(a, fill)
            ys, yd = (slice(dy, None), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, None))
            xs, xd = (slice(dx, None), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, None))
            o[yd, xd] = a[ys, xs]
            return o
        for r in range(2, 41, 2):
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                ok_s = _sh(okr, dy * r, dx * r, False)
                dc = np.abs(imf - _sh(imf, dy * r, dx * r, 0.0)).max(-1) + 0.2 * r
                upd = ok_s & mask & (dc < best)
                best = np.where(upd, dc, best)
                tgt = np.where(upd, _sh(lzr, dy * r, dx * r, 0.0), tgt)
        good = torch.from_numpy(np.isfinite(tgt) & (best < 24 + 0.2 * 40)).cuda()
        tg = torch.from_numpy(np.nan_to_num(tgt)).cuda()
        zk74 = torch.log((z[keep] * sc_t).clamp(min=1e-4))
        d74 = tg[v[keep], u[keep]] - zk74
        mv74 = good[v[keep], u[keep]] & (d74.abs() > math.log(1.5))
        sc_t = sc_t * torch.where(mv74, torch.exp(d74), torch.ones_like(d74))
        print(f"[F74] seeds snapped onto the known surface they continue: {int(mv74.sum().item())} / {len(mv74)}", flush=True)
    if "73" in FL:
        # F73 'flying pixels': where SHARP on a generated view meets a depth edge (trunk 1.5 m against fog 70 m) it
        # ramps through every depth in between over ~20 px (8, 14, 22, 26 m).  Those in-between splats belong to
        # neither surface; seen from the side they hang in mid-air as a ghost copy of the trunk's edge (horse -12..-4).
        # A seed at a pixel whose 9x9 neighbourhood spans > x3 in depth and that sits > x1.3 from BOTH the near and the
        # far surface there is dropped; fusion fills its pixel from the two real surfaces.
        zk73 = torch.log((z[keep] * sc_t).clamp(min=1e-4))
        pk = v[keep] * W + u[keep]
        s73 = torch.zeros(H * W, device=zk73.device).index_add_(0, pk, zk73)
        c73 = torch.zeros(H * W, device=zk73.device).index_add_(0, pk, torch.ones_like(zk73))
        has73 = (c73 > 0).view(H, W).cpu().numpy()
        zm73 = (s73 / c73.clamp(min=1)).view(H, W).cpu().numpy()
        lmin = torch.from_numpy(ndimage.grey_erosion(np.where(has73, zm73, 1e3), size=9).astype(np.float32)).cuda()
        lmax = torch.from_numpy(ndimage.grey_dilation(np.where(has73, zm73, -1e3), size=9).astype(np.float32)).cuda()
        a_, b_ = lmin[v[keep], u[keep]], lmax[v[keep], u[keep]]
        fly = (b_ - a_ > math.log(3.0)) & (zk73 - a_ > math.log(1.3)) & (b_ - zk73 > math.log(1.3))
        if fly.any():
            kidx = torch.nonzero(keep)[:, 0]
            keep = keep.clone(); keep[kidx[fly]] = False
            g_seed = L.lf.subset(g_seed, torch.nonzero(~fly)[:, 0])
            sc_t = sc_t[~fly]
        print(f"[F73] flying edge splats dropped: {int(fly.sum().item())} / {len(fly)}", flush=True)
    if "53" in FL:
        # per-seed extras (F45/F29/F18) stay as plain multipliers on top of the pushed field
        extra = sc_t / torch.from_numpy(scale_map).cuda()[v[keep], u[keep]]
        g_seed = f53_push(g_seed, np.log(scale_map.astype(np.float64)), u[keep], v[keep], f_d, cx, cy)
        g_seed = Gaussians3D(mean_vectors=g_seed.mean_vectors * extra[None, :, None], singular_values=g_seed.singular_values * extra[None, :, None],
                             quaternions=g_seed.quaternions, colors=g_seed.colors, opacities=g_seed.opacities)
    else:
        g_seed = Gaussians3D(
            mean_vectors=g_seed.mean_vectors * sc_t[None, :, None],
            singular_values=g_seed.singular_values * sc_t[None, :, None],
            quaternions=g_seed.quaternions,
            colors=g_seed.colors,
            opacities=g_seed.opacities,
        )

    # Transform seeded splats from camera k into camera 0 (world) frame
    E_inv = torch.linalg.inv(E_k.double()).float().to(g_seed.mean_vectors.device)
    g_world = apply_transform(g_seed, E_inv[:3, :4])

    # Critical safety clamp: any seeded splat projecting inside camera 0's visible frame MUST sit strictly
    # BEHIND Z0 so it can NEVER poke through the original photo foreground!
    pw = g_world.mean_vectors[0]
    zw = pw[:, 2].clamp(min=1e-4)
    uw = (pw[:, 0] / zw * f_d + cx).round().long()
    vw = (pw[:, 1] / zw * f_d + cy).round().long()
    n_drop = 0
    in0 = (pw[:, 2] > 1e-4) & (uw >= 4) & (uw < W - 4) & (vw >= 4) & (vw < H - 4)
    if "36" in FL:
        Z0v = torch.from_numpy(np.where(np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5), Z0, 0.0).astype(np.float32)).cuda()
        Ck = E_inv[:3, 3].to(pw.device)[None]
        fac, okv = visible_consistent(g_world, Ck, Z0v, f_d, cx, cy, W, H, u[keep], v[keep])
        mv_ = Ck + (g_world.mean_vectors[0] - Ck) * fac[:, None]
        g_world = Gaussians3D(mean_vectors=mv_[None], singular_values=g_world.singular_values * fac[None, :, None],
                              quaternions=g_world.quaternions, colors=g_world.colors, opacities=g_world.opacities)
        n_drop = int((~okv).sum().item())
        seed.n_push = getattr(seed, "n_push", 0) + int(((fac - 1).abs() > 0.01).sum().item())
        g_world = L.lf.subset(g_world, torch.nonzero(okv)[:, 0])
        in0 = torch.zeros_like(in0)  # the F4/F11/F14 poke rules are replaced
    if in0.any():
        Z0_t = torch.from_numpy(np.where(np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5), Z0, 0.0).astype(np.float32)).cuda()
        z0_hit = Z0_t[vw[in0], uw[in0]]
        poke = (z0_hit > 1e-4) & (zw[in0] < POKE * z0_hit)
        if poke.any():
            # F4: L13 pushed these behind Z0 along their ray (generated copies of the object landed on the background);
            # they are the object's own pixels repainted by the generator -> drop them
            drop = torch.zeros(g_world.mean_vectors.shape[1], dtype=torch.bool, device=pw.device)
            drop[torch.nonzero(in0)[:, 0][poke]] = True
            pushed = torch.zeros_like(drop)
            if "32" in FL and _CTX.get("Zl2") is not None:
                # F32: not every poking seed is a repainted copy of the occluder.  Revealed content behind it (the
                # horse's body behind the head) is often lifted too near by SHARP-on-the-generated-view and F4 threw
                # nearly all of it away -> SHARP's translucent ghost showed instead (crumbly neck at -12).  A poking seed
                # whose colour differs from the 0-deg photo pixel it covers, at a pixel where SHARP's own layer 2 says
                # something IS hidden there, goes back onto that hidden surface (1.05..1.5 x the occluder depth).
                # Sky / open pixels have no hidden layer -> still dropped (no L13 sky ghosts).
                idx = torch.nonzero(in0)[:, 0][poke]
                vv_, uu_ = vw[idx], uw[idx]
                zl2 = _CTX["Zl2"][vv_, uu_]
                zo = _CTX["Z0"][vv_, uu_]
                # SHARP's layer 2 sits on layer 1 almost everywhere (measured: median ratio 1.000), so 'something is
                # hidden here' = a farther surface within 31 px on the 0-deg depth map (next to an occlusion edge)
                hid = _CTX["Zfar"][vv_, uu_] > 1.15 * zo
                # revealed, not a repaint of the occluder: its pixel in the generated view lies well inside the mask
                # (the occluder itself renders correctly there and is unmasked; colour tests fail for a tan head over a
                # tan body).  Sky / open pixels have no farther surface nearby -> still dropped (no L13 sky ghosts).
                mi = torch.from_numpy(ndimage.binary_erosion(mask, iterations=PUSH_IN)).cuda()
                dif = torch.zeros_like(zo)
                ok = hid & mi[v[keep][idx], u[keep][idx]]
                tz = PUSH_Z * zo
                fac = torch.ones(g_world.mean_vectors.shape[1], device=pw.device)
                fac[idx[ok]] = tz[ok] / zw[idx[ok]].clamp(min=1e-4)
                pushed[idx[ok]] = True
                drop &= ~pushed
                seed.n_push = getattr(seed, "n_push", 0) + int(ok.sum().item())
                if os.environ.get("L15_DBG"):
                    print(f"[F32] poke {int(poke.sum())} hid {int(hid.sum())} difok {int((dif > PUSH_COL).sum())} push {int(ok.sum())} zl2/zo med {float((zl2 / zo.clamp(min=1e-4)).median()):.3f} al2 med {float(_CTX['Al2'][vv_, uu_].median()):.2f}", flush=True)
            # F11: drop by neighbourhood in the generated view -- where most seeds around a pixel poke, the few that
            # did not are the same repainted object edge; keeping them left isolated dark specks (tree bark dots)
            uk, vk = u[keep], v[keep]
            pix = vk * W + uk
            cnt = torch.bincount(pix, minlength=H * W).float().view(1, 1, H, W)
            pk_ = torch.bincount(pix[drop], minlength=H * W).float().view(1, 1, H, W)
            frac = F.avg_pool2d(pk_, 9, 1, 4) / F.avg_pool2d(cnt, 9, 1, 4).clamp(min=1e-6)
            # F14: ...but only seeds near the occluder's depth; far background seeds next to the edge stay (dropping
            # them left a see-through strip beside every trunk)
            ratio = torch.full_like(zw, 1e9)
            ratio[in0] = torch.where(z0_hit > 1e-4, zw[in0] / z0_hit.clamp(min=1e-4), torch.full_like(z0_hit, 1e9))
            near = ratio < (NBR_Z if "14" in FL else 1e9)
            drop |= (frac.view(-1)[pix] > POKE_NBR) & near
            drop &= ~pushed
            if "31" in FL:
                # F31: the generator repaints surfaces that are VISIBLE at 0 deg (the horse's body beside the head);
                # lifted, the copy lands just behind the real surface (0-15 %) and the two blend into crumbly speckle
                # at in-between angles.  Away from any 0-deg depth edge such a seed cannot be an object side -> drop.
                okz = np.isfinite(Z0) & (Z0 > 1e-4) & (A0 > 0.5)
                lz = ndimage.gaussian_filter(np.log(np.where(okz, Z0, np.nanmax(np.where(okz, Z0, np.nan)))), 1.0)
                gy, gx = np.gradient(lz)
                interior = okz & (ndimage.distance_transform_edt(np.hypot(gx, gy) <= B.FLY_GRAD) > DUP_EDGE)
                int_t = torch.from_numpy(interior).cuda()
                dup = torch.zeros_like(drop)
                rin = ratio[in0]
                dup[in0] = (rin >= POKE) & (rin < DUP_Z) & int_t[vw[in0].clamp(0, H - 1), uw[in0].clamp(0, W - 1)]
                drop |= dup
                seed.n_dup = getattr(seed, "n_dup", 0) + int(dup.sum().item())
            if "15" in FL:
                # F15: never drop into a hole -- where the generated view's pixel has no other cover (SHARP alpha < 0.5
                # and no kept seed within 1 px), the dropped seed is restored; otherwise the scene is see-through there
                # and the backdrop shows as white / dark columns beside every trunk edge
                kc = torch.bincount(pix[~drop], minlength=H * W).float().view(1, 1, H, W)
                kc = F.max_pool2d(kc, 3, 1, 1).view(-1)
                A_t = torch.from_numpy(np.nan_to_num(Ak_ref).astype(np.float32)).cuda().view(-1)
                restore = drop & (kc[pix] == 0) & (A_t[pix] < 0.5)
                drop &= ~restore
            n_drop = int(drop.sum().item())
            if pushed.any():
                # along the GENERATING camera's ray: the seed must keep reproducing the generated view
                Ck = E_inv[:3, 3].to(pw.device)[None]
                mv_ = Ck + (g_world.mean_vectors[0] - Ck) * fac[:, None]
                g_world = Gaussians3D(mean_vectors=mv_[None],
                                      singular_values=g_world.singular_values * fac[None, :, None],
                                      quaternions=g_world.quaternions, colors=g_world.colors, opacities=g_world.opacities)
            g_world = L.lf.subset(g_world, torch.nonzero(~drop)[:, 0])
    # F16 support: every lifted layer-1 splat of this view (scaled + in world), for filling see-through pixels later
    sc_all = torch.from_numpy(scale_map).cuda()[v, u]
    g_full = Gaussians3D(
        mean_vectors=g_l1.mean_vectors * sc_all[None, :, None],
        singular_values=g_l1.singular_values * sc_all[None, :, None],
        quaternions=g_l1.quaternions,
        colors=g_l1.colors,
        opacities=g_l1.opacities,
    )
    g_full = apply_transform(g_full, E_inv[:3, :4])
    del g_cam, g_l1, g_seed
    return g_world, n_drop, g_full




_F76: dict = {}


def fuse(
    g_orig: Gaussians3D,
    seeds: list[Gaussians3D],
    K: torch.Tensor,
    I0_u8: np.ndarray,
    novel_targets: list[tuple[torch.Tensor, np.ndarray, np.ndarray]],
    steps: int = 160,
) -> tuple[Gaussians3D, dict]:
    """Differentiable gsplat multi-view joint optimization (~12-18s on RTX 5070 Ti).

    - Freezes 3D positions & scales of g_orig Layer-1 splats (zero foreground geometry distortion!).
    - Optimizes opacities & colors across all splats (SHARP's Layer-2 ghosts automatically fade to 0 where
      repaired novel views show clean background; original 0-deg anchor weight=6.0 locks photo fidelity!).
    - Gently refines seeded splat positions/scales to weld seams invisibly in 3D space.
    """
    if _CTX.pop("sam", None) is not None:  # F63 SAM is not needed in the fusion
        gc.collect(); torch.cuda.empty_cache()
    import gsplat

    t0 = time.time()
    H, W = I0_u8.shape[:2]
    n_orig = g_orig.mean_vectors.shape[1]
    n_orig_l1 = n_orig // 2

    g_all = g_orig
    for s in seeds:
        if s is not None:
            g_all = L.lf.concat(g_all, s)
    N = g_all.mean_vectors.shape[1]

    # Prepare targets in sRGB float32 (1, 3, H, W)
    def _to_srgb_t(u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(u8)).cuda().float().permute(2, 0, 1)[None] / 255.0

    tgt0 = _to_srgb_t(I0_u8)
    E0 = torch.eye(4, device="cuda", dtype=torch.float32)
    n_views = []
    for Ek, im_u8, wm in novel_targets:
        wmap = torch.from_numpy(np.ascontiguousarray(wm, dtype=np.float32)).cuda()[None, None]
        n_views.append((Ek.float().cuda(), _to_srgb_t(im_u8), wmap))

    # Parameterize:
    # - Original Layer-1 [0 : n_orig_l1]: 100% FROZEN (means, scales, quats, opacities, colors) ->
    #   ZERO rainbow blotches on sky/faces, ZERO degradation of crisp foregrounds!
    # - Original Layer-2 [n_orig_l1 : n_orig]: ONLY opacity learnable -> prunes SHARP's behind-object ghosts to 0!
    # - Seeded splats [n_orig : N]: opacity + gentle anchored color + gentle position/scale refinement!
    means_base = g_all.mean_vectors[0].detach().clone()
    scales_base = g_all.singular_values[0].detach().clone().clamp(min=1e-6)
    quats_base = g_all.quaternions[0].detach().clone()
    op_base = g_all.opacities[0].detach().clamp(1e-4, 1.0 - 1e-4)
    col_base = g_all.colors[0].detach().clamp(1e-4, 1.0 - 1e-4)

    n_l2 = n_orig - n_orig_l1
    op_l2_logit = torch.logit(op_base[n_orig_l1:n_orig]).clone().requires_grad_(True)
    # F13: layer-1 opacity learnable too -- frozen layer-1 splats inside the error mask (edge curtains, bark dots,
    # pale stripes beside trunks) stayed in front of the generated content; outside the mask the target equals the
    # SHARP render and the 0-deg anchor holds them, so only splats that contradict the generated views fade.
    op_l1_logit = torch.logit(op_base[:n_orig_l1]).clone().requires_grad_("13" in FL)
    op_l1_max = op_l1_logit.detach().clone()
    op_l2_max = op_l2_logit.detach().clone()
    # F21: SHARP's own splat colours learnable (the 0-deg anchor pins the visible ones; hidden ones that show at the
    # generated views -- dark blobs beside posts -- take the generated colour instead of staying wrong)
    col_orig_init = col_base[:n_orig].clone()
    col_orig_logit = torch.logit(col_orig_init).clone().requires_grad_("21" in FL or "49" in FL)

    has_seeds = N > n_orig
    if has_seeds:
        scene_scale = float(torch.median(means_base[:n_orig_l1, 2].clamp(min=0.1)).item())
        op_seed_logit = torch.logit(op_base[n_orig:]).clone().requires_grad_(True)
        op_seed_max = op_seed_logit.detach().clone()
        op_base_logit_seed0 = op_seed_max
        col_seed_init = col_base[n_orig:].clone()
        col_seed_logit = torch.logit(col_seed_init).clone().requires_grad_(True)
        d_means_seed = torch.zeros((N - n_orig, 3), device="cuda", requires_grad=True)
        d_logsc_seed = torch.zeros((N - n_orig, 3), device="cuda", requires_grad=True)
        params = [
            {"params": [op_l2_logit], "lr": 0.12},
            {"params": [op_l1_logit], "lr": 0.06},
            {"params": [col_orig_logit], "lr": 0.02},
            {"params": [op_seed_logit], "lr": 0.08},
            {"params": [col_seed_logit], "lr": 0.008},
            # F48: seed positions frozen -- with lr tied to the scene's MEDIAN depth (sky/field, tens of metres) the
            # seeds behind a 1.5 m head drifted metres over 400 steps into a fog cloud that only looks right at the
            # supervised angles (0, +-16) -> crumbs in between
            {"params": [d_means_seed], "lr": 0.0 if ("48" in FL or "75" in FL) else 0.0006 * scene_scale},
            # F75: seed shape frozen too (scaled-up/-down seeds became crumbs that only fit the supervised angles)
            {"params": [d_logsc_seed], "lr": 0.0 if "75" in FL else 0.012},
        ]
    else:
        op_seed_logit = col_seed_logit = col_seed_init = d_means_seed = d_logsc_seed = None
        params = [{"params": [op_l2_logit], "lr": 0.12}, {"params": [op_l1_logit], "lr": 0.06}]

    opt = torch.optim.Adam(params)
    K3 = K[:3, :3].float().cuda()

    def _render_srgb(means, scales, quats, op, col, E):
        out, alph, _ = gsplat.rendering.rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=op,
            colors=col,
            viewmats=E[None],
            Ks=K3[None],
            width=W,
            height=H,
            render_mode="RGB",
            rasterize_mode="classic",
            packed=False,
        )
        # out is (1, H, W, 3) linearRGB -> (1, 3, H, W) sRGB
        _render_srgb.alpha = alph
        return _linear_to_srgb_diff(out.permute(0, 3, 1, 2))

    psnr0_init = None
    psnr0_final = None
    cov_views = [[E.float().cuda(), None] for E in COV_EXTRA] if "30" in FL else []
    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        op_l2 = torch.sigmoid(op_l2_logit)
        op_l1 = torch.sigmoid(op_l1_logit)
        if has_seeds:
            op_seed = torch.sigmoid(op_seed_logit)
            col_seed = torch.sigmoid(col_seed_logit)
            op = torch.cat([op_l1, op_l2, op_seed], dim=0)
            col = torch.cat([torch.sigmoid(col_orig_logit), col_seed], dim=0)
            means = torch.cat([means_base[:n_orig], means_base[n_orig:] + d_means_seed], dim=0)
            scales = torch.cat([scales_base[:n_orig], scales_base[n_orig:] * torch.exp(d_logsc_seed.clamp(-0.5, 0.5))], dim=0)
        else:
            op = torch.cat([op_l1, op_l2], dim=0)
            col = col_base
            means, scales = means_base, scales_base

        # 0-deg anchor loss (strong weight = 6.0 locks original sharpness & prevents seeded splats from poking through!)
        p0 = _render_srgb(means, scales, quats_base, op, col, E0)
        l1_0 = (p0 - tgt0).abs().mean()
        loss = 6.0 * (0.85 * l1_0 + 0.15 * _ssim_loss(p0, tgt0))
        if "17" in FL:  # F17: the scene must stay opaque (fading edge splats made see-through strips)
            loss = loss + COV_W * torch.relu(0.97 - _render_srgb.alpha).mean()

        if st == 0:
            mse0 = float(((p0.detach() - tgt0) ** 2).mean().item())
            psnr0_init = round(10.0 * math.log10(1.0 / max(mse0, 1e-8)), 2)

        # Novel-view repaired targets (all views supervised every step!)
        for vi, (Ek, tgt_k, wmap) in enumerate(n_views):
            if vi >= N_GEN_VIEWS and has_seeds and "50" not in FL:
                # F7 consistency views act on the seeds only: SHARP's own layer-2 splats (swirls the view's error mask
                # missed) must not be kept alive by a target rendered from SHARP itself
                op_v = torch.cat([op_l1.detach(), op_l2.detach(), op_seed], dim=0)
            else:
                op_v = op
            pk = _render_srgb(means, scales, quats_base, op_v, col, Ek)
            if "17" in FL and vi < N_GEN_VIEWS:
                loss = loss + COV_W * torch.relu(0.97 - _render_srgb.alpha).mean()
            l1_k = ((pk - tgt_k).abs() * wmap).mean()
            loss = loss + 2.0 * (0.85 * l1_k + 0.15 * _ssim_loss(pk, tgt_k))

        for cv in cov_views:
            # F30: in-between angles keep the coverage they had before fusion (opacity learning opened see-through,
            # semi-transparent bodies at -12 where no target looks)
            _render_srgb(means, scales, quats_base, op, col, cv[0])
            if cv[1] is None:
                cv[1] = (_render_srgb.alpha.detach() > 0.95).float()
            loss = loss + COV_W * (torch.relu(0.97 - _render_srgb.alpha) * cv[1]).mean()

        # Strong color anchor on seeded splats prevents ANY rainbow divergence; gentle sparsity prunes unused L2 ghosts
        loss = loss + 0.004 * op_l2.mean()
        if has_seeds:
            loss = loss + 0.40 * ((col_seed - col_seed_init) ** 2).mean() + 0.05 * (d_logsc_seed ** 2).mean()

        loss.backward()
        opt.step()
        if "75" in FL and has_seeds:
            # F75 'fade only': no splat may become MORE opaque than it was before fusion (SHARP's own or a seed).
            # Fusion may still fade SHARP's wrong splats (edge curtains, mane nets) and contradicting seeds, but it
            # can no longer raise half-hidden splats into specks that only fit the 0/3/6/8/16-deg targets.
            with torch.no_grad():
                op_l1_logit.clamp_(max=op_l1_max)
                op_l2_logit.clamp_(max=op_l2_max)
                op_seed_logit.clamp_(max=op_seed_max)
        if "42" in FL:
            # F42: SHARP's own splats may fade (ghosts behind objects) but never become MORE opaque than SHARP made
            # them -- raising its translucent edge ghosts to imitate the generated view made crumbs in between
            with torch.no_grad():
                op_l1_logit.clamp_(max=op_l1_max)
                op_l2_logit.clamp_(max=op_l2_max)

    with torch.no_grad():
        op_l2 = torch.sigmoid(op_l2_logit)
        op_l1 = torch.sigmoid(op_l1_logit)
        if has_seeds:
            op_fin = torch.cat([op_l1, op_l2, torch.sigmoid(op_seed_logit)], dim=0)
            col_fin = torch.cat([torch.sigmoid(col_orig_logit), torch.sigmoid(col_seed_logit)], dim=0)
            means_fin = torch.cat([means_base[:n_orig], means_base[n_orig:] + d_means_seed], dim=0)
            scales_fin = torch.cat([scales_base[:n_orig], scales_base[n_orig:] * torch.exp(d_logsc_seed.clamp(-0.5, 0.5))], dim=0)
        else:
            op_fin = torch.cat([op_l1, op_l2], dim=0)
            col_fin = col_base
            means_fin, scales_fin = means_base, scales_base
        p0 = _render_srgb(means_fin, scales_fin, quats_base, op_fin, col_fin, E0)
        mse0 = float(((p0 - tgt0) ** 2).mean().item())
        psnr0_final = round(10.0 * math.log10(1.0 / max(mse0, 1e-8)), 2)

        # Prune completely transparent splats (op < 0.01) for clean compact PLY
        keep = op_fin >= 0.01
        if "76" in FL and has_seeds:
            # F76: seeds the fusion faded to half-transparent are dropped -- half-faded seeds are the specks/haze seen
            # between the supervised angles (fully kept or fully faded seeds are not)
            op_s0 = torch.sigmoid(op_base_logit_seed0)
            half = (op_fin[n_orig:] < 0.35) & (op_fin[n_orig:] < 0.6 * op_s0)
            keep[n_orig:] &= ~half
            _F76["dropped"] = int(half.sum().item())
        _CTX["keep"] = keep.detach().cpu()
        _CTX["op_fin"] = op_fin.detach().cpu()
        g_out = Gaussians3D(
            mean_vectors=means_fin[keep][None],
            singular_values=scales_fin[keep][None],
            quaternions=quats_base[keep][None],
            colors=col_fin[keep][None],
            opacities=op_fin[keep][None],
        )
    dt = round(time.time() - t0, 2)
    return g_out, {
        "steps": steps,
        "fuse_s": dt,
        "psnr0_init": psnr0_init,
        "psnr0_final": psnr0_final,
        "splats_before": int(N),
        "splats_after": int(keep.sum().item()),
        "pruned_ghosts": int((~keep).sum().item()),
        "f76_dropped": _F76.get("dropped"),
    }




def _normconv(val, w, sigmas=((6.0, 1.0), (24.0, 0.4), (80.0, 0.15))):
    num = np.zeros_like(val)
    den = np.zeros(w.shape, np.float64)
    for sg, ws in sigmas:
        den += ws * ndimage.gaussian_filter(w, sg)
        for c in range(val.shape[-1]):
            num[..., c] += ws * ndimage.gaussian_filter(val[..., c] * w, sg)
    return num / np.maximum(den, 1e-6)[..., None], den


def harmonize(rep: np.ndarray, raw: np.ndarray, mask: np.ndarray, band: int = 6, tol: float = 28.0) -> np.ndarray:
    """F9 seam colour: the low-frequency colour offset between the kept pixels just outside the mask and the generated
    pixels just inside it is measured along the seam and spread over the generated region (multi-scale normalised
    convolution), so a generated sky / wall continues the photo's shade instead of showing a lighter / darker patch.
    Offsets larger than `tol` (8-bit) are object edges (a horse next to sky), not shade drift -> not used."""
    if not mask.any():
        return rep
    di = ndimage.distance_transform_edt(mask)
    do = ndimage.distance_transform_edt(~mask)
    inner = (mask & (di <= band)).astype(np.float64)
    outer = ((~mask) & (do <= band)).astype(np.float64)
    a, wa = _normconv(raw.astype(np.float64), outer, sigmas=((band, 1.0),))
    b, wb = _normconv(rep.astype(np.float64), inner, sigmas=((band, 1.0),))
    seam = (di <= 2) & mask & (wa > 1e-3) & (wb > 1e-3)
    d = a - b
    ok = seam & (np.abs(d).max(-1) < tol)
    if ok.sum() < 50:
        return rep
    dp, _ = _normconv(np.where(ok[..., None], d, 0.0), ok.astype(np.float64))
    out = rep.astype(np.float64) + np.where(mask[..., None], dp, 0.0)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# F51: progressive outward generation.  Fusion had targets only at 0 and +-16, so everything in between was
# unsupervised: the +-16 seeds only had to look right from +-16 and fell apart at +-8..12 ("only the photo and the
# max angle look good").  Now +-PROG_YAW is generated first (small revealed strips next to the photo), lifted, and
# the +-16 view is rendered from base + those seeds; only what is still uncovered there is generated.  Every revealed
# strip is thin and attached to content that already exists, and fusion gets targets at 0, +-8 and +-16.
PROG_YAW = float(os.environ.get("L15_PROG", "8"))


# F56: the white seam line at +8..12 and the dark wall at +16 are pasted, not generated: the hole mask takes
# alpha < 0.9, so the coverage edge (SHARP's frame-edge fringe, the edge of the other side's seeds: a white or dark
# rim with alpha 0.9..1) stays raw render, is copied into the generated view and lifted into 3D as a line.
# The coverage edge is never trusted: the mask grows by EDGE56 px around every not-fully-covered pixel.
EDGE56 = 8
_F56 = {}


def gen_views56(gen, views):
    if "56" in FL:
        for k, v in views.items():
            grow = ndimage.binary_dilation(v["A"] < 0.98, iterations=EDGE56)
            _F56[k] = int((grow & ~v["mask"]).sum())
            v["mask"] = v["mask"] | grow
    return B.GENS[gen](views)


def make_view(c, g, E, base_mask=None, g_sd=None):
    with torch.no_grad():
        col, al, dep = L.lf.render_full(g, c["K0"], E, c["W"], c["H"])
        a_s = L.lf.render_full(g_sd, c["K0"], E, c["W"], c["H"])[1].cpu().numpy() if g_sd is not None else None
    un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
    col = torch.where((al > 0.3)[None], un, col)
    im = (col.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    A, Z = al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)
    if base_mask is None:
        mk, _ = M.compute_error_mask_fb(c["Z0"], c["A0"], Z, A, E, c["f_d"], c["cx"], c["cy"])
        mk = ndimage.binary_closing(mk, iterations=4) | mk
        mk = (ndimage.gaussian_filter(mk.astype(np.float32), 3.0, mode="nearest") > 0.4) | ndimage.binary_erosion(mk, iterations=3, border_value=1)
        mk |= A < 0.9
    else:
        mk = base_mask & (a_s < 0.5)
        mk = ndimage.binary_opening(mk, iterations=2)
        mk = ndimage.binary_dilation(mk, iterations=4) | (A < 0.9)
    return dict(E=E, raw=im, A=A, Z=Z, mask=mk)


def run(arg: str, gen: str, tag: str = "l15") -> dict:
    t0 = time.time()
    if "26" in FL:
        _shadow_s1(L.intake(arg) or arg)
    c = B.prep(arg)
    if "64" in FL:
        c["g0"], n64 = swap_front(c["g0"])
        _F64["base_swapped"] = n64
        # the views' reference depth was the alpha-blend of both layers (front horse + field behind it -> a depth in
        # between); the seeds are aligned to it.  Use the front layer's own depth where it covers the pixel.
        with torch.no_grad():
            g_ = c["g0"].to("cuda")
            n1_ = g_.mean_vectors.shape[1] // 2
            g1_ = L.lf.subset(g_, torch.arange(n1_, device="cuda"))
            for k_, v_ in c["views"].items():
                _, a1_, z1_ = L.lf.render_full(g1_, c["K0"], v_["E"], c["W"], c["H"])
                a1_, z1_ = a1_.cpu().numpy(), z1_.cpu().numpy()
                okf = (a1_ > 0.5) & np.isfinite(z1_) & (z1_ > 1e-4)
                _F64[f"zref_front_{k_}"] = round(float(np.median(np.abs(np.log(np.where(okf, z1_, 1) / np.where(okf, np.maximum(v_["Z"], 1e-4), 1)))[okf])), 3)
                v_["Z"] = np.where(okf, z1_, v_["Z"]).astype(np.float32)
            del g_, g1_
            torch.cuda.empty_cache()
    slug = c["slug"]
    od = OUT_ROOT / slug / (gen + os.environ.get("L15_TAG", "l15")[3:])
    od.mkdir(parents=True, exist_ok=True)
    t_prep = time.time() - t0
    global N_GEN_VIEWS
    if "33" in FL and not MID_SEQ:
        add_mid_views(c)
    N_GEN_VIEWS = len(c["views"]) + (2 if "33" in FL and MID_SEQ else 0)
    full_views = None
    if "51" in FL:
        full_views = c["views"]
        g0c = c["g0"].to("cuda")
        c["views"] = {s_ + "8": make_view(c, g0c, C12.cam_2d(c["P"], y_, 0.0, 0.0)) for s_, y_ in (("L", -PROG_YAW), ("R", PROG_YAW))}
        del g0c
        N_GEN_VIEWS = 4
    elif "54" in FL and len(c["views"]) == 2:
        # F54: one author for each revealed surface.  The two outer views were generated independently, so the body
        # revealed behind a head was invented twice (two copies, different depth/texture) and in between the angles
        # the two copies interleave -> crumbs.  Generate the view with the larger hole first; the other view is then
        # rendered from SHARP + those seeds and only what is still missing is generated (re-uses the F51 path).
        order = sorted(c["views"], key=lambda k_: -int(c["views"][k_]["mask"].sum()))
        full_views = {order[1]: c["views"][order[1]]}
        c["views"] = {order[0]: c["views"][order[0]]}
        N_GEN_VIEWS = 1
    src = B.OUT_ROOT / slug / gen
    if gen == "fillp":
        _FILLP.update(fillp_prompts(c, slug))
        print("[fillp]", json.dumps(_FILLP), flush=True)
    reps, t_gen = {}, 0.0
    same = "56" not in FL and all((src / f"rep_{k}.jpg").exists() for k in c["views"]) and all(
        (np.asarray(Image.open(src / f"mask_{k}.png")) > 127).sum() == int(v["mask"].sum()) for k, v in c["views"].items())
    gc.collect()
    torch.cuda.empty_cache()
    L._trim()
    if same:
        reps = {k: np.asarray(Image.open(src / f"rep_{k}.jpg").convert("RGB")) for k in c["views"]}
        print(f"[{slug}] reused {gen} views from l14", flush=True)
    elif _reuse_ok(slug, c["views"]):
        reps = _reuse(slug, c["views"])
    else:
        t1 = time.time()
        reps = gen_hybrid(c, od) if gen == "hyb" else gen_views56(gen, c["views"])
        t_gen = time.time() - t1
        gc.collect()
        torch.cuda.empty_cache()
        L._trim()
    if "9" in FL:
        reps = {k: harmonize(r, c["views"][k]["raw"], c["views"][k]["mask"]) for k, r in reps.items()}  # F9
    for k, r in reps.items():
        Image.fromarray(r).save(od / f"rep_{k}.jpg", quality=94)
        Image.fromarray(r).save(od / f"rep_{k}.png")  # lossless copy for L15_REUSE
    t2 = time.time()
    sharp = L.core.load_model()
    sh_dir = L.Z1 / slug / ("l15_sh22" if "22" in FL else "l15_sh")
    if not (sh_dir / "y_p16.jpg").exists():  # F8 baseline on the same arc
        img, cx, cy = B.crop_work(c["info"])
        g_raw = L.core.predict(sharp, img, c["f"], cx=cx, cy=cy)
        C12.render_views(g_raw, c["info"], c["P"], c["f"], B.EVAL_VIEWS, sh_dir)
        del g_raw
    g0 = c["g0"].to("cuda")
    n_occ = 0
    if "44" in FL:
        g0, n_occ = restore_behind_occluders(c, g0)
        c["g0"] = g0
        print(f"[F44] layer-2 splats restored behind thin occluders: {n_occ}", flush=True)
    if "32" in FL:
        with torch.no_grad():
            nl1 = g0.mean_vectors.shape[1] // 2
            g_l2 = L.lf.subset(g0, torch.arange(nl1, g0.mean_vectors.shape[1], device=g0.mean_vectors.device))
            _, al2, zl2 = L.lf.render_full(g_l2, c["K0"], torch.eye(4, device="cuda"), c["W"], c["H"])
        T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).cuda()  # noqa: E731
        z0f = np.where(np.isfinite(c["Z0"]) & (c["A0"] > 0.5), c["Z0"], 0.0)
        _CTX.update(Zl2=torch.nan_to_num(zl2.float(), nan=0.0), Al2=al2.float(), Zfar=T_(ndimage.maximum_filter(z0f, 61)),
                    Z0=T_(np.where(np.isfinite(c["Z0"]), c["Z0"], 0.0)), I0=T_(B._lin(c["img_s"].astype(np.float64))))
    n_ghost = 0
    if "27" in FL:
        g0, n_ghost = drop_hidden_ghosts(g0, c)
    g0_cov_views = {}
    seeds, n_drop, fulls, n_fill = [], 0, {}, 0
    for k, v in c["views"].items():
        r = seed(sharp, reps[k], v["mask"], v["Z"], v["A"], c["Z0"], c["A0"], v["E"], c["f_d"], c["cx"], c["cy"])
        if r is not None:
            seeds.append(r[0])
            n_drop += r[1]
            fulls[k] = r[2]
    if full_views is not None and seeds:
        g_cov = g0
        for sd in seeds:
            g_cov = L.lf.concat(g_cov, sd)
        g_sd = seeds[0]
        for sd in seeds[1:]:
            g_sd = L.lf.concat(g_sd, sd)
        outer = {k: make_view(c, g_cov, v["E"], base_mask=v["mask"], g_sd=g_sd) for k, v in full_views.items()}
        if "64" in FL:
            n1_ = g0.mean_vectors.shape[1] // 2
            g_fr = L.lf.concat(L.lf.subset(g0, torch.arange(n1_, device=g0.mean_vectors.device)), g_sd)
            for k, v in outer.items():
                with torch.no_grad():
                    _, a1_, z1_ = L.lf.render_full(g_fr, c["K0"], v["E"], c["W"], c["H"])
                a1_, z1_ = a1_.cpu().numpy(), z1_.cpu().numpy()
                okf = (a1_ > 0.5) & np.isfinite(z1_) & (z1_ > 1e-4)
                v["Z"] = np.where(okf, z1_, v["Z"]).astype(np.float32)
            del g_fr
        del g_cov, g_sd
        outer = {k: v for k, v in outer.items() if v["mask"].sum() > 400}
        if outer:
            del sharp
            gc.collect(); torch.cuda.empty_cache(); L._trim()
            t1 = time.time()
            reps_o = _reuse(slug, outer) if _reuse_ok(slug, outer) else gen_views56(gen, outer)
            t_gen += time.time() - t1
            gc.collect(); torch.cuda.empty_cache(); L._trim()
            if "9" in FL:
                reps_o = {k: harmonize(r, outer[k]["raw"], outer[k]["mask"]) for k, r in reps_o.items()}
            sharp = L.core.load_model()
            for k, v in outer.items():
                Image.fromarray(reps_o[k]).save(od / f"rep_{k}.jpg", quality=94)
                Image.fromarray(reps_o[k]).save(od / f"rep_{k}.png")  # lossless copy for L15_REUSE
                Image.fromarray((v["mask"] * 255).astype(np.uint8)).save(od / f"mask_{k}.png")
                r = seed(sharp, reps_o[k], v["mask"], v["Z"], v["A"], c["Z0"], c["A0"], v["E"], c["f_d"], c["cx"], c["cy"])
                if r is not None:
                    seeds.append(r[0]); n_drop += r[1]; fulls[k] = r[2]
                c["views"][k] = v
                reps[k] = reps_o[k]
        N_GEN_VIEWS = len(c["views"])
    n_l2own = 0
    if "49" in FL and seeds:
        # F49: one geometry for revealed surfaces.  Each generated view lifted its own sheet for the body behind the
        # head; the two sheets and SHARP's layer-2 guess cross each other, so in between the angles three versions
        # interleave -> crumbs.  Where SHARP's layer 2 already covers a generated pixel, that seed is dropped and the
        # layer-2 splats there take the generated colour (fusion: SHARP colours learnable) -> one surface for all angles.
        nl1_ = g0.mean_vectors.shape[1] // 2
        g_l2 = L.lf.subset(g0, torch.arange(nl1_, g0.mean_vectors.shape[1], device=g0.mean_vectors.device))
        kept = []
        for (k, v), sd in zip([(k, v) for k, v in c["views"].items() if k in fulls], seeds):
            with torch.no_grad():
                _, a2, z2 = L.lf.render_full(g_l2, c["K0"], v["E"], c["W"], c["H"])
                pk = apply_transform(sd, v["E"][:3, :4].float().to(sd.mean_vectors.device)).mean_vectors[0]
                zk = pk[:, 2].clamp(min=1e-4)
                uk = (pk[:, 0] / zk * c["f_d"] + c["cx"]).round().long().clamp(0, c["W"] - 1)
                vk = (pk[:, 1] / zk * c["f_d"] + c["cy"]).round().long().clamp(0, c["H"] - 1)
                own = (a2[vk, uk] > L2OWN_A) & ~(zk < L2OWN_FRONT * z2[vk, uk])
            n_l2own += int(own.sum().item())
            keep = torch.nonzero(~own)[:, 0]
            kept.append(L.lf.subset(sd, keep) if keep.numel() else None)
        seeds = [x for x in kept if x is not None]
    if "33" in FL and MID_SEQ and seeds:
        # F33 (sequential): +-8 views are generated AFTER +-16 and only where the +-16 seeds left the view uncovered;
        # the rest of the +-8 image is the render of base + +-16 seeds, so both generations agree (the parallel version
        # painted two different contents into the same region -> speckle)
        g_cov = g0
        for sd in seeds:
            g_cov = L.lf.concat(g_cov, sd)
        g_sd = seeds[0]
        for sd in seeds[1:]:
            g_sd = L.lf.concat(g_sd, sd)
        mids = {}
        for side, yaw in (("L8", -MID_YAW), ("R8", MID_YAW)):
            E = C12.cam_2d(c["P"], yaw, 0.0, 0.0)
            with torch.no_grad():
                _, a_b, z_b = L.lf.render_full(g0, c["K0"], E, c["W"], c["H"])
                col, al, dep = L.lf.render_full(g_cov, c["K0"], E, c["W"], c["H"])
                _, a_s, _ = L.lf.render_full(g_sd, c["K0"], E, c["W"], c["H"])
            un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
            col = torch.where((al > 0.3)[None], un, col)
            im = (col.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            A, Z = al.cpu().numpy().astype(np.float32), dep.cpu().numpy().astype(np.float32)
            mb, _ = M.compute_error_mask_fb(c["Z0"], c["A0"], z_b.cpu().numpy().astype(np.float32),
                                           a_b.cpu().numpy().astype(np.float32), E, c["f_d"], c["cx"], c["cy"])
            unc = mb & (a_s.cpu().numpy() < 0.5)
            unc = ndimage.binary_opening(unc, iterations=2)
            unc = ndimage.binary_dilation(unc, iterations=4) | (A < 0.9)
            if unc.sum() > 400:
                mids[side] = dict(E=E, raw=im, A=A, Z=Z, mask=unc)
        del g_cov, g_sd
        if mids:
            del sharp
            gc.collect(); torch.cuda.empty_cache(); L._trim()
            t1 = time.time()
            reps_m = B.GENS[gen](mids)
            t_gen += time.time() - t1
            gc.collect(); torch.cuda.empty_cache(); L._trim()
            if "9" in FL:
                reps_m = {k: harmonize(r, mids[k]["raw"], mids[k]["mask"]) for k, r in reps_m.items()}
            sharp = L.core.load_model()
            for k, v in mids.items():
                Image.fromarray(reps_m[k]).save(od / f"rep_{k}.jpg", quality=94)
                Image.fromarray((v["mask"] * 255).astype(np.uint8)).save(od / f"mask_{k}.png")
                r = seed(sharp, reps_m[k], v["mask"], v["Z"], v["A"], c["Z0"], c["A0"], v["E"], c["f_d"], c["cx"], c["cy"])
                if r is not None:
                    seeds.append(r[0]); n_drop += r[1]; fulls[k] = r[2]
                c["views"][k] = v
                reps[k] = reps_m[k]
        N_GEN_VIEWS = len(c["views"])
    del sharp
    mv_st = {}
    if "35" in FL:
        g0, mv_st = mv_vote(g0, c["f_d"], c["cx"], c["cy"], c["W"], c["H"])
    if "28" in FL and seeds:
        g0, n_ghost = drop_hidden_ghosts(g0, c, seeds)
    if "16" in FL and seeds:
        # F16: no see-through pixels at the generated views -- render the coverage of SHARP + kept seeds there; where
        # alpha < 0.6 add the view's own lifted splats for those pixels (whatever depth SHARP gave them)
        g_cov = g0
        for sd in seeds:
            g_cov = L.lf.concat(g_cov, sd)
        for k, v in c["views"].items():
            if k not in fulls:
                continue
            with torch.no_grad():
                _, al, _ = L.lf.render_full(g_cov, c["K0"], v["E"], c["W"], c["H"])
                Image.fromarray((al.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(od / f"alpha_pre_{k}.png")
                hole = (al < 0.6)
                gf = fulls[k]
                pk = apply_transform(gf, v["E"][:3, :4].float().to(gf.mean_vectors.device)).mean_vectors[0]
                zk = pk[:, 2].clamp(min=1e-4)
                uk = (pk[:, 0] / zk * c["f_d"] + c["cx"]).round().long().clamp(0, c["W"] - 1)
                vk = (pk[:, 1] / zk * c["f_d"] + c["cy"]).round().long().clamp(0, c["H"] - 1)
                sel = hole[vk, uk] & (pk[:, 2] > 1e-3)
            if sel.any():
                add = L.lf.subset(gf, torch.nonzero(sel)[:, 0])
                seeds.append(add)
                n_fill += int(sel.sum().item())
        del g_cov
    fulls.clear()
    targets = [(v["E"], reps[k], np.where(v["mask"], 2.5, 1.0)) for k, v in c["views"].items()]
    if "20" in FL:
        pz = g0.mean_vectors[0]
        zz = pz[:, 2].clamp(min=1e-4)
        uu = pz[:, 0] / zz * c["f_d"] + c["cx"]
        vv = pz[:, 1] / zz * c["f_d"] + c["cy"]
        bu, bv = 0.06 * c["W"], 0.06 * c["H"]
        edge = (uu < bu) | (uu > c["W"] - 1 - bu) | (vv < bv) | (vv > c["H"] - 1 - bv)
        bind_col = edge.float()[None, :, None].expand(1, -1, 3).contiguous()
    for yaw in CONS_YAWS:  # F7
        E = C12.cam_2d(c["P"], yaw, 0.0, 0.0)
        im, A, Z = M._render_srgb_u8(g0, c["K0"], E, c["W"], c["H"])
        mk, _ = M.compute_error_mask_fb(c["Z0"], c["A0"], Z, A, E, c["f_d"], c["cx"], c["cy"])
        if "19" in FL:
            # F19: un-premultiplied target, and every not-fully-covered pixel excluded (partly transparent edges of
            # the F12-cleaned frame rendered dark and taught the seeds black blobs)
            with torch.no_grad():
                col, al, _ = L.lf.render_full(g0, c["K0"], E, c["W"], c["H"])
                un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
            im = (un.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            mk = ndimage.binary_dilation(mk | (A < 0.98), iterations=10)
            if "20" in FL:
                # F20: SHARP's frame-edge curtain reaches beyond F12's 2 % band; whatever the target shows from the
                # outer 6 % of the 0-deg frame is not trusted (else the seeds learn its white streaks)
                with torch.no_grad():
                    gi = Gaussians3D(mean_vectors=g0.mean_vectors, singular_values=g0.singular_values,
                                     quaternions=g0.quaternions, colors=bind_col.expand_as(g0.colors), opacities=g0.opacities)
                    ci, _, _ = L.lf.render_full(gi, c["K0"], E, c["W"], c["H"])
                mk |= ndimage.binary_dilation(ci[0].cpu().numpy() > 0.05, iterations=4)
        else:
            mk = ndimage.binary_dilation(mk | (A < 0.9), iterations=6)
        targets.append((E, im, np.where(mk, 0.0, CONS_W)))
    COV_EXTRA[:] = [C12.cam_2d(c["P"], y, 0.0, 0.0) for y in (-12.0, -8.0, 8.0, 12.0)] if "30" in FL else []
    g, fst = fuse(g0, seeds, c["K0"], c["img_s"], targets, steps=int(os.environ.get("L15_STEPS", "400")))
    if os.environ.get("L15_DUMP"):
        # diagnosis: the model before fusion and every splat's origin (0 SHARP layer 1, 1 SHARP layer 2, 2.. seeds of
        # each generated view in order), before and after fusion
        n0 = g0.mean_vectors.shape[1]
        lab = [torch.zeros(n0 // 2, dtype=torch.int8), torch.ones(n0 - n0 // 2, dtype=torch.int8)]
        g_pre = g0
        for si, sd in enumerate(seeds):
            if sd is not None:
                lab.append(torch.full((sd.mean_vectors.shape[1],), 2 + si, dtype=torch.int8))
                g_pre = L.lf.concat(g_pre, sd)
        lab = torch.cat(lab)
        save_ply(g_pre, c["f"], c["hw"], od / "scene_prefuse.ply")
        np.savez_compressed(od / "labels.npz", pre=lab.numpy(), post=lab[_CTX["keep"]].numpy(),
                            op_pre=g_pre.opacities[0].detach().cpu().numpy(), op_post=_CTX["op_fin"].numpy(),
                            views=np.array(list(c["views"].keys())))
    C12.render_views(g, c["info"], c["P"], c["f"], B.EVAL_VIEWS, L.Z1 / slug / f"{tag}_{gen}")
    with torch.no_grad():  # what the fused scene shows at the generated views (no backdrop) -> fused_*, alpha_*
        for k, v in c["views"].items():
            col, al, _ = L.lf.render_full(g, c["K0"], v["E"], c["W"], c["H"])
            Image.fromarray((col.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(od / f"fused_{k}.jpg", quality=90)
            Image.fromarray((al.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(od / f"alpha_{k}.png")
    save_ply(g, c["f"], c["hw"], od / "scene.ply")
    st = {"slug": slug, "gen": gen, "prep_s": round(t_prep, 1), "gen_s": round(t_gen, 1), "lift_fuse_s": round(time.time() - t2, 1),
          "total_s": round(time.time() - t0, 1), "flying_removed": c["n_fly"], "seed_dropped_front": n_drop, "hole_fill": n_fill, "snapped": getattr(seed, "n_snap", 0), "ghost_dropped": n_ghost, "dup_dropped": getattr(seed, "n_dup", 0), "pushed": getattr(seed, "n_push", 0), "rigid": [list(x) for x in _rigid_log], "mv": mv_st, "fillp": dict(_FILLP), "occ_restored": n_occ, "l2_owns": n_l2own, "f52": dict(_F52), "f55": dict(_F55), "f56": dict(_F56), "f59_hidden": getattr(seed, "n_hid", 0), "f63": dict(_F63), "f64": dict(_F64), "surf_fit": getattr(seed, "n_surf", 0), "tta": _TTA["stats"], "f40_res_pct": getattr(seed, "f40_res", []), "fuse": fst}
    (od / "stats.json").write_text(json.dumps(st, indent=2))
    print("DONE", json.dumps(st), flush=True)
    return st


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[a.index("--gen") + 1], tag=os.environ.get("L15_TAG", "l15"))
