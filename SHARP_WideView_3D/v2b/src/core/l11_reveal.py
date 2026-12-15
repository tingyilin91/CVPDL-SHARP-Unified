"""L11 S2b-2 (rubber cut) + S4 (reveal prediction by forward projection of the layer behind).

Units: visible depth step  f_d * b * dD >= 1 px  (f_d at the 1024 work grid, b = planned translation).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

import l8_layers as L
import l11_geom as GEO
from l10_reveal import mls_disparity
from sharp.utils.gaussians import Gaussians3D

SAMPLE_FRAC = (-1.0, -0.5, 0.5, 1.0)


import os
BL_MINPX = float(os.environ.get("L11_BLMINPX", "12"))   # steps smaller than this (foliage noise) stay SHARP's
BL_SHIFT = os.environ.get("L11_BLSHIFT", "0") == "1"
CAP_FP = float(os.environ.get("L11_CAP", "2.5"))   # splat size cap at a step, in grid footprints
TEAR_PX = 3.0   # a 2-px neighbourhood that opens by >= 3 px at the arc end is a tear (less is a stretch)


def edges(Dn, f_d, b):
    Dm = ndimage.median_filter(Dn, 3)
    Dmax3 = ndimage.maximum_filter(Dm, 3)
    Dmin3 = ndimage.minimum_filter(Dm, 3)
    return f_d * b * (Dmax3 - Dmin3) >= TEAR_PX, Dmax3, Dmin3


def cut_rubber(g, Dn, f_d, cx, cy, b, soft=None):
    """Splats on a visible depth step that sit between its two sides go to the near side; splats there are capped to
    1.5 grid footprints (no rubber sheet bridging the step -- the real hole becomes visible and is filled in S5)."""
    H, W = Dn.shape
    e, Dmax3, Dmin3 = edges(Dn, f_d, b)
    zone = e
    if os.environ.get("L11_NOCUT") == "1":
        zone = np.zeros_like(e)
    if soft is not None:
        # an out-of-focus step (defocused near door frame, bokeh) is a smooth depth ramp in SHARP: capping its
        # splats leaves a sparse grid of dots (12/13 sofa cat); stretched splats look like the blur they are
        zone = e & ~soft
    n = int(round((g.mean_vectors.shape[1] // 2) ** 0.5))
    f_grid = f_d * n / max(W, H)
    u, v, ok, z = GEO.splat_pixels(g, f_d, cx, cy, W, H)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).cuda()
    fb = np.zeros((H, W), bool)          # the frame border: SHARP stretches these splats outward over the frame edge
    fb[:2] = fb[-2:] = True
    fb[:, :2] = fb[:, -2:] = True
    zt = (torch.from_numpy(zone | fb).cuda()[v, u] & ok) | ~ok
    zn, zf = 1.0 / T(Dmax3)[v, u], 1.0 / T(Dmin3)[v, u]
    mid = zt & ok & torch.from_numpy(zone).cuda()[v, u] & (z > zn * 1.03) & (z < zf * 0.97)
    r = torch.where(mid, zn / z, torch.ones_like(z))
    sv = g.singular_values[0] * r[:, None]
    zn_new = z * r
    cap = (CAP_FP * zn_new / f_grid)[:, None]
    sv = torch.where(zt[:, None], torch.minimum(sv, cap), sv)
    g2 = Gaussians3D(mean_vectors=(g.mean_vectors[0] * r[:, None])[None], singular_values=sv[None],
                     quaternions=g.quaternions, colors=g.colors, opacities=g.opacities)
    # dropped (replaced by the fill layer's frame band): every splat within 4 px of the frame, and second-layer
    # splats within 8 px (SHARP's hidden layer is dark at the frame; it showed as a dashed dark seam)
    b4 = np.zeros((H, W), bool); b4[:4] = b4[-4:] = True; b4[:, :4] = b4[:, -4:] = True
    b8 = np.zeros((H, W), bool); b8[:8] = b8[-8:] = True; b8[:, :8] = b8[:, -8:] = True
    N_ = g.mean_vectors.shape[1]
    l2 = torch.arange(N_, device=z.device) >= N_ // 2
    border = ((torch.from_numpy(b4).cuda()[v, u] | (torch.from_numpy(b8).cuda()[v, u] & l2)) & ok) | ~ok
    return g2, {"edge_px_%": round(100 * float(e.mean()), 2), "moved": int(mid.sum()), "capped": int(zt.sum()),
                "_border": border}


def back_layer(Dn, valid, objs, f_d, b, D_Q, pad_x, pad_y):
    """Disparity of the surface BEHIND everything that can move in front of it, on the padded canvas.
    Removed (unknown): named objects (dilated 3 px) and the near side of every visible step within the reach R of the
    largest reveal; refilled from the far side by MLS (never nearer than the near surface there); side pads never
    nearer than the pivot."""
    H, W = Dn.shape
    e, _, _ = edges(Dn, f_d, b)
    Dv = np.where(valid, Dn, np.nan)
    J = ndimage.maximum_filter(np.nan_to_num(Dv, nan=0.0), 15) - ndimage.minimum_filter(np.nan_to_num(Dv, nan=1e9), 15)
    J995 = float(np.percentile(J[valid], 99.5))
    R = int(min(0.12 * 1024, math.ceil(f_d * b * J995)) + 4)
    dist_e = ndimage.distance_transform_edt(~e)
    Dfar = ndimage.minimum_filter(np.where(valid, Dn, 1e9), 2 * R + 1)
    if BL_SHIFT:
        # 12/13 (+-12 deg): 'within R of any edge and 1 px nearer' marked almost the whole photo unknown, so the MLS
        # had no far side to fill from and the back layer kept the objects (horse at its own depth).  A pixel is
        # hidden-side only if the step next to it can actually uncover it: distance to the step <= its own shift.
        # exposable iff some farther pixel q within r has (D_p - D_q) * f_d * b >= r  (multi-scale check)
        # at +-12 deg foliage/clutter has exposable steps almost everywhere (94 % of the horse photo); regenerating all
        # of it gave grey mush.  Only whole objects that stand out (below) are regenerated behind; small steps keep
        # SHARP's own layer 2.
        near = np.zeros_like(valid)
    else:
        near = (dist_e <= R) & (Dn - Dfar > 1.0 / (f_d * b)) & valid
    objm = np.zeros((H, W), bool)
    for o in objs:
        if not o.get("support"):
            if BL_SHIFT:
                # background things named by the VLM (trees, building) are not in front of anything: only objects
                # that stand out from their surroundings by >= 3 px of parallax are removed (12/13 horse: 55 % removed)
                ring = ndimage.binary_dilation(o["m_s"], iterations=15) & ~ndimage.binary_dilation(o["m_s"], iterations=3) & valid
                mm = o["m_s"] & valid
                if ring.sum() < 20 or mm.sum() < 20 or (np.median(Dn[mm]) - np.median(Dn[ring])) * f_d * b < 3.0:
                    continue
            objm |= o["m_s"]
    objm = ndimage.binary_dilation(objm, iterations=3)
    unk_in = (near | objm) & valid
    if os.environ.get("L11_DBGBL") == "1":
        print("DBGBL near%", round(100 * near.mean(), 1), "objm%", round(100 * objm.mean(), 1), "valid%",
              round(100 * valid.mean(), 1), [(o["name"], o.get("support"), round(100 * o["m_s"].mean(), 1)) for o in objs], flush=True)
    Hc, Wc = H + 2 * pad_y, W + 2 * pad_x
    Dc = np.zeros((Hc, Wc), np.float32)
    Dc[pad_y:pad_y + H, pad_x:pad_x + W] = Dn
    known = np.zeros((Hc, Wc), bool)
    known[pad_y:pad_y + H, pad_x:pad_x + W] = valid & ~unk_in
    dnear = np.zeros((Hc, Wc), np.float32)
    dnear[pad_y:pad_y + H, pad_x:pad_x + W] = np.where(unk_in, Dn, 0.0)
    unknown = ~known
    fill = mls_disparity(Dc, known, unknown, dnear)
    Dbg = np.where(known, Dc, fill if fill is not None else Dc)
    # pads: continue the frame-edge depth (row/column median of a 3 % band, smoothed), within the planning range:
    # never nearer than the pivot (sides), never farther than the far edge percentile used by budget C3
    e3 = max(2, round(0.03 * W))
    # FAR margin: continues the layer behind (what a near edge object uncovers when it slides out); the NEAR margin
    # (continuation of the visible edge surface) is a second layer: near_pads()
    inner = Dbg[pad_y:pad_y + H, pad_x:pad_x + W].copy()
    band = np.zeros((H, W), bool); band[:, :e3] = band[:, -e3:] = True
    D_far_edge = float(np.percentile(inner[band], 2))
    lc = ndimage.gaussian_filter1d(np.median(inner[:, :e3], 1), 6)
    rc = ndimage.gaussian_filter1d(np.median(inner[:, -e3:], 1), 6)
    # never farther than the far-edge percentile; NOT capped at the pivot any more: a margin behind a near object at
    # the frame edge (jelly box, horse road) moves less than that object and opens a gap the fill never covers --
    # the margin moves with the visible surface it continues
    lc = np.clip(lc, D_far_edge, D_Q); rc = np.clip(rc, D_far_edge, D_Q)
    Dbg[pad_y:pad_y + H, :pad_x] = lc[:, None]
    Dbg[pad_y:pad_y + H, pad_x + W:] = rc[:, None]
    tr = np.clip(ndimage.gaussian_filter1d(inner[0], 6), D_far_edge, D_Q)
    br = np.clip(ndimage.gaussian_filter1d(inner[-1], 6), D_far_edge, D_Q)
    Dbg[:pad_y, pad_x:pad_x + W] = tr[None]
    Dbg[pad_y + H:, pad_x:pad_x + W] = br[None]
    Dbg[:pad_y, :pad_x] = lc[0]; Dbg[:pad_y, pad_x + W:] = rc[0]
    Dbg[pad_y + H:, :pad_x] = lc[-1]; Dbg[pad_y + H:, pad_x + W:] = rc[-1]
    Dbg = np.maximum(Dbg, 1e-6)
    return Dbg.astype(np.float32), unknown, {"R": R, "near_%": round(100 * float(near.mean()), 2),
                                            "obj_%": round(100 * float(objm.mean()), 2)}


def near_pads(Dn, valid, Dbg, f_d, b, pad_x, pad_y):
    """NEAR margin layer: the visible frame-edge surface continued outward at its own depth (moves with an object
    cut by the frame -- jelly box: a far margin alone leaves a gap beside it).  Only where it is visibly nearer than
    the far margin (>= 1 px at the arc end).  Returns (Dnear canvas, mask)."""
    H, W = Dn.shape
    Hc, Wc = Dbg.shape
    vis = np.where(valid, Dn, Dbg[pad_y:pad_y + H, pad_x:pad_x + W])
    e3 = max(2, round(0.03 * W))
    band = np.zeros((H, W), bool); band[:, :e3] = band[:, -e3:] = True
    D_far_edge = float(np.percentile(vis[band], 2))
    # exactly the outermost 3 px (light smoothing): a band median differs from the real edge depth and opens a
    # dark crack at the frame seam (seen on round objects)
    sm = lambda a: np.maximum(ndimage.gaussian_filter1d(a, 1.5), D_far_edge)
    lc, rc = sm(np.median(vis[:, :3], 1)), sm(np.median(vis[:, -3:], 1))
    tr, br = sm(np.median(vis[:3], 0)), sm(np.median(vis[-3:], 0))
    Dv = np.zeros((Hc, Wc), np.float32)
    Dv[pad_y:pad_y + H, :pad_x] = lc[:, None]
    Dv[pad_y:pad_y + H, pad_x + W:] = rc[:, None]
    Dv[:pad_y, pad_x:pad_x + W] = tr[None]
    Dv[pad_y + H:, pad_x:pad_x + W] = br[None]
    Dv[:pad_y, :pad_x] = lc[0]; Dv[:pad_y, pad_x + W:] = rc[0]
    Dv[pad_y + H:, :pad_x] = lc[-1]; Dv[pad_y + H:, pad_x + W:] = rc[-1]
    pads = np.ones((Hc, Wc), bool); pads[pad_y:pad_y + H, pad_x:pad_x + W] = False
    m = pads & ((Dv - Dbg) * f_d * b >= 1.0)
    return np.where(m, Dv, Dbg).astype(np.float32), m


def view_E(P, theta, frac):
    return L.X.P1.so.cam(P, frac * theta)


def predict_reveal(G, Dbg, unknown, pad_x, pad_y, f_d, cx, cy, W, H, P, theta):
    K = L.core.intrinsics(f_d, cx, cy)
    Hc, Wc = Dbg.shape
    ys, xs = np.nonzero(unknown)
    u, v = xs - pad_x, ys - pad_y
    d = Dbg[ys, xs]
    X = np.stack([(u - cx) / f_d, (v - cy) / f_d, np.ones_like(d, dtype=np.float64)], 1) / d[:, None]
    reveal = np.zeros((Hc, Wc), bool)
    st = []
    for fr in SAMPLE_FRAC:
        E = view_E(P, theta, fr)
        _, a, _ = L.lf.render_full(G, K, E, W, H)
        hole = a.cpu().numpy() < 0.5
        En = E.cpu().numpy().astype(np.float64)
        Xc = X @ En[:3, :3].T + En[:3, 3]
        pu = Xc[:, 0] / Xc[:, 2] * f_d + cx
        pv = Xc[:, 1] / Xc[:, 2] * f_d + cy
        pi, pj = np.rint(pu).astype(int), np.rint(pv).astype(int)
        inb = (Xc[:, 2] > 0) & (pi >= 0) & (pi < W) & (pj >= 0) & (pj < H)
        holed = ndimage.binary_dilation(hole, iterations=1)
        hit = np.zeros(len(d), bool)
        hit[inb] = holed[pj[inb], pi[inb]]
        reveal[ys[hit], xs[hit]] = True
        landed = np.zeros((H, W), bool)
        landed[pj[inb], pi[inb]] = True
        landed = ndimage.binary_dilation(landed, iterations=1)
        st.append({"frac": fr, "hole_%": round(100 * float(hole.mean()), 3),
                   "unexplained_%": round(100 * float((hole & ~landed).mean()), 3)})
    reveal = ndimage.binary_dilation(reveal, iterations=2) & unknown
    return reveal, st


def solid_splats(Dbg, mask, pad_x, pad_y, f_d, cx, cy, rgb=(1.0, 0.0, 1.0), colors=None):
    ys, xs = np.nonzero(mask)
    u, v = xs - pad_x, ys - pad_y
    d = Dbg[ys, xs].astype(np.float64)
    z = 1.0 / d
    X = np.stack([(u - cx) / f_d * z, (v - cy) / f_d * z, z], 1)
    N = len(z)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).cuda()
    sv = np.repeat((0.7 * z / f_d)[:, None], 3, 1)
    q = np.zeros((N, 4)); q[:, 0] = 1.0
    col = np.tile(np.asarray(rgb, np.float32), (N, 1)) if colors is None else colors[ys, xs]
    return Gaussians3D(mean_vectors=T(X)[None], singular_values=T(sv)[None], quaternions=T(q)[None],
                       colors=T(col)[None], opacities=T(np.ones(N))[None])


def pad_widths(Dn, f_d, cx, cy, P, theta):
    """Margins = the real displacement of the frame-edge points at the arc ends (+16 px), not a budget guess."""
    H, W = Dn.shape
    mx, my = 0.0, 0.0
    for fr in (-1.0, 1.0):
        E = view_E(P, theta, fr).cpu().numpy().astype(np.float64)
        for sl, kind in ((np.s_[:, :3], "x"), (np.s_[:, -3:], "x"), (np.s_[:3, :], "y"), (np.s_[-3:, :], "y")):
            v, u = np.mgrid[0:H, 0:W]
            u, v, d = u[sl].ravel(), v[sl].ravel(), Dn[sl].ravel()
            X = np.stack([(u - cx) / f_d, (v - cy) / f_d, np.ones_like(d)], 1) / d[:, None]
            Xc = X @ E[:3, :3].T + E[:3, 3]
            pu, pv = Xc[:, 0] / Xc[:, 2] * f_d + cx, Xc[:, 1] / Xc[:, 2] * f_d + cy
            if kind == "x":
                mx = max(mx, float(np.percentile(np.abs(pu - u), 99)))
            else:
                my = max(my, float(np.percentile(np.abs(pv - v), 99)))
    return int(min(0.3 * W, np.ceil(mx) + 16)), int(min(0.3 * H, np.ceil(my) + 16))
