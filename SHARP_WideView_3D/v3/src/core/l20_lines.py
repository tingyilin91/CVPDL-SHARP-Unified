"""R08: straight lines stay straight in 3D.

A 3D straight line has 1/z affine along its image projection. Long straight photo segments whose depth fits that
(robustly) get their front-surface depth snapped to the fit; the ratio fades out harmonically; splats are scaled
along their rays (0 deg view unchanged). Generic: no classes, no per-photo values. See r08_lines/ROUND.md."""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
import torch
from scipy import ndimage

import l20_obj as O
from l14_genab import Gaussians3D

MIN_LEN = 0.10      # x long side
OFF = 3             # px, side sampling offset
BAND = 4            # px, band width on the chosen side
FADE = 0.035        # x long side
INLIER = 0.03       # relative depth residual
MIN_IN = 0.60
CLIP = (0.88, 1.14)


def segments(img, H, W):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    L = max(H, W) * MIN_LEN
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        segs = lsd.detect(gray)[0]
        segs = np.zeros((0, 4), np.float32) if segs is None else segs.reshape(-1, 4)
    except Exception:
        e = cv2.Canny(gray, 60, 150)
        segs = cv2.HoughLinesP(e, 1, np.pi / 360, 60, minLineLength=int(L), maxLineGap=4)
        segs = np.zeros((0, 4), np.float32) if segs is None else segs.reshape(-1, 4).astype(np.float32)
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[ln >= L]


def _fit(t, iz):
    """Robust affine fit iz = a + b t (IRLS, Huber-like). Returns (a, b, inlier mask)."""
    w = np.ones_like(t)
    a = b = 0.0
    for _ in range(8):
        A = np.stack([np.ones_like(t), t], 1) * w[:, None]
        sol, *_ = np.linalg.lstsq(A, iz * w, rcond=None)
        a, b = sol
        res = np.abs(iz - (a + b * t)) / np.maximum(np.abs(iz), 1e-6)
        w = 1.0 / np.maximum(res / INLIER, 1.0)
    return a, b, res <= INLIER


def straighten(d, g, log=print):
    if os.environ.get("L20_LINES", "0") != "1":
        return g, {}
    H, W = d["H"], d["W"]
    A0, Z0 = O.render0(g, d)
    ok = (A0 > 0.5) & np.isfinite(Z0) & (Z0 > 1e-3)
    segs = segments(d["img_s"], H, W)
    known = np.zeros((H, W), bool)
    rlog = np.zeros((H, W), np.float64)
    nacc, res_b, res_a = 0, [], []
    for x0, y0, x1, y1 in segs:
        Ls = math.hypot(x1 - x0, y1 - y0)
        n = int(Ls)
        t = np.linspace(0, 1, n)
        xs, ys = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        nx, ny = -(y1 - y0) / Ls, (x1 - x0) / Ls
        best = None
        for sgn in (1, -1):
            px = np.clip(np.round(xs + sgn * OFF * nx).astype(int), 0, W - 1)
            py = np.clip(np.round(ys + sgn * OFF * ny).astype(int), 0, H - 1)
            v = ok[py, px]
            if v.mean() < 0.8:
                continue
            z = Z0[py, px]
            zm = float(np.median(z[v]))
            if best is None or zm < best[0]:
                best = (zm, sgn, v, z)
        if best is None:
            continue
        _, sgn, v, z = best
        tv, zv = t[v], z[v]
        a, b, inl = _fit(tv, 1.0 / zv)
        if inl.mean() < MIN_IN:
            continue
        zfit = 1.0 / np.maximum(a + b * t, 1e-6)
        r = np.clip(zfit / np.where(v, z, zfit), *CLIP)
        res_b.append(float(np.median(np.abs(zv - zfit[v]) / zv)))
        nacc += 1
        for o in range(0, BAND + 1):
            px = np.clip(np.round(xs + sgn * (OFF - 2 + o) * nx).astype(int), 0, W - 1)
            py = np.clip(np.round(ys + sgn * (OFF - 2 + o) * ny).astype(int), 0, H - 1)
            known[py, px] = True
            rlog[py, px] = np.log(r)
    info = dict(segments=int(len(segs)), accepted=nacc,
                resid_before_med=round(float(np.median(res_b)), 4) if res_b else None)
    if nacc == 0:
        return g, info
    D = FADE * max(H, W)
    far = ndimage.distance_transform_edt(~known) > D
    kn = known | far
    val = np.exp(np.where(known, rlog, 0.0))
    R = O.harmonic(val, kn, ~kn, scale=2)
    # per splat, front surface only, ray-continuous
    u, vv, z, inb = O.proj(g, d)
    Rt = torch.from_numpy(R.astype(np.float32)).cuda()
    Ft = torch.from_numpy(np.where(ok, Z0, np.inf).astype(np.float32)).cuda()
    uc, vc = u.clamp(0, W - 1), vv.clamp(0, H - 1)
    front = inb & (z <= Ft[vc, uc] * 1.08)
    k = torch.where(front, Rt[vc, uc], torch.ones_like(z))
    P = g.mean_vectors[0]
    g1 = Gaussians3D(mean_vectors=(P * k[:, None])[None], singular_values=(g.singular_values[0] * k[:, None])[None],
                     quaternions=g.quaternions, colors=g.colors, opacities=g.opacities)
    info.update(moved=int((k != 1).sum()), ratio_p5_p95=[round(float(np.percentile(R[known], q)), 3) for q in (5, 95)])
    # check: residual after, on the same segments (re-render)
    info["mask_px"] = int(known.sum())
    d["_lines_known"] = known
    return g1, info


# ------------------------------------------------------------------------------------------------ R10 strips
def _merge(segs, long_side):
    """Merge collinear fragments: same angle (+-2 deg), offset +-3 px, gap <= 0.03 x long side."""
    out = []
    used = np.zeros(len(segs), bool)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    for i in np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])):
        if used[i]:
            continue
        x0, y0, x1, y1 = segs[i]
        d = np.array([x1 - x0, y1 - y0]); d /= np.linalg.norm(d) + 1e-9
        nrm = np.array([-d[1], d[0]])
        p0 = np.array([x0, y0])
        lo, hi = 0.0, float(np.hypot(x1 - x0, y1 - y0))
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in np.nonzero(~used)[0]:
                da = abs(ang[j] - ang[i]); da = min(da, 180 - da)
                if da > 2:
                    continue
                q = segs[j].reshape(2, 2)
                off = np.abs((q - p0) @ nrm)
                if off.max() > 3:
                    continue
                tt = (q - p0) @ d
                a, b = tt.min(), tt.max()
                if a > hi + 0.03 * long_side or b < lo - 0.03 * long_side:
                    continue
                lo, hi = min(lo, a), max(hi, b)
                used[j] = True
                changed = True
        out.append((p0 + lo * d, p0 + hi * d, d, nrm))
    return out


def strips(d, g, log=print):
    """Generalized-cylinder regularization of straight strips (pillars, frames, posts). See r10_strips/ROUND.md."""
    if os.environ.get("L20_STRIPS", "0") != "1":
        return g, {}
    H, W = d["H"], d["W"]
    LS = max(H, W)
    A0, Z0 = O.render0(g, d)
    ok = (A0 > 0.5) & np.isfinite(Z0) & (Z0 > 1e-3)
    gray = cv2.cvtColor(d["img_s"], cv2.COLOR_RGB2GRAY)
    try:
        segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
        segs = np.zeros((0, 4), np.float32) if segs is None else segs.reshape(-1, 4)
    except Exception:
        return g, dict(skip="no LSD")
    ln = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    segs = segs[ln >= 0.03 * LS]
    lines = [L for L in _merge(segs, LS) if np.linalg.norm(L[1] - L[0]) >= 0.08 * LS]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    K = np.ones((H, W), np.float32)
    Kz = np.full((H, W), np.inf, np.float32)      # depth of the strip that set K (nearer wins)
    acc = []
    rej = {}
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a0, a1, da, na = lines[i]
            b0, b1, db, nb = lines[j]
            if abs(float(da @ db)) < math.cos(math.radians(3)):
                continue
            if float(da @ db) < 0:
                b0, b1 = b1, b0
            w = float((b0 - a0) @ na)
            if not (8 <= abs(w) <= 0.12 * LS):
                continue
            ta = (np.array([a0, a1]) - a0) @ da
            tb = (np.array([b0, b1]) - a0) @ da
            lo, hi = max(ta.min(), tb.min()), min(ta.max(), tb.max())
            if hi - lo < 0.6 * min(np.ptp(ta), np.ptp(tb)) or hi - lo < 0.08 * LS:
                continue
            # strip coordinates
            rel = np.stack([xx - a0[0], yy - a0[1]], -1)
            t = rel @ da
            s = (rel @ na) / w
            m = (t >= lo) & (t <= hi) & (s >= 0.08) & (s <= 0.92) & ok
            if m.sum() < 200:
                continue
            sa = (t >= lo) & (t <= hi) & ok & (s < 0) & (s > -6 / abs(w))
            sb = (t >= lo) & (t <= hi) & ok & (s > 1) & (s < 1 + 6 / abs(w))
            zin = Z0[m]
            zm = float(np.median(zin))
            side = [float(np.median(Z0[q])) for q in (sa, sb) if q.sum() >= 25]
            # foreground strip: nearer than at least one side by 4%, and not behind either side (adjacent pillars OK)
            if not side or zm > 0.96 * max(side) or zm > 1.04 * min(side):
                rej["fg"] = rej.get("fg", 0) + 1
                continue
            if np.percentile(zin, 90) / np.percentile(zin, 10) > 1.25:
                rej["jump"] = rej.get("jump", 0) + 1
                continue
            tn = (t[m] - lo) / (hi - lo)
            sn = (s[m] - 0.08) / 0.84
            tb_ = np.clip((tn * 20).astype(int), 0, 19)
            sb_ = np.clip((sn * 12).astype(int), 0, 11)
            med = np.array([np.median(zin[tb_ == k]) if (tb_ == k).sum() > 3 else np.nan for k in range(20)])
            okb = np.isfinite(med)
            if okb.sum() < 8:
                continue
            tc = (np.arange(20) + 0.5) / 20
            aa, bb, inl = _fit(tc[okb], 1.0 / med[okb])
            axis = 1.0 / np.maximum(aa + bb * tn, 1e-6)
            rel_z = zin / axis
            prof = np.array([np.median(rel_z[sb_ == k]) if (sb_ == k).sum() > 3 else 1.0 for k in range(12)])
            target = axis * prof[sb_]
            k = np.clip(target / zin, 0.9, 1.1).astype(np.float32)
            ys, xs = np.nonzero(m)
            zz = zin.astype(np.float32)
            nearer = zz < Kz[ys, xs]
            K[ys[nearer], xs[nearer]] = k[nearer]
            Kz[ys[nearer], xs[nearer]] = zz[nearer]
            acc.append(dict(w=round(abs(w), 1), len=round(hi - lo, 1), k_p5_p95=[round(float(np.percentile(k, q)), 3) for q in (5, 95)]))
    info = dict(lines=len(lines), strips=len(acc), rejected=rej, detail=acc[:6])
    if not acc:
        return g, info
    K = cv2.medianBlur(K, 5)
    u, vv, z, inb = O.proj(g, d)
    Kt = torch.from_numpy(K).cuda()
    Ft = torch.from_numpy(np.where(ok, Z0, np.inf).astype(np.float32)).cuda()
    uc, vc = u.clamp(0, W - 1), vv.clamp(0, H - 1)
    front = inb & (z <= Ft[vc, uc] * 1.08)
    k = torch.where(front, Kt[vc, uc], torch.ones_like(z))
    P = g.mean_vectors[0]
    g1 = Gaussians3D(mean_vectors=(P * k[:, None])[None], singular_values=(g.singular_values[0] * k[:, None])[None],
                     quaternions=g.quaternions, colors=g.colors, opacities=g.opacities)
    info["moved"] = int((k != 1).sum())
    return g1, info
