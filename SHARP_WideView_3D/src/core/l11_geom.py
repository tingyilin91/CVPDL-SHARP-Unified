"""L11 S2a/S2b: geometry per surface (DESIGN_1212_L11.md section 5, S2a / S2b) + M1 shape metric.

All tolerances derive from the endpoint-pixel unit:  tolD = 0.5 / (f_d * b)  (a disparity error of tolD moves a point
0.5 px at the end of the planned arc, 1024 px long side).  Nothing here is tuned per photo.

Work grid = the 0-degree render at a 1024 px long side (D = 1/z there).  The geometry returns a new disparity field
D_new; splats are moved along their rays by z_new/z_old of the pixel they project to (whole surfaces move together:
every first-layer splat of a pixel, and second-layer splats within 6 % of that pixel's depth).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy import ndimage

VIS_PX = 0.5   # a correction is applied only when the error it removes is >= 0.5 px RMS at the arc end
EXT_PX = 4     # splats up to 4 px outside a corrected region follow it when their depth matches it

SHAPES = ("flat-round", "flat-rect", "box", "cylinder", "round-solid", "organic", "thin", "architecture")

SHAPE_ASK = (
    "The photo contains these objects (box = x0,y0,x1,y1 on a 0-1000 scale of the image):\n{lst}\n"
    "For each object choose ONE shape class:\n"
    "  flat-round   : a flat circular thing (wheel, plate, dish, lid, clock face, coin, disc)\n"
    "  flat-rect    : a flat rectangular thing (sign, board, book, card, panel, screen)\n"
    "  box          : a solid with flat faces (box, crate, cabinet, carton, tin box)\n"
    "  cylinder     : can, bottle, cup, glass, jar, column, pipe, pole\n"
    "  round-solid  : fruit, ball, egg, round food item\n"
    "  organic      : animal, person, hand, plant, flower, food pile, cloth, soft irregular thing\n"
    "  thin         : rope, wire, cable, rein, strap, stick, spoke, hair\n"
    "  architecture : building, gate, roof, wall, bridge, large structure\n"
    "Also say whether the object is in sharp focus (true) or blurred / out of focus (false).\n"
    'Reply with only a JSON list: [{{"i": 0, "shape": "...", "sharp": true}}, ...]'
)


# ------------------------------------------------------------------------------------------------ blur map
def blur_blocks(img_s: np.ndarray, blk: int = 32) -> np.ndarray:
    """Gradient-ratio defocus estimate (re-blur with sigma0 = 1) on edge pixels, summarised on blk x blk blocks.
    Returns a per-pixel sigma map (px at the work grid); blocks with < 8 edge pixels get +inf (no texture: treated
    as smooth / defocused)."""
    g = cv2.cvtColor(img_s, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    def gm(x):
        return np.hypot(ndimage.sobel(x, 1), ndimage.sobel(x, 0))
    m1 = gm(g)
    m2 = gm(ndimage.gaussian_filter(g, 1.0))
    thr = np.percentile(m1, 90)
    edge = (m1 >= thr) & (m1 >= ndimage.maximum_filter(m1, 3)) & (m1 > 0.04)
    R = m1 / np.maximum(m2, 1e-6)
    sig = np.where(edge & (R > 1.01), 1.0 / np.sqrt(np.maximum(R ** 2 - 1, 1e-6)), np.nan)
    H, W = g.shape
    out = np.full((H, W), np.inf, np.float32)
    for y in range(0, H, blk):
        for x in range(0, W, blk):
            s = sig[y:y + blk, x:x + blk]
            s = s[np.isfinite(s)]
            if len(s) >= 8:
                out[y:y + blk, x:x + blk] = np.median(s)
    return out


# ------------------------------------------------------------------------------------------------ ellipse / circle pose
def ellipse_conic(xc, yc, a, b, ang_deg):
    t = np.radians(ang_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    T = np.eye(3)
    T[:2, :2] = R.T
    T[:2, 2] = -R.T @ np.array([xc, yc])
    return T.T @ np.diag([1 / a ** 2, 1 / b ** 2, -1.0]) @ T


def circle_normals(K: np.ndarray, conic: np.ndarray) -> list[np.ndarray]:
    """Exact perspective: the two possible unit normals of a circle whose image is `conic` (pixel coords)."""
    Q = K.T @ conic @ K
    Q = Q / np.abs(Q).max()
    w, V = np.linalg.eigh(Q)
    if (w > 0).sum() == 1:
        w = -w
    order = np.argsort(-w)
    w, V = w[order], V[:, order]           # l1 >= l2 > 0 > l3
    l1, l2, l3 = w
    e1, e3 = V[:, 0], V[:, 2]
    c1 = np.sqrt(max(0.0, (l1 - l2) / (l1 - l3)))
    c3 = np.sqrt(max(0.0, (l2 - l3) / (l1 - l3)))
    out = []
    for s in (1.0, -1.0):
        n = s * c1 * e1 + c3 * e3
        n /= np.linalg.norm(n)
        if n[2] > 0:
            n = -n                          # facing the camera
        out.append(n)
    return out


def ellipse_ransac(mask: np.ndarray, iters: int = 300, seed: int = 0):
    """Robust ellipse on the outer contour (a wheel with a pipe attached still yields the rim)."""
    m = ndimage.binary_fill_holes(mask).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=len)[:, 0].astype(np.float32)
    if len(c) < 60:
        return None
    rng = np.random.default_rng(seed)
    def dist(e):
        (xc, yc), (A, B), ang = e
        a, b = A / 2, B / 2
        if min(a, b) < 1:
            return np.full(len(c), 1e9)
        t = np.radians(ang)
        d = c - np.array([xc, yc])
        x = d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)
        y = -d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
        r = np.sqrt((x / a) ** 2 + (y / b) ** 2)
        return np.abs(r - 1) * np.sqrt(a * b)
    best, bn = None, 0
    for _ in range(iters):
        s = c[rng.choice(len(c), 6, replace=False)]
        try:
            e = cv2.fitEllipse(s)
        except cv2.error:
            continue
        if not np.all(np.isfinite(e[1])) or max(e[1]) > 4 * max(mask.shape):
            continue
        k = int((dist(e) < 2.0).sum())
        if k > bn:
            bn, best = k, e
    if best is None:
        return None
    inl = dist(best) < 2.0
    e = cv2.fitEllipse(c[inl])
    inl = dist(e) < 2.0
    (xc, yc), (A, B), ang = e
    a, b = A / 2, B / 2
    em = np.zeros_like(m)
    cv2.ellipse(em, ((xc, yc), (A, B), ang), 1, -1)
    em = em.astype(bool)
    if em.sum() < 50:
        return None
    t = np.radians(ang)
    d = c[inl] - np.array([xc, yc])
    phi = np.arctan2(-d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t), d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t))
    cover = len(np.unique(((phi + np.pi) / (2 * np.pi) * 36).astype(int).clip(0, 35))) / 36
    ok = (min(a, b) >= 15 and inl.mean() >= 0.5 and cover >= 0.75 and (em & m.astype(bool)).sum() >= 0.9 * em.sum()
          and em.sum() >= 0.3 * m.sum())
    return {"e": e, "a": a, "b": b, "inl_frac": float(inl.mean()), "cover": cover, "em": em, "rim": c[inl], "ok": bool(ok)}


def _rays(H, W, f, cx, cy):
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    return np.stack([(xs - cx) / f, (ys - cy) / f, np.ones_like(xs)], -1)


# ------------------------------------------------------------------------------------------------ main geometry
def robust_linfit(t, y, thr, iters=3):
    w = np.ones_like(y, bool)
    p = np.polyfit(t, y, 1)
    for _ in range(iters):
        r = y - np.polyval(p, t)
        w = np.abs(r) < thr
        if w.sum() < 10:
            break
        p = np.polyfit(t[w], y[w], 1)
    return p, w


def plane_ransac(u, v, d, thr, iters=200, rng=None):
    rng = rng or np.random.default_rng(0)
    best, bn = None, 0
    A = np.stack([u, v, np.ones_like(u)], 1)
    for _ in range(iters):
        i = rng.choice(len(d), 3, replace=False)
        try:
            p = np.linalg.solve(A[i], d[i])
        except np.linalg.LinAlgError:
            continue
        k = int((np.abs(A @ p - d) < thr).sum())
        if k > bn:
            bn, best = k, p
    if best is None:
        return None, None
    inl = np.abs(A @ best - d) < thr
    p = np.linalg.lstsq(A[inl], d[inl], rcond=None)[0]
    return p, np.abs(A @ p - d) < thr


def geometry(D, valid, img_s, objs, f_d, cx, cy, b, D_s, log):
    """Returns D_new, debug dict.  objs: [{name, m_s, shape, sharp, support}]"""
    H, W = D.shape
    tol = 0.5 / (f_d * b)
    Dn = D.copy()
    dbg = {"tolD": tol, "ellipses": [], "planes": [], "lines": [], "backdrop": [], "snaps": []}
    ov = np.zeros((H, W), np.uint8)       # 1 ellipse, 2 plane, 3 smooth, 4 backdrop, 5 line band
    rays = _rays(H, W, f_d, cx, cy)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    K = np.array([[f_d, 0, cx], [0, f_d, cy], [0, 0, 1.0]])
    rng = np.random.default_rng(0)
    for o in objs:
        m = o["m_s"] & valid
        if m.sum() < 200 or o.get("support"):
            continue
        shp = o.get("shape", "organic")
        Dm = float(np.median(D[m]))
        done = np.zeros_like(m)
        if shp == "flat-round":
            el = ellipse_ransac(m)
            if el is not None and el["ok"]:
                (xc, yc), (A, B), ang = el["e"]
                ns = circle_normals(K, ellipse_conic(xc, yc, A / 2, B / 2, ang))
                inside = el["em"] & m
                X = rays[inside] / D[inside][:, None]
                c0 = np.median(X, 0)
                n_sh = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][-1]
                n = max(ns, key=lambda q: abs(float(q @ n_sh)))
                dpl = float(np.median(X @ n))
                Dpl = (rays @ n) / dpl
                tt = np.radians(ang)
                dx, dy = uu - xc, vv - yc
                ex = dx * np.cos(tt) + dy * np.sin(tt)
                ey = -dx * np.sin(tt) + dy * np.cos(tt)
                rr = np.sqrt((ex / (A / 2)) ** 2 + (ey / (B / 2)) ** 2)
                # only the rim ring: a boss, handle or food in the middle is not on the disc plane
                snap = inside & (rr >= 0.75) & (np.abs(D - Dpl) <= np.maximum(0.08 * Dpl, 4 * tol)) & (Dpl > 0)
                rms_px = float(f_d * b * np.sqrt(np.mean((D[snap] - Dpl[snap]) ** 2))) if snap.any() else 0.0
                if rms_px < VIS_PX:
                    snap[:] = False
                Dn[snap] = Dpl[snap]
                if snap.any():   # splat-level: every splat of the disc goes exactly onto the plane
                    dbg["snaps"].append((ndimage.binary_dilation(snap, iterations=2) & el["em"] & (rr >= 0.72), Dpl, 0.08))
                done |= snap
                ov[snap] = 1
                tilt = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
                dbg["ellipses"].append({"obj": o["name"], "e": [float(xc), float(yc), float(A), float(B), float(ang)],
                                        "tilt_deg": round(tilt, 1), "snap_px": int(snap.sum()), "rim": el["rim"].tolist()[::4],
                                        "inl": round(el["inl_frac"], 2), "cover": round(el["cover"], 2), "rms_px": round(rms_px, 2)})
            else:
                log(f"  ellipse rejected for {o['name']}: {None if el is None else (round(el['inl_frac'],2), round(el['cover'],2))}")
                shp = "organic"
        if shp in ("flat-rect", "box", "architecture"):
            ys, xs = np.nonzero(m)
            st = max(1, int(np.sqrt(len(ys) / 20000)))
            sel = np.arange(0, len(ys), st)
            u, v, d = xs[sel].astype(float), ys[sel].astype(float), D[ys[sel], xs[sel]]
            left = np.ones(len(d), bool)
            for _ in range(4):
                if left.sum() < 0.15 * len(d) or left.sum() < 300:
                    break
                p, inl = plane_ransac(u[left], v[left], d[left], 2 * tol, rng=rng)
                if p is None or inl.sum() < 0.15 * len(d):
                    break
                Dpl = p[0] * uu + p[1] * vv + p[2]
                band = m & ~done & (np.abs(D - Dpl) < np.maximum(4 * tol, 0.03 * Dm))
                band = ndimage.binary_opening(band, iterations=2)
                lab, nl = ndimage.label(band)
                if nl:
                    sz = ndimage.sum(band, lab, range(1, nl + 1))
                    keep = np.isin(lab, 1 + np.nonzero(sz >= 0.05 * m.sum())[0])
                    rms_px = float(f_d * b * np.sqrt(np.mean((D[keep] - Dpl[keep]) ** 2))) if keep.any() else 0.0
                    # a plane snap must take whole surfaces: a speckled band (a torii's pillar half on, half off the
                    # fitted plane) splits one surface and opens cracks the background shows through (12/12 torii)
                    solid = ndimage.binary_fill_holes(ndimage.binary_closing(keep, iterations=4)) & m
                    fill = float(keep.sum()) / max(1.0, float(solid.sum()))
                    if rms_px < VIS_PX or fill < PLANE_SOLID:
                        keep[:] = False
                    Dn[keep] = Dpl[keep]
                    if keep.any():
                        dbg["snaps"].append((ndimage.binary_dilation(keep, iterations=2) & ndimage.binary_dilation(o["m_s"], iterations=2), Dpl, 0.06))
                    done |= keep
                    ov[keep] = 2
                    dbg["planes"].append({"obj": o["name"], "px": int(keep.sum()), "rms_px": round(rms_px, 2), "solid": round(fill, 3)})
                idx = np.nonzero(left)[0]
                left[idx[inl]] = False
    # ---- defocused parts of an object outside its SAM mask (12/13 hand-apple: blurred fingers sat at wall depth and
    # peeled off the hand as a pale ghost when turning).  Next to each named object, blurred pixels that look like the
    # object (colour likelihood vs the local background) and are connected to it join it: object-edge depth.
    if GROW_SOFT:
        sig0 = blur_blocks(img_s)
        lab = cv2.cvtColor(img_s, cv2.COLOR_RGB2LAB).astype(np.float64)
        allm = np.zeros((H, W), bool)
        for o in objs:
            if not o.get("support"):
                allm |= o["m_s"]
        Rg = int(0.06 * max(H, W))
        grown_tot = 0
        for o in objs:
            m = o["m_s"] & valid
            if m.sum() < 400 or o.get("support"):
                continue
            din = ndimage.distance_transform_edt(m)
            dout, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
            ob = m & (din <= 12)
            bgb = valid & ~allm & (dout >= 25) & (dout <= 60)
            if ob.sum() < 100 or bgb.sum() < 100:
                continue
            def gll(sel):
                X = lab[sel]
                mu = X.mean(0); C = np.cov(X.T) + np.eye(3) * 4.0
                Ci = np.linalg.inv(C); ld = np.linalg.slogdet(C)[1]
                d = lab - mu
                return -0.5 * (np.einsum("hwi,ij,hwj->hw", d, Ci, d) + ld)
            llr = gll(ob) - gll(bgb)
            Dedge = Dn[iy, ix]
            cand = valid & ~allm & (dout <= Rg) & (sig0 >= 2.0) & (llr > np.log(4.0)) & (D < 0.9 * Dedge)
            log(f"  grow {o['name']}: cand {int(cand.sum())} ob {int(ob.sum())} bgb {int(bgb.sum())}")
            if not cand.any():
                continue
            md = ndimage.binary_dilation(m, iterations=6)     # the mixed boundary ring itself is neither
            lb, nl = ndimage.label(cand | md)
            keep_l = np.unique(lb[md])
            g = cand & np.isin(lb, keep_l[keep_l > 0])
            g = ndimage.binary_closing(g | (md & ~m & valid & (D < 0.9 * Dedge) & (llr > 0)), iterations=2) & ~allm & valid
            if g.sum() < 50:
                continue
            Dn = np.where(g, Dedge, Dn)
            o["m_s"] = o["m_s"] | g
            grown_tot += int(g.sum())
            dbg.setdefault("grown", []).append({"obj": o["name"], "px": int(g.sum())})
    # ---- carry snap corrections onto the continuous surface next to them (12/13 tin rim: the ring snapped in patches
    # and the wall below kept SHARP's depth -> the silhouette tore into bumps).  An unsnapped pixel within CARRY_PX
    # of a snapped one takes its correction (fading) when SHARP had them on one surface (depth within 6 %).
    if CARRY_PX > 0:
        chg = (ov == 1) | (ov == 2)
        if chg.any():
            dist, (iy, ix) = ndimage.distance_transform_edt(~chg, return_indices=True)
            Dsrc = D[iy, ix]
            cont = valid & ~chg & (dist <= CARRY_PX) & (np.abs(D - Dsrc) <= 0.06 * Dsrc)
            wgt = np.exp(-dist / (CARRY_PX / 2.0))
            Dn = np.where(cont, D + wgt * (Dn[iy, ix] - Dsrc), Dn)
            dbg["carry_px"] = int(cont.sum())
    # ---- defocused backdrop: background, blurred, behind the subject -> robust quadratic per component
    sig = blur_blocks(img_s)
    objm = np.zeros((H, W), bool)
    for o in objs:
        if not o.get("support"):
            objm |= o["m_s"]
    cand = valid & ~ndimage.binary_dilation(objm, iterations=4) & (sig >= 2.0) & (D < 0.9 * D_s)
    cand = ndimage.binary_opening(cand, iterations=3)
    lab, nl = ndimage.label(cand)
    for k in range(1, nl + 1):
        r = lab == k
        if r.sum() < 0.03 * H * W:
            continue
        ys, xs = np.nonzero(r)
        st = max(1, int(np.sqrt(len(ys) / 30000)))
        ys, xs = ys[::st], xs[::st]
        x, y = xs / W - 0.5, ys / H - 0.5
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
        d = D[ys, xs]
        w = np.ones_like(d)
        for _ in range(6):
            p = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]
            res = d - A @ p
            s = 1.4826 * np.median(np.abs(res)) + 1e-9
            w = np.sqrt(np.clip(1.345 * s / np.maximum(np.abs(res), 1e-12), 0, 1))
        rms_tol = float(np.sqrt(np.mean(res ** 2)) / tol)
        if rms_tol > 4.0:      # real structure (cups, trunks, people) -> never flatten it; only noise-level relief goes
            dbg["backdrop"].append({"px": int(r.sum()), "rms_res_tol": round(rms_tol, 2), "applied": False})
            continue
        X, Y = uu / W - 0.5, vv / H - 0.5
        Dq = p[0] + p[1] * X + p[2] * Y + p[3] * X * X + p[4] * X * Y + p[5] * Y * Y
        # only pixels already on the fitted surface move: a structure inside the component (a gate edge that SAM
        # missed, sitting in a smooth-sky block) is far off the fit and keeps its depth (12/12 torii smear: the gate
        # was pushed to sky depth, its splats grew x5)
        on = r & (np.abs(D - Dq) <= np.maximum(4 * tol, 3 * s))
        on = ndimage.binary_opening(on, iterations=1)
        dt = ndimage.distance_transform_edt(on)
        wt = np.clip(dt / 8.0, 0, 1)
        Dn = np.where(on & (Dq > 0), wt * Dq + (1 - wt) * Dn, Dn)
        ov[on] = 4
        dbg["backdrop"].append({"px": int(r.sum()), "on_px": int(on.sum()), "rms_res_tol": round(rms_tol, 2), "applied": True})
    # ---- straight lines (LSD) on sharp regions
    g8 = cv2.cvtColor(img_s, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(g8)[0]
    lines = np.zeros((0, 4)) if lines is None else np.asarray(lines).reshape(-1, 4)
    diag = np.hypot(H, W)
    # straight-line depth only for man-made structure: a straight-looking outline of an ORGANIC object (banana
    # stem, 12/13) was forced linear in depth and its silhouette band split into notches when turning
    orgm = np.zeros((H, W), bool)
    for o in objs:
        if o.get("shape") == "organic" and not o.get("support"):
            orgm |= o["m_s"]
    orgm = ndimage.binary_dilation(orgm, iterations=6) if LINE_SKIP_ORGANIC else np.zeros((H, W), bool)
    num = np.zeros((H, W))
    den = np.zeros((H, W))
    wmx = np.zeros((H, W))
    for x0, y0, x1, y1 in lines:
        Ln = np.hypot(x1 - x0, y1 - y0)
        if Ln < 0.03 * diag:
            continue
        mx, my = int(np.clip((x0 + x1) / 2, 0, W - 1)), int(np.clip((y0 + y1) / 2, 0, H - 1))
        if sig[my, mx] >= 2.0:
            continue
        tq = np.linspace(0, 1, 9)
        qx = np.clip(np.rint(x0 + tq * (x1 - x0)).astype(int), 0, W - 1)
        qy = np.clip(np.rint(y0 + tq * (y1 - y0)).astype(int), 0, H - 1)
        if orgm[qy, qx].mean() > 0.5:
            dbg.setdefault("lines_skipped_organic", 0)
            dbg["lines_skipped_organic"] += 1
            continue
        dv = np.array([x1 - x0, y1 - y0]) / Ln
        nv = np.array([-dv[1], dv[0]])
        t = np.arange(0, Ln, 1.0)
        P = np.array([x0, y0])[None] + t[:, None] * dv[None]
        def samp(off):
            q = P + off * nv[None]
            ok = (q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & (q[:, 1] <= H - 1)
            q = np.clip(q, 0, [W - 1, H - 1])
            vals = ndimage.map_coordinates(Dn, [q[:, 1], q[:, 0]], order=1)
            vm = ndimage.map_coordinates(valid.astype(np.float32), [q[:, 1], q[:, 0]], order=0) > 0.5
            return vals, ok & vm
        DL, okL = samp(-3.0)
        DR, okR = samp(3.0)
        if (okL & okR).sum() < 10:
            continue
        diff = float(np.median((DL - DR)[okL & okR]))
        sides = ([-1.0] if diff > 0 else [1.0]) if abs(diff) > 3 * tol else [-1.0, 1.0]
        for sd in sides:
            y_, ok_ = (DL, okL) if sd < 0 else (DR, okR)
            if ok_.sum() < 0.8 * len(t):
                continue
            Dmed = float(np.median(y_[ok_]))
            p, inl = robust_linfit(t[ok_], y_[ok_], max(4 * tol, 0.06 * Dmed))
            if inl.mean() < 0.8:
                continue
            res = y_[ok_] - np.polyval(p, t[ok_])
            rms = float(np.sqrt(np.mean(res[inl] ** 2)))
            entry = {"seg": [float(x0), float(y0), float(x1), float(y1)], "side": sd, "rms_tol": round(rms / tol, 2),
                     "occl": len(sides) == 1, "applied": False}
            if rms >= 2 * VIS_PX * tol:
                corr = np.zeros(len(t))
                tt = t[ok_][inl]
                corr_v = (np.polyval(p, tt) - y_[ok_][inl])
                corr = np.interp(t, tt, corr_v)
                for dd in np.arange(-1.0, 10.5, 0.5):
                    q = P + sd * dd * nv[None]
                    qi = np.rint(q).astype(int)
                    okq = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < H)
                    qi, cc = qi[okq], corr[okq]
                    ref = np.polyval(p, t[okq])
                    same = np.abs(Dn[qi[:, 1], qi[:, 0]] - (ref - cc)) < max(4 * tol, 0.06 * Dmed)
                    qi, cc = qi[same], cc[same]
                    wv = float(np.exp(-max(0.0, dd - 3.0) ** 2 / (2 * 4.0 ** 2)))
                    np.add.at(num, (qi[:, 1], qi[:, 0]), wv * cc)
                    np.add.at(den, (qi[:, 1], qi[:, 0]), wv)
                    np.maximum.at(wmx, (qi[:, 1], qi[:, 0]), wv)
                entry["applied"] = True
            entry["fit"] = [float(p[0]), float(p[1])]
            dbg["lines"].append(entry)
    band = den > 0
    Dn[band] = Dn[band] + (num[band] / den[band]) * wmx[band]
    ov[band & (wmx > 0.5)] = 5
    dbg["ov"] = ov
    dbg["sig"] = sig
    return Dn, dbg


# ------------------------------------------------------------------------------------------------ apply to splats
def splat_pixels(g, f_d, cx, cy, W, H):
    p = g.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-6)
    u = (p[:, 0] / z * f_d + cx).round().long()
    v = (p[:, 1] / z * f_d + cy).round().long()
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (p[:, 2] > 0)
    return u.clamp(0, W - 1), v.clamp(0, H - 1), ok, z


def apply_ratio(g, z0, D_old, D_new, f_d, cx, cy, snaps=()):
    """Move splats along their rays by z_new/z_old.  A corrected region carries its ratio EXT_PX px outward (nearest
    corrected pixel); a splat there takes the corrected ratio when its depth is closer to that region's surface than to
    its own pixel's depth -- so an object's silhouette splats move with the object (the l10m / 12/12 wheel-rim lesson:
    never split one surface).  Layer-2 splats inside a region follow it only within 6 % of the pixel depth."""
    from sharp.utils.gaussians import Gaussians3D
    H, W = D_old.shape
    rat = D_old / np.maximum(D_new, 1e-9)
    chg = np.abs(rat - 1) > 1e-6
    dist, (iy, ix) = ndimage.distance_transform_edt(~chg, return_indices=True)
    ext = (~chg) & (dist <= EXT_PX)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).cuda()
    ratio, z0t = T(rat), T(z0)
    rat_e, z_e = T(rat[iy, ix]), T(z0[iy, ix])
    ext_t = torch.from_numpy(ext).cuda()
    u, v, ok, z = splat_pixels(g, f_d, cx, cy, W, H)
    N = z.shape[0]
    l1 = torch.arange(N, device=z.device) < N // 2
    zp, ze = z0t[v, u], z_e[v, u]
    rp = ratio[v, u]
    # same surface, or a splat the moved-back surface would now be behind (it must not poke through)
    # layer 1 follows its pixel only when it is ON that surface or behind it: a silhouette splat in front of its
    # pixel's surface (banana stem / tin rim over sky, 12/13) belongs to the object, not to the moved backdrop -- it
    # took the sky's ratio, was pushed back and the outline broke into notches when turning
    l1_own = l1 & ((z >= 0.94 * zp) | ~torch.from_numpy(chg).cuda()[v, u]) if L1_SURF else l1
    own = torch.where(l1_own | (~l1 & ((z <= 1.06 * zp) | (z <= 1.06 * zp * rp))), rp, torch.ones_like(z))
    closer = (z - ze).abs() / ze < (z - zp).abs() / zp
    r = torch.where(ext_t[v, u] & closer, rat_e[v, u], own)
    r = torch.where(ok, r, torch.ones_like(z))
    for reg, Dpl, rt in snaps:     # splat-level snap onto a fitted plane (whole object surface, no pixel split)
        regt, Dp = torch.from_numpy(reg).cuda(), T(Dpl)
        dp = Dp[v, u]
        sel = ok & regt[v, u] & (dp > 0) & ((z * dp - 1).abs() <= rt)
        # move by the pixel's surface ratio (plane / visible surface), not each splat exactly onto the plane: putting
        # layer 1 and the blurrier layer 2 at the SAME depth loses their order and layer 2 smears over the surface
        # (12/12 torii).  Layer 1 still lands on the plane; offsets behind it are kept.
        # ...but only where the pixel's visible surface IS on the plane: a rim splat seen over sky would take the sky's
        # ratio and fly toward the camera (12/13 wheel 'birds').  Elsewhere the splat goes onto the plane itself.
        # layer 1 always exactly on the plane (a clean rim); layer 2 keeps its offset behind the surface
        on_pl = ((zp * dp - 1).abs() <= rt) & ~l1
        if SNAP_MODE == "exact":
            on_pl = torch.zeros_like(on_pl)
        r = torch.where(sel, torch.where(on_pl, 1.0 / (dp * zp), 1.0 / (dp * z)), r)
    r = torch.nan_to_num(r, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.2, 5.0)
    return Gaussians3D(mean_vectors=(g.mean_vectors[0] * r[:, None])[None],
                       singular_values=(g.singular_values[0] * r[:, None])[None],
                       quaternions=g.quaternions, colors=g.colors, opacities=g.opacities), float((r != 1).float().mean())


def compress_occluders(g, objs, D, b, f_d, cx, cy):
    """S2b-1: a frame-cut near object turns at most 0.35 rad: push it back along the rays (shape kept)."""
    from sharp.utils.gaussians import Gaussians3D
    H, W = D.shape
    u, v, ok, z = splat_pixels(g, f_d, cx, cy, W, H)
    r = torch.ones_like(z)
    info = []
    for o in objs:
        if not o.get("occluder"):
            continue
        Dm = float(np.median(D[o["m_s"]]))
        if b * Dm <= 0.35:
            continue
        s = b * Dm / 0.35
        m = torch.from_numpy(o["m_s"]).cuda()
        sel = ok & m[v, u] & (z < 1.5 / Dm)
        r = torch.where(sel, torch.full_like(z, s), r)
        info.append({"obj": o["name"], "scale": round(s, 2)})
    if not info:
        return g, info
    return Gaussians3D(mean_vectors=(g.mean_vectors[0] * r[:, None])[None],
                       singular_values=(g.singular_values[0] * r[:, None])[None],
                       quaternions=g.quaternions, colors=g.colors, opacities=g.opacities), info


# ------------------------------------------------------------------------------------------------ M1 metric
def _project(X, E, f_d, cx, cy):
    Xc = X @ E[:3, :3].T + E[:3, 3]
    return np.stack([Xc[:, 0] / Xc[:, 2] * f_d + cx, Xc[:, 1] / Xc[:, 2] * f_d + cy], 1)


def m1_shapes(dbg, D_old, D_new, f_d, cx, cy, Es):
    """RMS (px, 1024 long side) of the constrained lines / ellipses re-fitted at the arc ends, before vs after."""
    H, W = D_old.shape
    out = {"lines_before": [], "lines_after": [], "ell_before": [], "ell_after": []}
    for ln in dbg["lines"]:
        x0, y0, x1, y1 = ln["seg"]
        Ln = np.hypot(x1 - x0, y1 - y0)
        dv = np.array([x1 - x0, y1 - y0]) / Ln
        nv = np.array([-dv[1], dv[0]])
        t = np.arange(0, Ln, 2.0)
        P = np.array([x0, y0])[None] + t[:, None] * dv[None] + ln["side"] * 1.5 * nv[None]
        P = np.clip(P, 0, [W - 1, H - 1])
        for key, Dm in (("lines_before", D_old), ("lines_after", D_new)):
            d = ndimage.map_coordinates(Dm, [P[:, 1], P[:, 0]], order=1)
            X = np.stack([(P[:, 0] - cx) / f_d, (P[:, 1] - cy) / f_d, np.ones(len(P))], 1) / np.maximum(d, 1e-9)[:, None]
            worst = 0.0
            for E in Es:
                q = _project(X, E, f_d, cx, cy)
                c = q - q.mean(0)
                s = np.linalg.svd(c, full_matrices=False)[1]
                worst = max(worst, float(s[-1] / np.sqrt(len(q))))
            out[key].append(worst)
    for el in dbg["ellipses"]:
        rim = np.asarray(el["rim"], float)
        if len(rim) < 10:
            continue
        cen = np.array(el["e"][:2])
        P = rim + 2.0 * (cen - rim) / np.maximum(np.linalg.norm(cen - rim, axis=1, keepdims=True), 1e-6)
        for key, Dm in (("ell_before", D_old), ("ell_after", D_new)):
            d = ndimage.map_coordinates(Dm, [P[:, 1], P[:, 0]], order=1)
            X = np.stack([(P[:, 0] - cx) / f_d, (P[:, 1] - cy) / f_d, np.ones(len(P))], 1) / np.maximum(d, 1e-9)[:, None]
            worst = 0.0
            for E in Es:
                q = _project(X, E, f_d, cx, cy).astype(np.float32)
                e = cv2.fitEllipse(q)
                (xc, yc), (A, B), ang = e
                a, b_ = A / 2, B / 2
                tt = np.radians(ang)
                dd = q - np.array([xc, yc])
                x = dd[:, 0] * np.cos(tt) + dd[:, 1] * np.sin(tt)
                y = -dd[:, 0] * np.sin(tt) + dd[:, 1] * np.cos(tt)
                r = np.abs(np.sqrt((x / a) ** 2 + (y / b_) ** 2) - 1) * np.sqrt(a * b_)
                worst = max(worst, float(np.sqrt(np.mean(r ** 2))))
            out[key].append(worst)
    summ = {}
    for k, v in out.items():
        summ[k] = {"n": len(v), "median": round(float(np.median(v)), 2) if v else None, "max": round(float(np.max(v)), 2) if v else None}
    return summ


# ------------------------------------------------------------------------------------------------ upright objects
GROW_SOFT = __import__("os").environ.get("L11_GROW", "0") == "1"   # 12/13: hand-apple dotted speckles, not adopted
CARRY_PX = int(__import__("os").environ.get("L11_CARRY", "16"))
LINE_SKIP_ORGANIC = __import__("os").environ.get("L11_LINEORG", "1") == "1"
L1_SURF = __import__("os").environ.get("L11_L1SURF", "1") == "1"
SNAP_MODE = "pixel"    # "exact": every snapped splat exactly on the plane (pre-12/12 behaviour, diagnostics only)
PLANE_SOLID = 0.9      # fraction of the closed band the plane snap really covers
UP_MIN_DEG = 3.0       # leans below this are left alone
UP_MAX_DEG = 50.0      # above this the 'upright' label or the mask is not trusted
UP_MAX_ORGANIC = 15.0  # a body really bends (sitting, leaning person/animal): only a small lean is SHARP's error


def straighten_upright(D, valid, objs, gaxis, f_d, cx, cy, b, log=print):
    """An object the VLM calls upright (pole, pipe, bottle, column, standing figure) must have its 3D axis along
    gravity: SHARP often leans it toward / away from the camera (wheel pipe: 35 deg), and a leaning axis swings on
    screen as the camera turns.  Per object: forward distance d = X.n_h (n_h = camera forward made horizontal) is fit
    as d0 + k h (h = height along gravity) on the object's own pixels (depth outliers = background bleed excluded);
    the lean k is removed about the object's base (its lowest 10 %), the relief around the fit is kept.  Applied only
    when the lean is 3..50 deg and the change is visible at the arc end (>= VIS_PX)."""
    H, W = D.shape
    g = np.asarray(gaxis, float)
    g = g / np.linalg.norm(g)
    if g[1] < 0:
        g = -g                                    # g points down (image +y)
    ez = np.array([0.0, 0.0, 1.0])
    nh = ez - (ez @ g) * g
    nh /= np.linalg.norm(nh)
    yy, xx = np.mgrid[0:H, 0:W]
    R = np.stack([(xx - cx) / f_d, (yy - cy) / f_d, np.ones((H, W))], -1)
    Dn = D.copy()
    rep = []
    for o in objs:
        if not o.get("upright") or o.get("support"):
            continue
        m0 = ndimage.binary_erosion(o["m_s"], iterations=2) & valid
        if m0.sum() < 200:
            continue
        ys = np.nonzero(m0)[0]
        if ys.max() - ys.min() < 0.08 * H:
            continue
        z = 1.0 / D
        zm = float(np.median(z[m0]))
        m = m0 & (np.abs(z - zm) < 0.15 * zm)
        X = R[m] * z[m][:, None]
        h, d = X @ g, X @ nh
        # robust line d = d0 + k h on height bins (medians), then Huber-like reweighting
        qs = np.quantile(h, np.linspace(0, 1, 11))
        hb, db = [], []
        for a_, b_ in zip(qs[:-1], qs[1:]):
            s = (h >= a_) & (h <= b_)
            if s.sum() >= 10:
                hb.append(np.median(h[s])); db.append(np.median(d[s]))
        if len(hb) < 4:
            continue
        k, d0 = np.polyfit(hb, db, 1)
        lean = float(np.degrees(np.arctan(abs(k))))
        h0 = float(np.quantile(h, 0.9))           # base: the lowest part stays where it is
        rho_all = (R[o["m_s"]] * z[o["m_s"]][:, None]) @ nh - (d0 + k * ((R[o["m_s"]] * z[o["m_s"]][:, None]) @ g))
        msk = o["m_s"] & valid & (np.abs(z - zm) < 0.25 * zm)
        Xm = R[msk] * z[msk][:, None]
        rho = Xm @ nh - (d0 + k * (Xm @ g))
        rho = np.clip(rho, -0.15 * zm, 0.15 * zm)
        dnew = d0 + k * h0 + rho
        rn = R[msk] @ nh
        znew = dnew / np.maximum(rn, 1e-6)
        Dnew = 1.0 / np.maximum(znew, 1e-6)
        vis = float(np.percentile(f_d * b * np.abs(Dnew - D[msk]), 95))
        lim = UP_MAX_ORGANIC if str(o.get("shape", "")) == "organic" else UP_MAX_DEG
        ok = UP_MIN_DEG <= lean <= lim and vis >= VIS_PX
        rep.append({"name": o["name"], "lean_deg": round(lean, 1), "vis_px": round(vis, 2), "applied": bool(ok)})
        if ok:
            Dn[msk] = Dnew
        del rho_all
    log(f"upright: {rep}")
    return Dn, rep
