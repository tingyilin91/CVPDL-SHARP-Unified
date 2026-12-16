"""L20 generation stages . Design: final/L20_INDEX.md.
B  border : canvas around the photo (input view), FLUX.1 Fill draws only the border (no LaMa agreement filter), SHARP
            lifts the canvas with depth = SHARP canvas depth x ratio field extended from the scene; only splats outside
            the photo rectangle are kept (0 deg unchanged).
C  sides  : per separated object a back layer (inflation: round cross-section from the medial radius, capped before the
            background), one oriented splat per pixel so the side wall is a continuous surface; its colour starts as the
            front colour and is refined by FLUX.1 Fill at +-SIDE_YAW (strength < 1, mask = where the back layer shows),
            projected back onto the back-layer splats.
"""
from __future__ import annotations

import gc
import math
import os
import time

import cv2
import numpy as np
import torch
from scipy import ndimage

import l20_obj as O
import l16_ldi as L16
from l14_genab import L, C12, Gaussians3D
from sharp.utils import linalg as SL

MX = float(os.environ.get("L20_MX", "0.40"))
MY = float(os.environ.get("L20_MY", "0.30"))
MX2 = float(os.environ.get("L20_MX2", "0.95"))     # second ring (outer border), fraction of the photo per side
MY2 = float(os.environ.get("L20_MY2", "0.60"))
SIDE_YAW = float(os.environ.get("L20_SIDE_YAW", "25"))
SIDE_STRENGTH = float(os.environ.get("L20_SIDE_STRENGTH", "0.65"))
REFINE = float(os.environ.get("L20_REFINE", "0"))   # R15: tile refine strength of the border (0 = off)
TILED = os.environ.get("L20_TILED", "0") == "1"        # R15: lift the border in native-resolution tiles
TILE, TOV = 1024, 160
ZMIN_B = float(os.environ.get("L20_BORDER_ZMIN", "0.8"))  # R16: border depth >= this x photo p1 depth (0 = off)
DEVIG = os.environ.get("L20_DEVIG", "1") == "1"      # R17: remove FLUX's outward vignette before harmonize
CORE = os.environ.get("L20_CORE", "0") == "1"
CORE_MAX = float(os.environ.get("L20_CORE_MAX", "0.12"))        # R17: object core sheet so inner gaps show the object, not the plate
VIG_FLOOR = float(os.environ.get("L20_VIG_FLOOR", "0.3"))
TONE_L = float(os.environ.get("L20_TONE_L", "0.5"))
SEAM_L = float(os.environ.get("L20_SEAM_L", "0.12"))
ROUND = {"organic", "round-solid", "cylinder", "sphere", "round"}
FLAT = {"box", "architecture"}
THIN = {"flat-round", "flat-rect", "thin"}


def render_np(g, d, E):
    col, al, dep = L.lf.render_full(g, O.Bz.K_of(d), E, d["W"], d["H"])
    un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
    col = torch.where((al > 0.3)[None], un, col)
    return (col.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8), al.cpu().numpy(), dep.cpu().numpy()


# ------------------------------------------------------------------------------------------------ B border
def canvas_prep(c):
    d = c["d"]
    img = d["img_s"]
    H, W = img.shape[:2]
    mx, my = round(MX * W), round(MY * H)
    can = cv2.copyMakeBorder(img, my, my, mx, mx, cv2.BORDER_REFLECT_101)
    mask = np.ones(can.shape[:2], bool)
    mask[my + 4:my + H - 4, mx + 4:mx + W - 4] = False
    sides = (d.get("parse") or {}).get("sides", {}) if isinstance(d.get("parse"), dict) else {}
    where = ", ".join(f"{v} on the {k}" if k in ("left", "right") else f"{v} {'above' if k == 'top' else 'below'}"
                      for k, v in sides.items() if v)
    prompt = ("natural photograph, seamless continuation of the same scene beyond the frame"
              + (f": {where}" if where else "") + ". same lighting, same camera, sharp focus, no new objects.")
    c["can"] = dict(img=can, mask=mask, mx=mx, my=my, prompt=prompt)


def _lift_ring(c, sharp, can, ox, oy, Zknown, inner, can_tone=None):
    """SHARP lift of a canvas whose photo origin is at (ox, oy); depth = SHARP canvas depth x ratio field extended
    from the known depth (Zknown, canvas-sized, nan = unknown); keep only splats outside the inner rectangle."""
    d = c["d"]
    Hc, Wc = can.shape[:2]
    dc = dict(d, W=Wc, H=Hc, cx=d["cx"] + ox, cy=d["cy"] + oy)
    gm = L.core.predict(sharp, can, d["f_d"], cx=dc["cx"], cy=dc["cy"])
    Am, Zm = O.render0(gm, dc)
    del gm
    okm = np.isfinite(Zm) & (Zm > 1e-3) & (Am > 0.5)
    known = np.isfinite(Zknown) & okm
    r = np.where(known, Zknown / np.where(okm, Zm, 1.0), 1.0)
    rf = O.harmonic(r, known, ~known)
    Zc = np.where(okm, Zm * rf, np.nan)
    Zc = np.where(np.isfinite(Zknown), Zknown, Zc)
    bad = ~np.isfinite(Zc) | (Zc <= 1e-3)
    if bad.any():
        ii = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        Zc = Zc[ii[0], ii[1]]
    Z0 = c["Z0"]
    za = c.get("zanchor") or float(np.percentile(Z0[np.isfinite(Z0) & (Z0 > 1e-3)], 1))
    y0, x0, h0, w0 = inner
    rect = np.zeros((Hc, Wc), bool)
    rect[y0:y0 + h0, x0:x0 + w0] = True
    if ZMIN_B > 0:     # R16: invented content is never nearer than the nearest real content (orbit camera passes by it)
        Zc = np.where(rect, Zc, np.maximum(Zc, ZMIN_B * za))
    gk = L16.predict_injected_snapped(sharp, can, d["f_d"], dc["cx"], dc["cy"], Zc.astype(np.float32), z_min_anchor=za)
    u, v, z, inb = O.proj(gk, dc)
    keep = inb & ~torch.from_numpy(rect).cuda()[v, u]
    if ZMIN_B > 0:
        keep &= z >= (ZMIN_B - 0.1) * za
    if can_tone is not None:         # R07: tone changes colour only, never the lifted geometry
        dl = torch.from_numpy((O._lin(can_tone) - O._lin(can)).astype(np.float32)).cuda()
        uu, vv = u.clamp(0, Wc - 1), v.clamp(0, Hc - 1)
        col = gk.colors[0]
        col[keep] = (col[keep] + dl[vv[keep], uu[keep]]).clamp(min=0.0)
    return O.sub(gk, keep), Zc, int(keep.sum())


def devignette(f, rect, ref, lp, dist, y0, x0, H, W, nb=24, gmax=2.5):
    """R17: FLUX Fill darkens what it extends (photographic vignette, compounding over rings). Per side of the photo,
    the median ratio lowpass(generated)/lowpass(photo-edge membrane) per distance bin, made non-increasing outward and
    capped at 1, is the systematic falloff; divide it out as an RGB gain. Local dark content keeps its contrast."""
    Hc, Wc = rect.shape
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    sides = np.stack([x0 - xx, xx - (x0 + W - 1), y0 - yy, yy - (y0 + H - 1)], 0)
    lab = np.argmax(sides, 0)
    Lf = lp(f).mean(-1)
    Lr = lp(ref).mean(-1)
    ratio = Lf / np.maximum(Lr, 4.0)
    out = ~rect
    edges = np.linspace(0, dist[out].max() + 1, nb + 1)
    b = np.clip(np.digitize(dist, edges) - 1, 0, nb - 1)
    gain = np.ones((Hc, Wc), np.float32)
    profs = []
    for k in range(4):
        sel = out & (lab == k)
        if sel.sum() < 100:
            profs.append(None)
            continue
        pr, last = np.ones(nb), 1.0
        for i in range(nb):
            m = sel & (b == i)
            last = float(np.median(ratio[m])) if m.sum() > 50 else last
            pr[i] = last
        pr = np.minimum(np.minimum.accumulate(pr), 1.0)
        gain[sel] = 1.0 / np.maximum(pr[b[sel]], VIG_FLOOR)
        profs.append(round(float(pr[-1]), 2))
    gain = cv2.GaussianBlur(gain, (0, 0), 0.02 * max(Hc, Wc))
    w = np.clip(dist / 6.0, 0, 1)
    g = 1.0 + w * (gain - 1.0)
    # low frequency fully corrected (gain up to 1/0.12), detail amplified at most gmax (no noise blow-up)
    lo_f = lp(f)
    gh = np.minimum(g, gmax)
    f2 = np.clip(lo_f * g[..., None] + (f - lo_f) * gh[..., None], 0, 255)
    f2[rect] = f[rect]
    return f2, profs


def harmonize(can, y0, x0, H, W, ref_img=None, inner=None, c=None):
    """Border low frequency follows the membrane extension of the background (plate) edge colours; FLUX keeps the
    detail (R07). R09: then remove the residual steps at the photo edge and at the ring-1/ring-2 joint (seam_fix)."""
    Hc, Wc = can.shape[:2]
    c = {} if c is None else c
    rect = np.zeros((Hc, Wc), bool)
    rect[y0:y0 + H, x0:x0 + W] = True
    f = can.astype(np.float32)
    fr = f.copy()
    if ref_img is not None:          # R07: background-only reference (objects removed) so edge objects are not copied
        fr[y0:y0 + H, x0:x0 + W] = ref_img.astype(np.float32)
    ref = np.stack([O.harmonic(fr[..., k] + 1.0, rect, ~rect, scale=8) - 1.0 for k in range(3)], -1)
    sig = 0.06 * max(Hc, Wc)
    s8 = 8
    small = lambda a: cv2.resize(a, (Wc // s8, Hc // s8), interpolation=cv2.INTER_AREA)
    lp = lambda a: cv2.resize(cv2.GaussianBlur(small(a), (0, 0), sig / s8), (Wc, Hc), interpolation=cv2.INTER_LINEAR)
    dist = ndimage.distance_transform_edt(~rect)
    if DEVIG:
        f, c["devig"] = devignette(f, rect, ref, lp, dist, y0, x0, H, W)
    corr = lp(ref) - lp(f)
    w = (np.clip(dist / 6.0, 0, 1) * np.exp(-dist / (TONE_L * max(H, W))))[..., None]
    out = np.clip(f + w * corr, 0, 255)
    out[rect] = f[rect]
    if inner is not None:
        r1 = np.zeros((Hc, Wc), bool)
        iy, ix, ih, iw = inner
        r1[iy:iy + ih, ix:ix + iw] = True
        out = seam_fix(out, r1, lam=SEAM_L * max(H, W))
    out = seam_fix(out, rect, lam=SEAM_L * max(H, W))
    out[rect] = f[rect]
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _nblur(f, m, sig):
    mf = m.astype(np.float32)
    den = cv2.GaussianBlur(mf, (0, 0), sig)[..., None]
    return cv2.GaussianBlur(f * mf[..., None], (0, 0), sig) / np.maximum(den, 1e-4)


def seam_fix(f, inside, lam=80.0, band=6, sig=16.0):
    """R09: remove the tone step across the boundary of `inside`: step = (inside band mean - outside band mean),
    smoothed along the boundary, taken at the nearest inside pixel, added outside with exp(-d/lam) decay.
    Only the outside changes; content and detail are untouched."""
    f = f.astype(np.float32)
    d_in = ndimage.distance_transform_edt(inside)
    d_out, idx = ndimage.distance_transform_edt(~inside, return_indices=True)
    b_in = inside & (d_in <= band)
    b_out = ~inside & (d_out <= band)
    step = _nblur(f, b_in, sig) - _nblur(f, b_out, sig)
    st = step[idx[0], idx[1]]
    corr = st * np.exp(-d_out / lam)[..., None]
    out = f.copy()
    out[~inside] += corr[~inside]
    return out


@torch.no_grad()
def tiled_lift(c, sharp, can, can_tone, Zc, ox, oy):
    """R15 (idea: recursive SHARP at the exact focal, as in an iterative-inpainting variant): lift the whole border canvas in
    native-resolution tiles with the depth already solved for the full canvas, so border splats are as dense as the
    photo's (one 1536^2 pass over a ~3x photo-wide canvas made them ~3x coarser -> blur)."""
    d = c["d"]
    H, W = d["H"], d["W"]
    Hc, Wc = can.shape[:2]
    za = c.get("zanchor") or float(np.percentile(c["Z0"][np.isfinite(c["Z0"]) & (c["Z0"] > 1e-3)], 1))
    dl_full = (O._lin(can_tone) - O._lin(can)).astype(np.float32)
    out, n = [], 0
    for (y, x, h, w) in _tiles(Hc, Wc):
        photo = np.zeros((h, w), bool)
        py0, px0 = oy - y, ox - x
        photo[max(0, py0):max(0, min(h, py0 + H)), max(0, px0):max(0, min(w, px0 + W))] = True
        if photo.all():
            continue
        dc = dict(d, W=w, H=h, cx=d["cx"] + px0, cy=d["cy"] + py0)
        gk = L16.predict_injected_snapped(sharp, np.ascontiguousarray(can[y:y + h, x:x + w]), d["f_d"], dc["cx"],
                                          dc["cy"], Zc[y:y + h, x:x + w].astype(np.float32), z_min_anchor=za)
        u, v, z, inb = O.proj(gk, dc)
        # core of the tile (half the overlap on inner sides) -> every canvas pixel is owned by exactly one tile
        core = np.zeros((h, w), bool)
        cy0 = 0 if y == 0 else TOV // 2
        cx0 = 0 if x == 0 else TOV // 2
        cy1 = h if y + h >= Hc else h - TOV // 2
        cx1 = w if x + w >= Wc else w - TOV // 2
        core[cy0:cy1, cx0:cx1] = True
        keep = inb & torch.from_numpy(core & ~photo).cuda()[v, u]
        dl = torch.from_numpy(dl_full[y:y + h, x:x + w]).cuda()
        col = gk.colors[0]
        col[keep] = (col[keep] + dl[v[keep], u[keep]]).clamp(min=0.0)
        out.append(O.sub(gk, keep))
        n += int(keep.sum())
        del gk
    return O.cat(*out), n


def border_lift(c, sharp):
    d = c["d"]
    cv = c["can"]
    H, W = d["H"], d["W"]
    mx, my = cv["mx"], cv["my"]
    can = cv.get("gen_raw", cv["gen"])
    Hc, Wc = can.shape[:2]
    Z0, A0 = c["Z0"], c["A0"]
    Zk = np.full((Hc, Wc), np.nan, np.float64)
    Zk[my:my + H, mx:mx + W] = np.where((A0 > 0.5) & np.isfinite(Z0) & (Z0 > 1e-3), Z0, np.nan)
    g1, Zc1, n1 = _lift_ring(c, sharp, can, mx, my, Zk, (my, mx, H, W), cv["gen"])
    parts, info = [g1], dict(ring1=n1)
    c2 = c.get("can2")
    if c2 is not None:
        dy, dx = c2["dy"], c2["dx"]
        Zk2 = np.full(c2["gen"].shape[:2], np.nan, np.float64)
        Zk2[dy:dy + Hc, dx:dx + Wc] = Zc1
        g2, Zc2, n2 = _lift_ring(c, sharp, c2.get("gen_raw", c2["gen"]), mx + dx, my + dy, Zk2, (dy, dx, Hc, Wc),
                                 c2["gen"])
        parts.append(g2)
        info["ring2"] = n2
        if TILED:
            gt, nt = tiled_lift(c, sharp, c2.get("gen_raw", c2["gen"]), c2["gen"], Zc2, mx + dx, my + dy)
            parts, info = [gt], dict(tiled=nt, ring1_old=n1, ring2_old=n2)
    c["g_border"] = O.cat(*parts)
    c.setdefault("info", {})["border_pts"] = info


# ------------------------------------------------------------------------------------------------ C back layer
def _backproject(d, xs, ys, z):
    return np.stack([(xs - d["cx"]) / d["f_d"] * z, (ys - d["cy"]) / d["f_d"] * z, z], -1)


def back_layer_one(d, g2, o, Zp, union=None):
    """Try 2: smoothed front depth, back layer only in a band near the silhouette, sub-pixel samples along the inward
    normal where the wall is steep (continuity from density, not from stretched splats), small round splats."""
    m = ndimage.binary_opening(o["m_s"], iterations=1)
    if m.sum() < 200:
        return None, dict(skip="small")
    F = O.front_depth_raw(g2, d, ndimage.binary_dilation(m, iterations=1))
    # try 3: only the object's own front depth (edge pixels SHARP gave to the background are not object)
    fin = m & np.isfinite(F) & (F > 1e-3)
    zm = float(np.median(F[fin])) if fin.any() else 1.0
    Fm = ndimage.median_filter(np.where(np.isfinite(F), F, zm), 9)
    own = fin & (F > 0.7 * zm) & (F < 1.3 * zm) & (np.abs(F - Fm) < 0.12 * Fm)
    if own.sum() < 100:
        return None, dict(skip="no own depth")
    ii = ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True)
    F = F[ii[0], ii[1]]
    Fs = ndimage.gaussian_filter(ndimage.median_filter(F, 5), 1.5)
    dt = ndimage.distance_transform_edt(m)
    ridge = m & (dt >= ndimage.maximum_filter(dt, 3) - 0.5) & (dt >= 2)
    if not ridge.any():
        return None, dict(skip="no ridge")
    _, (iy, ix) = ndimage.distance_transform_edt(~ridge, return_indices=True)
    R = np.maximum(dt[iy, ix], dt)
    shape = o.get("shape", "organic")
    kind = "flat" if shape in FLAT else ("thin" if shape in THIN else "round")
    cap_thin = 0.15 * dt.max()

    def prof(sv, Rv):
        if kind == "flat":
            return 2 * Rv * np.ones_like(sv)
        t = 2 * np.sqrt(np.clip(2 * Rv * sv - sv ** 2, 0, None))
        return np.minimum(t, cap_thin) if kind == "thin" else t

    lim = np.clip(0.5 * R, 4, 40)
    if union is not None:            # R06: only along true silhouettes (edges against background, not other objects)
        bg = ~ndimage.binary_dilation(union, iterations=2)
        dt_bg = ndimage.distance_transform_edt(~bg)
        band = m & own & (dt >= 0.5) & (dt <= lim) & (dt_bg <= lim + 2)
    else:
        band = m & own & (dt >= 0.5) & (dt <= lim)
    ys, xs = np.nonzero(band)
    if len(ys) < 50:
        return None, dict(skip="no band")
    gy, gx = np.gradient(ndimage.gaussian_filter(dt, 1.0))
    gn = np.hypot(gx, gy) + 1e-9
    nx, ny = gx[ys, xs] / gn[ys, xs], gy[ys, xs] / gn[ys, xs]          # inward normal
    dtp, Rp, Fp, Zpp = dt[ys, xs], R[ys, xs], Fs[ys, xs], Zp[ys, xs]
    steps = np.clip(np.ceil(np.abs(prof(dtp + 0.5, Rp) - prof(np.maximum(dtp - 0.5, 0), Rp))), 1, 8).astype(int)
    pts, cols, pix_l = [], [], []
    lin = O._lin(d["img_s"])
    for k in range(int(steps.max())):
        sel = steps > k
        off = -0.5 + (k + 0.5) / steps[sel]
        sv = np.maximum(dtp[sel] + off, 0)
        xq, yq = xs[sel] + off * nx[sel], ys[sel] + off * ny[sel]
        Fq = Fp[sel]
        Z = Fq + prof(sv, Rp[sel]) * Fq / d["f_d"]
        Z = np.maximum(np.minimum(Z, 0.97 * Zpp[sel]), Fq * 1.005)
        pts.append(_backproject(d, xq, yq, Z))
        cols.append(lin[ys[sel], xs[sel]])
        pix_l.append(Z / d["f_d"])
    sv_l = [0.75 * p for p in pix_l]
    n_core = 0
    if CORE and kind == "round":     # R17 try 3: organic bodies only; try 2: stitch depth steps INSIDE the silhouette (a curtain from the near to the far side of each
        # step, object colours) so a rotation never opens a gap onto the plate; nothing is placed off the front surface
        inner = ndimage.binary_erosion(m, iterations=1)
        lo = ndimage.minimum_filter(Fs, size=5)
        hi = ndimage.maximum_filter(Fs, size=5)
        stp = inner & ((hi - lo) > 0.015 * Fs) & ((hi - lo) < CORE_MAX * lo)   # small self-occlusion steps only
        cy_, cx_ = np.nonzero(stp)
        if len(cy_):
            l0, h0 = lo[cy_, cx_], hi[cy_, cx_]
            k = np.clip(np.ceil((h0 - l0) / (h0 / d["f_d"]) / 1.5), 1, 16).astype(int)
            med = O._lin(cv2.medianBlur(np.ascontiguousarray(d["img_s"]), 7))
            for j in range(int(k.max())):
                sel = k > j
                Zc = l0[sel] + (h0[sel] - l0[sel]) * (j + 1) / (k[sel] + 1)
                pts.append(_backproject(d, cx_[sel].astype(np.float64), cy_[sel].astype(np.float64), Zc))
                cols.append(med[cy_[sel], cx_[sel]])
                pix_l.append(Zc / d["f_d"])
                sv_l.append(0.9 * Zc / d["f_d"])
                n_core += int(sel.sum())
    P = np.concatenate(pts)
    C = np.concatenate(cols)
    pix = np.concatenate(pix_l)
    svv = np.concatenate(sv_l)
    ok = np.isfinite(P).all(1)
    P, C, pix, svv = P[ok], C[ok], pix[ok], svv[ok]
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).cuda()
    n = len(P)
    q = torch.zeros(1, n, 4, device="cuda")
    q[..., 0] = 1.0
    gs = Gaussians3D(mean_vectors=T(P)[None], singular_values=T(np.repeat(svv[:, None], 3, 1))[None],
                     quaternions=q, colors=T(C)[None], opacities=torch.full((1, n), 0.98, device="cuda"))
    return gs, dict(kind=kind, pts=n, core=n_core, band_px=int(len(ys)), R_med=round(float(np.median(Rp)), 1),
                    sub_med=float(np.median(steps)))


def back_layers(c):
    d = c["d"]
    out, info = [], {}
    for o in c["sel"]:
        gs, inf = back_layer_one(d, c["g2"], o, c["Zp"], c.get("union"))
        info[o["name"]] = inf
        if gs is not None:
            out.append(gs)
    c["g_back"] = O.cat(*out) if out else None
    c.setdefault("info", {})["back"] = info


def side_prep(c):
    """Render the side views and the area where the back layer is the visible surface."""
    d = c["d"]
    c["sides"] = []
    if c.get("g_back") is None:
        return
    g_all = O.cat(c["g_out"], c["g_back"])
    for yaw in (-SIDE_YAW, SIDE_YAW):
        E = C12.cam_2d(d["P"], yaw, 0.0, 0.0)
        im, A, Z = render_np(g_all, d, E)
        _, As, Zs = render_np(c["g_back"], d, E)
        vis = (As > 0.5) & (Zs <= Z * 1.01)
        vis = ndimage.binary_opening(vis, iterations=1)
        lab, n = ndimage.label(vis)
        if n:
            sz = ndimage.sum(vis, lab, range(1, n + 1))
            vis = np.isin(lab, np.nonzero(sz >= 30)[0] + 1)
        if vis.sum() < 50:
            continue
        c["sides"].append(dict(yaw=yaw, E=E, im=im, Z=Z, mask=vis))


def _tiles(Hc, Wc, tile=TILE, ov=TOV):
    def starts(n):
        if n <= tile:
            return [0]
        k = math.ceil((n - ov) / (tile - ov))
        return [round(i * (n - tile) / (k - 1)) for i in range(k)]
    return [(y, x, min(tile, Hc), min(tile, Wc)) for y in starts(Hc) for x in starts(Wc)]


def refine_tiles(gen, can, mask, emb, strength=REFINE, seed=7):
    """R15: FLUX re-draws the border at native resolution, tile by tile (low strength keeps the layout, adds detail).
    The ring generation runs at ~0.5 px per canvas px, so its detail is upsampled; this restores photo-like grain."""
    Hc, Wc = mask.shape
    acc = np.zeros((Hc, Wc, 3), np.float32)
    wsum = np.zeros((Hc, Wc), np.float32)
    for i, (y, x, h, w) in enumerate(_tiles(Hc, Wc)):
        mk = mask[y:y + h, x:x + w]
        if mk.mean() < 0.02:
            continue
        out = gen.fill(np.ascontiguousarray(can[y:y + h, x:x + w]), mk, emb, long=TILE, steps=20, guidance=30.0,
                       seed=seed + i, strength=strength)
        yy = np.minimum(np.arange(h) + 1, h - np.arange(h))[:, None]
        xx = np.minimum(np.arange(w) + 1, w - np.arange(w))[None, :]
        wt = np.clip(np.minimum(yy, xx) / (TOV / 2), 0.05, 1.0).astype(np.float32)
        acc[y:y + h, x:x + w] += out.astype(np.float32) * wt[..., None]
        wsum[y:y + h, x:x + w] += wt
    hit = wsum > 0
    res = can.copy()
    res[hit] = (acc[hit] / wsum[hit, None]).round().clip(0, 255).astype(np.uint8)
    res[~mask] = can[~mask]
    return res


def flux_batch(cs):
    """One FLUX.1 Fill session: borders (strength 1) and object sides (strength SIDE_STRENGTH)."""
    prompts = {}
    for s, c in cs.items():
        prompts[f"{s}|border"] = c["can"]["prompt"]
        if c.get("sides"):
            names = ", ".join(o["name"] for o in c["sel"])
            prompts[f"{s}|side"] = (f"{names}, seen slightly from the side. natural photograph, same object, same "
                                    f"material, same lighting, continuous surface texture.")
    import l20_plate as PL
    embs = L.F1.embed(prompts)
    gen = __import__("l20_fp4").get()
    for s, c in cs.items():
        t0 = time.time()
        cv = c["can"]
        g1 = gen.fill(np.ascontiguousarray(cv["img"]), cv["mask"], embs[f"{s}|border"], long=1280, steps=20,
                      guidance=30.0, seed=0)
        # tone: photo - FLUX measured inside the photo rectangle, spread smoothly into the border; photo pasted back
        g1 = PL.drift_fix(g1, cv["img"], cv["mask"], sigma=48.0, tol=80.0, feather=6)
        H, W = c["d"]["H"], c["d"]["W"]
        g1[cv["my"]:cv["my"] + H, cv["mx"]:cv["mx"] + W] = c["d"]["img_s"]
        cv["gen"] = g1
        if MX2 > MX or MY2 > MY:
            dx, dy = round((MX2 - MX) * W), round((MY2 - MY) * H)
            h1, w1 = g1.shape[:2]
            can2 = cv2.copyMakeBorder(g1, dy, dy, dx, dx, cv2.BORDER_REFLECT_101)
            m2 = np.ones(can2.shape[:2], bool)
            m2[dy + 4:dy + h1 - 4, dx + 4:dx + w1 - 4] = False
            g2 = gen.fill(np.ascontiguousarray(can2), m2, embs[f"{s}|border"], long=1536, steps=20, guidance=30.0,
                          seed=1)
            g2 = PL.drift_fix(g2, can2, m2, sigma=64.0, tol=80.0, feather=6)
            g2[dy:dy + h1, dx:dx + w1] = g1
            if REFINE > 0:
                nb = np.ones(g2.shape[:2], bool)
                nb[dy + cv["my"]:dy + cv["my"] + H, dx + cv["mx"]:dx + cv["mx"] + W] = False
                g2 = refine_tiles(gen, g2, nb, embs[f"{s}|border"])
                g1 = g2[dy:dy + h1, dx:dx + w1].copy()
                cv["gen"] = g1
            ref = c.get("plate")
            g2h = harmonize(g2, dy + cv["my"], dx + cv["mx"], H, W, ref, inner=(dy, dx, h1, w1), c=c.setdefault("info", {}))
            cv["gen_raw"] = g2[dy:dy + h1, dx:dx + w1].copy()
            cv["gen"] = g2h[dy:dy + h1, dx:dx + w1].copy()
            c["can2"] = dict(gen=g2h, gen_raw=g2, dx=dx, dy=dy)
        else:
            cv["gen_raw"] = g1
            cv["gen"] = harmonize(g1, cv["my"], cv["mx"], H, W, c.get("plate"), c=c.setdefault("info", {}))
        c["t_border"] = time.time() - t0
        t0 = time.time()
        for v in c.get("sides", []):
            v["gen"] = gen.fill(np.ascontiguousarray(v["im"]), ndimage.binary_dilation(v["mask"], iterations=1),
                                embs[f"{s}|side"], long=1024, steps=20, guidance=30.0, seed=0, strength=SIDE_STRENGTH)
        c["t_side"] = time.time() - t0
    gen.release()
    del gen
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def recolor(c):
    """Generated side colours -> back-layer splats visible in that view (averaged over views)."""
    gb = c.get("g_back")
    if gb is None or not c.get("sides"):
        return
    d = c["d"]
    Pw = gb.mean_vectors[0]
    N = Pw.shape[0]
    acc = torch.zeros(N, 3, device="cuda")
    wsum = torch.zeros(N, device="cuda")
    K = O.Bz.K_of(d)
    for v in c["sides"]:
        if "gen" not in v:
            continue
        E = v["E"]
        pc = Pw @ E[:3, :3].T + E[:3, 3]
        z = pc[:, 2]
        uu = (K[0, 0] * pc[:, 0] / z.clamp(min=1e-4) + K[0, 2]).round().long()
        vv = (K[1, 1] * pc[:, 1] / z.clamp(min=1e-4) + K[1, 2]).round().long()
        inb = (z > 1e-3) & (uu >= 0) & (uu < d["W"]) & (vv >= 0) & (vv < d["H"])
        uc, vc = uu.clamp(0, d["W"] - 1), vv.clamp(0, d["H"] - 1)
        Zt = torch.from_numpy(v["Z"].astype(np.float32)).cuda()
        Mt = torch.from_numpy(v["mask"]).cuda()
        vis = inb & Mt[vc, uc] & (z <= Zt[vc, uc] * 1.015)
        G = torch.from_numpy(O._lin(v["gen"]).astype(np.float32)).cuda()
        acc[vis] += G[vc[vis], uc[vis]]
        wsum[vis] += 1
    col = gb.colors[0].clone()
    hit = wsum > 0
    col[hit] = acc[hit] / wsum[hit, None]
    c["g_back"] = Gaussians3D(gb.mean_vectors, gb.singular_values, gb.quaternions, col[None], gb.opacities)
    c["info"]["side_recolored"] = int(hit.sum())
