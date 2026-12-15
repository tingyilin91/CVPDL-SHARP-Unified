"""L11 S5-S7: per-layer completion of the predicted reveal, depth = the layer behind, tiled SHARP lift.

Proven pieces from L10 are kept (LaMa at work resolution + a native sub-pass; FLUX SDEdit only on the out-of-frame
margins, strength 0.92; tiles of aspect <= 1.3 with their own principal point; exact pull to the target depth).
New in L11: the inpainter never sees any named object (whole SAM masks removed, dilated by the blur radius) nor the
near side next to a reveal, so no subject colour can leak into the background (avoids ghosting).
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

import l8_layers as L
import l11_geom as GEO
import l11_reveal as RV
from sharp.utils.gaussians import Gaussians3D


def fill_mask(reveal, objs, Dn, Dbg, valid, f_d, b, pad_x, pad_y):
    Hc, Wc = Dbg.shape
    H, W = Dn.shape
    pads = np.ones((Hc, Wc), bool)
    pads[pad_y:pad_y + H, pad_x:pad_x + W] = False
    objm = np.zeros((H, W), bool)
    for o in objs:
        if not o.get("support"):
            objm |= o["m_s"]
    objm = ndimage.binary_dilation(objm, iterations=4)
    fg = np.zeros((Hc, Wc), bool)
    fg[pad_y:pad_y + H, pad_x:pad_x + W] = ((Dn - Dbg[pad_y:pad_y + H, pad_x:pad_x + W]) * f_d * b >= 1.0) | objm | ~valid
    zone = ndimage.binary_dilation(reveal, iterations=24)
    M = reveal | pads | (zone & fg)
    obj_c = np.zeros((Hc, Wc), bool)
    obj_c[pad_y:pad_y + H, pad_x:pad_x + W] = objm
    return M | obj_c, pads


def inpaint(canvas, M, pads, pad_x, pad_y, H, W, prompt, use_flux, release, restore, log):
    lam = L.inp.lama_inpaint(canvas, M, max_side=1024)
    y0, y1, x0, x1 = max(0, pad_y - 32), min(canvas.shape[0], pad_y + H + 32), max(0, pad_x - 32), min(canvas.shape[1], pad_x + W + 32)
    sub = np.ascontiguousarray(lam[y0:y1, x0:x1]).copy()
    subm = M[y0:y1, x0:x1].copy()
    subm[:32] = subm[-32:] = False
    subm[:, :32] = subm[:, -32:] = False
    if subm.any():
        sl = L.inp.lama_inpaint(sub, subm, max_side=max(sub.shape[:2]))
        lam = lam.copy()
        lam[y0:y1, x0:x1][subm] = sl[subm]
    if not use_flux or not pads.any():
        return lam, 0
    release()
    emb = L.F1.embed({"bg": prompt})["bg"]
    gen = L.F1.Fill()
    fx = lam.copy()
    lab, nl = ndimage.label(pads & M)
    nreg = 0
    for k in range(1, nl + 1):
        rm = lab == k
        if rm.sum() < 0.002 * rm.size:
            continue
        ys, xs = np.nonzero(rm)
        h_, w_ = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        nt = max(1, int(np.ceil(max(h_, w_) / 1100)))
        for t in range(nt):
            sm = rm.copy()
            if nt > 1:
                if h_ >= w_:
                    a, b_ = ys.min() + t * h_ // nt, ys.min() + (t + 1) * h_ // nt
                    sm[:a] = False; sm[b_:] = False
                else:
                    a, b_ = xs.min() + t * w_ // nt, xs.min() + (t + 1) * w_ // nt
                    sm[:, :a] = False; sm[:, b_:] = False
            if not sm.any():
                continue
            out = L.fill_crop(gen, fx, sm, emb, strength=0.92, seed=0, cap=1280, margin=0.25, steps=18, guidance=30.0)
            fx[sm] = out[sm]
        nreg += 1
    gen.release()
    del gen
    torch.cuda.empty_cache()
    L._trim()
    restore()
    fx = L.match_local_lab(fx, lam, pads & M)
    return np.where(pads[..., None], fx, lam), nreg


BORDER_IN = 6


def lift_reveal(model, comp, Dbg, reveal, f, S, cxd, cyd, pad_x, pad_y, Dn=None):
    """Tiled SHARP lift of the completed canvas; keep first-layer splats on the reveal, pulled exactly onto 1/Dbg.
    With Dn: also the photo's own BORDER_IN-px frame band (at its own depth) -- it replaces SHARP's frame-border
    splats, which are stretched outward (smear) or, capped, show as dots in front of the margin fill."""
    Hc, Wc = Dbg.shape
    Dt = Dbg.copy()
    Ufull = ndimage.binary_dilation(reveal, iterations=2)
    if Dn is not None:
        H, W = Dn.shape
        band = np.zeros((Hc, Wc), bool)
        band[pad_y:pad_y + H, pad_x:pad_x + W] = True
        band[pad_y + BORDER_IN:pad_y + H - BORDER_IN, pad_x + BORDER_IN:pad_x + W - BORDER_IN] = False
        inner = np.zeros((Hc, Wc), bool)
        inner[pad_y:pad_y + H, pad_x:pad_x + W] = True
        Dc = np.zeros((Hc, Wc), np.float32)
        Dc[pad_y:pad_y + H, pad_x:pad_x + W] = Dn
        Dt = np.where(band & ~reveal, Dc, Dt)
        Ufull |= band
    Ztgt = torch.from_numpy(1.0 / np.maximum(Dt, 1e-4)).float().cuda()
    cyc = (cyd + pad_y) / S
    tw = int(1.3 * Hc)
    ntile = max(1, int(np.ceil(Wc / tw)))
    ov = 48
    adds = []
    for ti in range(ntile):
        c0, c1 = ti * Wc // ntile, (ti + 1) * Wc // ntile
        if not Ufull[:, c0:c1].any():
            continue
        x0t, x1t = max(0, c0 - ov), min(Wc, c1 + ov)
        tile = np.ascontiguousarray(comp[:, x0t:x1t])
        tfull = np.asarray(Image.fromarray(tile).resize((round((x1t - x0t) / S), round(Hc / S)), Image.LANCZOS))
        Zt = Ztgt[:, x0t:x1t].contiguous()
        gl = L.lift_aligned(model, tfull, f, (cxd + pad_x - x0t) / S, cyc, Zt, exact_blend=1.0)
        zl, n = L.zgrid(gl)
        core = np.zeros((Hc, x1t - x0t), bool)
        core[:, c0 - x0t:c1 - x0t] = True
        Um = L.gridm(Ufull[:, x0t:x1t] & core, n)
        N = gl.mean_vectors.shape[1]
        cell = torch.arange(N, device="cuda") % (n * n)
        lay1 = torch.arange(N, device="cuda") < n * n
        keep = Um.flatten()[cell] & lay1
        if not keep.any():
            continue
        gt = L.lf.subset(gl, torch.nonzero(keep)[:, 0])
        tgt = F.interpolate(Zt[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0].flatten()
        ratio = (tgt[cell[keep]] / gt.mean_vectors[0, :, 2].clamp(min=1e-4)).clamp(0.2, 5.0)
        adds.append(L.scale_g(gt, ratio))
        del gl
    if not adds:
        return None
    g = adds[0]
    for a in adds[1:]:
        g = L.lf.concat(g, a)
    return g


def drop_hidden_guesses(G, reveal, pad_x, pad_y, f_d, cx, cy, W, H, border=None):
    """SHARP's own second-layer guesses inside the in-frame reveal (behind their pixel's first layer) are the smears:
    drop them -- the lifted completion replaces them."""
    n = int(round((G.mean_vectors.shape[1] // 2) ** 0.5))
    zw, _ = L.zgrid(G)
    N = G.mean_vectors.shape[1]
    cell = torch.arange(N, device="cuda") % (n * n)
    Rin = ndimage.binary_dilation(reveal, iterations=1)[pad_y:pad_y + H, pad_x:pad_x + W]
    Sm = L.gridm(Rin, n)
    l2 = torch.arange(N, device="cuda") >= n * n
    behind = G.mean_vectors[0, :, 2] > 1.06 * zw.flatten()[cell]
    drop = Sm.flatten()[cell] & l2 & behind
    if border is not None:
        drop = drop | border
    return L.lf.subset(G, torch.nonzero(~drop)[:, 0]), int(drop.sum())


def guesses_behind(G, region):
    """SHARP's second-layer splats behind their pixel's first layer, on pixels of `region` (H x W): behind a named
    object / the near side of a step.  SHARP copies the foreground colour there (12/13 hand-apple: a pale hand-shaped
    ghost covered the disocclusion, so it was never predicted as reveal and the wall fill never replaced it)."""
    n = int(round((G.mean_vectors.shape[1] // 2) ** 0.5))
    zw, _ = L.zgrid(G)
    N = G.mean_vectors.shape[1]
    cell = torch.arange(N, device="cuda") % (n * n)
    Sm = L.gridm(region, n)
    l2 = torch.arange(N, device="cuda") >= n * n
    behind = G.mean_vectors[0, :, 2] > 1.06 * zw.flatten()[cell]
    return Sm.flatten()[cell] & l2 & behind


SURFEL = __import__("os").environ.get("L11_SURFEL", "0") == "1"
SMOOTH_BG = float(__import__("os").environ.get("L11_SMOOTHBG", "0"))
L2_ONLY = __import__("os").environ.get("L11_L2ONLY", "0") == "1"
VIS_THR = float(__import__("os").environ.get("L11_VISTHR", "0.05"))
GAP_FRAC = float(__import__("os").environ.get("L11_GAPFRAC", "0.25"))


def contribution(G, f_d, cx, cy, W, H):
    """Per-splat visible weight in the input view: sum over pixels of transmittance x alpha (= d image / d colour).
    ~0 for splats fully hidden behind others (SHARP's guesses / duplicates), large for anything you can see."""
    import gsplat
    K = L.core.intrinsics(f_d, cx, cy)
    col = torch.ones((G.mean_vectors.shape[1], 1), device="cuda", requires_grad=True)
    out, _, _ = gsplat.rendering.rasterization(
        means=G.mean_vectors[0].detach(), quats=G.quaternions[0].detach(), scales=G.singular_values[0].detach(),
        opacities=G.opacities[0].detach(), colors=col, viewmats=torch.eye(4, device="cuda")[None], Ks=K[None, :3, :3],
        width=W, height=H, render_mode="RGB", rasterize_mode="classic", packed=False)
    out.sum().backward()
    return col.grad[:, 0].detach()


def guesses_near_steps(G, f_d, cx, cy, W, H, ratio=1.2, near_k=0.8, win=31, b=None, px_near=4.0, px_behind=1.0):
    """Splats >= 20 % behind the visible surface of their input pixel, where that pixel is the NEAR side of a depth
    step (z0 < 0.8 x the farthest depth within 31 px).  These are SHARP's guesses of what is behind a near object; the
    12/13 report showed them as the main thing still broken (wheel tank, torii pedestrians, hand).  Dropping them lets
    the reveal prediction see the real disocclusion, which the objects-removed fill then covers."""
    _, _, z0 = L.lf.render_full(G, L.core.intrinsics(f_d, cx, cy), torch.eye(4, device="cuda"), W, H)
    z0 = z0.squeeze()
    zn = z0.cpu().numpy()
    p = G.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-6)
    u = (p[:, 0] / z * f_d + cx).round().long().clamp(0, W - 1)
    v = (p[:, 1] / z * f_d + cy).round().long().clamp(0, H - 1)
    if b is not None and L2_ONLY:
        # 12/13: the alpha-weighted depth of foliage is pulled forward, so visible layer-1 leaves looked 'behind' and
        # were dropped (black holes).  Front surface = layer 1 only; only layer-2 splats are candidates.
        n_ = G.mean_vectors.shape[1]
        _, a1, z1 = L.lf.render_full(L.lf.subset(G, torch.arange(n_ // 2, device=G.mean_vectors.device)),
                                     L.core.intrinsics(f_d, cx, cy), torch.eye(4, device="cuda"), W, H)
        zn = z1.squeeze().cpu().numpy()
        ok = np.isfinite(zn) & (zn > 0) & (a1.squeeze().cpu().numpy() > 0.5)
        zn = np.where(ok, zn, np.nanmax(np.where(ok, zn, np.nan)))
        z0 = torch.from_numpy(zn).cuda()
    if b is not None:
        # 12/13: in parallax units at the end of the arc -- a z-ratio flagged noisy far sky as 'near' and thinned it
        # into white streaks.  near: moves >= px_near px against the farthest point within win; behind: >= px_behind px.
        # an object's own layers sit just behind its visible surface (dropping >= 1 px behind made hands/horses
        # translucent): drop only what lies >= GAP_FRAC of the way from the near surface to the far one.
        zf = ndimage.maximum_filter(zn, win)
        gap = (1.0 / zn - 1.0 / zf)
        near = torch.from_numpy(gap * f_d * b >= px_near).cuda()
        gapt = torch.from_numpy(gap).cuda().clamp(min=1e-9)
        frac = (1.0 / z0[v, u] - 1.0 / z) / gapt[v, u]
        out = (frac >= GAP_FRAC) & near[v, u]
        if L2_ONLY:
            out[: G.mean_vectors.shape[1] // 2] = False
        if VIS_THR > 0:
            # 12/13: never drop what is visible in the photo (foliage leaves looked 'behind' the alpha-weighted depth)
            out &= contribution(G, f_d, cx, cy, W, H) < VIS_THR
        return out
    near = torch.from_numpy(zn < near_k * ndimage.maximum_filter(zn, win)).cuda()
    return (z > ratio * z0[v, u]) & near[v, u]


def guesses_in_gap(G, f_d, cx, cy, W, H, lo=1.08, hi=0.88, near_k=0.8, win=31):
    """Layer-2 splats floating INSIDE a depth gap: behind the visible near surface (z > 1.08 z0) but clearly in front of
    the far surface next to it (z < 0.88 zfar).  At +-theta they show as a smeared ghost of the near object
    (12/13 torii: a walking-person ghost behind the woman).  Guesses near the far depth (real background continuation)
    are kept -- dropping those too (v8) left torn fragments."""
    _, _, z0 = L.lf.render_full(G, L.core.intrinsics(f_d, cx, cy), torch.eye(4, device="cuda"), W, H)
    zn = z0.squeeze().cpu().numpy()
    zfar_n = ndimage.maximum_filter(zn, win)
    near = torch.from_numpy(zn < near_k * zfar_n).cuda()
    z0t = torch.from_numpy(zn).cuda(); zft = torch.from_numpy(zfar_n).cuda()
    n = G.mean_vectors.shape[1]
    l2 = torch.zeros(n, dtype=torch.bool, device="cuda"); l2[n // 2:] = True
    p = G.mean_vectors[0]
    z = p[:, 2].clamp(min=1e-6)
    u = (p[:, 0] / z * f_d + cx).round().long().clamp(0, W - 1)
    v = (p[:, 1] / z * f_d + cy).round().long().clamp(0, H - 1)
    return l2 & near[v, u] & (z > lo * z0t[v, u]) & (z < hi * zft[v, u])


def solidify(reveal, pad_x, pad_y, H, W):
    """Margin reveal as a solid band: every margin pixel between the frame edge and the farthest revealed one in its
    row (column for top/bottom).  Extra splats there sit behind the visible edge (harmless); gaps would be holes.
    In-frame: a 3-px closing."""
    R = reveal.copy()
    Hc, Wc = R.shape
    L_ = R[:, :pad_x]
    far = np.where(L_.any(1), np.argmax(L_, 1), pad_x)
    R[:, :pad_x] = np.arange(pad_x)[None, :] >= far[:, None]
    Rr = R[:, pad_x + W:]
    far = np.where(Rr.any(1), Rr.shape[1] - 1 - np.argmax(Rr[:, ::-1], 1), -1)
    R[:, pad_x + W:] = np.arange(Rr.shape[1])[None, :] <= far[:, None]
    T = R[:pad_y]
    far = np.where(T.any(0), np.argmax(T, 0), pad_y)
    R[:pad_y] = np.arange(pad_y)[:, None] >= far[None, :]
    B = R[pad_y + H:]
    far = np.where(B.any(0), B.shape[0] - 1 - np.argmax(B[::-1], 0), -1)
    R[pad_y + H:] = np.arange(B.shape[0])[:, None] <= far[None, :]
    inner = R[pad_y:pad_y + H, pad_x:pad_x + W]
    R[pad_y:pad_y + H, pad_x:pad_x + W] = ndimage.binary_closing(inner, iterations=3) | inner
    return R


def side_masks(pads, pad_x, pad_y, H, W):
    Hc, Wc = pads.shape
    sm = {k: np.zeros((Hc, Wc), bool) for k in ("left", "right", "top", "bottom")}
    sm["left"][:, :pad_x] = True
    sm["right"][:, pad_x + W:] = True
    sm["top"][:pad_y, pad_x:pad_x + W] = True
    sm["bottom"][pad_y + H:, pad_x:pad_x + W] = True
    return {k: v & pads for k, v in sm.items()}


def edge_sigma(img_s, side, frac=0.04):
    """Defocus (px) of the photo's band along one frame edge (median of the finite block estimates; inf = no
    texture -> treated as soft, 3 px)."""
    sig = GEO.blur_blocks(img_s)
    H, W = sig.shape
    e = max(8, round(frac * max(H, W)))
    band = {"left": sig[:, :e], "right": sig[:, -e:], "top": sig[:e], "bottom": sig[-e:]}[side]
    f = band[np.isfinite(band)]
    return float(np.median(f)) if f.size > 0.2 * band.size else 3.0


def inpaint2(canvas, M_in, pads, pad_x, pad_y, H, W, img_s, prompts, use_flux, release, restore):
    """Two references.  Margins: the photo as it is (the frame edge continues outward: an object cut by the frame
    continues, a background surface continues), LaMa layout then FLUX per side with that side's own prompt, then
    re-blurred to the defocus of the photo's edge band.  In-frame reveal (behind an object edge): objects removed
    (M_in), LaMa (narrow strips continue the far side's own texture)."""
    A = L.inp.lama_inpaint(canvas, pads, max_side=1024)
    Bm = M_in | pads
    B = L.inp.lama_inpaint(canvas, Bm, max_side=1024)
    y0, y1, x0, x1 = max(0, pad_y - 32), min(canvas.shape[0], pad_y + H + 32), max(0, pad_x - 32), min(canvas.shape[1], pad_x + W + 32)
    sub = np.ascontiguousarray(B[y0:y1, x0:x1]).copy()
    subm = M_in[y0:y1, x0:x1].copy()
    subm[:32] = subm[-32:] = False
    subm[:, :32] = subm[:, -32:] = False
    if subm.any():
        sl = L.inp.lama_inpaint(sub, subm, max_side=max(sub.shape[:2]))
        B = B.copy()
        B[y0:y1, x0:x1][subm] = sl[subm]
    fx = A.copy()
    nreg = 0
    sides = side_masks(pads, pad_x, pad_y, H, W)
    if use_flux and pads.any():
        release()
        live = {k: rm for k, rm in sides.items() if rm.sum() >= 0.002 * rm.size}
        embs = L.F1.embed({k: prompts[k] for k in live})
        gen = L.F1.Fill()
        for side, rm in live.items():
            emb = embs[side]
            ys, xs = np.nonzero(rm)
            h_, w_ = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
            nt = max(1, int(np.ceil(max(h_, w_) / 1100)))
            for t in range(nt):
                sm = rm.copy()
                if nt > 1:
                    if h_ >= w_:
                        a, b_ = ys.min() + t * h_ // nt, ys.min() + (t + 1) * h_ // nt
                        sm[:a] = False; sm[b_:] = False
                    else:
                        a, b_ = xs.min() + t * w_ // nt, xs.min() + (t + 1) * w_ // nt
                        sm[:, :a] = False; sm[:, b_:] = False
                if not sm.any():
                    continue
                out = L.fill_crop(gen, fx, sm, emb, strength=0.92, seed=0, cap=1280, margin=0.25, steps=18, guidance=30.0)
                fx[sm] = out[sm]
            nreg += 1
        gen.release()
        del gen
        torch.cuda.empty_cache()
        L._trim()
        restore()
        fx = L.match_local_lab(fx, A, pads)
    blur = {}
    for side, rm in sides.items():
        if not rm.any():
            continue
        s_ = edge_sigma(img_s, side)
        blur[side] = round(s_, 2)
        if s_ > 1.2:
            bl = np.stack([ndimage.gaussian_filter(fx[..., c].astype(np.float32), s_) for c in range(3)], -1)
            fx = np.where(rm[..., None], np.clip(bl, 0, 255).astype(np.uint8), fx)
    comp = canvas.copy()
    comp[pads] = fx[pads]
    comp[M_in] = B[M_in]
    return comp, nreg, blur, B


def surfels(Dt, mask, pad_x, pad_y, f_d, cx, cy, colors, k=0.75, tmax=4.0):
    """One flat disc per canvas pixel, lying in the surface (tangents from the neighbouring pixels' 3D points), so a
    tilted sheet stays closed at +-theta (12/13: isotropic 0.7 px balls on a tilted back sheet spread into wavy rows).
    Tangents across depth jumps are clamped to tmax pixel footprints."""
    from sharp.utils.gaussians import Gaussians3D
    Hc, Wc = Dt.shape
    v, u = np.mgrid[0:Hc, 0:Wc].astype(np.float64)
    z = 1.0 / np.maximum(Dt.astype(np.float64), 1e-6)
    X = np.stack([(u - pad_x - cx) / f_d * z, (v - pad_y - cy) / f_d * z, z], -1)
    tu = 0.5 * (np.roll(X, -1, 1) - np.roll(X, 1, 1))
    tv = 0.5 * (np.roll(X, -1, 0) - np.roll(X, 1, 0))
    ys, xs = np.nonzero(mask)
    tu, tv, Xs, zs = tu[ys, xs], tv[ys, xs], X[ys, xs], z[ys, xs]
    fp = zs / f_d
    for t in (tu, tv):
        nrm = np.linalg.norm(t, axis=1)
        sc = np.minimum(1.0, tmax * fp / np.maximum(nrm, 1e-12))
        t *= sc[:, None]
    n = np.cross(tu, tv)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    A = np.stack([k * tu, k * tv, 0.05 * fp[:, None] * n], 2)        # columns
    U_, S_, _ = np.linalg.svd(A)
    det = np.linalg.det(U_)
    U_[:, :, 2] *= np.sign(det)[:, None]
    S_ = np.maximum(S_, 0.02 * fp[:, None])
    import scipy.spatial.transform as sst
    q = sst.Rotation.from_matrix(U_).as_quat()                        # x,y,z,w
    q = np.concatenate([q[:, 3:4], q[:, :3]], 1)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).cuda()
    return Gaussians3D(mean_vectors=T(Xs)[None], singular_values=T(S_)[None], quaternions=T(q)[None],
                       colors=T(colors[ys, xs])[None], opacities=T(np.ones(len(zs)))[None])


def direct_splats(comp, Dbg, reveal, f_d, cx, cy, pad_x, pad_y, Dn, photo=None):
    """The completed layer as one isotropic splat per canvas pixel at its exact target depth (no SHARP re-lift: a
    re-lift of a smooth margin is pulled onto a depth it did not predict -- ratio clamps, grain, dashed seams).
    Region = reveal (dilated 2) + the photo's BORDER_IN-px frame band at its own depth."""
    from sharp.utils.color_space import sRGB2linearRGB
    Hc, Wc = Dbg.shape
    U = ndimage.binary_dilation(reveal, iterations=2)
    if Dn is None:            # a margin-only layer (near margin): no frame band
        col = sRGB2linearRGB(torch.from_numpy(comp.astype(np.float32) / 255.0)).numpy()
        pads = np.ones((Hc, Wc), bool)
        pads[pad_y:Hc - pad_y, pad_x:Wc - pad_x] = False
        return RV.solid_splats(Dbg, U & pads, pad_x, pad_y, f_d, cx, cy, colors=col)
    H, W = Dn.shape
    band = np.zeros((Hc, Wc), bool)
    band[pad_y:pad_y + H, pad_x:pad_x + W] = True
    band[pad_y + BORDER_IN:pad_y + H - BORDER_IN, pad_x + BORDER_IN:pad_x + W - BORDER_IN] = False
    Dc = np.zeros((Hc, Wc), np.float32)
    Dc[pad_y:pad_y + H, pad_x:pad_x + W] = Dn
    Dt = np.where(band & ~reveal, Dc, Dbg)
    if SMOOTH_BG > 0:
        # 12/13: the back layer behind objects carried per-pixel depth noise (foliage); one splat per pixel then
        # scattered into white dots at +-theta.  A surface hidden behind an object is drawn as a smooth sheet.
        Ds = ndimage.gaussian_filter(ndimage.median_filter(Dbg, 9), SMOOTH_BG)
        Dt = np.where(reveal & ~band, Ds, Dt)
    U |= band
    if photo is not None:     # the frame band shows the photo itself (comp holds the objects-removed fill there)
        comp = np.where((band & ~reveal)[..., None], photo, comp)
    col = sRGB2linearRGB(torch.from_numpy(comp.astype(np.float32) / 255.0)).numpy()
    if SURFEL:
        return surfels(Dt, U, pad_x, pad_y, f_d, cx, cy, col)
    return RV.solid_splats(Dt, U, pad_x, pad_y, f_d, cx, cy, colors=col)


# ------------------------------------------------------------------------------------------------ judged fills
DE_REF, DET_REF = 8.0, 0.4
MARGIN_CANDS = (("flux1.0", 1.0, 0), ("flux0.85", 0.85, 0))
INFRAME_MAX = 3


def _flux_side(gen, base, rm, emb, strength, seed):
    fx = base.copy()
    ys, xs = np.nonzero(rm)
    h_, w_ = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    nt = max(1, int(np.ceil(max(h_, w_) / 1100)))
    for t in range(nt):
        sm = rm.copy()
        if nt > 1:
            if h_ >= w_:
                a, b_ = ys.min() + t * h_ // nt, ys.min() + (t + 1) * h_ // nt
                sm[:a] = False; sm[b_:] = False
            else:
                a, b_ = xs.min() + t * w_ // nt, xs.min() + (t + 1) * w_ // nt
                sm[:, :a] = False; sm[:, b_:] = False
        if sm.any():
            out = L.fill_crop(gen, fx, sm, emb, strength=strength, seed=seed, cap=1280, margin=0.25, steps=18, guidance=30.0)
            fx[sm] = out[sm]
    return fx


def inpaint3(canvas, M_in, reveal, pads, pad_x, pad_y, H, W, img_s, side_txt, scene_bg, use_flux, release, restore, log=print):
    """Judged completion.  Margins: per side LaMa + FLUX candidates (plain content prompts, no meta words -- 'photo',
    'edge' made FLUX write text), each colour- and detail-matched to the photo edge, hard seam checks, VLM score,
    best kept.  In-frame reveal (behind objects): per largest region, LaMa (objects removed) vs FLUX regenerating the
    whole removed object area from real background context; VLM scores the revealed part (outlined); best kept."""
    import l11_judge as J
    A = L.inp.lama_inpaint(canvas, pads, max_side=1024)
    B = L.inp.lama_inpaint(canvas, M_in | pads, max_side=1024)
    y0, y1, x0, x1 = max(0, pad_y - 32), min(canvas.shape[0], pad_y + H + 32), max(0, pad_x - 32), min(canvas.shape[1], pad_x + W + 32)
    sub = np.ascontiguousarray(B[y0:y1, x0:x1]).copy()
    subm = M_in[y0:y1, x0:x1].copy()
    subm[:32] = subm[-32:] = False
    subm[:, :32] = subm[:, -32:] = False
    if subm.any():
        sl = L.inp.lama_inpaint(sub, subm, max_side=max(sub.shape[:2]))
        B = B.copy()
        B[y0:y1, x0:x1][subm] = sl[subm]
    sides = {k: v for k, v in side_masks(pads, pad_x, pad_y, H, W).items() if v.sum() >= 0.002 * v.size}
    base = np.where(pads[..., None], A, canvas)
    cands = {k: [("lama", base)] for k in sides}
    # in-frame regions: components of the in-frame reveal, largest first
    rin = reveal & ~pads & M_in
    lab, nl = ndimage.label(ndimage.binary_dilation(rin, iterations=3) & M_in)
    regs = []
    if nl:
        sz = ndimage.sum(rin, lab, index=np.arange(1, nl + 1))
        for i in np.argsort(-sz)[:INFRAME_MAX]:
            if sz[i] < 300:
                break
            comp_m = lab == (i + 1)
            # the FLUX mask: the removed-object area connected to this reveal (regenerated from real context)
            ol, _ = ndimage.label(M_in)
            ids = np.unique(ol[comp_m])
            obj_area = np.isin(ol, ids[ids > 0])
            regs.append({"rev": comp_m & rin, "mask": obj_area})
    incands = [[("lama", B)] for _ in regs]
    if use_flux and (sides or regs):
        release()
        prompts = {k: f"{scene_bg}, {side_txt[k]}. natural colours and lighting, soft focus matching the surroundings."
                   for k in sides}
        prompts["_in"] = f"{scene_bg}. empty background only, natural colours and lighting."
        embs = L.F1.embed(prompts)
        gen = L.F1.Fill()
        for k, rm in sides.items():
            for nm, stg, sd in MARGIN_CANDS:
                cands[k].append((nm, _flux_side(gen, base, rm, embs[k], stg, sd)))
        for r, lst in zip(regs, incands):
            for sd in (0,):
                out = L.fill_crop(gen, B, r["mask"], embs["_in"], strength=1.0, seed=sd, cap=1024, margin=0.35, steps=18, guidance=30.0)
                lst.append((f"flux_s{sd}", np.where(r["mask"][..., None], out, B)))
        gen.release()
        del gen
        import torch
        torch.cuda.empty_cache()
        L._trim()
    # colour + detail matching, hard checks
    rep = {}
    for k, rm in sides.items():
        new = []
        for nm, fx in cands[k]:
            fx = L.match_local_lab(fx, A, rm)
            fx = J.match_detail(fx, rm, k, pad_x, pad_y, H, W)
            fx = J.harmonize_seam(fx, rm, k, pad_x, pad_y, H, W)
            new.append((nm, fx, J.seam_checks(fx, k, pad_x, pad_y, H, W)))
        cands[k] = new
    need_vlm = use_flux and (any(len(c) > 1 for c in cands.values()) or any(len(c) > 1 for c in incands))
    chosen = {}
    v = None
    if need_vlm:
        from m2_vlm import VLM
        v = VLM()

    def metric(ck):
        return ck["dE"] / DE_REF + abs(ck["detail"]) / DET_REF

    for k, lst in cands.items():
        # tournament: hard checks first; among the survivors the VLM decides by pairs (both orders), a tie goes
        # to the better seam metric
        ok = [c for c in lst if c[2]["ok"]] or [min(lst, key=lambda c: metric(c[2]))]
        best = min(ok, key=lambda c: metric(c[2])) if v is None else ok[0]
        log_ = []
        if v is not None:
            for c in ok[1:]:
                a_crop, where = J.judge_crop(best[1], k, pad_x, pad_y, H, W)
                b_crop, _ = J.judge_crop(c[1], k, pad_x, pad_y, H, W)
                pr = J.pair_pref(v, a_crop, b_crop, J.PAIR_ASK.format(where=where))
                if pr < 0 or (pr == 0 and metric(c[2]) < metric(best[2])):
                    log_.append((best[0], c[0], pr, c[0]))
                    best = c
                else:
                    log_.append((best[0], c[0], pr, best[0]))
        chosen[k] = best[1]
        rep[k] = {"chosen": best[0], "pairs": log_, "checks": {c[0]: c[2] for c in lst}}
    inrep = []
    inchosen = []
    for r, lst in zip(regs, incands):
        best = lst[0]
        log_ = []
        if v is not None:
            for c in lst[1:]:
                a_crop, box = J.region_crop(best[1], r["rev"])
                y0_, y1_, x0_, x1_ = box
                b_crop = np.ascontiguousarray(c[1][y0_:y1_, x0_:x1_])
                pr = J.pair_pref(v, a_crop, b_crop, J.PAIR_IN_ASK)
                if pr < 0:
                    best = c
                log_.append((lst[0][0], c[0], pr, best[0]))
        inchosen.append(best[1])
        inrep.append({"chosen": best[0], "pairs": log_})
    if v is not None:
        del v
        import torch
        torch.cuda.empty_cache()
        L._trim()
    if use_flux or need_vlm:
        restore()
    comp = canvas.copy()
    for k, rm in sides.items():
        comp[rm] = chosen[k][rm]
    comp[M_in] = B[M_in]
    for r, fx in zip(regs, inchosen):
        comp[r["mask"]] = fx[r["mask"]]
    comp_far = comp.copy()
    comp_far[pads] = B[pads]            # behind a near margin: the objects-removed continuation
    log(f"judge margins: { {k: rep[k]['chosen'] for k in rep} } pairs: { {k: rep[k]['pairs'] for k in rep} } in-frame: {[i['chosen'] for i in inrep]}")
    return comp, comp_far, {"margins": rep, "inframe": inrep}


# ------------------------------------------------------------------------------------------------ full-canvas fill
FULL_LONG = int(__import__("os").environ.get("L11_FULL_LONG", "1280"))
FULL_STEPS = 24


def _full(gen, init, mask, emb, seed, strength=1.0):
    Hc, Wc = mask.shape
    o = gen.fill(np.ascontiguousarray(init), mask, emb, strength=strength, guidance=30.0, seed=seed,
                 long=min(FULL_LONG, max(Hc, Wc)), steps=FULL_STEPS)
    return np.where(mask[..., None], o, init)


AGREE_RGB = 22.0
LOW_SIGMA = 6.0


def detail_transfer(Bl, Bf, mask):
    """Background behind removed objects: layout (low frequencies) from LaMa, which never invents, plus FLUX's
    texture detail; where FLUX's own layout disagrees with LaMa's (it invented an object there -- a lens, a mesh blob,
    coral) LaMa alone."""
    g = lambda a: np.stack([ndimage.gaussian_filter(a[..., c].astype(np.float32), LOW_SIGMA) for c in range(3)], -1)
    lowL, lowF = g(Bl), g(Bf)
    dis = np.linalg.norm(lowF - lowL, axis=-1)
    agree = ndimage.gaussian_filter((dis < AGREE_RGB).astype(np.float32), 3)
    agree = np.minimum(agree, ndimage.minimum_filter(agree, 9))
    out = lowL + agree[..., None] * (Bf.astype(np.float32) - lowF) + (1 - agree[..., None]) * (Bl.astype(np.float32) - lowL)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return np.where(mask[..., None], out, Bl), float((agree[mask] > 0.5).mean()) if mask.any() else 1.0


def inpaint4(canvas, M_in, pads, pad_x, pad_y, H, W, scene_bg, use_flux, release, restore, log=print):
    """Whole-canvas outpainting (12/12: a margin filled strip by strip gave FLUX only ~80 px of photo context -> fog
    or unrelated content and visible seams; the whole canvas at once continues the scene coherently on every side).
      A (photo continued) : mask = margins;                 two seeds, kept by the seam checks (colour jump + detail)
      B (background only) : mask = margins + removed objects; for the reveal behind objects and the far margin layer
    Both colour/detail matched and seam-harmonized next to the photo."""
    import l11_judge as J
    Ab = L.inp.lama_inpaint(canvas, pads, max_side=1024)
    Bm = M_in | pads
    Bb = L.inp.lama_inpaint(canvas, Bm, max_side=1024)
    sides = {k: v for k, v in side_masks(pads, pad_x, pad_y, H, W).items() if v.sum() >= 0.002 * v.size}
    rep = {}
    if use_flux:
        release()
        embs = L.F1.embed({"A": f"{scene_bg}. natural photograph, same lens blur and lighting.",
                           "B": f"{scene_bg}. natural photograph, same lens blur and lighting, empty background."})
        gen = L.F1.Fill()
        Acands = [(f"flux_s{sd}", _full(gen, Ab, pads, embs["A"], sd)) for sd in (0, 1)]
        B = _full(gen, Bb, Bm, embs["B"], 0)
        gen.release()
        del gen
        import torch
        torch.cuda.empty_cache()
        L._trim()
        restore()
    else:
        Acands, B = [("lama", Ab)], Bb

    def post(fx, ref):
        for k, rm in sides.items():
            fx = L.match_local_lab(fx, ref, rm)
            fx = J.match_detail(fx, rm, k, pad_x, pad_y, H, W)
            fx = J.harmonize_seam(fx, rm, k, pad_x, pad_y, H, W)
        return fx

    import os
    dbgdir = os.environ.get("L11_FILLDBG")
    if dbgdir:
        from PIL import Image as _I
        os.makedirs(dbgdir, exist_ok=True)
        _I.fromarray(Ab).save(f"{dbgdir}/A_lama.jpg", quality=92)
        for nm, fx in Acands:
            _I.fromarray(fx).save(f"{dbgdir}/A_raw_{nm}.jpg", quality=92)
        _I.fromarray(B).save(f"{dbgdir}/B_raw.jpg", quality=92)
    scored = []
    for nm, fx in Acands:
        fx = post(fx, Ab)
        cks = {k: J.seam_checks(fx, k, pad_x, pad_y, H, W) for k in sides}
        m = sum(c["dE"] / DE_REF + abs(c["detail"]) / DET_REF for c in cks.values())
        scored.append((m, nm, fx, cks))
    scored.sort(key=lambda t: t[0])
    A = scored[0][2]
    rep["A"] = [{"cand": t[1], "metric": round(t[0], 2), "checks": t[3]} for t in scored]
    B, agree = detail_transfer(Bb, B, Bm)
    rep["B_flux_agree"] = round(agree, 3)
    B = post(B, Bb)
    if dbgdir:
        _I.fromarray(scored[0][2]).save(f"{dbgdir}/A_post.jpg", quality=92)
        _I.fromarray(B).save(f"{dbgdir}/B_post.jpg", quality=92)
    comp = canvas.copy()
    comp[pads] = A[pads]
    comp[M_in] = B[M_in]
    comp_far = comp.copy()
    comp_far[pads] = B[pads]
    log(f"fill: A chosen {scored[0][1]} metrics {[(t[1], round(t[0], 2)) for t in scored]}")
    return comp, comp_far, rep


# ------------------------------------------------------------------------------------------------ margin depth
FD_BAND = 0.15        # photo band (fraction of the short side) the monocular depth is aligned on
FD_DECAY = 48.0
FD_TAU = float(__import__("os").environ.get("L11_TAU", "0.08"))
FD_FLAT = __import__("os").environ.get("L11_FLAT", "0") == "1"
FD_HARD = __import__("os").environ.get("L11_HARD", "0") == "1"
NEW_BEHIND = __import__("os").environ.get("L11_NEWBEHIND", "1") == "1"       # px: the seam correction fades out over this distance into the margin


def fill_depth(comp, Dn, valid, pad_x, pad_y, H, W, Dbg=None):
    """Depth for the generated margin from the generated image itself (12/13: the near margin used to copy the
    depth of SHARP's outermost column and extrude it sideways row by row -> each row moved by a different amount
    when turning and the clean FLUX content was sheared into wavy streaks that looked like SHARP's edge smear).
    Depth Anything V2 on the completed canvas, affinely aligned (in inverse depth) to SHARP on a photo band next to
    the frame, plus a seam correction so the margin meets SHARP exactly at the frame and fades to the aligned
    monocular shape further out."""
    import torch
    import torch.nn.functional as F_
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    Hc, Wc = comp.shape[:2]
    proc = AutoImageProcessor.from_pretrained(str(L.DAV2_DIR))
    mdl = AutoModelForDepthEstimation.from_pretrained(str(L.DAV2_DIR)).cuda().eval()
    with torch.no_grad():
        inp = proc(images=Image.fromarray(comp), return_tensors="pt").to("cuda")
        pred = mdl(**inp).predicted_depth
        disp = F_.interpolate(pred[:, None].float(), size=(Hc, Wc), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    del mdl, proc, inp, pred
    torch.cuda.empty_cache()
    Dc = np.zeros((Hc, Wc), np.float32)
    Dc[pad_y:pad_y + H, pad_x:pad_x + W] = Dn
    ok = np.zeros((Hc, Wc), bool)
    ok[pad_y:pad_y + H, pad_x:pad_x + W] = valid
    bw = max(8, int(FD_BAND * min(H, W)))
    band = np.zeros((Hc, Wc), bool)
    band[pad_y:pad_y + H, pad_x:pad_x + W] = True
    band[pad_y + bw:pad_y + H - bw, pad_x + bw:pad_x + W - bw] = False
    sel = band & ok
    x, y = disp[sel].astype(np.float64), Dc[sel].astype(np.float64)
    st = max(1, len(x) // 40000)
    x, y = x[::st], y[::st]
    w = np.ones_like(x)
    for _ in range(8):                                   # robust (Huber-IRLS) affine fit D = a * disp + c
        A = np.stack([x, np.ones_like(x)], 1)
        a, c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        r = y - (a * x + c)
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        w = np.sqrt(np.clip(1.345 * s / np.maximum(np.abs(r), 1e-12), 0, 1))
    if not a > 0:
        return None, {"fit": "failed"}
    # 12/13 v2: a global affine fit was badly off on a defocused near door post (rms 1.4 D) and the continued post
    # sank behind the background.  Anchor every margin pixel to SHARP's depth at the frame edge of its row/column
    # and take only the CHANGE of depth from the monocular map (slope of a robust fit on that side's band):
    #   D(x) = D_edge(row) + a_side * (disp(x) - disp_edge(row))
    # -> content that continues the edge keeps the edge depth; content that changes (trunk -> car) steps.
    def side_slope(sel_):
        x_, y_ = disp[sel_].astype(np.float64), Dc[sel_].astype(np.float64)
        st_ = max(1, len(x_) // 20000)
        x_, y_ = x_[::st_], y_[::st_]
        if len(x_) < 200:
            return float(a)
        w_ = np.ones_like(x_)
        for _ in range(8):
            A_ = np.stack([x_, np.ones_like(x_)], 1)
            a_, c_ = np.linalg.lstsq(A_ * w_[:, None], y_ * w_, rcond=None)[0]
            r_ = y_ - (a_ * x_ + c_)
            s_ = 1.4826 * np.median(np.abs(r_)) + 1e-9
            w_ = np.sqrt(np.clip(1.345 * s_ / np.maximum(np.abs(r_), 1e-12), 0, 1))
        return float(a_) if a_ > 0 else 0.0
    Dglob = (a * disp + c).astype(np.float32)
    dv = disp[ok]
    tau = FD_TAU * float(np.percentile(dv, 95) - np.percentile(dv, 5)) + 1e-6
    Dm = np.zeros((Hc, Wc), np.float32)
    acc = np.zeros((Hc, Wc), np.float32)
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    slopes = {}
    for side in ("left", "right", "top", "bottom"):
        sb = np.zeros((Hc, Wc), bool)
        if side == "left":
            sb[pad_y:pad_y + H, pad_x:pad_x + bw] = True
            cs = (slice(None), slice(pad_x, pad_x + 3))
        elif side == "right":
            sb[pad_y:pad_y + H, pad_x + W - bw:pad_x + W] = True
            cs = (slice(None), slice(pad_x + W - 3, pad_x + W))
        elif side == "top":
            sb[pad_y:pad_y + bw, pad_x:pad_x + W] = True
            cs = (slice(pad_y, pad_y + 3), slice(None))
        else:
            sb[pad_y + H - bw:pad_y + H, pad_x:pad_x + W] = True
            cs = (slice(pad_y + H - 3, pad_y + H), slice(None))
        sl = side_slope(sb & ok)
        slopes[side] = round(sl, 6)
        ax = 1 if side in ("left", "right") else 0
        wv = ok[cs].astype(np.float32)
        de = ndimage.gaussian_filter1d((Dc[cs] * wv).sum(ax), 1.5) / np.maximum(ndimage.gaussian_filter1d(wv.sum(ax), 1.5), 1e-6)
        pe = ndimage.gaussian_filter1d((disp[cs] * wv).sum(ax), 1.5) / np.maximum(ndimage.gaussian_filter1d(wv.sum(ax), 1.5), 1e-6)
        if side in ("left", "right"):
            k = np.clip(yy, pad_y, pad_y + H - 1)
            d = (pad_x - xx) if side == "left" else (xx - (pad_x + W - 1))
        else:
            k = np.clip(xx, pad_x, pad_x + W - 1)
            d = (pad_y - yy) if side == "top" else (yy - (pad_y + H - 1))
        # generated content never comes nearer than the nearest visible edge surface around it (a FLUX pole in the
        # margin flew across the frame at +theta, 12/13 horse): cap by the max edge depth within +-6 % of the side
        win = max(3, int(0.06 * len(de)))
        cap = ndimage.maximum_filter1d(de, 2 * win + 1)
        anch = de[k] + (0.0 if FD_FLAT else sl) * (disp - pe[k])
        # anchoring is only valid while the margin content continues the edge pixel: where the monocular map says it
        # changed a lot (a thin near pole at the frame edge, 12/13 horse), use the globally aligned depth instead
        wgt_c = np.exp(-((disp - pe[k]) / tau) ** 2)
        if FD_HARD:     # a clean step instead of a ramp: splats on a ramp spread into rows of lines (12/13 jelly box)
            wgt_c = ndimage.binary_opening(wgt_c > 0.5, iterations=2).astype(np.float32)
        # content that does NOT continue the edge is something FLUX invented: never nearer than the layer behind
        # (12/13 horse: an invented second pole and bicycle flew across the frame at +theta)
        Dnew = Dglob if (Dbg is None or not NEW_BEHIND) else np.minimum(Dglob, Dbg)
        est = np.minimum(wgt_c * anch + (1 - wgt_c) * Dnew, cap[k])
        m = d > 0
        Dm[m] += (est * d)[m]
        acc[m] += d[m]
    out = acc > 0
    Dm = np.where(out, Dm / np.maximum(acc, 1e-6), Dc)
    lo, hi = float(np.percentile(Dn[valid], 0.5)), float(np.percentile(Dn[valid], 99.5))
    Dm = np.clip(Dm, 0.7 * lo, hi)
    rms = float(np.sqrt(np.mean(r ** 2)))
    return Dm, {"a": float(a), "c": float(c), "rms_D": round(rms, 5), "slopes": slopes}
