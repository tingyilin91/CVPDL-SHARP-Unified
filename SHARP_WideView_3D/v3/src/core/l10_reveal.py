"""L10 : SHARP + reveal-strip completion.

Principle.  A turned view shows, at every pixel, either
  (A) a surface the photo saw            -> SHARP's own splats (whole image, untouched: 0 deg = the photo), or
  (B) a surface the photo did not see    -> it is (B1) behind a nearer surface, next to a depth discontinuity, or
                                            (B2) outside the frame.
Where (B) lies and how wide it is follows from geometry alone: a depth step between z_near and z_far opens by
    w = f * z_piv * sin(deg) * (1/z_near - 1/z_far)   px
at the max angle.  So only those strips (and the frame border band) are completed -- nothing else is invented,
nothing is segmented into layers.  Every depth discontinuity counts (door frames, sofa backs, trunks), not only
objects a VLM named.  The completion of a strip:
  depth : the FAR surface continued under the near one (moving-least-squares affine fit of disparity on the far-side
          ring -> exact for planes, no domes, no steps at the seam);
  colour: inpainted from far-side context only (the near side next to the strip is masked too, so the inpainter
          cannot extend the near object into it; the mask is a band along the edge, not an object silhouette, so the
          generator has no object-shaped hole to fill with a new object).
The completed pixels are lifted by SHARP on the completed picture, pulled per pixel onto that depth, and only the
strip/border splats are added.  SHARP's own second-layer guesses inside the strips are dropped (they are the
smears).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("L8_AUTOCAM", "1")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402  (helpers only)
from sharp.utils.gaussians import Gaussians3D  # noqa: E402

DEG = float(os.environ.get("L10_DEG", "14"))
TAG = os.environ.get("L10_TAG", "l10")
RL = int(os.environ.get("L10_RL", "1536"))          # working resolution (long side) for depth/strips/fill
MINW = float(os.environ.get("L10_MINW", "2.0"))     # strips narrower than this (px at RL) never show
GEN = os.environ.get("L10_GEN", "flux")             # flux | lama
NEAR_MARGIN = float(os.environ.get("L10_NEARM", "0.5"))
OUTD = L.ROOT / "work" / "fast_ext" / "l10" / TAG


def _t(t0):
    return round(time.time() - t0, 1)


def render0(g, f, cx, cy, W, H, P):
    K = L.core.intrinsics(f, cx, cy)
    c, a, d = L.lf.render_full(g, K, L.X.P1.so.cam(P, 0.0), W, H)
    return c, a, d


def strips(z, fS, zp, deg):
    """Near-side strips (where the far surface gets revealed at +-deg) for horizontal parallax.
    Returns strip mask, near disparity at strip pixels, per-pixel reveal width map at edges."""
    H, W = z.shape
    D = 1.0 / np.maximum(z, 1e-4)
    s = np.sin(np.radians(deg))
    k = 3
    Dl, Dr = D[:, :-k], D[:, k:]
    wpx = fS * s * zp * np.abs(Dl - Dr)
    rel = np.abs(Dl - Dr) / np.maximum(np.minimum(Dl, Dr), 1e-6)
    E = (wpx >= MINW) & (rel > 0.05)
    strip = np.zeros((H, W), bool)
    dnear = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(E)
    for y, x in zip(ys.tolist(), xs.tolist()):
        ww = int(np.ceil(wpx[y, x] * 1.15)) + 2
        dn, df = max(Dl[y, x], Dr[y, x]), min(Dl[y, x], Dr[y, x])
        mid = 0.5 * (dn + df)
        if Dl[y, x] > Dr[y, x]:       # near on the left -> far surface continues leftwards under it
            x0 = max(0, x + 1 - ww); seg = slice(x0, x + 1)
        else:
            x1 = min(W, x + k + ww); seg = slice(x + k, x1)
        sel = D[y, seg] > mid
        strip[y, seg] |= sel
        dnear[y, seg] = np.where(sel, np.maximum(dnear[y, seg], D[y, seg]), dnear[y, seg])
    # close row-to-row gaps (one strip per edge, no comb)
    strip0 = strip
    strip = ndimage.binary_closing(strip, structure=np.ones((5, 1), bool))
    dn5 = ndimage.maximum_filter(dnear, size=(5, 1))
    # only pixels of the NEAR surface can hide something: a pixel added by the closing that is itself far (wall
    # above an ear) stays observed -- copying it into the strip would duplicate the wall at another depth (ghost)
    strip = strip0 | (strip & (D >= 0.9 * dn5))
    dnear = np.where(strip, np.maximum(dn5, D * strip0), 0)
    dnear = np.where(strip & (dnear <= 0), D, dnear)
    return strip, dnear, int(E.sum())


@torch.no_grad()
def halo_fix(z, img, win=31, band=24):
    """Depth edges must sit on colour edges.  Near a depth jump, each pixel's colour is compared with the local mean
    colour of the clearly-near and the clearly-far pixels (window `win`); a pixel carrying the NEAR depth whose colour
    belongs to the FAR side (white wall around a cat's head that SHARP gave the cat's depth) gets the far depth, and
    vice versa.  Returns the corrected depth (same shape)."""
    zt = torch.from_numpy(z).float().cuda()
    D = 1.0 / zt.clamp(min=1e-4)
    im = torch.from_numpy(img.astype(np.float32) / 255.0).cuda().permute(2, 0, 1)
    lab = torch.from_numpy(L._srgb_to_lab8(img).astype(np.float32)).cuda().permute(2, 0, 1)
    k = win
    dmax = F.max_pool2d(D[None, None], k, 1, k // 2)[0, 0]
    dmin = -F.max_pool2d(-D[None, None], k, 1, k // 2)[0, 0]
    jump = (dmax - dmin) / dmin.clamp(min=1e-6) > 0.08
    mid = 0.5 * (dmax + dmin)
    nearc = (D > dmax - 0.15 * (dmax - dmin)).float()   # clearly near
    farc = (D < dmin + 0.15 * (dmax - dmin)).float()    # clearly far
    def bmean(x, m):
        num = F.avg_pool2d((x * m)[None], k, 1, k // 2, count_include_pad=False)[0]
        den = F.avg_pool2d(m[None, None], k, 1, k // 2, count_include_pad=False)[0]
        return num / den.clamp(min=1e-6), den[0]
    cn, wn = bmean(lab, nearc); cf, wf = bmean(lab, farc)
    dn, _ = bmean(D[None], nearc); df, _ = bmean(D[None], farc)
    en = ((lab - cn) ** 2).sum(0).sqrt(); ef = ((lab - cf) ** 2).sum(0).sqrt()
    sep = ((cn - cf) ** 2).sum(0).sqrt()               # the two sides must differ in colour to decide anything
    ok = jump & (wn > 0.1) & (wf > 0.1) & (sep > 12.0)
    is_near = D > mid
    to_far = ok & is_near & (ef < 0.6 * en)
    to_near = ok & ~is_near & (en < 0.6 * ef)
    Dn = torch.where(to_far, df[0], torch.where(to_near, dn[0], D))
    zc = 1.0 / Dn.clamp(min=1e-6)
    return zc.cpu().numpy(), int(to_far.sum()), int(to_near.sum())


@torch.no_grad()
def guided_logdepth(z, img, r=12, eps=1e-3, maxrel=0.10):
    """Depth relief needs image evidence: a guided filter (guide = luminance) smooths log-depth where the photo is
    smooth (defocused background, plain walls), where SHARP's depth is mostly noise that turns into a speckled
    mosaic once the view turns, and keeps depth steps that sit on colour edges.  Change capped at +-maxrel."""
    lz = torch.from_numpy(np.log(np.maximum(z, 1e-4))).float().cuda()[None, None]
    I = torch.from_numpy(img.astype(np.float32).mean(2) / 255.0).cuda()[None, None]
    k = 2 * r + 1
    box = lambda x: F.avg_pool2d(x, k, 1, r, count_include_pad=False)
    mI, mp = box(I), box(lz)
    vI = box(I * I) - mI * mI; cIp = box(I * lz) - mI * mp
    a = cIp / (vI + eps); b = mp - a * mI
    q = box(a) * I + box(b)
    d = (q - lz).clamp(-maxrel, maxrel)
    return torch.exp(lz + d)[0, 0].cpu().numpy()


MLSCLAMP = os.environ.get("L10_MLSCLAMP", "1") == "1"


@torch.no_grad()
def mls_disparity(D, known, unknown, dnear, step=6):
    """Affine (in x, y) moving-least-squares fit of disparity from `known` ring pixels, evaluated on `unknown`.
    For strip pixels only ring pixels clearly behind the near surface there (D < 0.9 dnear) take part."""
    H, W = D.shape
    Hc, Wc = (H + step - 1) // step, (W + step - 1) // step
    def coarse(a, red):
        t = torch.from_numpy(a.astype(np.float32)).cuda()[None, None]
        return (F.max_pool2d(t, step, step, ceil_mode=True) if red == "max" else F.avg_pool2d(t, step, step, ceil_mode=True))[0, 0]
    Dc = coarse(np.where(known, D, 0), "avg") / coarse(known.astype(np.float32), "avg").clamp(min=1e-6)
    Kc = coarse(known.astype(np.float32), "avg") > 0.6
    Uc = coarse(unknown.astype(np.float32), "max") > 0
    Nc = coarse(dnear, "max")
    dist = torch.from_numpy(ndimage.distance_transform_edt(~Kc.cpu().numpy())).float().cuda()
    ring = Kc & (torch.from_numpy(ndimage.distance_transform_edt(~Uc.cpu().numpy())).cuda() <= 14)
    ry, rx = torch.nonzero(ring, as_tuple=True)
    rv = Dc[ry, rx]
    qy, qx = torch.nonzero(Uc, as_tuple=True)
    out = torch.zeros(Hc, Wc, device="cuda")
    if len(qy) == 0 or len(ry) < 3:
        return None
    for i in range(0, len(qy), 2048):
        y, x = qy[i:i + 2048].float(), qx[i:i + 2048].float()
        sig = torch.clamp(dist[qy[i:i + 2048], qx[i:i + 2048]], min=3.0) * 1.2 + 2.0
        dy = ry.float()[None] - y[:, None]; dx = rx.float()[None] - x[:, None]
        wgt = torch.exp(-(dx * dx + dy * dy) / (2 * sig[:, None] ** 2))
        dn = Nc[qy[i:i + 2048], qx[i:i + 2048]]
        wgt = wgt * torch.where(dn[:, None] > 0, (rv[None] < 0.9 * dn[:, None]).float(), torch.ones_like(wgt))
        sw = wgt.sum(1).clamp(min=1e-8)
        # weighted affine fit: v = a + b dx + c dy
        A11 = sw; A12 = (wgt * dx).sum(1); A13 = (wgt * dy).sum(1)
        A22 = (wgt * dx * dx).sum(1); A23 = (wgt * dx * dy).sum(1); A33 = (wgt * dy * dy).sum(1)
        b1 = (wgt * rv[None]).sum(1); b2 = (wgt * dx * rv[None]).sum(1); b3 = (wgt * dy * rv[None]).sum(1)
        A = torch.stack([torch.stack([A11, A12, A13], -1), torch.stack([A12, A22, A23], -1), torch.stack([A13, A23, A33], -1)], -2)
        A = A + torch.eye(3, device="cuda")[None] * torch.stack([sw * 0, sw * 4.0, sw * 4.0], -1)[:, None, :] * 1.0  # ridge on slopes
        bb = torch.stack([b1, b2, b3], -1)[..., None]
        sol = torch.linalg.solve(A, bb)[..., 0]
        v = sol[:, 0]
        mean = b1 / sw
        v = torch.where(torch.isfinite(v), v, mean)
        # an unseen continuation can't be nearer (or farther) than what was seen around it: clamp to the
        # range of the ring values that actually carry weight (affine extrapolation otherwise bulges toward the camera)
        sig_w = wgt > 0.05 * wgt.max(1, keepdim=True).values.clamp(min=1e-12)
        vmax = torch.where(sig_w, rv[None].expand_as(wgt), torch.full_like(wgt, -1e9)).max(1).values
        vmin = torch.where(sig_w, rv[None].expand_as(wgt), torch.full_like(wgt, 1e9)).min(1).values
        if MLSCLAMP:
            v = torch.minimum(torch.maximum(v, vmin), vmax)
        lo = rv.min() * 0.5
        v = torch.maximum(v, lo)
        v = torch.where(dn > 0, torch.minimum(v, 0.97 * dn), v)
        v = torch.where(wgt.sum(1) > 1e-6, v, mean)
        out[qy[i:i + 2048], qx[i:i + 2048]] = v
    full = F.interpolate(out[None, None], size=(Hc * step, Wc * step), mode="bilinear", align_corners=False)[0, 0, :H, :W]
    return full.cpu().numpy()


def main():
    args = [L.intake(a) or a for a in sys.argv[1:]]
    stems = L.FC.resolve_stems(args)
    for stem in stems:
        t0 = time.time()
        info = L.load_photo_auto(stem)
        s_w = L.WORK_LONG / max(info["w"], info["h"])
        if s_w < 1.0:
            W2_, H2_ = round(info["w"] * s_w), round(info["h"] * s_w)
            s_w = W2_ / info["w"]
            info["img"] = np.asarray(Image.fromarray(info["img"]).resize((W2_, H2_), Image.LANCZOS))
            info["letterbox"] = np.asarray(Image.fromarray(info["letterbox"].astype(np.uint8) * 255).resize((W2_, H2_), Image.NEAREST)) > 127
            info["w"], info["h"], info["f_px"] = W2_, H2_, float(info["f_px"]) * s_w
        lb = info["letterbox"].astype(bool)
        if lb.any():
            ry_, rx_ = np.nonzero(~lb)
            y_min, y_max, x_min, x_max = int(ry_.min()), int(ry_.max()) + 1, int(rx_.min()), int(rx_.max()) + 1
        else:
            y_min, y_max, x_min, x_max = 0, info["h"], 0, info["w"]
        img_w = np.ascontiguousarray(info["img"][y_min:y_max, x_min:x_max])
        hw, ww = img_w.shape[:2]
        f = float(info["f_px"]); cx_w = info["w"] / 2.0 - x_min; cy_w = info["h"] / 2.0 - y_min
        slug = info["slug"]
        od = OUTD / slug; od.mkdir(parents=True, exist_ok=True)
        st = {}
        # camera: the L8 run's auto camera when present (same views for the A/B), else frame-centre pivot
        P = None
        for ref in ("v9i", "v9h", "v9g"):
            sp = L.OUT_L8 / ref / slug / "stats.json"
            if sp.exists():
                js_ = json.loads(sp.read_text())
                # L8 'rectified' runs replaced the photo by a generated re-view (other focal/pitch): their camera
                # does not belong to the reviewer's photo -> own centre pivot instead
                if not js_.get("rectified"):
                    P = np.asarray(js_["P"], float)
                break
        model = L.core.load_model()
        gw = L.core.predict(model, img_w, f, cx=cx_w, cy=cy_w)
        st["t_sharp"] = _t(t0)
        S = RL / max(ww, hw); W, H = round(ww * S), round(hw * S); fS = f * S
        if P is None:
            zg, n = L.zgrid(gw)
            c = slice(n // 3, 2 * n // 3)
            zc = float(zg[c, c].median()); zc = min(zc, 2.0 * float(torch.quantile(zg.flatten()[::7], 0.25)))
            P = np.array([0.0, 0.0, zc, 1.0, 0.0, 1.0, 0.0])
        zp = float(P[2])
        if os.environ.get("L10_BASE", "0") == "1":  # plain SHARP on the reviewer's photo, same camera (baseline column)
            L.render_crop(gw, info, P, f, [float(x) for x in np.arange(-DEG, DEG + 0.5, 1.0)], L.Z1 / slug / "s12o", "s12o")
        _, a0, z0t = render0(gw, fS, cx_w * S, cy_w * S, W, H, P)
        z0 = ndimage.median_filter(z0t.cpu().numpy(), 3)
        z0 = np.where(np.isfinite(z0) & (z0 > 0), z0, np.nanmax(z0[np.isfinite(z0)]))
        img_s = np.asarray(Image.fromarray(img_w).resize((W, H), Image.LANCZOS))
        if os.environ.get("L10_HALO", "1") == "1":
            z0h, nf_, nn_ = halo_fix(z0, img_s)
            st["halo_to_far"], st["halo_to_near"] = nf_, nn_
            # move SHARP's splats along their rays onto the corrected depth (0 deg unchanged)
            rz = torch.from_numpy(z0h / np.maximum(z0, 1e-4)).float().cuda()
            p_ = gw.mean_vectors[0]; zz = p_[:, 2].clamp(min=1e-6)
            uu = (p_[:, 0] / zz * fS + cx_w * S).long().clamp(0, W - 1); vv = (p_[:, 1] / zz * fS + cy_w * S).long().clamp(0, H - 1)
            # only splats lying on the 0 deg surface of their pixel are moved (a hidden splat keeps its depth)
            on = (zz - torch.from_numpy(z0).float().cuda()[vv, uu]).abs() < 0.08 * zz
            rr = torch.where(on, rz[vv, uu], torch.ones_like(zz))
            gw = Gaussians3D(gw.mean_vectors * rr[None, :, None], gw.singular_values * rr[None, :, None], gw.quaternions, gw.colors, gw.opacities)
            z0 = z0h
        if os.environ.get("L10_DENOISE", "0") == "1":
            z0d = guided_logdepth(z0, img_s)
            rz = torch.from_numpy(z0d / np.maximum(z0, 1e-4)).float().cuda()
            p_ = gw.mean_vectors[0]; zz = p_[:, 2].clamp(min=1e-6)
            uu = (p_[:, 0] / zz * fS + cx_w * S).long().clamp(0, W - 1); vv = (p_[:, 1] / zz * fS + cy_w * S).long().clamp(0, H - 1)
            on = (zz - torch.from_numpy(z0).float().cuda()[vv, uu]).abs() < 0.08 * zz
            rr = torch.where(on, rz[vv, uu], torch.ones_like(zz))
            gw = Gaussians3D(gw.mean_vectors * rr[None, :, None], gw.singular_values * rr[None, :, None], gw.quaternions, gw.colors, gw.opacities)
            st["denoise_mean_abs_%"] = round(float(np.abs(z0d / np.maximum(z0, 1e-4) - 1).mean() * 100), 2)
            z0 = z0d
        strip, dnear, ne = strips(z0, fS, zp, DEG)
        # border band (out of frame at +-DEG): far content enters by ~f sin(deg); near content cut by the frame by
        # f sin(deg) (zp/z - 1).  Pads sized to the larger, capped.
        Dz = 1.0 / z0
        sdeg = np.sin(np.radians(DEG))
        shift_far = fS * sdeg
        shift_near = fS * sdeg * max(0.0, zp * float(np.percentile(np.concatenate([Dz[:, :8].ravel(), Dz[:, -8:].ravel()]), 98)) - 1.0)
        # out-of-frame continuation is kept at or behind the pivot depth (below): a near object cut by the frame is
        # not extruded toward the camera (it would sweep across the whole view as an invented slab), so the pad
        # content moves at most like far content -> pad width from shift_far only
        if os.environ.get("L10_PADPIV", "1") == "1":
            shift_near = 0.0
        pl = int(min(0.5 * W, 1.1 * max(shift_far, shift_near))) + 8
        pt = int(0.06 * H) + 8
        Wc, Hc = W + 2 * pl, H + 2 * pt
        canvas = np.zeros((Hc, Wc, 3), np.uint8); canvas[pt:pt + H, pl:pl + W] = img_s
        Uc = np.ones((Hc, Wc), bool); Uc[pt:pt + H, pl:pl + W] = strip
        Dcan = np.zeros((Hc, Wc), np.float32); Dcan[pt:pt + H, pl:pl + W] = Dz
        Ncan = np.zeros((Hc, Wc), np.float32); Ncan[pt:pt + H, pl:pl + W] = dnear
        known = ~Uc
        Dfill = mls_disparity(Dcan, known, Uc, Ncan)
        Dt = np.where(Uc, Dfill, Dcan)
        if os.environ.get("L10_PADPIV", "1") == "1":
            outside = np.zeros((Hc, Wc), bool); outside[:, :pl] = True; outside[:, pl + W:] = True  # yaw: side pads only
            Dt = np.where(outside, np.minimum(Dt, 1.0 / zp), Dt)
        st.update({"strip_%": round(100 * float(strip.mean()), 2), "edges": ne, "pad": [pl, pt], "t_geom": _t(t0)})
        # colour: mask = strips + border + a margin of the near side next to each strip (no near context)
        near_side = np.zeros((Hc, Wc), bool)
        near_side[pt:pt + H, pl:pl + W] = (Dz > 0) & ~strip
        mg = int(max(16, NEAR_MARGIN * 0.07 * W))  # near side hidden from the inpainter well beyond the strip
        # each pixel near a strip is near-side or far-side w.r.t. the far surface continued there (the strip's own
        # extrapolated disparity, carried to the neighbourhood): near-side pixels are masked (no near context)
        dt_, idx_ = ndimage.distance_transform_edt(~(Uc & ~np.pad(np.zeros((H, W), bool), ((pt, pt), (pl, pl)), constant_values=True)), return_indices=True)
        Dfar_nb = Dt[idx_[0], idx_[1]]
        zone = (dt_ <= mg) & ~Uc
        Mfill = Uc | (zone & (Dcan > 1.08 * Dfar_nb))
        # LaMa: the picture area at working resolution (narrow strips must stay sharp), the border band coarser
        lam = L.inp.lama_inpaint(canvas, Mfill, max_side=1024)
        y0_, y1_, x0_, x1_ = max(0, pt - 32), min(Hc, pt + H + 32), max(0, pl - 32), min(Wc, pl + W + 32)
        sub = np.ascontiguousarray(lam[y0_:y1_, x0_:x1_]).copy()
        subm = Mfill[y0_:y1_, x0_:x1_].copy()
        subm[:32] = subm[-32:] = False; subm[:, :32] = subm[:, -32:] = False
        if subm.any():
            sub_l = L.inp.lama_inpaint(sub, subm, max_side=max(sub.shape[:2]))
            lam = lam.copy(); lam[y0_:y1_, x0_:x1_][subm] = sub_l[subm]
        # narrow strips: LaMa (continues the far side's own texture -- fur behind a nose, wall behind an ear);
        # wide unknowns (border band, strips wider than WIDE px): FLUX SDEdit from the LaMa layout (sharp, but the
        # layout stays the far-side continuation, not an invention)
        WIDE = int(os.environ.get("L10_WIDE", "24"))
        pad_m = np.ones((Hc, Wc), bool); pad_m[pt:pt + H, pl:pl + W] = False
        core_ = ndimage.binary_opening(Mfill & ~pad_m, structure=np.ones((WIDE, WIDE), bool))
        wide = pad_m | (ndimage.binary_dilation(core_, iterations=WIDE // 2) & Mfill)
        if os.environ.get("L10_INFLUX", "0") != "1":  # in-frame strips: FLUX continues the near subject (fur plumes) -> LaMa
            wide = pad_m.copy()
        st["wide_%"] = round(100 * float((wide & ~pad_m).mean()), 2)
        filled = lam
        if GEN == "flux" and wide.any():
            an = {}
            for ref in ("v9i", "v9h", "v9g"):
                sp = L.OUT_L8 / ref / slug / "vlm_scene.json"
                if sp.exists():
                    an = json.loads(sp.read_text()); break
            bgd = str(an.get("background") or "the surrounding scene").strip(" .")
            style = "sharp realistic photograph, natural texture and contrast"
            prompt = f"{bgd}. {style}, exact matching colour and lighting, continuous texture and straight lines, no new objects."
            del model; gw = gw.to('cpu'); torch.cuda.empty_cache(); L._trim()
            emb = L.F1.embed({"bg": prompt})["bg"]
            gen = L.F1.Fill()
            # per region at (close to) native resolution: border bands and each sizeable in-frame wide region
            fx = lam.copy()
            lab_, nlab_ = ndimage.label(wide)
            sizes = ndimage.sum(np.ones_like(lab_), lab_, index=np.arange(1, nlab_ + 1))
            regs = []
            for i_ in np.argsort(-sizes):
                if sizes[i_] < 0.002 * wide.size or len(regs) >= int(os.environ.get("L10_MAXREG", "8")):
                    break
                regs.append(lab_ == (i_ + 1))
            for rm in regs:
                is_pad = bool((rm & pad_m).sum() > 0.5 * rm.sum())
                # a region that spans the whole canvas height in a band: split into tiles of <= 1280 px
                ys_, xs_ = np.nonzero(rm)
                h_, w_ = ys_.max() - ys_.min() + 1, xs_.max() - xs_.min() + 1
                nt = max(1, int(np.ceil(max(h_, w_) / 1100)))
                for t_ in range(nt):
                    sub = rm.copy()
                    if nt > 1:
                        if h_ >= w_:
                            a_, b_ = ys_.min() + t_ * h_ // nt, ys_.min() + (t_ + 1) * h_ // nt
                            sub[:a_] = False; sub[b_:] = False
                        else:
                            a_, b_ = xs_.min() + t_ * w_ // nt, xs_.min() + (t_ + 1) * w_ // nt
                            sub[:, :a_] = False; sub[:, b_:] = False
                    if not sub.any():
                        continue
                    out_ = L.fill_crop(gen, fx, sub, emb, strength=(0.92 if is_pad else float(os.environ.get("L10_STR", "0.75"))),
                                       seed=0, cap=1280, margin=0.25, steps=18, guidance=30.0)
                    fx[sub] = out_[sub]
            st["flux_regions"] = len(regs)
            fx = L.match_local_lab(fx, lam, wide & ~pad_m) if (wide & ~pad_m).any() else fx
            filled = lam.copy(); filled[wide] = fx[wide]
            gen.release(); del gen; torch.cuda.empty_cache(); L._trim()
            model = L.core.load_model(); gw = gw.to('cuda')
            st["prompt"] = prompt
        comp = canvas.copy(); comp[Mfill] = filled[Mfill]
        comp[pt:pt + H, pl:pl + W][~strip] = img_s[~strip]   # observed pixels stay the photo
        st["t_fill"] = _t(t0)
        # lift the completed canvas; pull every splat onto the target depth; keep strip/border splats only
        Ztgt = torch.from_numpy(1.0 / np.maximum(Dt, 1e-4)).float().cuda()
        cxc, cyc = (cx_w * S + pl) / S, (cy_w * S + pt) / S
        # SHARP's grid is square: a wide canvas would stretch every splat sideways (hatching) -> lift in tiles of
        # aspect <= ~1.3, each with its own principal point; keep each tile's core
        Ufull = ndimage.binary_dilation(Uc, iterations=2)
        tw_ = int(1.3 * Hc); ntile = max(1, int(np.ceil(Wc / tw_))); ov_ = 48
        adds = []; n_keep = 0
        for ti in range(ntile):
            c0, c1 = ti * Wc // ntile, (ti + 1) * Wc // ntile
            x0t, x1t = max(0, c0 - ov_), min(Wc, c1 + ov_)
            tile = np.ascontiguousarray(comp[:, x0t:x1t])
            tfull = np.asarray(Image.fromarray(tile).resize((round((x1t - x0t) / S), round(Hc / S)), Image.LANCZOS))
            Zt = Ztgt[:, x0t:x1t].contiguous()
            gl = L.lift_aligned(model, tfull, f, (cx_w * S + pl - x0t) / S, cyc, Zt, exact_blend=1.0)
            zl, n = L.zgrid(gl)
            core_m = np.zeros((Hc, x1t - x0t), bool); core_m[:, c0 - x0t:c1 - x0t] = True
            Um = L.gridm(Ufull[:, x0t:x1t] & core_m, n)
            cell = torch.arange(gl.mean_vectors.shape[1], device="cuda") % (n * n)
            lay1 = torch.arange(gl.mean_vectors.shape[1], device="cuda") < n * n
            keep_l = Um.flatten()[cell] & lay1
            g_t = L.lf.subset(gl, torch.nonzero(keep_l)[:, 0])
            tgt_n = F.interpolate(Zt[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0].flatten()
            ratio = (tgt_n[cell[keep_l]] / g_t.mean_vectors[0, :, 2].clamp(min=1e-4)).clamp(0.2, 5.0)
            adds.append(L.scale_g(g_t, ratio)); n_keep += int(keep_l.sum())
            del gl
        g_add = adds[0]
        for g_t in adds[1:]:
            g_add = L.lf.concat(g_add, g_t)
        keep_l = torch.ones(n_keep, dtype=torch.bool)
        # whole-image SHARP at depth edges: (1) flying pixels -- a splat whose depth lies BETWEEN the near and the far
        # side of a jump at its own 0 deg pixel is an anti-aliasing blend, not a surface; it is moved along its ray to
        # the side it is closer to (0 deg unchanged).  (2) a splat stretched along the jump (rubber sheet) has its long
        # axes capped to ~its pixel footprint: turned, it no longer smears across the revealed strip.
        if os.environ.get("L10_EDGEFIX", "1") == "1":
            zr = torch.from_numpy(z0).float().cuda()
            lz = torch.log(zr.clamp(min=1e-4))
            kq = 7
            mn = -F.max_pool2d(-lz[None, None], kq, 1, kq // 2)[0, 0]
            mx = F.max_pool2d(lz[None, None], kq, 1, kq // 2)[0, 0]
            p_ = gw.mean_vectors[0]
            zz = p_[:, 2].clamp(min=1e-6)
            uu = (p_[:, 0] / zz * fS + cx_w * S).long().clamp(0, W - 1)
            vv = (p_[:, 1] / zz * fS + cy_w * S).long().clamp(0, H - 1)
            lzs = torch.log(zz)
            rng = (mx - mn)[vv, uu]
            a_ = lzs - mn[vv, uu]; b_ = mx[vv, uu] - lzs
            fl = (rng > 0.12) & (a_ > 0.04) & (b_ > 0.04)
            r = torch.where(fl, torch.exp(torch.where(a_ < b_, -a_, b_)), torch.ones_like(zz))
            zone = rng > 0.12
            sv = gw.singular_values[0] * r[:, None]
            smid = sv.median(dim=1).values
            cap = torch.maximum(2.0 * smid, 1.5 * zz * r / fS)
            if os.environ.get("L10_CAP", "0") == "1":  # off: capping thins oblique near surfaces into a mesh
                sv = torch.where(zone[:, None], torch.minimum(sv, cap[:, None]), sv)
            gw = Gaussians3D(gw.mean_vectors * r[None, :, None], sv[None], gw.quaternions, gw.colors, gw.opacities)
            st["fliers_snapped"] = int(fl.sum()); st["edge_zone_splats"] = int(zone.sum())
        # whole-image SHARP: drop its second-layer guesses inside the strips
        zw, nw = L.zgrid(gw)
        cellw = torch.arange(gw.mean_vectors.shape[1], device="cuda") % (nw * nw)
        Sm = L.gridm(ndimage.binary_dilation(strip, iterations=1), nw)
        # a second-layer splat is a smear when it sits clearly behind its own pixel's first layer (between the
        # near and the far surface); one at the first layer's depth is the near surface's own thickness -> kept
        l2 = torch.arange(gw.mean_vectors.shape[1], device="cuda") >= nw * nw
        z1c = zw.flatten()[cellw]
        behind = gw.mean_vectors[0, :, 2] > 1.06 * z1c
        drop = Sm.flatten()[cellw] & l2 & behind & (os.environ.get("L10_DROPL2", "1") == "1")
        g_obs = L.lf.subset(gw, torch.nonzero(~drop)[:, 0])
        sc = L.lf.concat(g_obs, g_add)
        st["added"] = int(keep_l.sum()); st["dropped_l2"] = int(drop.sum()); st["t_lift"] = _t(t0)
        Image.fromarray(comp).save(od / "completed.jpg", quality=88)
        ov = comp.astype(np.float32); ov[Mfill] = 0.5 * ov[Mfill] + 0.5 * np.array([255, 0, 0]); Image.fromarray(ov.astype(np.uint8)).save(od / "mask.jpg", quality=80)
        dv = (255 * np.clip((Dt - np.percentile(Dt, 1)) / (np.percentile(Dt, 99) - np.percentile(Dt, 1) + 1e-6), 0, 1)).astype(np.uint8)
        Image.fromarray(dv).save(od / "disp.jpg", quality=85)
        degs = [float(d) for d in range(-int(DEG), int(DEG) + 1)]
        L.render_crop(sc, info, P, f, degs, L.Z1 / slug / TAG, TAG)
        with torch.no_grad():
            sA = 1024 / max(ww, hw); wA, hA = round(ww * sA), round(hw * sA)
            a_ = render0(gw, f * sA, cx_w * sA, cy_w * sA, wA, hA, P)[0]; b_ = render0(sc, f * sA, cx_w * sA, cy_w * sA, wA, hA, P)[0]
            st["psnr0"] = round(float(-10 * torch.log10(((a_ - b_) ** 2).mean().clamp(min=1e-12))), 2)
        st["seconds"] = _t(t0); st["P"] = [float(x) for x in P]
        (od / "stats.json").write_text(json.dumps(st, indent=1))
        torch.save({"means": sc.mean_vectors[0].half().cpu(), "sv": sc.singular_values[0].half().cpu(), "quat": sc.quaternions[0].half().cpu(),
                    "col": sc.colors[0].half().cpu(), "op": sc.opacities[0].half().cpu(), "f": f, "w": ww, "h": hw, "Pc": P,
                    "segs": [("obs", int(g_obs.mean_vectors.shape[1])), ("add", int(g_add.mean_vectors.shape[1]))]}, od / "final_gs.pt")
        print(f"DONE {slug} {json.dumps({k: v for k, v in st.items() if k != 'prompt'})}", flush=True)
        del gw, sc, g_add, g_obs, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
