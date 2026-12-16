"""L20 object stage : make objects rigid and cleanly separated from the background before side completion.
  S1 rigid geometry : L11 surface-level depth fixes (disc / plane / line / upright) on the SHARP depth.
  S2 separation     : per selected object, Gaussians hidden behind the object's front surface inside its mask
                      (SHARP's guesses, mostly background colour) and Gaussians hanging between object and
                      background just outside the mask (rubber sheet) are removed.
  S3 behind layer   : background plate in the input view (objects removed, generated), depth = harmonic
                      continuation of the background around the objects, lifted by SHARP with that depth injected.
Objects are selected by geometry: an object is processed when the background it hides is revealed by >= REVEAL_PX
pixels at THETA degrees (no per-photo choice).
Usage: python l20_obj.py <slug> [...]      (env L20_TAG names the output folder, L20_GEN=0 uses LaMa for the plate)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

SELF = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF))
import l20_base as Bz  # noqa: E402
from l14_genab import L, C12, GEO, Gaussians3D  # noqa: E402
import l16_ldi as L16  # noqa: E402

THETA = float(os.environ.get("L20_THETA", "25"))
REVEAL_PX = 4.0
SEL_BEHIND = float(os.environ.get("L20_SEL_BEHIND", "0.2"))
TAG = os.environ.get("L20_TAG", "obj")
USE_GEN = os.environ.get("L20_GEN", "1") == "1"
EVAL = [(-20, 0), (20, 0), (-20, 10), (20, -10), (0, 12)]


def sub(g, keep):
    return Gaussians3D(*[t[:, keep] for t in (g.mean_vectors, g.singular_values, g.quaternions, g.colors, g.opacities)])


def cat(*gs):
    gs = [g for g in gs if g is not None and g.mean_vectors.shape[1] > 0]
    return Gaussians3D(*[torch.cat([getattr(g, k) for g in gs], 1) for k in
                         ("mean_vectors", "singular_values", "quaternions", "colors", "opacities")])


def proj(g, d):
    mv = g.mean_vectors[0]
    z = mv[:, 2]
    zc = z.clamp(min=1e-4)
    u = (d["f_d"] * mv[:, 0] / zc + d["cx"]).round().long()
    v = (d["f_d"] * mv[:, 1] / zc + d["cy"]).round().long()
    inb = (z > 1e-3) & (u >= 0) & (u < d["W"]) & (v >= 0) & (v < d["H"])
    return u.clamp(0, d["W"] - 1), v.clamp(0, d["H"] - 1), z, inb


def render0(g, d):
    col, al, dep = L.lf.render_full(g, Bz.K_of(d), torch.eye(4, device="cuda"), d["W"], d["H"])
    return al.cpu().numpy(), dep.cpu().numpy()


# ------------------------------------------------------------------------------------------------ S1 rigid geometry
def rigid(d):
    g = d["g"]
    if os.environ.get("L20_RIGID", "0") != "1":
        # the per-pixel depth ratio splits thin parts (rim, pipe) from their edge splats -> frayed when turning;
        # replaced by the ray-continuous skeleton fix (l20_geom)
        if os.environ.get("L20_SKEL", "1") == "1":
            import l20_geom as GM
            g, info = GM.skeleton(d)
        else:
            info = {}
        import l20_lines as LN          # R08: straight photo lines stay straight in 3D
        g, info["lines"] = LN.straighten(d, g)
        return g, info
    al, z0 = render0(g, d)
    valid = np.isfinite(z0) & (z0 > 0) & (al > 0.5)
    z0f = np.where(valid, z0, np.nanmax(np.where(valid, z0, np.nan)))
    D = 1.0 / z0f
    objs = [dict(o, support=o["role"] == "surface") for o in d["objs"]]
    if not objs:
        return g, {}
    P = np.asarray(d["P"])
    R = float(np.linalg.norm(P[:3]))
    b = math.radians(12.0) * R
    zs = float(P[2])
    Dn, dbg = GEO.geometry(D, valid, d["img_s"], objs, d["f_d"], d["cx"], d["cy"], b, 1.0 / zs, lambda _: None)
    Dn, _ = GEO.straighten_upright(Dn, valid, objs, np.asarray(d["gravity"]["axis"]), d["f_d"], d["cx"], d["cy"], b,
                                   lambda _: None)
    g1, _ = GEO.apply_ratio(g, z0f, D, Dn, d["f_d"], d["cx"], d["cy"], dbg["snaps"])
    return g1, {"snaps": [str(s)[:60] for s in dbg.get("snaps", [])][:12]}


# ------------------------------------------------------------------------------------------------ helpers
def front_depth(g, d, region):
    """Per-pixel nearest Gaussian depth inside `region` (median filtered)."""
    u, v, z, inb = proj(g, d)
    ok = inb & (g.opacities[0] > 0.1)
    rt = torch.from_numpy(region).cuda()
    ok = ok & rt[v, u]
    F = torch.full((d["H"] * d["W"],), float("inf"), device="cuda")
    F.scatter_reduce_(0, (v * d["W"] + u)[ok], z[ok], reduce="amin")
    F = F.view(d["H"], d["W"]).cpu().numpy()
    fin = np.isfinite(F)
    if fin.any():
        idx = ndimage.distance_transform_edt(~fin, return_distances=False, return_indices=True)
        F = F[idx[0], idx[1]]
        F = ndimage.median_filter(F, 5)
    return F


def harmonic(val, known, unknown, scale=4):
    """Laplace fill of log(val) inside `unknown` from `known` boundary values, solved at 1/scale resolution."""
    H, W = val.shape
    h, w = (H + scale - 1) // scale, (W + scale - 1) // scale
    lv = np.log(np.clip(val, 1e-4, None))
    pad = lambda a: np.pad(a, ((0, h * scale - H), (0, w * scale - W)), mode="edge")
    kn = pad(known.astype(np.float32)).reshape(h, scale, w, scale).mean((1, 3))
    lvs = (pad(np.where(known, lv, 0)).reshape(h, scale, w, scale).sum((1, 3)) /
           np.maximum(pad(known.astype(np.float32)).reshape(h, scale, w, scale).sum((1, 3)), 1e-6))
    unk = pad(unknown).reshape(h, scale, w, scale).any((1, 3)) | (kn < 0.5)
    fixed = ~unk
    if not fixed.any():
        return val
    idx = -np.ones((h, w), np.int64)
    idx[unk] = np.arange(unk.sum())
    n = int(unk.sum())
    rows, cols, vals = [], [], []
    rhs = np.zeros(n)
    ys, xs = np.nonzero(unk)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        yy, xx = ys + dy, xs + dx
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        k = np.nonzero(inside)[0]
        rows.append(idx[ys[k], xs[k]]); cols.append(idx[ys[k], xs[k]]); vals.append(np.ones(k.size))
        nb_unk = unk[yy[k], xx[k]]
        ku = k[nb_unk]
        rows.append(idx[ys[ku], xs[ku]]); cols.append(idx[yy[ku], xx[ku]]); vals.append(-np.ones(ku.size))
        kf = k[~nb_unk]
        np.add.at(rhs, idx[ys[kf], xs[kf]], lvs[yy[kf], xx[kf]])
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    sol = lvs.copy()
    sol[unk] = spsolve(A, rhs)
    up = np.asarray(Image.fromarray(sol.astype(np.float32)).resize((w * scale, h * scale), Image.BILINEAR))[:H, :W]
    out = np.where(unknown, np.exp(up), val)
    return out


# ------------------------------------------------------------------------------------------------ S2 separation
def select_objects(g, d, Z0):
    P = np.asarray(d.get("P_orig", d["P"]))      # R07: selection keeps the planned pivot; the clamp is for viewing
    b = math.radians(THETA) * float(np.linalg.norm(P[:3]))
    sel = []
    for o in d["objs"]:
        if o["role"] != "object" or o["m_s"].mean() < 0.003:
            continue
        m = o["m_s"]
        ring = ndimage.binary_dilation(m, iterations=12) & ~ndimage.binary_dilation(m, iterations=3)
        zf = float(np.median(Z0[m]))
        zr = Z0[ring]
        # R16: separate only if a real share of the outline lies BEHIND the object (a depth step against what is
        # around it). Doors / wheels flush with a wall or hidden behind another object have ~0-5 % (the old test
        # kept any 50 farther ring pixels and removed doors from walls -> plates opened the wall).
        if (zr > zf * 1.03).mean() < SEL_BEHIND:
            continue
        zr = zr[zr > zf * 1.03]
        if zr.size < 50:
            continue
        zb = float(np.median(zr))
        w = d["f_d"] * b * (1.0 / zf - 1.0 / zb)
        if w >= REVEAL_PX:
            sel.append(dict(o, zf=zf, zb=zb, reveal_px=round(w, 1)))
    return sel


def _lin(u8):
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def separate(g, d, sel, Zb, plate=None):
    """Remove (a) hidden Gaussians inside an object's mask that look like the background behind it (SHARP's
    background-coloured guesses: the halo / smear when turning) and (b) Gaussians hanging in the depth gap just
    outside the mask (rubber sheet). Hidden Gaussians that look like the object (its own back layer, another object
    behind it) are kept. Without a plate yet, only (b) is applied."""
    u, v, z, inb = proj(g, d)
    drop = torch.zeros_like(inb)
    Zb_t = torch.from_numpy(Zb.astype(np.float32)).cuda()
    col = g.colors[0]
    photo_t = torch.from_numpy(_lin(d["img_s"])).cuda()
    plate_t = torch.from_numpy(_lin(plate)).cuda() if plate is not None else None
    stats = {}
    # R06: a splat on another selected object's own surface belongs to that object (pipe base on the housing)
    other_keep = {}
    fr = {o["name"]: torch.from_numpy(front_depth_raw(g, d, ndimage.binary_dilation(o["m_s"], iterations=3))
                                      .astype(np.float32)).cuda() for o in sel}
    for o in sel:
        k = torch.zeros_like(inb)
        for o2 in sel:
            if o2 is o:
                continue
            m2 = torch.from_numpy(ndimage.binary_dilation(o2["m_s"], iterations=3)).cuda()[v, u]
            F2 = fr[o2["name"]][v, u]
            k |= inb & m2 & ((z - F2).abs() <= 0.08 * F2)
        other_keep[o["name"]] = k
    for o in sel:
        m = o["m_s"]
        # thin parts (rims, spokes, wires, stems) are left as SHARP made them: cutting them frays them
        yy, xx = np.ogrid[-4:5, -4:5]
        thick = ndimage.binary_opening(m, structure=(yy * yy + xx * xx) <= 16)
        md = ndimage.binary_dilation(m, iterations=2) & ndimage.binary_dilation(thick, iterations=6)
        ring = (ndimage.binary_dilation(m, iterations=10) & ~ndimage.binary_dilation(m, iterations=2)
                & ndimage.binary_dilation(thick, iterations=14))
        F_raw = front_depth_raw(g, d, ndimage.binary_dilation(m, iterations=2))
        F_t = torch.from_numpy(F_raw.astype(np.float32)).cuda()
        md_t, ring_t = torch.from_numpy(md).cuda(), torch.from_numpy(ring).cuda()
        f_at, zb_at = F_t[v, u], Zb_t[v, u]
        in_m = inb & md_t[v, u]
        in_r = inb & ring_t[v, u]
        hidden = z > f_at * 1.03
        if plate_t is not None and os.environ.get("L20_HIDBG", "1") == "1":
            dp = (col - plate_t[v, u]).abs().sum(-1)
            do = (col - photo_t[v, u]).abs().sum(-1)
            bgish = dp < 0.7 * do
        else:
            bgish = torch.zeros_like(inb)
        ok2 = other_keep[o["name"]]
        d_in = in_m & hidden & bgish & ~ok2
        gap = (z > f_at * 1.06) & (z < zb_at * 0.92)
        d_ring = in_r & gap & ~ok2
        # R11 ghost rule: a hidden part of an object cannot lie deeper than the object's own visible depth range
        # (+15%). SHARP puts object-coloured copies far behind (horse ghost at 7x the head depth); they float
        # as translucent duplicates when turning. Receding objects (torii row) have a wide visible range -> kept.
        if os.environ.get("L20_GHOST", "1") == "1" and m.sum() >= 50:
            zmax = float(np.percentile(F_raw[m], 95))
            in_m2 = inb & torch.from_numpy(ndimage.binary_dilation(m, iterations=2)).cuda()[v, u]
            d_gh = in_m2 & hidden & (z > zmax * 1.15) & ~ok2
        else:
            d_gh = torch.zeros_like(inb)
        drop |= d_in | d_ring | d_gh
        stats[o["name"]] = dict(hidden_bg=int(d_in.sum()), sheet=int(d_ring.sum()), ghost=int(d_gh.sum()),
                                reveal_px=o["reveal_px"])
    return sub(g, ~drop), drop, stats


def trim_edge_spill(g, d, probe=None):
    """R12: SHARP's splats at the photo frame edge are large and reach past the frame (its guess of what is outside).
    With a generated border they show as a lighter scalloped halo over it when turning. Shrink each such splat
    (isotropically) so its 2.5-sigma footprint stops at the frame edge; drop centres outside the frame."""
    mv = g.mean_vectors[0]
    z = mv[:, 2].clamp(min=1e-4)
    u = d["f_d"] * mv[:, 0] / z + d["cx"]
    v = d["f_d"] * mv[:, 1] / z + d["cy"]
    de = torch.minimum(torch.minimum(u + 0.5, d["W"] - 0.5 - u), torch.minimum(v + 0.5, d["H"] - 0.5 - v))
    r = 2.5 * g.singular_values[0].max(dim=-1).values * d["f_d"] / z
    k = torch.where(r > de + 0.5, ((de + 0.5) / r.clamp(min=1e-6)).clamp(0.15, 1.0), torch.ones_like(r))
    keep = de > -0.5
    touched = (k < 1) | ~keep
    # guard: a spill splat that is the only cover of some view (no border behind it there) is restored, so the
    # trim never opens a black hole. Probe views = the viewer's extreme corners and sides.
    if probe is not None and touched.any():
        g_try = sub(Gaussians3D(g.mean_vectors, g.singular_values * k[None, :, None], g.quaternions, g.colors,
                                g.opacities), keep)
        g_all0, g_all1 = cat(g, *probe), cat(g_try, *probe)
        restore = torch.zeros_like(touched)
        import l20_base as Bz
        K = Bz.K_of(d)
        for yaw, pit in ((-28, 0), (28, 0), (-28, 12), (28, 12), (-28, -12), (28, -12), (0, 12), (0, -12)):
            a0 = Bz.render(g_all0, d, yaw, pit)[1]
            a1 = Bz.render(g_all1, d, yaw, pit)[1]
            hole = ndimage.binary_dilation((a1 < 0.6) & (a0 >= 0.6), iterations=6)
            if not hole.any():
                continue
            E = Bz.C12.cam_2d(d["P"], float(yaw), float(pit), 0.0).to(mv)
            pc = mv @ E[:3, :3].T + E[:3, 3]
            zc = pc[:, 2].clamp(min=1e-4)
            uu = (K[0, 0] * pc[:, 0] / zc + K[0, 2]).round().long()
            vv = (K[1, 1] * pc[:, 1] / zc + K[1, 2]).round().long()
            ok = (pc[:, 2] > 1e-3) & (uu >= 0) & (uu < d["W"]) & (vv >= 0) & (vv < d["H"])
            ht = torch.from_numpy(hole).to(mv.device)
            hit = torch.zeros_like(touched)
            hit[ok] = ht[vv[ok], uu[ok]]
            restore |= hit & touched
        k = torch.where(restore, torch.ones_like(k), k)
        keep = keep | restore
    g1 = Gaussians3D(g.mean_vectors, g.singular_values * k[None, :, None], g.quaternions, g.colors, g.opacities)
    return sub(g1, keep), dict(shrunk=int((k < 1).sum()), dropped=int((~keep).sum()),
                               restored=int(restore.sum()) if probe is not None and touched.any() else 0)


def row_fill(val, known, unknown, fallback):
    """R13: fill `unknown` per image row by linear interpolation (in log) between the nearest known pixels left and
    right in that row; one side only -> that side's value; neither -> `fallback`. Ground and most backgrounds keep
    depth along rows, so a 2D membrane (which mixes far rows into near ones) is the wrong prior behind objects."""
    H, W = val.shape
    lv = np.log(np.clip(val, 1e-4, None))
    xs = np.arange(W)[None, :].repeat(H, 0)
    kl = np.where(known, xs, -1)
    left = np.maximum.accumulate(kl, axis=1)
    kr = np.where(known, xs, W)
    right = np.minimum.accumulate(kr[:, ::-1], axis=1)[:, ::-1]
    rr = np.arange(H)[:, None].repeat(W, 1)
    hasL, hasR = left >= 0, right < W
    vL = lv[rr, np.clip(left, 0, W - 1)]
    vR = lv[rr, np.clip(right, 0, W - 1)]
    t = np.where(hasL & hasR, (xs - left) / np.maximum(right - left, 1), 0.0)
    out = np.where(hasL & hasR, vL * (1 - t) + vR * t, np.where(hasL, vL, np.where(hasR, vR, np.log(np.clip(fallback, 1e-4, None)))))
    return np.where(unknown, np.exp(out), val)


def bg_fit(Z0, Zm, bgmask, seed=0):
    """R13: robust log-log fit Z0 ~ exp(a) * Zm^b over background pixels (b in [0.5, 1.5]). -> (a, b, inlier share)."""
    ok = bgmask & np.isfinite(Z0) & (Z0 > 1e-3) & np.isfinite(Zm) & (Zm > 1e-3)
    x, y = np.log(Zm[ok]), np.log(Z0[ok])
    if x.size < 500:
        return None
    rng = np.random.default_rng(seed)
    sub = rng.choice(x.size, min(20000, x.size), replace=False)
    xs, ys = x[sub], y[sub]
    best, bi = None, -1
    tol = np.log(1.4)
    for _ in range(400):
        i, j = rng.choice(xs.size, 2, replace=False)
        if abs(xs[i] - xs[j]) < 0.3:
            continue
        b = (ys[i] - ys[j]) / (xs[i] - xs[j])
        if not 0.5 <= b <= 1.5:
            continue
        a = ys[i] - b * xs[i]
        n = int((np.abs(ys - a - b * xs) < tol).sum())
        if n > bi:
            bi, best = n, (a, b)
    if best is None:
        return None
    a, b = best
    inl = np.abs(ys - a - b * xs) < tol
    A = np.stack([np.ones(inl.sum()), xs[inl]], 1)          # refine on inliers
    a, b = np.linalg.lstsq(A, ys[inl], rcond=None)[0]
    b = float(np.clip(b, 0.5, 1.5))
    return float(a), b, float(inl.mean())


def bg_correct(g, d, Z0, Zfit, bgmask):
    """Move background front splats whose depth is off the plate fit by > x2 to the fit (soft, along rays)."""
    res = np.log(np.clip(Z0, 1e-4, None)) - np.log(np.clip(Zfit, 1e-4, None))
    w = np.clip((np.abs(res) - np.log(1.5)) / (np.log(2.5) - np.log(1.5)), 0, 1)
    w = np.where(bgmask & np.isfinite(res), w, 0.0)
    w = ndimage.gaussian_filter(w, 3.0)
    lk = np.where(np.isfinite(res), -res * w, 0.0)
    u, v, z, inb = proj(g, d)
    Zt = torch.from_numpy(np.nan_to_num(Z0, nan=1e9).astype(np.float32)).cuda()
    front = inb & (z <= Zt[v, u] * 1.10)
    k = torch.ones_like(z)
    kt = torch.from_numpy(np.exp(lk).astype(np.float32)).cuda()
    k[front] = kt[v[front], u[front]]
    mv = g.mean_vectors * k[None, :, None]
    sv = g.singular_values * k[None, :, None]
    g1 = Gaussians3D(mv, sv, g.quaternions, g.colors, g.opacities)
    return g1, dict(moved=int((front & ((k - 1).abs() > 0.05)).sum()), px=float((w > 0.5).mean()))


def front_depth_raw(g, d, region):
    """Nearest Gaussian depth per pixel inside region, nearest-filled outside (no median: thin parts survive)."""
    u, v, z, inb = proj(g, d)
    ok = inb & (g.opacities[0] > 0.1) & torch.from_numpy(region).cuda()[v, u]
    F = torch.full((d["H"] * d["W"],), float("inf"), device="cuda")
    F.scatter_reduce_(0, (v * d["W"] + u)[ok], z[ok], reduce="amin")
    F = F.view(d["H"], d["W"]).cpu().numpy()
    fin = np.isfinite(F)
    if fin.any():
        idx = ndimage.distance_transform_edt(~fin, return_distances=False, return_indices=True)
        F = F[idx[0], idx[1]]
    return F


# ------------------------------------------------------------------------------------------------ S3 behind layer
def plate(d, region, prompt):
    img = d["img_s"]
    if not USE_GEN:
        return L.inp.lama_inpaint(img, region, max_side=1024)
    emb = L.F1.embed({"bg": prompt})["bg"]
    import l20_fp4 as F4
    gen = F4.get()
    out = gen.fill(np.ascontiguousarray(img), region, emb, long=1280, steps=24, guidance=30.0, seed=0, strength=1.0)
    gen.release()
    del gen
    gc.collect()
    torch.cuda.empty_cache()
    return out


def upright_cut_rule(d):
    """R18: L11 drops the upright rule for any object touching the frame. A rigid post/column cut at the TOP or the
    sides is still straight and its ground contact (lower end) is visible; only a cut bottom hides the contact.
    VLM says upright + rigid shape + taller than wide + lower end inside the frame -> upright."""
    things = {str(t.get("name")): t for t in (d.get("parse") or {}).get("things", [])}
    changed = []
    for o in d["objs"]:
        t = things.get(o["name"])
        if o.get("upright") or t is None or not t.get("upright") or o.get("role") == "surface":
            continue
        if o.get("shape") not in ("cylinder", "box", "flat-rect", "architecture"):
            continue
        ys, xs = np.nonzero(o["m_s"])
        if not ys.size:
            continue
        Hm = o["m_s"].shape[0]
        e_ = max(3, round(0.01 * max(o["m_s"].shape)))
        if ys.max() >= Hm - 1 - e_:
            continue
        if (ys.max() - ys.min() + 1) >= 1.2 * (xs.max() - xs.min() + 1):
            o["upright"] = True
            changed.append(o["name"])
    return changed


def prepare(slug, sharp):
    t0 = time.time()
    d = Bz.load_scene(slug, sharp)
    if os.environ.get("L20_UPCUT", "1") == "1":
        d["upcut"] = upright_cut_rule(d)
    g1, rst = rigid(d)
    A0, Z0 = render0(g1, d)
    sel = select_objects(g1, d, Z0)
    c = dict(d=d, g1=g1, rst=rst, A0=A0, Z0=Z0, sel=sel, t0=t0)
    if sel:
        union = np.zeros_like(sel[0]["m_s"])
        for o in sel:
            union |= o["m_s"]
        Wd = max(d["W"], d["H"])
        region = ndimage.binary_dilation(union, iterations=max(6, round(0.012 * Wd)))
        zmin_obj = min(o["zf"] for o in sel)
        known = (~region) & (Z0 > zmin_obj * 1.03) & (A0 > 0.5)
        Zb = harmonic(np.where(np.isfinite(Z0), Z0, 1.0), known, ~known & ndimage.binary_dilation(region, iterations=4))
        c.update(union=union, region=region, Zb=Zb)
    c["t_prep"] = time.time() - t0
    return c


def plates(cs):
    import l20_plate as PL
    items = [(s, c["d"]["img_s"], [o["name"] for o in c["sel"]]) for s, c in cs.items() if c["sel"]]
    if not items:
        return
    t0 = time.time()
    cache = Bz.OUT / "plate_cache"
    cache.mkdir(parents=True, exist_ok=True)
    q4 = os.environ.get("L20_QIE", "fp4") == "fp4"
    key = lambda s, names: cache / f"{s}__{'_'.join(n.replace(' ', '-') for n in names)}{'__q4' if q4 else ''}.png"
    outs = {}
    todo = []
    for s, img, names in items:
        k = key(s, names)
        if k.exists():
            outs[s] = (np.asarray(Image.open(k).convert("RGB")), 0.0)
        else:
            todo.append((s, img, names))
    if todo:
        if q4:
            import l20_plate4 as PL4
            new = PL4.qie_remove_fp4(todo)
        else:
            new = PL.qie_remove(todo)
        for s, img, names in todo:
            Image.fromarray(new[s][0]).save(key(s, names))
            outs[s] = new[s]
    for s, c in cs.items():
        if not c["sel"]:
            continue
        q, tq = outs[s]
        qa, ainfo = PL.align(q, c["d"]["img_s"], c["region"])
        c["plate"] = PL.drift_fix(qa, c["d"]["img_s"], c["region"])
        c["t_plate"] = tq
        c["align"] = ainfo
    print(f"  plates {len(items)} in {time.time() - t0:.1f}s", flush=True)


def finish(slug, c, sharp):
    t1 = time.time()
    d = c["d"]
    od = Bz.OUT / TAG / slug
    od.mkdir(parents=True, exist_ok=True)
    g_raw = d["g"]
    sel = c["sel"]
    info = {}
    if not sel:
        g_out = c["g1"]
    else:
        P_img = c["plate"]
        Image.fromarray(P_img).save(od / "plate.jpg", quality=92)
        g2, drop, sst = separate(c["g1"], d, sel, c["Zb"], P_img)
        c.update(g2=g2, drop=drop, sst=sst)
        A0, Z0 = c["A0"], c["Z0"]
        valid0 = np.isfinite(Z0) & (Z0 > 1e-3) & (A0 > 0.5)
        zanchor = float(np.percentile(Z0[valid0], 1))
        # plate depth: SHARP's own relative shape of the plate (a left-over base stays near, open water stays far),
        # scaled to the photo's depth by a smooth ratio field fitted outside the objects
        gm = L.core.predict(sharp, P_img, d["f_d"], cx=d["cx"], cy=d["cy"])
        Am, Zm = render0(gm, d)
        del gm
        reg, un = c["region"], c["union"]
        known = (~reg) & valid0 & (Am > 0.5) & np.isfinite(Zm) & (Zm > 1e-3) & ~ndimage.binary_dilation(un, iterations=3)
        r = np.where(known, Z0 / np.where(known, Zm, 1.0), 1.0)
        rf = harmonic(r, known, ~known)
        Zp = np.where(np.isfinite(Zm) & (Zm > 1e-3), Zm, c["Zb"] / np.maximum(rf, 1e-3)) * rf
        Zp = np.where(un, np.maximum(Zp, Z0 * 1.03), Zp)
        c["Zp"] = Zp
        gb = L16.predict_injected_snapped(sharp, P_img, d["f_d"], d["cx"], d["cy"], Zp, z_min_anchor=zanchor)
        ub, vb, zb_, inbb = proj(gb, d)
        keep_b = inbb & torch.from_numpy(ndimage.binary_dilation(c["union"], iterations=3)).cuda()[vb, ub]
        gB = sub(gb, keep_b)
        g_out = cat(c["g2"], gB)
        info = dict(objects=c["sst"], plate_pts=int(keep_b.sum()), dropped=int(c["drop"].sum()), align=c.get("align"))
        ov = d["img_s"].copy()
        reg, un = c["region"], c["union"]
        ov[reg & ~un] = (0.5 * ov[reg & ~un] + [0, 90, 0]).astype(np.uint8)
        ov[un] = (0.5 * ov[un] + [110, 0, 110]).astype(np.uint8)
        Image.fromarray(ov).save(od / "regions.jpg", quality=85)
    c["g_out"] = g_out
    g_side = None
    if sel and os.environ.get("L20_SIDE", "1") == "1":
        import l20_side as SD
        shells, sh_info = [], {}
        for o in sel:
            sh, inf = SD.build_shell(d, c["g2"], o, c["Z0"], c["Zp"])
            sh_info[o["name"]] = inf
            if sh is not None:
                shells.append(sh)
        g_side = cat(g_out, *shells) if shells else g_out
        info["side"] = sh_info
    c["g_side"] = g_side
    torch.save([t.detach().cpu() for t in (g_out.mean_vectors, g_out.singular_values, g_out.quaternions, g_out.colors,
                                           g_out.opacities)], od / "g.pt")
    t_lift = time.time() - t1
    ims, lbs = [], []
    for (y, p) in EVAL:
        for nm, gg in (("SHARP", g_raw), (f"L20 {TAG}", g_out)) + ((("+side shell", g_side),) if g_side is not None else ()):
            im, al, _ = Bz.render(gg, d, y, p)
            ims.append(im)
            lbs.append(f"{nm} yaw {y:+d} pitch {p:+d}")
    Bz.grid(ims, lbs, 3 if g_side is not None else 2, 520).save(od / "compare.jpg", quality=88)
    if sel:
        ys_, xs_ = np.nonzero(c["union"])
        cy0, cy1, cx0, cx1 = ys_.min(), ys_.max(), xs_.min(), xs_.max()
        ph, pw = int(0.25 * (cy1 - cy0)), int(0.35 * (cx1 - cx0))
        box = (max(0, cx0 - pw), max(0, cy0 - ph), min(d["W"], cx1 + pw), min(d["H"], cy1 + ph))
        zims, zlbs = [], []
        for (y, p) in ((-28, 0), (28, 0), (0, 15), (-20, -10)):
            for nm, gg in (("SHARP", g_raw), (f"L20 {TAG}", g_out)) + ((("+side shell", g_side),) if g_side is not None else ()):
                im, al, _ = Bz.render(gg, d, y, p, bg=(40, 40, 40))
                zims.append(im[box[1]:box[3], box[0]:box[2]])
                zlbs.append(f"{nm} yaw {y:+d} pitch {p:+d}")
        Bz.grid(zims, zlbs, 3 if g_side is not None else 2, 420).save(od / "zoom.jpg", quality=88)
    if g_side is not None:
        torch.save([t.detach().cpu() for t in g_side], od / "g_side.pt")
    st = dict(slug=slug, selected=[(o["name"], o["reveal_px"]) for o in sel], info=info,
              t=dict(prep=round(c["t_prep"], 1), plate=round(c.get("t_plate", 0), 1), lift=round(t_lift, 1)),
              total_s=round(c["t_prep"] + c.get("t_plate", 0) + t_lift, 1))
    (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(f"[L20 {TAG}] {slug}: {st}", flush=True)
    return st


def main():
    sharp = L.core.load_model()
    cs = {s: prepare(s, sharp) for s in sys.argv[1:]}
    sharp.cpu()
    torch.cuda.empty_cache()
    plates(cs)
    sharp.cuda()
    for s, c in cs.items():
        finish(s, c, sharp)


if __name__ == "__main__":
    main()
