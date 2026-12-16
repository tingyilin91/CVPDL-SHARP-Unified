"""Depth analysis -> test of every proposed part on SHARP 原版 (results/fast_ext/analysis/index.html).

Each part is a low-dimensional edit in disparity (1/z) of SHARP's own scene, moved with p_transport (no second
SHARP pass, the input view stays the photo):
  A  turn axis from the photo's vertical vanishing point (image evidence) instead of SHARP's floor fit
  B  lines: along an image segment that points to vanishing direction D, a straight 3D line has 1/z = s |r x D|
     (r = K^-1 p).  s from SHARP (median), the shape from the image; the change spreads over depth-continuous
     cells (screened diffusion), stops at depth steps and at people
  D  a standing person whose 3D head-feet axis leans > LEAN_MIN from the turn axis: 1/z += beta (v - v_feet) inside
     the person (a projective shear: no flattening), beta so the axis is upright; feet stay where they are
  C  transparent umbrella (m1_glass masks): shell (ribs, drops, rim) on a dome in front, the street seen through it
     continued from the street outside, the holder keeps its depth
Versions rendered (only when the part changes the photo): A, A+B, A+D, A+C, all.
    python src/core/w1_run.py [prefixes]   -> results/fast_ext/w1/<slug>/<tag>/, runs.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
sys.path[:0] = [str(SELF), str(ROOT / "tools")]
import common as FC  # noqa: E402
import p1_run as P1  # noqa: E402
import p_transport as T  # noqa: E402
import sharp_core as core  # noqa: E402
import v1_run as V  # noqa: E402

OUT = Path(os.environ.get("W1_OUT", str(ROOT / "work" / "fast_ext" / "w1")))
D0 = ROOT / "work" / "fast_ext" / "d0"
VP_MIN_N, VP_MIN_SUP, VP_MAX_TILT = 20, 0.15, 40.0
SEG_MIN = 0.03          # B: segments >= 3 % of the image diagonal
B_MAX_REL = 0.35        # B: a segment whose fit needs > 35 % disparity change is not that 3D line -> skipped
B_FADE = 0.08           # B: change fades over 8 % of the grid
LEAN_MIN = float(os.environ.get("W1_LEAN_MIN", "8"))
APEX, RIM, BEHIND = 0.80, 0.88, 1.08  # C: same dome as m1_glass
C_BAND = float(os.environ.get("W1_C_BAND", "0.08"))


def lines(slug, w, h):
    p = D0 / slug / "lines.npz"
    if not p.exists():
        return None
    L = np.load(p)
    js = json.loads((D0 / slug / "lines.json").read_text())
    seg = L["seg"].copy()
    y0, _, x0, _ = js["box"]
    seg[:, [0, 2]] += x0
    seg[:, [1, 3]] += y0
    return {"seg": seg, "lab": L["lab_as"], "V": L["V_as"], "vps": js["vps_assumed"]}


# ---------------------------------------------------------------- A
def axis_vp(Ln):
    """Down direction (camera coords, +y down) from the vertical vanishing point, or None."""
    if Ln is None:
        return None, "no lines"
    V_ = np.asarray(Ln["V"], float)
    k = int(np.argmax(np.abs(V_[:, 1])))
    v = V_[k] / np.linalg.norm(V_[k])
    v = v * np.sign(v[1])
    tilt = math.degrees(math.acos(min(1.0, abs(v[1]))))
    info = Ln["vps"][k]
    why = f"vertical VP: {info['n']} segments, support {info['support']}, tilt {tilt:.1f}"
    if info["n"] < VP_MIN_N or info["support"] < VP_MIN_SUP or tilt > VP_MAX_TILT:
        return None, why + " -> not reliable"
    return v, why


# ---------------------------------------------------------------- shared
def spread(dfix, fixed, z0, L, barrier=None, thr=0.05, iters=3000):
    lam = 1.0 / max(L, 1.0) ** 2
    cs = []
    for dim, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        zn = torch.roll(z0, sh, dim)
        c = ((zn - z0).abs() / z0.clamp(min=1e-6) < thr).float()
        if barrier is not None:
            c = c * (~barrier).float() * (~torch.roll(barrier, sh, dim)).float()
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


def masked_smooth(a, m, s):
    k = torch.exp(-torch.arange(-3 * int(s) - 1, 3 * int(s) + 2, device=a.device).float() ** 2 / (2 * s * s))
    k = k / k.sum()
    p = len(k) // 2

    def bl(x):
        x = F.conv2d(x[None, None], k.view(1, 1, 1, -1), padding=(0, p))
        return F.conv2d(x, k.view(1, 1, -1, 1), padding=(p, 0))[0, 0]
    mf = m.float()
    return bl(a * mf) / bl(mf).clamp(min=1e-6)


def pushpull(val, valid):
    """Fill invalid cells from valid ones by a masked pyramid (smooth membrane-like fill, any hole size)."""
    v, m = val[None, None] * valid[None, None].float(), valid[None, None].float()
    pyr = [(v, m)]
    while min(v.shape[-2:]) > 2:
        v, m = F.avg_pool2d(v, 2, ceil_mode=True), F.avg_pool2d(m, 2, ceil_mode=True)
        pyr.append((v, m))
    v, m = pyr[-1]
    cur = v / m.clamp(min=1e-6)
    for v, m in reversed(pyr[:-1]):
        up = F.interpolate(cur, size=v.shape[-2:], mode="bilinear", align_corners=False)
        cur = torch.where(m > 0.999, v / m.clamp(min=1e-6), (v + (1 - m) * up))
    return cur[0, 0]


def persons(slug, w, h, n):
    out = {}
    for k, m in V.person_masks(slug, w, h).items():
        out[k] = (m, V.grid_mask(m, n))
    return out


# ---------------------------------------------------------------- B
def line_delta(z0, Ln, f, w, h, barrier, st):
    """Disparity change (n x n) that makes every reliable segment a straight 3D line along its vanishing direction."""
    n = z0.shape[0]
    zc = z0.cpu().numpy()
    zmin = -F.max_pool2d(-z0[None, None], 3, 1, 1)[0, 0].cpu().numpy()
    bar = barrier.cpu().numpy()
    acc = np.zeros((n, n))
    cnt = np.zeros((n, n))
    used = skipped = 0
    diag = math.hypot(w, h)
    for s_, l_ in zip(Ln["seg"], Ln["lab"]):
        if l_ < 0 or math.hypot(s_[2] - s_[0], s_[3] - s_[1]) < SEG_MIN * diag:
            continue
        D = np.asarray(Ln["V"][l_], float)
        t = np.linspace(0.05, 0.95, 40)
        x = s_[0] + t * (s_[2] - s_[0])
        y = s_[1] + t * (s_[3] - s_[1])
        ix = np.clip((x / w * n).astype(int), 1, n - 2)
        iy = np.clip((y / h * n).astype(int), 1, n - 2)
        if bar[iy, ix].mean() > 0.3:
            continue
        r = np.stack([(x - w / 2) / f, (y - h / 2) / f, np.ones_like(x)], 1)
        g = np.linalg.norm(np.cross(r, D[None]), axis=1)
        d = 1.0 / zmin[iy, ix]
        s = np.median(d / g)
        dt = s * g
        rel = np.abs(dt - d) / d
        if np.median(rel) > B_MAX_REL:
            skipped += 1
            continue
        used += 1
        for a, b, dd, dtt in zip(iy, ix, d, dt):
            nb = zc[a - 1:a + 2, b - 1:b + 2]
            sel = nb <= zmin[a, b] * 1.03
            for (u, v) in zip(*np.nonzero(sel)):
                if bar[a - 1 + u, b - 1 + v]:
                    continue
                acc[a - 1 + u, b - 1 + v] += dtt - dd
                cnt[a - 1 + u, b - 1 + v] += 1
    st["B_segments_used"], st["B_segments_skipped"] = used, skipped
    if used == 0:
        return None
    fixed = torch.from_numpy(cnt > 0).cuda()
    dfix = torch.from_numpy(np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)).float().cuda()
    dd = spread(dfix, fixed, z0, B_FADE * n, barrier=barrier)
    dd = torch.where(barrier, torch.zeros_like(dd), dd)
    st["B_cells_fixed"] = int(fixed.sum())
    fr = (dfix.abs() * z0)[fixed]
    st["B_fixed_rel_p50_p95"] = [round(float(torch.quantile(fr, 0.5)), 3), round(float(torch.quantile(fr, 0.95)), 3)]
    st["B_rel_change_p95"] = round(float(torch.quantile((dd.abs() * z0)[dd != 0][::5], 0.95)) if (dd != 0).any() else 0.0, 3)
    return dd


# ---------------------------------------------------------------- D
def upright_delta(g, z0, prs, up, f, w, h, st):
    n = z0.shape[0]
    hw = n * n
    X = g.mean_vectors[0, :hw].view(n, n, 3).float().cpu().numpy()
    dd = torch.zeros_like(z0)
    lab = {}
    st["D"] = []
    upn = up / np.linalg.norm(up)
    for k, (mfull, M) in prs.items():
        Mn = M.cpu().numpy()
        if Mn.sum() < 1500:
            continue
        ys, xs = np.nonzero(mfull)
        hgt, wid = ys.max() - ys.min(), np.percentile(xs, 95) - np.percentile(xs, 5)
        feet_vis = ys.max() < 0.985 * h
        head_vis = ys.min() > 0.01 * h
        E = ndi.binary_erosion(Mn, iterations=2)
        yy, xx = np.nonzero(E)
        if len(yy) < 500:
            continue
        y0, y1 = yy.min(), yy.max()
        H = y1 - y0

        def band(a, b):
            B = E.copy()
            B[:int(y0 + a * H)] = False
            B[int(y0 + b * H) + 1:] = False
            return B
        Bh, Bf = band(0, 0.12), band(0.88, 1.0)
        Xh, Xf = np.median(X[Bh], 0), np.median(X[Bf], 0)
        ax = Xh - Xf
        lean = math.degrees(math.acos(min(1.0, abs(ax @ upn) / np.linalg.norm(ax))))
        rec = {"person": k, "lean_deg": round(lean, 1), "tall": round(float(hgt / max(wid, 1)), 2), "feet_visible": bool(feet_vis),
               "head_visible": bool(head_vis)}
        st["D"].append(rec)
        if lean < LEAN_MIN or not feet_vis or not head_vis or hgt / max(wid, 1) < 1.8:
            continue
        vh = (np.median(np.nonzero(Bh)[0]) + 0.5) / n * h
        vf = (np.median(np.nonzero(Bf)[0]) + 0.5) / n * h
        dh = 1.0 / Xh[2]
        rh = Xh / Xh[2]
        best = (lean, 0.0)
        for beta in np.linspace(-0.7 * dh, 0.7 * dh, 281) / (vh - vf):
            dn = dh + beta * (vh - vf)
            if dn <= 0.2 * dh:
                continue
            a2 = rh / dn - Xf
            ang = math.degrees(math.acos(min(1.0, abs(a2 @ upn) / np.linalg.norm(a2))))
            if ang < best[0]:
                best = (ang, beta)
        rec["lean_after_deg"] = round(best[0], 1)
        rows = (torch.arange(n, device=z0.device).float()[:, None] + 0.5) / n * h
        dd = torch.where(M, best[1] * (rows - vf) * torch.ones_like(z0), dd)
        lab[k] = M
    return (dd if lab else None), lab


# ---------------------------------------------------------------- C
def glass_targets(slug, img, z0, w, h, st):
    p = ROOT / "work" / "fast_ext" / "m1" / slug / "glass"
    if not (p / "masks.npz").exists():
        return None
    import glass_layers as GL
    seg = json.loads((p / "seg.json").read_text())
    Z = np.load(p / "masks.npz")
    n = z0.shape[0]
    kinds = seg["kinds"]
    solids = [k for k in Z.files if kinds.get(k) == "solid"]
    glass = [k for k in Z.files if kinds.get(k) == "glass"]
    if not glass:
        return None
    rs = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127  # noqa: E731
    Sg = {k: V.grid_mask(rs(Z[k]), n) for k in solids}
    solid_any = torch.zeros_like(z0, dtype=torch.bool)
    for m in Sg.values():
        solid_any |= m
    G = {k: rs(Z[k]) for k in glass}
    Gg = {k: V.grid_mask(m, n) for k, m in G.items()}
    glass_any = torch.zeros_like(solid_any)
    for m in Gg.values():
        glass_any |= m
    zt = z0.clone()
    lab = torch.ones_like(z0, dtype=torch.long)
    # the street seen through: log z continued inward from the street around (not glass, not solid)
    outside = ~glass_any & ~solid_any
    lz = torch.log(masked_smooth(z0, outside, 3.0).clamp(min=1e-4))
    lz_in = pushpull(lz, outside)
    street = torch.exp(lz_in)
    st["C"] = []
    fronts = {}
    for k in glass:
        M = Gg[k]
        if M.sum() < 100:
            continue
        hold = max(solids, key=lambda s: int((Sg[s] & M).sum())) if solids else None
        hm = (Sg[hold] & M) if hold else M
        anchor = float(torch.quantile(z0[hm].float(), 0.2)) if hm.sum() > 20 else float(torch.quantile(z0[M].float(), 0.1))
        dist = torch.from_numpy(ndi.distance_transform_edt(M.cpu().numpy())).float().cuda()
        phi = 1 - (1 - dist / dist.max().clamp(min=1)) ** 2
        Zf = anchor * (RIM - (RIM - APEX) * phi)
        det = GL.glass_details_bounded(img, G[k])
        shell = V.grid_mask(det, n) | (torch.from_numpy(np.asarray(Image.fromarray(det.astype(np.uint8) * 255).resize((n, n), Image.BOX))).cuda() > 60)
        shell = shell & M & ~solid_any
        fronts[k] = (M, Zf, shell)
        st["C"].append({"glass": k, "holder": hold, "anchor_m": round(anchor, 3), "shell_frac": round(float(shell.sum() / M.sum()), 3)})
    li = 3
    # next to a solid (the holder's head) the street moving back would open a hole SHARP never filled: there the
    # change fades in over C_BAND of the grid (the background stretches instead, as SHARP does at any silhouette)
    dsol = torch.from_numpy(ndi.distance_transform_edt(~solid_any.cpu().numpy())).float().cuda()
    wgt = (dsol / (C_BAND * n)).clamp(0, 1)
    for k, (M, Zf, shell) in fronts.items():
        see = M & ~solid_any & ~shell
        tgt = torch.maximum(street, BEHIND * Zf)
        tgt = torch.exp(torch.lerp(torch.log(z0), torch.log(tgt), wgt))
        zt = torch.where(see, tgt, zt)
        zt = torch.where(shell, Zf, zt)
        lab = torch.where(see, torch.full_like(lab, 2), lab)
        lab = torch.where(shell, torch.full_like(lab, li), lab)
        li += 1
    for i, (k, m) in enumerate(Sg.items()):
        lab = torch.where(m, torch.full_like(lab, 20 + i), lab)
    return zt, lab


FC_STEM = [None]
E_K = float(os.environ.get("W1_E_K", "3"))     # E: a Gaussian at a depth step may be at most E_K x longer along its ray than across
E_STEP = 1.10                                   # E: depth step = max/min depth over a 5 x 5 cell window > 10 %


@torch.no_grad()
def edge_clamp(g, st):
    """E: SHARP bridges a depth step with Gaussians stretched along the view ray (front edge -> background); turned,
    they show as streaks dragged out of the silhouette.  Shrink their length along the ray to E_K x their width
    across it (the input view barely changes: the footprint is the across-ray part)."""
    X = g.mean_vectors[0].float()
    N_ = X.shape[0]
    hw = N_ // 2
    n = int(round(hw ** 0.5))
    z0 = X[:hw, 2].view(n, n)
    mx = F.max_pool2d(z0[None, None], 5, 1, 2)[0, 0]
    mn = -F.max_pool2d(-z0[None, None], 5, 1, 2)[0, 0]
    step = (mx / mn.clamp(min=1e-6) > E_STEP).flatten()
    cell = torch.arange(N_, device=X.device) % hw
    cand = step[cell]
    q = g.quaternions[0].float().clone()
    s = g.singular_values[0].float().clone()
    idx = torch.nonzero(cand).flatten()
    if len(idx) == 0:
        return g, 0
    u = F.normalize(X[idx], dim=-1)
    Rm = T.quat_to_rotmat(q[idx])
    Sig = Rm @ torch.diag_embed(s[idx] ** 2) @ Rm.transpose(1, 2)
    sr2 = torch.einsum("ni,nij,nj->n", u, Sig, u)
    Pp = torch.eye(3, device=X.device)[None] - u[:, :, None] * u[:, None, :]
    lat = torch.linalg.matrix_norm(Pp @ Sig @ Pp, ord=2) if False else (Pp @ Sig @ Pp).diagonal(dim1=1, dim2=2).sum(-1) / 2
    c = torch.clamp(E_K * lat.clamp(min=1e-20).sqrt() / sr2.clamp(min=1e-20).sqrt(), max=1.0)
    sel = c < 1.0
    idx, u, Sig, c = idx[sel], u[sel], Sig[sel], c[sel]
    A = torch.eye(3, device=X.device)[None] + (c - 1)[:, None, None] * u[:, :, None] * u[:, None, :]
    S2 = A @ Sig @ A.transpose(1, 2)
    S2 = 0.5 * (S2 + S2.transpose(1, 2))
    tr = (S2[:, 0, 0] + S2[:, 1, 1] + S2[:, 2, 2]).clamp(min=1e-20)
    Am = (S2 / tr[:, None, None]).double()
    ev = torch.empty(len(Am), 3, device=X.device, dtype=Am.dtype)
    Vv = torch.empty_like(Am)
    prev = torch.backends.cuda.preferred_linalg_library()
    torch.backends.cuda.preferred_linalg_library("magma")
    try:
        for i in range(0, len(Am), 262144):
            ev[i:i + 262144], Vv[i:i + 262144] = torch.linalg.eigh(Am[i:i + 262144])
    finally:
        torch.backends.cuda.preferred_linalg_library(prev)
    ev, Vv = (ev * tr[:, None]).float(), Vv.float()
    det = torch.linalg.det(Vv)
    Vv[:, :, 0] = Vv[:, :, 0] * torch.where(det < 0, -1.0, 1.0)[:, None]
    q[idx] = T.rotmat_to_quat(Vv)
    s[idx] = ev.clamp(min=1e-14).sqrt()
    st["E_clamped"] = int(len(idx))
    st["E_clamped_frac"] = round(len(idx) / N_, 4)
    return type(g)(mean_vectors=g.mean_vectors, singular_values=s[None], quaternions=q[None], colors=g.colors, opacities=g.opacities), len(idx)


def main() -> int:
    stems = FC.resolve_stems(sys.argv[1:]) if sys.argv[1:] else list(json.loads((ROOT / "data" / "photos_sharp" / "intrinsics.json").read_text()))
    model = core.load_model()
    runs_f = OUT / "runs.json"
    OUT.mkdir(parents=True, exist_ok=True)
    runs = json.loads(runs_f.read_text()) if runs_f.exists() else {}
    for stem in stems:
        FC_STEM[0] = stem
        info = FC.load_photo_and_camera(stem)
        slug, img, w, h = info["slug"], info["img"], info["w"], info["h"]
        f = float(info["f_px"])
        P = np.asarray(info["P"], float)
        if len(P) < 7:
            P = np.array([*P[:4], 0.0, 1.0, 0.0])
        degs = json.loads((ROOT / "work" / "e41" / slug / "metrics.json").read_text())["page_degs"]
        st = {"P_sharp": [round(float(x), 4) for x in P]}
        g = core.predict(model, img, f)
        hw = g.mean_vectors.shape[1] // 2
        n = int(round(hw ** 0.5))
        z0 = g.mean_vectors[0, :hw, 2].view(n, n).float()
        Ln = lines(slug, w, h)
        # A
        down, why = axis_vp(Ln)
        st["A"] = why
        PA = P.copy()
        if down is not None:
            PA[4:7] = down
            st["A_axis_change_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(down @ P[4:7]) / np.linalg.norm(P[4:7]))))), 1)
        vers = {}
        if down is not None and st["A_axis_change_deg"] >= 2.0:
            vers["A"] = g
        prs = persons(slug, w, h, n)
        barrier = torch.zeros_like(z0, dtype=torch.bool)
        for _, M in prs.values():
            barrier |= M
        dB = line_delta(z0, Ln, f, w, h, barrier, st) if Ln is not None else None
        dD, labD = upright_delta(g, z0, prs, PA[4:7], f, w, h, st)
        gl = glass_targets(slug, img, z0, w, h, st)
        st["n"] = n

        def apply(dd_list, glass=None):
            d0 = 1.0 / z0
            dsum = torch.zeros_like(z0)
            lab = torch.ones_like(z0, dtype=torch.long)
            for i, (_, M) in enumerate(prs.values()):
                lab = torch.where(M, torch.full_like(lab, 60 + i), lab)
            for dd, lb in dd_list:
                dsum = dsum + dd
                for i, M in enumerate(lb.values() if lb else []):
                    lab = torch.where(M, torch.full_like(lab, 40 + i), lab)
            dn = torch.maximum(d0 + dsum, 0.25 * d0)
            zt = 1.0 / dn
            if glass is not None:
                zg, lg = glass
                sel = lg != 1
                zt = torch.where(sel, zg, zt)
                lab = torch.where(sel, lg, lab)
            r = (zt / z0).clamp(0.2, 5.0)
            return T.transport(g, r, lab, f, w, h, slope_max=1.0)
        if dB is not None:
            vers["AB"] = apply([(dB, None)])
        if dD is not None:
            vers["AD"] = apply([(dD, labD)])
        if gl is not None:
            vers["AC"] = apply([], gl)
        # B is NOT in "all": tested on 24 photos it bent the cake's paper cup into the tray and changed nothing visible
        # on the station ; kept as its own version for the record
        parts = []
        if dD is not None:
            parts.append((dD, labD))
        if os.environ.get("W1_E", "1") == "1":
            vers["AE"], _ = edge_clamp(g, st)
        if len([v for v in vers if v not in ("A", "AB")]) >= 2 or ("A" in vers and len([v for v in vers if v not in ("A", "AB")]) >= 1):
            gall = apply(parts, gl) if (parts or gl is not None) else g
            vers["ALL"], _ = edge_clamp(gall, {}) if "AE" in vers else (gall, 0)
        for tag, gg in vers.items():
            P1.render(gg, info, PA, f, degs, OUT / slug / tag.lower(), tag.lower())
        st["versions"] = list(vers)
        st["P_A"] = [round(float(x), 4) for x in PA]
        runs[slug] = st
        print(slug, json.dumps(st, ensure_ascii=False), flush=True)
        runs_f.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
        del g, vers
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
