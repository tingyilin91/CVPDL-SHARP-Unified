"""X1 (12/08): one turn angle for every photo + depth shape from normals.

Goal: every view uses the same turn angle, with the camera position handled per photo; a head
and hat break apart when the view turns, the cake is warped -- so other models / cues are combined to estimate the real depth.

1. Camera (all photos): turn +-12 deg about the subject (E38-C pivot), axis = W1 A (vertical vanishing point) when
   it applied.  What differs per photo is how far the virtual camera sits from the scene, done as an affine map of
   disparity about the pivot,  d' = d_p + c (d - d_p)  -- a projective map of space: the 0 deg view is the photo,
   straight lines stay straight, the subject stays put and turns the full 12 deg, everything else moves c times
   its old amount relative to the subject.  c = min(1, PAR / (f/w sin12 Q95(|z_p/z - 1|))): the 95th-percentile
   parallax relative to the subject at 12 deg is at most PAR of the frame width (0.25 = a test photo at
   12 deg).  Telephoto / far scenes (castle 156 m, +-0.1 deg before) get a small c instead of a tiny angle.
2. Shape from normals (N): Marigold normals (Sapiens on persons) integrated in log-depth with only a weak pull to
   SHARP (offsets of each piece, scales > ~100 cells): planes come out flat, boxes boxy, heads round, and SHARP's
   texture noise and low-frequency bends (cake tray floor 15 deg off, bowed 18 %) are gone.  Pieces are cut only at
   occlusions (SHARP's smoothed log-depth step > N_EDGE per cell beyond what the normals explain); the sky / far
   field (z > 10 x P10) keeps SHARP.  A person is one piece incl. the hat (the old head box held only the face).
3. D (W1): persons upright, recomputed on the N shape.

Versions per photo: cam (plain SHARP + camera only), x1 (N + D + camera).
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

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
sys.path[:0] = [str(SELF), str(ROOT / "tools")]
import common as FC  # noqa: E402
import m1_dn as M1  # noqa: E402
import normals as NR  # noqa: E402
import p1_run as P1  # noqa: E402
import p_transport as T  # noqa: E402
import sharp_core as core  # noqa: E402
import w1_run as W  # noqa: E402

OUT = Path(os.environ.get("X1_OUT", str(ROOT / "work" / "fast_ext" / "x1")))
ANG = 12.0
NF = 25
PAR = float(os.environ.get("X1_PAR", "0.25"))
N_EDGE = float(os.environ.get("X1_N_EDGE", "0.03"))
N_LAM = float(os.environ.get("X1_N_LAM", "1e-4"))
FAR_K = 10.0
SAPIENS = os.environ.get("X1_SAPIENS", "1") == "1"
BACKDROP = os.environ.get("X1_BACKDROP", "1") == "1"
ZMAX = float(os.environ.get("X1_ZMAX", "1.15"))
TEX_MIN = float(os.environ.get("X1_TEX_MIN", "0.6"))


# ---------------------------------------------------------------- 1 camera
def contraction(g, zp: float, c: float):
    """d' = d_p + c (d - d_p) applied to every Gaussian exactly: X -> r(z) X, r = 1 / (c + (1 - c) z / z_p)."""
    if c >= 0.999:
        return g
    X = g.mean_vectors[0].float()
    z = X[:, 2].clamp(min=1e-6)
    r = 1.0 / (c + (1.0 - c) * z / zp)
    drdz = -(1.0 - c) / zp * r * r
    J = r[:, None, None] * torch.eye(3, device=X.device)[None].repeat(len(X), 1, 1)
    J[:, :, 2] = J[:, :, 2] + X * drdz[:, None]
    return cov_apply(g, X * r[:, None], J)


def cov_apply(g, Xn, J):
    q = g.quaternions[0].float()
    s = g.singular_values[0].float()
    qn = torch.empty_like(q)
    sn = torch.empty_like(s)
    prev = torch.backends.cuda.preferred_linalg_library()
    torch.backends.cuda.preferred_linalg_library("magma")
    try:
        for i in range(0, len(q), 262144):
            sl = slice(i, i + 262144)
            Rm = T.quat_to_rotmat(q[sl])
            Sig = Rm @ torch.diag_embed(s[sl] ** 2) @ Rm.transpose(1, 2)
            S2 = J[sl] @ Sig @ J[sl].transpose(1, 2)
            S2 = 0.5 * (S2 + S2.transpose(1, 2))
            tr = (S2[:, 0, 0] + S2[:, 1, 1] + S2[:, 2, 2]).clamp(min=1e-20)
            ev, V = torch.linalg.eigh((S2 / tr[:, None, None]).double())
            ev, V = (ev * tr[:, None]).float(), V.float()
            det = torch.linalg.det(V)
            V[:, :, 0] = V[:, :, 0] * torch.where(det < 0, -1.0, 1.0)[:, None]
            qn[sl] = T.rotmat_to_quat(V)
            sn[sl] = ev.clamp(min=1e-14).sqrt()
    finally:
        torch.backends.cuda.preferred_linalg_library(prev)
    return type(g)(mean_vectors=Xn[None], singular_values=sn[None], quaternions=qn[None], colors=g.colors, opacities=g.opacities)


def pick_c(g, zp: float, fw: float) -> tuple[float, float]:
    hw = g.mean_vectors.shape[1] // 2
    z = g.mean_vectors[0, :hw, 2].float()
    ok = g.opacities[0, :hw].float() > 0.5
    s = (zp / z[ok] - 1).abs()
    s = s[torch.randperm(len(s), device=s.device)[:300000]]
    q95 = float(torch.quantile(s, 0.95))
    par = fw * math.sin(math.radians(ANG)) * q95
    return min(1.0, PAR / max(par, 1e-9)), par


def edge_zoom(g, info, Pc, f, box) -> tuple[float, dict]:
    """Zoom at +-12 deg, decided per photo (zooming hides defects on some photos and hurts others).
    The turn shows a strip beyond the photo's border (rows / columns from a frame edge > 10 % empty).  That strip is
    filled with the neighbouring background colour (backdrop); the fill is invisible next to smooth content (sky,
    out-of-focus blur) and a visible smear next to texture.  So:
      * a side needs zooming only if the opaque band just inside its empty strip is textured: mean luminance
        gradient there >= TEX_MIN x the picture's mean gradient;
      * the zoom never crops the subject (E38 subject box, 3 % margin) -- Kumamon's ears were cut at 1.3x;
      * Z = 1 / (1 - 2 m) for the largest such margin m, capped at ZMAX.  f(deg) = f (1 + (Z - 1) |deg| / 12)."""
    w, h = info["w"], info["h"]
    sc = 320 / max(w, h)
    W2, H2 = round(w * sc), round(h * sc)
    K2 = core.intrinsics(f * sc, W2 / 2, H2 / 2)
    lb = np.asarray(Image.fromarray(info["letterbox"].astype(np.uint8) * 255).resize((W2, H2), Image.NEAREST)) > 127
    need, sides = 0.0, []

    def run(v):
        k = 0
        while k < len(v) and v[k] > 0.10:
            k += 1
        return k
    for d in (-ANG, ANG):
        col, al, _ = P1.lf.render_full(g, K2, P1.so.cam(Pc, d), W2, H2)
        a = al.squeeze().float().cpu().numpy()
        L = (col.float().cpu().numpy().mean(0) / np.maximum(a, 1e-3)) ** (1 / 2.2)
        gy, gx = np.gradient(L)
        G = np.hypot(gx, gy)
        op = (a > 0.95) & ~lb
        gmean = float(G[op].mean()) if op.any() else 1.0
        e = (a < 0.5) & ~lb
        # a side strip makes every row look "empty" (Kumamon: top 0.53 from a 0.15 left strip), so measure rows over the
        # columns inside the side strips and columns over the rows inside the top/bottom strips (two passes)
        kl = kr = kt = kb = 0
        for _ in range(2):
            ry = e[:, kl:W2 - kr].mean(1)
            kt, kb = run(ry), run(ry[::-1])
            cx = e[kt:H2 - kb].mean(0)
            kl, kr = run(cx), run(cx[::-1])
        for name, k, n_, sl in (("left", kl, W2, lambda k, b: (slice(kt, H2 - kb), slice(k, k + b))),
                                ("right", kr, W2, lambda k, b: (slice(kt, H2 - kb), slice(W2 - k - b, W2 - k))),
                                ("top", kt, H2, lambda k, b: (slice(k, k + b), slice(kl, W2 - kr))),
                                ("bottom", kb, H2, lambda k, b: (slice(H2 - k - b, H2 - k), slice(kl, W2 - kr)))):
            if k == 0:
                continue
            band = sl(k, max(6, k))
            m_ = op[band]
            tex = float(G[band][m_].mean()) / gmean if m_.sum() > 20 else 1.0
            sides.append({"deg": d, "side": name, "margin": round(k / n_, 3), "tex": round(tex, 2)})
            if tex >= TEX_MIN:
                need = max(need, k / n_)
    Z = min(ZMAX, 1.0 / max(1e-3, 1.0 - 2.0 * need))
    x0, y0, x1, y1 = box[0] / w, box[1] / h, box[2] / w, box[3] / h
    zs = min(0.5 / max(1e-3, 0.5 - x0), 0.5 / max(1e-3, x1 - 0.5), 0.5 / max(1e-3, 0.5 - y0), 0.5 / max(1e-3, y1 - 0.5)) * 0.97
    Zf = float(max(1.0, min(Z, zs)))
    return Zf, {"need": round(need, 3), "z_texture": round(Z, 3), "z_subject_max": round(zs, 3), "sides": sides}


def backdrop(col, al, dep):
    """What the photo never saw (alpha < 1 after the turn: behind an edge, beyond the border) is shown as the
    smooth colour of the FAR side next to it -- a pyramid fill from pixels that are opaque and at the far end of
    their 31-pixel neighbourhood (depth > 0.7 x local max), so a hole behind a tower edge takes the sky, never the
    tower.  Nothing is invented: the fill has no texture, only the surrounding background colour."""
    a = al.float()
    dmax = F.max_pool2d(dep[None, None].float(), 31, 1, 15)[0, 0]
    bg = (a > 0.95) & (dep >= 0.7 * dmax)
    if bg.sum() < 50:
        return col
    rgb = col.float() / a.clamp(min=1e-3)[None]
    B = torch.stack([W.pushpull(rgb[c], bg) for c in range(3)])
    return (col.float() + (1 - a)[None] * B).clamp(0, 1)


def render(g, info, Pc, f, degs, Z, od: Path, tag: str, long: int = 640):
    w, h = info["w"], info["h"]
    sc = long / max(w, h)
    W2, H2 = round(w * sc), round(h * sc)
    lb2 = np.asarray(Image.fromarray(info["letterbox"].astype(np.uint8) * 255).resize((W2, H2), Image.NEAREST)) > 127
    od.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(degs):
        K2 = core.intrinsics(f * sc * (1 + (Z - 1) * abs(d) / ANG), W2 / 2, H2 / 2)
        col, al, dep = P1.lf.render_full(g, K2, P1.so.cam(Pc, d), W2, H2)
        if BACKDROP:
            col = backdrop(col, al, dep)
        rgb = P1.rf.to_u8(col)
        cl = P1.ef.clay(dep, al, K2)
        if lb2.any():
            rgb[lb2] = 0
            cl[lb2] = 0
        Image.fromarray(rgb).save(od / f"{tag}_c{i:02d}.jpg", quality=84)
        Image.fromarray(cl).save(od / f"{tag}_k{i:02d}.jpg", quality=80)


# ---------------------------------------------------------------- 2 shape from normals
def normals_grid(mg, img, prs, n):
    nm = F.normalize(M1.to_grid(mg(img), n), dim=-1)
    nm = F.normalize(nm * torch.tensor([1.0, -1.0, -1.0], device=nm.device), dim=-1)
    nm[..., 2] = -nm[..., 2].abs()
    nm = F.normalize(nm, dim=-1)
    used = []
    if SAPIENS:
        for k, (m, M) in prs.items():
            if m.mean() < 0.01:
                continue
            ys, xs = np.nonzero(m)
            sp = NR.sapiens(img, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            sp, _ = NR.orient(sp, [m])
            spg = F.normalize(M1.to_grid(sp, n), dim=-1)
            good = M & (spg.norm(dim=-1) > 0.5)
            nm = torch.where(good[..., None], spg, nm)
            used.append(k)
    return nm, used


def _down(a, k):
    if a.dim() == 2:
        return F.avg_pool2d(a[None, None], k)[0, 0]
    return F.avg_pool2d(a.permute(2, 0, 1)[None], k)[0].permute(1, 2, 0)


def ndepth(z0, nm, f, w, h, st):
    """log-depth from normals, cut at occlusions, weakly anchored to SHARP; coarse-to-fine CG."""
    l0f = z0.clamp(min=1e-4).log()
    zq = torch.quantile(z0.flatten()[:: max(1, z0.numel() // 200000)], 0.10)
    farf = z0 > FAR_K * zq
    x = None
    for k in (8, 4, 2, 1):
        l0 = _down(l0f, k) if k > 1 else l0f
        far = (_down(farf.float(), k) > 0.5) if k > 1 else farf
        nmk = F.normalize(_down(nm, k), dim=-1) if k > 1 else nm
        n = l0.shape[0]
        gx, gy = M1.normal_gradient(nmk, f, w, h, w / 2, h / 2)
        tx, ty = 0.5 * (gx[:, 1:] + gx[:, :-1]), 0.5 * (gy[1:] + gy[:-1])
        ls = M1._gauss(l0, 1.5)
        edge = N_EDGE * k ** 0.5
        wex = ((M1._dx(ls) - tx).abs() < edge).float() * ~(far[:, 1:] | far[:, :-1])
        wey = ((M1._dy(ls) - ty).abs() < edge).float() * ~(far[1:] | far[:-1])
        wd = torch.where(far, torch.ones_like(l0), torch.full_like(l0, N_LAM * k * k))
        Wt = {"wd": wd, "wex": wex, "wey": wey, "tx": tx, "ty": ty}
        x0 = l0 if x is None else F.interpolate(x[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0]
        x, s = solve(l0, Wt, x0, iters=3000 if k > 1 else 1500)
    st["N"] = {"cg_rel_res": round(s["cg_rel_res"], 6), "far_%": round(100 * float(farf.float().mean()), 1),
               "cut_%": round(100 * float(1 - wex.mean()), 2),
               "dl_p50": round(float((x - l0f).abs().median()), 4), "dl_p99": round(float((x - l0f).abs().quantile(0.99)), 4)}
    return x.exp()


def solve(l0, Wt, x, iters):
    n = l0.shape[0]
    wd, wex, wey = Wt["wd"], Wt["wex"], Wt["wey"]

    def A(v):
        return wd * v + M1._dxT(wex * M1._dx(v), n) + M1._dyT(wey * M1._dy(v), n)

    b = wd * l0 + M1._dxT(wex * Wt["tx"], n) + M1._dyT(wey * Wt["ty"], n)
    dg = wd.clone()
    dg[:, 1:] += wex
    dg[:, :-1] += wex
    dg[1:] += wey
    dg[:-1] += wey
    r = b - A(x)
    zz = r / dg
    p = zz.clone()
    rz = (r * zz).sum()
    bn = float(b.norm())
    for it in range(iters):
        Ap = A(p)
        a = rz / (p * Ap).sum()
        x = x + a * p
        r = r - a * Ap
        if it % 100 == 0 and float(r.norm()) < 1e-6 * bn:
            break
        zz = r / dg
        rz2 = (r * zz).sum()
        p = zz + (rz2 / rz) * p
        rz = rz2
    return x, {"cg_rel_res": float(r.norm()) / bn, "iters": it + 1}


def labels(z, prs):
    """transport labels: persons, else pieces between occlusion steps (5 x 5 max/min > 1.1 -> 0 = no gradient)."""
    lab = torch.ones_like(z, dtype=torch.long)
    zmax = F.max_pool2d(z[None, None], 5, 1, 2)[0, 0]
    zmin = -F.max_pool2d(-z[None, None], 5, 1, 2)[0, 0]
    lab = torch.where(zmax / zmin > 1.1, torch.zeros_like(lab), lab)
    for i, (_, M) in enumerate(prs.values()):
        lab = torch.where(M, torch.full_like(lab, 60 + i), lab)
    return lab


# ---------------------------------------------------------------- main
def main() -> int:
    stems = FC.resolve_stems(sys.argv[1:]) if sys.argv[1:] else list(json.loads((ROOT / "data" / "photos_sharp" / "intrinsics.json").read_text()))
    model = core.load_model()
    mg = M1.Marigold()
    w1 = json.loads((ROOT / "work" / "fast_ext" / "w1" / "runs.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    runs_f = OUT / "runs.json"
    runs = json.loads(runs_f.read_text()) if runs_f.exists() else {}
    degs = [round(float(x), 2) for x in np.linspace(-ANG, ANG, NF)]
    for stem in stems:
        W.FC_STEM[0] = stem
        info = FC.load_photo_and_camera(stem)
        slug, img, w, h = info["slug"], info["img"], info["w"], info["h"]
        f = float(info["f_px"])
        cj = info["cam_json"]
        P0 = np.asarray(cj["P"], float)
        r1 = w1.get(slug, {})
        ax = np.asarray(r1["P_A"][4:7], float) if "A" in r1.get("versions", []) else np.asarray(cj["g"], float)
        Pc = np.array([*P0, 1.0, *ax])
        st = {"P": [round(float(x), 4) for x in Pc], "old_angle": cj.get("angle_max"), "axis": "A" if "A" in r1.get("versions", []) else "E38"}
        g = core.predict(model, img, f)
        hw = g.mean_vectors.shape[1] // 2
        n = int(round(hw ** 0.5))
        z0 = g.mean_vectors[0, :hw, 2].view(n, n).float()
        prs = W.persons(slug, w, h, n)
        # 2 N
        nm, used = normals_grid(mg, img, prs, n)
        st["sapiens"] = used
        zN = ndepth(z0, nm, f, w, h, st)
        lab = labels(zN, prs)
        gN = T.transport(g, (zN / z0).clamp(0.2, 5.0), lab, f, w, h, slope_max=2.0)
        # 3 D on the N shape
        dD, labD = W.upright_delta(gN, zN, prs, ax, f, w, h, st)
        if dD is not None:
            zD = 1.0 / torch.maximum(1.0 / zN + dD, 0.25 / zN)
            gN = T.transport(gN, (zD / zN).clamp(0.2, 5.0), lab, f, w, h, slope_max=1.0)
        # 1 camera
        fw = f / w
        vers = {}
        for tag, gg in (("cam", g), ("x1", gN)):
            c, par = pick_c(gg, float(P0[2]), fw)
            st[f"c_{tag}"], st[f"par95_{tag}"] = round(c, 4), round(par, 3)
            vers[tag] = contraction(gg, float(P0[2]), c)
        for tag, gg in vers.items():
            Z, ms = edge_zoom(gg, info, Pc, f, cj["box"])
            st[f"zoom_{tag}"], st[f"edge_{tag}"] = round(Z, 3), ms
            render(gg, info, Pc, f, degs, Z, OUT / slug / tag, tag)
        st["degs"] = degs
        runs[slug] = st
        print(slug, json.dumps(st, ensure_ascii=False), flush=True)
        runs_f.write_text(json.dumps(runs, ensure_ascii=False, indent=1))
        del g, gN, vers
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
