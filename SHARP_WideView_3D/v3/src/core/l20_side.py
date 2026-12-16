"""L20 side stage : give each separated object a side surface behind its silhouette, so that turning the
camera shows the object's side rolling into view instead of a cut-out edge.

Geometry first (shape class decides the cross-section, never the photo):
  round  (organic, round-solid, cylinder): circular cross-section tangent to the viewing ray at the silhouette,
          radius = local half-width of the object mask.
  flat   (box, architecture)             : straight side face going back along the viewing ray, depth = half-width.
  thin   (flat-round, flat-rect, thin)    : straight side face, depth = 0.08 x half-width.
Only silhouette pixels where the outside is clearly behind the object get a shell (not frame edges, not contacts,
not edges hidden by a nearer object). The shell never goes behind the background it stands in front of.
Texture: L20_SIDE_TEX=edge (colour of the object's own edge) or gen (novel-view generation, lifted by SHARP).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF))
import l20_base as Bz  # noqa: E402
import l20_obj as O  # noqa: E402
from l14_genab import Gaussians3D  # noqa: E402

ROUND = ("organic", "round-solid", "cylinder")
FLAT = ("box", "architecture")
THIN = ("flat-round", "flat-rect", "thin")
PHI_MAX = math.radians(80)


def front_index(g, d, region):
    """Per-pixel index of the nearest Gaussian inside region (-1 where none)."""
    u, v, z, inb = O.proj(g, d)
    ok = inb & (g.opacities[0] > 0.1) & torch.from_numpy(region).cuda()[v, u]
    key = v * d["W"] + u
    F = torch.full((d["H"] * d["W"],), float("inf"), device="cuda")
    F.scatter_reduce_(0, key[ok], z[ok], reduce="amin")
    win = ok & (z <= F[key] * 1.0001)
    idx = torch.full((d["H"] * d["W"],), -1, device="cuda", dtype=torch.long)
    ar = torch.arange(z.shape[0], device="cuda")
    idx.scatter_reduce_(0, key[win], ar[win], reduce="amax")
    return idx.view(d["H"], d["W"]), F.view(d["H"], d["W"])


def backproject(d, x, y, z):
    return np.stack([(x - d["cx"]) / d["f_d"] * z, (y - d["cy"]) / d["f_d"] * z, z], -1)


MIRROR = os.environ.get("L20_MIRROR", "1") == "1"


def build_shell(d, g, o, Z0, Zb):
    """Shell Gaussians for one object (world = input camera frame)."""
    H, W = Z0.shape
    m = o["m_s"]
    shape = o.get("shape", "organic")
    kind = "round" if shape in ROUND else ("flat" if shape in FLAT else "thin")
    dt_in = ndimage.distance_transform_edt(m)
    sdf = ndimage.gaussian_filter(dt_in - ndimage.distance_transform_edt(~m), 2.0)
    gy, gx = np.gradient(sdf)
    nrm = np.hypot(gx, gy) + 1e-6
    nx, ny = -gx / nrm, -gy / nrm                      # outward image normal
    B = m & ~ndimage.binary_erosion(m)
    ys, xs = np.nonzero(B)
    e = 3
    keep = (xs > e) & (xs < W - 1 - e) & (ys > e) & (ys < H - 1 - e)
    ys, xs = ys[keep], xs[keep]
    nxp, nyp = nx[ys, xs], ny[ys, xs]
    # inner point (2 px in) for depth/colour, outer point (5 px out) for what is behind
    xi = np.clip(np.round(xs - 2 * nxp), 0, W - 1).astype(int)
    yi = np.clip(np.round(ys - 2 * nyp), 0, H - 1).astype(int)
    xo = np.clip(np.round(xs + 5 * nxp), 0, W - 1).astype(int)
    yo = np.clip(np.round(ys + 5 * nyp), 0, H - 1).astype(int)
    idx, F = front_index(g, d, ndimage.binary_dilation(m, iterations=1))
    Fn = F.cpu().numpy()
    fin = np.isfinite(Fn)
    if not fin.any():
        return None, {}
    ii = ndimage.distance_transform_edt(~fin, return_distances=False, return_indices=True)
    Fn = Fn[ii[0], ii[1]]
    idxn = idx.cpu().numpy()[ii[0], ii[1]]
    z_in = Fn[yi, xi]
    z_out = np.where(m[yo, xo], z_in, Zb[yo, xo])
    sil = (z_out > z_in * 1.06) & ~m[yo, xo]
    # local half-width: largest inner distance along the inward normal (marching up to half the object size)
    ysm, xsm = np.nonzero(m)
    smax = int(max(4, 0.5 * min(np.ptp(ysm) + 1, np.ptp(xsm) + 1)))
    steps = np.arange(1, smax + 1, max(1, smax // 40))
    px = np.clip(np.round(xs[:, None] - steps[None] * nxp[:, None]), 0, W - 1).astype(int)
    py = np.clip(np.round(ys[:, None] - steps[None] * nyp[:, None]), 0, H - 1).astype(int)
    dtp = dt_in[py, px] * m[py, px]
    # local half-width = first peak of the inner distance along the inward normal (a head is measured as a head,
    # not as the body it sits on)
    dec = np.diff(dtp, axis=1) < -1.0
    first = np.where(dec.any(1), dec.argmax(1) + 1, dtp.shape[1])
    cols_ = np.arange(dtp.shape[1])[None]
    rho_px = np.maximum(np.where(cols_ < first[:, None], dtp, 0).max(1), 2.0)
    rho = rho_px * z_in / d["f_d"]
    if kind == "thin":
        rho = 0.08 * rho
    room = 0.97 * z_out - z_in                         # never behind the background behind it
    rho = np.minimum(rho, np.maximum(room, 0))
    ok = sil & (rho > 0) & (rho_px >= 6)              # thin parts (rims, wires, stems) get no shell
    if ok.sum() < 10:
        return None, dict(kind=kind, sil=int(sil.sum()))
    xs, ys, nxp, nyp, z_in, rho, xi, yi = [a[ok] for a in (xs, ys, nxp, nyp, z_in, rho, xi, yi)]
    S = backproject(d, xs.astype(np.float64), ys.astype(np.float64), z_in)
    r = S / np.linalg.norm(S, axis=-1, keepdims=True)
    S2 = backproject(d, xs + nxp, ys + nyp, z_in)
    n3 = S2 - S
    n3 -= (n3 * r).sum(-1, keepdims=True) * r
    n3 /= np.linalg.norm(n3, axis=-1, keepdims=True) + 1e-9
    foot = z_in / d["f_d"]                             # one pixel at that depth
    pts, src, sz, arc = [], [], [], []
    if kind == "round":
        nphi = np.clip(np.ceil(rho * PHI_MAX / (0.8 * foot)), 1, 64).astype(int)
        for k in range(1, int(nphi.max()) + 1):
            sel = nphi >= k
            phi = (k / nphi[sel]) * PHI_MAX
            C = S[sel] - rho[sel, None] * n3[sel]
            P = C + rho[sel, None] * (np.cos(phi)[:, None] * n3[sel] + np.sin(phi)[:, None] * r[sel])
            pts.append(P); src.append(np.nonzero(sel)[0]); sz.append(foot[sel]); arc.append(rho[sel] * phi)
    else:
        nt = np.clip(np.ceil(rho / (0.8 * foot)), 1, 64).astype(int)
        for k in range(1, int(nt.max()) + 1):
            sel = nt >= k
            t = (k / nt[sel]) * rho[sel]
            P = S[sel] + t[:, None] * r[sel]
            pts.append(P); src.append(np.nonzero(sel)[0]); sz.append(foot[sel]); arc.append(t)
    P = np.concatenate(pts)
    si = np.concatenate(src)
    sz = np.concatenate(sz)
    # colour: mirror-wrap the front texture around the silhouette (a side point at arc length s takes the front colour
    # s inward from the silhouette), so the side continues the object's own texture instead of streaking one edge colour
    s_px = np.concatenate(arc) / foot[si]
    if MIRROR:
        xm = np.clip(np.round(xs[si] - (2 + s_px) * nxp[si]), 0, W - 1).astype(int)
        ym = np.clip(np.round(ys[si] - (2 + s_px) * nyp[si]), 0, H - 1).astype(int)
        inm = m[ym, xm]
        xm, ym = np.where(inm, xm, xi[si]), np.where(inm, ym, yi[si])
    else:
        xm, ym = xi[si], yi[si]
    gi = idxn[ym, xm]
    gi_t = torch.from_numpy(gi).cuda().clamp(min=0)
    n = P.shape[0]
    mv = torch.from_numpy(P.astype(np.float32)).cuda()[None]
    sv = torch.from_numpy((1.0 * sz).astype(np.float32)).cuda()[:, None].repeat(1, 3)[None]
    q = torch.zeros(1, n, 4, device="cuda"); q[..., 0] = 1.0
    col = g.colors[0, gi_t][None]
    op = torch.full((1, n), 0.95, device="cuda")
    sh = Gaussians3D(mv, sv, q, col, op)
    return sh, dict(kind=kind, sil=int(ok.sum()), pts=n, rho_px_med=float(np.median(rho_px[ok])) if ok.any() else 0)
