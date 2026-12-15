"""Move SHARP's Gaussians to a new depth without a second SHARP pass (12/07 night, depth rethink part 2).

The 12/07 override pass fed the new depth with the OLD image features, so SHARP predicted Gaussian sizes that no
longer fit (grain).  Here the scene SHARP already made is deformed instead: every Gaussian of grid cell c moves along
its ray by r(c) = Z*(c) / Z0(c), and its covariance is carried by the Jacobian of that map,
    phi(X) = r(pi(X)) X,   J = r I + X (grad_X r)^T,   Sigma' = J Sigma J^T,
so a Gaussian on a surface that gets tilted is tilted and stretched with it (first order: its footprint in the
photo is unchanged -- the input view stays exact).  grad r is taken inside one region only (labels), so a jump of r
at an object's outline does not smear the Gaussians across it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(N,3,3) proper rotations -> (N,4) w,x,y,z."""
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.zeros(len(m), 4, device=m.device, dtype=m.dtype)
    c0 = t > 0
    s = torch.sqrt((t[c0] + 1).clamp(min=1e-12)) * 2
    q[c0] = torch.stack([0.25 * s, (m[c0, 2, 1] - m[c0, 1, 2]) / s, (m[c0, 0, 2] - m[c0, 2, 0]) / s, (m[c0, 1, 0] - m[c0, 0, 1]) / s], -1)
    c1 = ~c0 & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    s = torch.sqrt((1 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2]).clamp(min=1e-12)) * 2
    q[c1] = torch.stack([(m[c1, 2, 1] - m[c1, 1, 2]) / s, 0.25 * s, (m[c1, 0, 1] + m[c1, 1, 0]) / s, (m[c1, 0, 2] + m[c1, 2, 0]) / s], -1)
    c2 = ~c0 & ~c1 & (m[:, 1, 1] > m[:, 2, 2])
    s = torch.sqrt((1 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2]).clamp(min=1e-12)) * 2
    q[c2] = torch.stack([(m[c2, 0, 2] - m[c2, 2, 0]) / s, (m[c2, 0, 1] + m[c2, 1, 0]) / s, 0.25 * s, (m[c2, 1, 2] + m[c2, 2, 1]) / s], -1)
    c3 = ~c0 & ~c1 & ~c2
    s = torch.sqrt((1 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1]).clamp(min=1e-12)) * 2
    q[c3] = torch.stack([(m[c3, 1, 0] - m[c3, 0, 1]) / s, (m[c3, 0, 2] + m[c3, 2, 0]) / s, (m[c3, 1, 2] + m[c3, 2, 1]) / s, 0.25 * s], -1)
    return F.normalize(q, dim=-1)


def region_grad(r: torch.Tensor, lab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """d r / d col, d r / d row on the grid; differences only between cells of the same label."""
    def d1(a, L, dim):
        ap = torch.roll(a, -1, dim)
        am = torch.roll(a, 1, dim)
        Lp = torch.roll(L, -1, dim) == L
        Lm = torch.roll(L, 1, dim) == L
        n = a.shape[dim]
        idx = torch.arange(n, device=a.device)
        edge_p = (idx == n - 1) if dim == 1 else (idx == n - 1)[:, None]
        edge_m = (idx == 0) if dim == 1 else (idx == 0)[:, None]
        Lp = Lp & ~edge_p
        Lm = Lm & ~edge_m
        both = Lp & Lm
        return torch.where(both, (ap - am) / 2, torch.where(Lp, ap - a, torch.where(Lm, a - am, torch.zeros_like(a))))
    return d1(r, lab, 1), d1(r, lab, 0)


@torch.no_grad()
def transport(g, r: torch.Tensor, lab: torch.Tensor, f: float, w: int, h: int, behind_gap: float = 0.01, colocated: float = 0.01, l2_slope: bool = False,
              sm: float = 4.0, slope_max: float = 2.0):
    """g: SHARP Gaussians3D (2 layers on the n x n grid stretched over w x h, principal point at the centre).
    r: n x n ratio Z*/Z0 of the first layer; lab: n x n int labels (gradients stay inside a label).
    Second-layer Gaussians within `colocated` of their cell's surface move with it; the others stay, kept at least
    behind_gap behind the moved surface."""
    n = r.shape[0]
    hw = n * n
    X = g.mean_vectors[0].float()
    N_ = X.shape[0]
    cell = torch.arange(N_, device=X.device) % hw
    # the gradient (-> rotation / stretch of each Gaussian) from r smoothed inside its region: r = Z*/Z0 carries
    # SHARP's own per-cell depth jitter, which the move itself removes but which must not turn into random shears
    m = (lab > 0).float()[None, None]
    k = torch.exp(-torch.arange(-12, 13, device=r.device).float() ** 2 / (2 * sm ** 2))
    k = k / k.sum()
    def blur(a):
        a = F.conv2d(a, k.view(1, 1, 1, -1), padding=(0, 12))
        return F.conv2d(a, k.view(1, 1, -1, 1), padding=(12, 0))
    rs = torch.where(lab > 0, (blur(r[None, None] * m) / blur(m).clamp(min=1e-6))[0, 0], r)
    gc, gr = region_grad(rs, lab)
    # a change of r by dr per cell tilts the surface by a slope of dr * f / cell_px: limit that to slope_max
    gc = gc.clamp(-slope_max * (w / n) / f, slope_max * (w / n) / f)
    gr = gr.clamp(-slope_max * (h / n) / f, slope_max * (h / n) / f)
    ru = gc.flatten()[cell] / (w / n)  # per pixel
    rv = gr.flatten()[cell] / (h / n)
    rr = r.flatten()[cell]
    z1 = X[:hw, 2]
    if N_ > hw:
        # SHARP's second layer is of two kinds.  Mostly it is a second copy of the visible surface (within ~0.3 % of
        # the first layer's depth): that copy is the same surface and moves with it -- a copy left at the old depth
        # shows through the moved surface as a veil when the view turns (faces, glasses).  The rest is what
        # SHARP put behind the surface to fill disocclusions: that belongs to what is behind and stays put, unless the
        # moved surface now lies behind it -- then it is pushed just behind that surface (moving it forward with the
        # head veiled the face from the other side).
        i2 = torch.arange(hw, N_, device=X.device)
        z2 = X[i2, 2].clamp(min=1e-6)
        z1c = z1[cell[i2]]
        same = (z2 - z1c).abs() < colocated * z1c
        z1n = z1c * rr[i2]
        r2 = torch.where(same, rr[i2], torch.clamp(z1n * (1 + behind_gap) / z2, min=1.0))
        rr = torch.cat([rr[:hw], r2])
        # second-layer Gaussians are large blobs: the slope term of the Jacobian would stretch them along the view ray
        # into smears in front of the face once the view turns, so they only move and scale (l2_slope=False)
        keep = same & (r2 != 1.0) if l2_slope else torch.zeros_like(same)
        ru = torch.cat([ru[:hw], torch.where(keep, ru[i2], torch.zeros_like(r2))])
        rv = torch.cat([rv[:hw], torch.where(keep, rv[i2], torch.zeros_like(r2))])
    Z = X[:, 2].clamp(min=1e-6)
    gx = ru * f / Z
    gy = rv * f / Z
    gz = -(ru * f * X[:, 0] / Z + rv * f * X[:, 1] / Z) / Z
    grad = torch.stack([gx, gy, gz], -1)
    J = rr[:, None, None] * torch.eye(3, device=X.device)[None] + X[:, :, None] * grad[:, None, :]
    moved = (rr != 1) | (ru != 0) | (rv != 0)
    Xn = X * rr[:, None]
    q = g.quaternions[0].float().clone()
    s = g.singular_values[0].float().clone()
    if moved.any():
        Rm = quat_to_rotmat(q[moved])
        S = s[moved] ** 2
        Sig = Rm @ torch.diag_embed(S) @ Rm.transpose(1, 2)
        Jm = J[moved]
        Sig2 = Jm @ Sig @ Jm.transpose(1, 2)
        Sig2 = 0.5 * (Sig2 + Sig2.transpose(1, 2))
        Sig2 = torch.nan_to_num(Sig2)
        tr = (Sig2[:, 0, 0] + Sig2[:, 1, 1] + Sig2[:, 2, 2]).clamp(min=1e-20)
        A = (Sig2 / tr[:, None, None]).double()  # unit trace: well-scaled for the solver
        ev = torch.empty(len(A), 3, device=A.device, dtype=A.dtype)
        V = torch.empty_like(A)
        prev = torch.backends.cuda.preferred_linalg_library()
        torch.backends.cuda.preferred_linalg_library("magma")  # this machine's cusolver refuses batched 3x3 eigh
        try:
            for i in range(0, len(A), 262144):
                ev[i:i + 262144], V[i:i + 262144] = torch.linalg.eigh(A[i:i + 262144])
        finally:
            torch.backends.cuda.preferred_linalg_library(prev)
        ev, V = (ev * tr[:, None]).float(), V.float()
        det = torch.linalg.det(V)
        V[:, :, 0] = V[:, :, 0] * torch.where(det < 0, -1.0, 1.0)[:, None]
        q[moved] = rotmat_to_quat(V)
        s[moved] = ev.clamp(min=1e-14).sqrt()
    return type(g)(mean_vectors=Xn[None], singular_values=s[None], quaternions=q[None],
                   colors=g.colors, opacities=g.opacities)
