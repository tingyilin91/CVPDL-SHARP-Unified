"""L20 skeleton fix : shape priors on SHARP objects, moving every splat only along its own camera ray by a factor
that is a continuous function of the ray direction (0 deg unchanged; neighbouring splats move together -> no fraying).
  disc   (shape flat-round): plane normal from the 0-deg ellipse of a circle; rim snapped onto the plane
  upright (elongated, labelled upright, axis < 45 deg off gravity): axis made parallel to gravity, pivot at its lower end
Design + pass criteria: final/L20_INDEX.md "Skeleton fix design".
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
import torch
from scipy import ndimage

import l20_obj as O
from l14_genab import Gaussians3D


def _unit(a):
    a = np.asarray(a, np.float64)
    return a / (np.linalg.norm(a) + 1e-12)


def _ang(a, b):
    return math.degrees(math.acos(min(1.0, abs(float(_unit(a) @ _unit(b))))))


def members(g, d, m, taken, others=None):
    """Splats of one object: in its mask (dilated 2 px) and inside its own depth band; R08: never pixels that belong
    to another object (the housing seen through the wheel, the housing top under the pipe)."""
    u, v, z, inb = O.proj(g, d)
    md = ndimage.binary_dilation(m, iterations=2)
    F = O.front_depth_raw(g, d, md)
    zm = float(np.median(F[m])) if m.any() else 1.0
    Ft = torch.from_numpy(F.astype(np.float32)).cuda()
    sel = inb & torch.from_numpy(md).cuda()[v, u] & (z > zm * 0.85) & (z < zm * 1.18) & (z <= Ft[v, u] * 1.25) & ~taken
    if others is not None and others.any():
        sel &= ~torch.from_numpy(others & ~m).cuda()[v, u]
    return sel, u, v


def single_member(m):
    """R08 guard: the upright rule is for ONE elongated part (pipe, post, trunk). A gate / fence / group of pillars has
    a sparse bounding box: fill = area / min-area-rect < 0.55, or aspect < 2.5 -> skip."""
    lab, n = ndimage.label(m)
    if n == 0:
        return False, {}
    big = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    ys, xs = np.nonzero(big)
    (cx, cy), (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    fill = float(big.sum()) / max(w * h, 1.0)
    aspect = max(w, h) / max(min(w, h), 1.0)
    return (fill >= float(os.environ.get("L20_UP_FILL", "0.45")) and aspect >= 2.5), dict(fill=round(fill, 2), aspect=round(aspect, 1))


def trimmed_plane(X):
    keep = np.ones(len(X), bool)
    for _ in range(3):
        c = np.median(X[keep], 0)
        _, S, Vt = np.linalg.svd(X[keep] - c, full_matrices=False)
        r = np.abs((X - c) @ Vt[2])
        keep = r <= np.quantile(r, 0.8)
    return c, Vt, S


def disc_fix(d, P, sel, u, v, m):
    X = P[sel].double().cpu().numpy()
    if len(X) < 300:
        return None, dict(skip="few points")
    c_s, Vt, S = trimmed_plane(X)
    n_s = Vt[2]
    mf = ndimage.binary_fill_holes(m).astype(np.uint8)
    cs, _ = cv2.findContours(mf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cs, key=cv2.contourArea)
    if len(cnt) < 20:
        return None, dict(skip="contour")
    (ex, ey), (w_, h_), th = cv2.fitEllipse(cnt)
    el = np.zeros_like(mf)
    cv2.ellipse(el, ((ex, ey), (w_, h_), th), 1, -1)
    iou = float((el & mf).sum() / max(1, (el | mf).sum()))
    a, b = max(w_, h_) / 2, min(w_, h_) / 2
    tau = math.acos(min(1.0, b / a))
    t = math.radians(th)
    mdir = np.array([math.cos(t), math.sin(t)]) if w_ < h_ else np.array([-math.sin(t), math.cos(t)])
    r0 = _unit([(ex - d["cx"]) / d["f_d"], (ey - d["cy"]) / d["f_d"], 1.0])
    e1 = _unit(np.cross([0, 1.0, 0], r0))
    e2 = np.cross(r0, e1)
    cands = []
    for sg in (1, -1):
        nl = np.array([sg * math.sin(tau) * mdir[0], sg * math.sin(tau) * mdir[1], -math.cos(tau)])
        cands.append(_unit(nl[0] * e1 + nl[1] * e2 + nl[2] * r0))
    n_c = min(cands, key=lambda cn: _ang(cn, n_s))
    da = _ang(n_c, n_s)
    info = dict(iou=round(iou, 3), sharp_vs_circle_deg=round(da, 1), ellipse=[round(a, 1), round(b, 1)])
    if iou < 0.85 or da > 30:
        info["skip"] = "guard"
        return None, info
    # disc centre = ellipse-centre ray on SHARP's plane
    c = r0 * float(c_s @ n_s) / float(r0 @ n_s)
    p = P[sel].double()
    T = lambda x: torch.from_numpy(np.asarray(x, np.float64)).cuda()
    tp = p.norm(dim=-1)
    r = p / tp[:, None]
    rn_s, rn_c = r @ T(n_s), r @ T(n_c)
    ok = (rn_s.abs() > 0.15) & (rn_c.abs() > 0.15)
    t_s = float(c @ n_s) / rn_s
    t_c = float(c @ n_c) / rn_c
    e = tp / t_s - 1.0
    # elliptical radius of the splat's pixel -> rim (rho >= 0.85) snapped, inner relief kept (rho <= 0.6)
    ct, st = math.cos(t), math.sin(t)
    dx, dy = u[sel].double() - ex, v[sel].double() - ey
    xr, yr = dx * ct + dy * st, -dx * st + dy * ct
    rho = torch.sqrt((xr / (w_ / 2)) ** 2 + (yr / (h_ / 2)) ** 2)
    lam = ((0.85 - rho) / 0.25).clamp(0, 1)
    tn = t_c * (1 + lam * e)
    k = torch.where(ok, tn / tp, torch.ones_like(tp)).clamp(0.6, 1.6)
    info.update(moved=int(ok.sum()), k_med=round(float(k.median()), 3), rim_rms_before=round(float(
        (e[rho > 0.85].pow(2).mean().sqrt()) if (rho > 0.85).any() else 0), 4))
    return k.float(), info


def upright_fix(d, P, sel, grav):
    X = P[sel].double().cpu().numpy()
    if len(X) < 200:
        return None, dict(skip="few points")
    c_s = np.median(X, 0)
    _, S, Vt = np.linalg.svd(X - c_s, full_matrices=False)
    a_s = Vt[0]
    ratio = float(S[1] / S[0])
    dg = _ang(a_s, grav)
    info = dict(sv_ratio=round(ratio, 3), axis_vs_gravity_deg=round(dg, 1))
    if ratio > 0.5 or dg > 45:
        info["skip"] = "guard"
        return None, info
    q = (X - c_s) @ a_s
    ends = [c_s + np.quantile(q, 0.02) * a_s, c_s + np.quantile(q, 0.98) * a_s]
    B = max(ends, key=lambda e: e[1] / e[2])          # lower end in the image = contact
    a_t = _unit(grav) * (1 if float(_unit(grav) @ a_s) > 0 else -1)
    p = P[sel].double()
    T = lambda x: torch.from_numpy(np.asarray(x, np.float64)).cuda()
    tp = p.norm(dim=-1)
    r = p / tp[:, None]

    def closest(Bp, a):
        ra = r @ T(a)
        den = 1 - ra ** 2
        return (r @ T(Bp) - float(np.asarray(a) @ np.asarray(Bp)) * ra) / den.clamp(min=1e-6), den

    s_s, den_s = closest(B, a_s)
    s_t, den_t = closest(B, a_t)
    ok = (den_s > 0.05) & (den_t > 0.05) & (s_s > 1e-3) & (s_t > 1e-3)
    # R08: only the tube itself (distance to the SHARP axis <= 2x median radius) moves; anything else stays
    Xt = T(X)
    dist = ((Xt - T(c_s)) - ((Xt - T(c_s)) @ T(a_s))[:, None] * T(a_s)[None]).norm(dim=-1)
    tube = dist <= 2.0 * dist.median()
    ok &= tube
    k = torch.where(ok, s_t / s_s, torch.ones_like(tp)).clamp(0.6, 1.6)
    info.update(moved=int(ok.sum()), k_med=round(float(k.median()), 3))
    return k.float(), info


@torch.no_grad()
def skeleton(d):
    g = d["g"]
    P = g.mean_vectors[0]
    N = P.shape[0]
    K = torch.ones(N, device=P.device)
    taken = torch.zeros(N, dtype=torch.bool, device=P.device)
    grav = _unit(d["gravity"]["axis"])
    info = {}
    allm = np.zeros((d["H"], d["W"]), bool)
    for o in d["objs"]:
        allm |= o["m_s"]
    for o in d["objs"]:
        shape = o.get("shape", "")
        is_disc = shape == "flat-round"
        is_up = bool(o.get("upright")) and shape not in ("surface",)
        if not (is_disc or is_up):
            continue
        if is_up and not is_disc:
            okm, gi = single_member(o["m_s"])
            if not okm:
                info[o["name"]] = dict(rule="upright", skip="not a single elongated part", **gi)
                continue
        others = allm & ~o["m_s"]
        sel, u, v = members(g, d, o["m_s"], taken, others)
        if is_disc and int(sel.sum()) > 200:      # R08: plane members only (no housing behind the spokes)
            Xs = P[sel].double().cpu().numpy()
            c0, Vt0, _ = trimmed_plane(Xs)
            res = np.abs((Xs - c0) @ Vt0[2])
            tol = max(3.0 * float(np.median(res)), 0.01 * float(np.ptp(Xs @ Vt0[0])))
            idx = torch.nonzero(sel).squeeze(1)
            sel[idx[torch.from_numpy(res > tol).cuda()]] = False
        k, inf = (disc_fix(d, P, sel, u, v, o["m_s"]) if is_disc else upright_fix(d, P, sel, grav))
        inf["rule"] = "disc" if is_disc else "upright"
        if k is not None:
            K[sel] = k
            taken |= sel
            # post-check on the moved splats
            Xn = (P[sel] * k[:, None]).double().cpu().numpy()
            if is_disc:
                _, Vt, _ = trimmed_plane(Xn)
                inf["after_normal_vs_circle_deg"] = None  # filled below by the caller-independent check
                inf["after_plane_vs_before_deg"] = round(_ang(Vt[2], trimmed_plane(P[sel].double().cpu().numpy())[1][2]), 1)
            else:
                c = np.median(Xn, 0)
                _, _, Vt = np.linalg.svd(Xn - c, full_matrices=False)
                inf["after_axis_vs_gravity_deg"] = round(_ang(Vt[0], grav), 1)
        info[o["name"]] = inf
    g1 = Gaussians3D(mean_vectors=(P * K[:, None])[None], singular_values=(g.singular_values[0] * K[:, None])[None],
                     quaternions=g.quaternions, colors=g.colors, opacities=g.opacities)
    return g1, info
