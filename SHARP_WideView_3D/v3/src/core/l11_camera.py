"""L11 S0/S1(subject part)/S3: gravity, subject + objects, camera planner (DESIGN_1212_L11.md sections 5-S0, S1, S3).

Everything is in physical / perceptual units:
  f_d  = focal at a 1024 px long side,  D = 1/z,  b = max camera translation.
  A point of disparity D moves on screen by  du = f_d * b * (D_Q - D)  px at the end of the arc,
  an object of disparity D is seen turned by  alpha = b * D  rad.
"""
from __future__ import annotations

import json
import re

import cv2
import numpy as np
import torch
from scipy import ndimage

# ---- budgets (design section 9.4; tune only on the dev set) ----
ALPHA_MAX = np.radians(10.0)   # C1 max turn of any object (turn, not stretch)
REVEAL_MAX = 0.12              # C2 in-frame reveal width, fraction of the 1024 px long side
BORDER_MAX = 0.10              # C3 out-of-frame reveal width
SUBJ_MAX = 0.06                # C4 subject drift on screen
THETA_CAP = np.radians(14.0)   # C5 reviewer cap
PIVOT_ON_SUBJECT = True        # reviewer: orbit exactly about the subject (no pivot search behind it)
LONG = 1024

SUPPORT_WORDS = ("table", "floor", "ground", "road", "desk", "tabletop", "counter", "surface", "water", "waterway",
                 "sky", "wall", "grass", "field", "street", "pavement", "sidewalk", "lawn", "sea", "lake", "river",
                 "background", "backdrop", "tablecloth", "mat", "tray")


def is_support(name: str) -> bool:
    n = name.lower()
    return any(re.search(r"\b" + w + r"s?\b", n) for w in SUPPORT_WORDS)


# ------------------------------------------------------------------------------------------------ S1: objects
def objects_from_vlm(scene: dict, img: np.ndarray, sam) -> list[dict]:
    """VLM boxes (0..999 of the working image) -> SAM masks. Returns [{name, m, support}]."""
    h, w = img.shape[:2]
    out = []
    for o in scene.get("objects", []):
        if not (isinstance(o, dict) and isinstance(o.get("box"), list) and len(o["box"]) == 4):
            continue
        x0, y0, x1, y1 = [float(v) for v in o["box"]]
        b = [x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h]
        if b[2] - b[0] < 8 or b[3] - b[1] < 8:
            continue
        m, sc = sam.seg(img, b)
        if m.sum() < 0.001 * m.size:
            continue
        out.append({"name": str(o.get("name", "object")), "m": m, "support": is_support(str(o.get("name", ""))), "sam": sc})
    return out


def pick_subject(objs: list[dict], D: np.ndarray) -> dict | None:
    """E38 rule R1 (as l8 auto_camera): sqrt(area) x centrality x completeness x nearness, support surfaces excluded."""
    H, W = D.shape
    rows = []
    for o in objs:
        if o["support"]:
            continue
        m = o["m_s"]
        if m.sum() < 20:
            continue
        ys, xs = np.nonzero(m)
        area = float(m.mean())
        cd = float(np.hypot((xs.mean() - W / 2) / W, (ys.mean() - H / 2) / H))
        e = max(2, round(0.005 * max(W, H)))
        cut = int(xs.min() <= e) + int(xs.max() >= W - 1 - e) + int(ys.min() <= e)
        rows.append((np.sqrt(area) * np.exp(-(cd / 0.3) ** 2) * 0.3 ** cut * np.sqrt(float(np.median(D[m]))), o))
    if not rows:
        return None
    best = max(rows, key=lambda r: r[0])[1]
    return best if best["m_s"].mean() >= 0.02 else None


def flag_occluders(objs: list[dict], D: np.ndarray, D_s: float) -> None:
    """Frame-cut near object: >= 2 % of its outline on the image border and median depth < 0.6 x the subject's."""
    H, W = D.shape
    for o in objs:
        m = o["m_s"]
        edge = m ^ ndimage.binary_erosion(m)
        on_border = edge[0].sum() + edge[-1].sum() + edge[:, 0].sum() + edge[:, -1].sum()
        o["occluder"] = bool(not o["support"] and edge.sum() > 0 and on_border >= 0.02 * edge.sum()
                             and float(np.median(D[m])) > D_s / 0.6)


# ------------------------------------------------------------------------------------------------ S0: gravity
def _backproject(z: np.ndarray, f: float, cx: float, cy: float, step: int) -> tuple[np.ndarray, np.ndarray]:
    H, W = z.shape
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    zz = z[ys, xs]
    return np.stack([(xs - cx) * zz / f, (ys - cy) * zz / f, zz], -1), np.stack([ys, xs], -1)


def support_plane(z: np.ndarray, f: float, cx: float, cy: float, region: np.ndarray, seed: int = 0) -> dict | None:
    """RANSAC plane on the 3-D points of `region`; accepted as the gravity reference if it covers >= 15 % of the
    image with >= 60 % inliers (1.5 % relative depth) and its normal is within 60 deg of the camera's up."""
    H, W = z.shape
    step = max(1, round(max(H, W) / 128))
    X, yx = _backproject(z, f, cx, cy, step)
    sel = region[yx[..., 0], yx[..., 1]] & np.isfinite(X[..., 2]) & (X[..., 2] > 0)
    if sel.mean() < 0.15:
        return None
    P = X[sel]
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(400):
        a, b_, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b_ - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = np.abs((P - a) @ n) / P[:, 2]
        k = int((d < 0.015).sum())
        if k > best_n:
            best_n, best = k, (n, a)
    if best is None or best_n < 0.6 * len(P):
        return None
    n, a = best
    inl = np.abs((P - a) @ n) / P[:, 2] < 0.015
    # least-squares refit on the inliers
    Q = P[inl]
    c0 = Q.mean(0)
    n = np.linalg.svd(Q - c0)[2][-1]
    if n[1] < 0:
        n = -n                      # "down" side: camera y points down
    ang = np.degrees(np.arccos(np.clip(n[1], -1, 1)))
    if ang > 60:
        return None
    return {"axis": n.tolist(), "inliers": round(float(inl.mean()), 3), "region_%": round(100 * float(sel.mean()), 1),
            "tilt_from_cam_y_deg": round(float(ang), 1)}


def line_roll(img: np.ndarray) -> list[float]:
    """Tilt (deg, from image vertical) of long near-vertical LSD segments."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    s = LONG / max(g.shape)
    g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector().detect(g)[0]
    out = []
    if lines is None:
        return out
    for x0, y0, x1, y1 in np.asarray(lines).reshape(-1, 4):
        L_ = np.hypot(x1 - x0, y1 - y0)
        if L_ < 0.10 * g.shape[0]:
            continue
        t = np.degrees(np.arctan2(x1 - x0, y1 - y0))
        t = (t + 90) % 180 - 90
        if abs(t) <= 20:
            out.append(float(t))
    return out


def _roll_rule(a: np.ndarray, img) -> tuple[np.ndarray, dict]:
    """Visual check (some photos looked tilted): a roll is only believed when >= 3 long near-vertical
    image lines agree with it (within 3 deg); otherwise roll = 0 (keep only the pitch).  A wrong roll makes the camera
    slide diagonally."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    roll = float(np.degrees(np.arctan2(a[0], a[1])))
    tl = line_roll(img)
    keep = len(tl) >= 3 and abs(float(np.median(tl)) - roll) <= 3.0
    rc = roll if keep else 0.0
    hor = np.hypot(a[0], a[1])
    b = np.array([hor * np.sin(np.radians(rc)), hor * np.cos(np.radians(rc)), a[2]])
    return b / np.linalg.norm(b), {"roll_raw": round(roll, 1), "roll_used": round(rc, 1), "vertical_lines": len(tl)}


def gravity_axis(z, f, cx, cy, objs, gc: dict | None, img) -> dict:
    """S0 order: support plane -> GeoCalib (only when |pitch| >= 8 deg) -> camera y; roll by _roll_rule."""
    H, W = z.shape
    region = np.zeros((H, W), bool)
    region[H // 2:] = True
    sup = [o for o in objs if o["support"]]
    if sup:
        region = np.zeros((H, W), bool)
        for o in sup:
            region |= o["m_s"]
    for o in objs:
        if not o["support"]:
            region &= ~o["m_s"]
    sp = support_plane(z, f, cx, cy, region)
    if sp is not None:
        a, r = _roll_rule(sp["axis"], img)
        return {"axis": a.tolist(), "source": "support_plane", "plane": sp, **r}
    if gc is not None and abs(float(gc.get("pitch_deg", 0.0))) >= 8.0:
        a, r = _roll_rule(-np.asarray(gc["gravity"], float), img)
        return {"axis": a.tolist(), "source": "geocalib", "pitch": gc.get("pitch_deg"), **r}
    return {"axis": [0.0, 1.0, 0.0], "source": "camera_y"}


VIEW_ROLL_MAX = 4.5   # deg: in-image rotation at the arc end = theta * g_z (fish 4.5 looked fine, shrimp 7.3 tilted)


def plan_roll_capped(D, f_d, cx, cy, objs, subj, axis) -> dict:
    """Orbiting a steep top-down shot about the true vertical also spins the picture by theta*g_z.  Cap that spin by
    leaning the axis toward the camera's y (a blend of the world-vertical and camera-axis orbits)."""
    g = np.asarray(axis, float) / np.linalg.norm(axis)
    for _ in range(4):
        pl = plan_sim(D, f_d, cx, cy, objs, subj, g.tolist())
        spin = pl["theta_deg"] * abs(g[2])
        if spin <= VIEW_ROLL_MAX + 0.05:
            break
        gz = np.sign(g[2]) * np.sin(np.arcsin(min(1.0, VIEW_ROLL_MAX / pl["theta_deg"])))
        hor = np.sqrt(max(1e-9, 1 - gz ** 2))
        r = np.hypot(g[0], g[1])
        g = np.array([g[0] / r * hor, g[1] / r * hor, gz])
    pl["view_spin_deg"] = round(float(pl["theta_deg"] * abs(g[2])), 2)
    pl["axis_used"] = [round(float(x), 4) for x in g]
    return pl


# ------------------------------------------------------------------------------------------------ S3: planner
def plan(D: np.ndarray, f_d: float, cx: float, cy: float, objs: list[dict], subj: dict | None, axis) -> dict:
    """Largest translation b under C1..C5, pivot disparity D_Q searched on the subject's ray. D at the 1024 grid."""
    H, W = D.shape
    g = np.asarray(axis, float)
    g /= np.linalg.norm(g)
    occ = np.zeros((H, W), bool)
    for o in objs:
        if o.get("occluder"):
            occ |= o["m_s"]
    occ_d = ndimage.binary_dilation(occ, iterations=8)
    valid = ~occ_d & np.isfinite(D) & (D > 0)
    # subject
    if subj is not None:
        ms = subj["m_s"] & valid
        if ms.sum() < 20:
            ms = subj["m_s"]
        D_s = float(np.median(D[ms]))
        ys, xs = np.nonzero(ms)
        u_s, v_s = float(xs.mean()), float(ys.mean())
        name = subj["name"]
    else:
        c = np.zeros((H, W), bool)
        c[H // 3:2 * H // 3, W // 3:2 * W // 3] = True
        D_s = float(np.median(D[c & valid]))
        D_s = max(D_s, 0.5 * float(np.percentile(D[valid], 75)))   # never deeper than 2x the 25th pct depth
        u_s, v_s, name = W / 2, H / 2, "centre"
    # C1: every object (not support, not occluder, >= 0.5 % area)
    c1 = {}
    for o in objs:
        if o["support"] or o.get("occluder") or o["m_s"].mean() < 0.005:
            continue
        m = o["m_s"] & valid
        if m.sum() < 20:
            continue
        c1[o["name"]] = float(np.percentile(D[m], 90))
    if not c1:
        c1["image_p90"] = float(np.percentile(D[valid], 90))
    b1 = ALPHA_MAX / max(c1.values())
    # C2: local jumps (15x15 at 1024)
    Dv = np.where(valid, D, np.nan)
    Dmax = ndimage.maximum_filter(np.nan_to_num(Dv, nan=-1e9), 15)
    Dmin = ndimage.minimum_filter(np.nan_to_num(Dv, nan=1e9), 15)
    J = np.where(valid & (Dmax > -1e8) & (Dmin < 1e8), Dmax - Dmin, 0.0)
    J995 = float(np.percentile(J[valid], 99.5))
    b2 = REVEAL_MAX * LONG / (f_d * max(J995, 1e-9))
    # C3/C4 depend on D_Q
    e = max(2, round(0.03 * max(H, W)))
    band = np.zeros((H, W), bool)
    band[:, :e] = band[:, -e:] = True
    band &= valid
    D_en, D_ef = float(np.percentile(D[band], 98)), float(np.percentile(D[band], 2))
    ray = np.array([(u_s - cx) / f_d, (v_s - cy) / f_d, 1.0])
    D_lo = float(np.percentile(D[valid], 2))
    best = None
    for D_Q in ([D_s] if PIVOT_ON_SUBJECT else np.linspace(D_s, max(D_lo, 1e-6), 50)):
        zQ = 1.0 / D_Q
        Q = ray * zQ
        R_h = float(np.linalg.norm(Q - (Q @ g) * g))
        b3 = BORDER_MAX * LONG / (f_d * max(abs(D_Q - D_en), abs(D_Q - D_ef), 1e-9))
        b4 = SUBJ_MAX * LONG / (f_d * max(abs(D_Q - D_s), 1e-9))
        b5 = THETA_CAP * R_h
        bs = {"C1": b1, "C2": b2, "C3": b3, "C4": b4, "C5": b5}
        b = min(bs.values())
        if best is None or b > 1.01 * best["b"]:
            best = {"b": b, "D_Q": float(D_Q), "Q": Q.tolist(), "R_h": R_h, "limits": bs}
    lim = min(best["limits"], key=best["limits"].get)
    theta = best["b"] / best["R_h"]
    return {
        "theta_deg": round(float(np.degrees(theta)), 2), "b": best["b"], "R_h": best["R_h"], "D_Q": best["D_Q"],
        "z_Q": 1.0 / best["D_Q"], "z_s": 1.0 / D_s, "subject": name, "limited_by": lim,
        "limits_b": {k: round(float(v), 5) for k, v in best["limits"].items()},
        "subject_turn_deg": round(float(np.degrees(best["b"] * D_s)), 2),
        "max_object_turn_deg": round(float(np.degrees(best["b"] * max(c1.values()))), 2),
        "reveal_%": round(100 * f_d * best["b"] * J995 / LONG, 1),
        "border_%": round(100 * f_d * best["b"] * max(abs(best["D_Q"] - D_en), abs(best["D_Q"] - D_ef)) / LONG, 1),
        "occluders": [o["name"] for o in objs if o.get("occluder")],
        "P": [float(x) for x in best["Q"]] + [1.0] + [float(x) for x in g],
    }


def old_budget(D, f_d, P_old, deg=14.0):
    """What the old fixed +-deg orbit costs, in the same units (for the report)."""
    zQ = float(P_old[2])
    b = zQ * np.radians(deg)
    valid = np.isfinite(D) & (D > 0)
    Dmax = ndimage.maximum_filter(np.where(valid, D, -1e9), 15)
    Dmin = ndimage.minimum_filter(np.where(valid, D, 1e9), 15)
    J = np.where(valid, Dmax - Dmin, 0.0)
    return {"theta_deg": deg, "max_object_turn_deg_p99": round(float(np.degrees(b * np.percentile(D[valid], 99))), 1),
            "reveal_%": round(100 * f_d * b * float(np.percentile(J[valid], 99.5)) / LONG, 1)}


# ------------------------------------------------------------------------------------------------ S3: reveal simulation
SIM_LONG = 512


def hole_runs(D: np.ndarray, du_per_b: np.ndarray, b: float, W: int) -> tuple[float, float]:
    """Row-wise forward shift x -> x + b*du_per_b (px); neighbours on one surface (|shift difference| < 1.5 px) span
    their gap.  Returns (p99 over rows of the widest interior hole, p99 of the widest hole touching the frame edge)."""
    H = D.shape[0]
    xs = np.arange(W)[None, :] + b * du_per_b
    lo = np.floor(np.minimum(xs[:, :-1], xs[:, 1:])).astype(np.int64)
    hi = np.ceil(np.maximum(xs[:, :-1], xs[:, 1:])).astype(np.int64)
    cont = np.abs(xs[:, 1:] - xs[:, :-1]) < 2.5
    cov = np.zeros((H, W + 2), np.int32)
    rows = np.repeat(np.arange(H)[:, None], W - 1, 1)
    lo_c, hi_c = np.clip(lo, 0, W), np.clip(hi + 1, 0, W + 1)
    m = cont & (hi >= 0) & (lo < W)
    np.add.at(cov, (rows[m], lo_c[m]), 1)
    np.add.at(cov, (rows[m], hi_c[m]), -1)
    covered = np.cumsum(cov, 1)[:, :W] > 0
    xi = np.rint(xs).astype(np.int64)
    ok = (xi >= 0) & (xi < W)
    covered[np.repeat(np.arange(H)[:, None], W, 1)[ok], xi[ok]] = True
    hole = ~covered
    inner, border = np.zeros(H), np.zeros(H)
    for y in range(H):
        h = hole[y]
        if not h.any():
            continue
        d = np.diff(np.concatenate([[0], h.astype(np.int8), [0]]))
        st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        ln = en - st
        edge = (st == 0) | (en == W)
        if (~edge).any():
            inner[y] = ln[~edge].max()
        if edge.any():
            border[y] = ln[edge].max()
    return float(np.percentile(inner, 99)), float(np.percentile(border, 99))


def plan_sim(D: np.ndarray, f_d: float, cx: float, cy: float, objs: list[dict], subj: dict | None, axis) -> dict:
    """S3 with C2/C3 measured by simulating the reveal (a thin near object only reveals its own width), on a
    SIM_LONG grid.  C1, C4, C5 as in plan()."""
    from PIL import Image as _I
    H0, W0 = D.shape
    s = SIM_LONG / max(H0, W0)
    W, H = round(W0 * s), round(H0 * s)
    Ds = np.asarray(_I.fromarray(D.astype(np.float32)).resize((W, H), _I.NEAREST))
    fs = f_d * s
    base = plan(D, f_d, cx, cy, objs, subj, axis)          # C1/C4/C5 inputs, subject, ray
    g = np.asarray(axis, float); g /= np.linalg.norm(g)
    occ = np.zeros((H, W), bool)
    for o in objs:
        if o.get("occluder"):
            occ |= np.asarray(_I.fromarray(o["m_s"].astype(np.uint8) * 255).resize((W, H), _I.NEAREST)) > 127
    D_s = 1.0 / base["z_s"]
    b1 = ALPHA_MAX / max(1e-9, np.radians(base["max_object_turn_deg"]) / base["b"]) if base["b"] > 0 else 1.0
    if subj is not None:
        ys, xs = np.nonzero(subj["m_s"])
        u_s, v_s = float(xs.mean()), float(ys.mean())
    else:
        u_s, v_s = W0 / 2, H0 / 2
    ray = np.array([(u_s - cx) / f_d, (v_s - cy) / f_d, 1.0])
    D_lo = float(np.percentile(D[np.isfinite(D) & (D > 0)], 2))
    best = None
    for D_Q in ([D_s] if PIVOT_ON_SUBJECT else np.linspace(D_s, max(D_lo, 1e-6), 25)):
        Q = ray / D_Q
        R_h = float(np.linalg.norm(Q - (Q @ g) * g))
        b4 = SUBJ_MAX * LONG / (f_d * max(abs(D_Q - D_s), 1e-9))
        b5 = THETA_CAP * R_h
        hi = min(b1, b4, b5)
        def ok(b):
            Deff = np.where(occ, np.minimum(Ds, 0.35 / max(b, 1e-9)), Ds)   # occluders compressed (S2b)
            for sg in (1.0, -1.0):
                inner, border = hole_runs(Deff, sg * fs * (D_Q - Deff), b, W)
                if inner > REVEAL_MAX * SIM_LONG or border > BORDER_MAX * SIM_LONG:
                    return False
            return True
        if ok(hi):
            b, lim = hi, min({"C1": b1, "C4": b4, "C5": b5}, key={"C1": b1, "C4": b4, "C5": b5}.get)
        else:
            lo_, hi_ = 0.0, hi
            for _ in range(10):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if ok(mid) else (lo_, mid)
            b, lim = lo_, "C2/C3"
        if best is None or b > 1.01 * best["b"]:
            best = {"b": b, "D_Q": float(D_Q), "Q": Q.tolist(), "R_h": R_h, "lim": lim}
    b = best["b"]
    Deff = np.where(occ, np.minimum(Ds, 0.35 / max(b, 1e-9)), Ds)
    rr = [hole_runs(Deff, sg * fs * (best["D_Q"] - Deff), b, W) for sg in (1.0, -1.0)]
    out = dict(base)
    out.update({
        "theta_deg": round(float(np.degrees(b / best["R_h"])), 2), "b": b, "R_h": best["R_h"], "D_Q": best["D_Q"],
        "z_Q": 1.0 / best["D_Q"], "limited_by": best["lim"],
        "subject_turn_deg": round(float(np.degrees(b * D_s)), 2),
        "max_object_turn_deg": round(float(np.degrees(b * np.radians(base["max_object_turn_deg"]) / base["b"])), 2) if base["b"] > 0 else 0.0,
        "reveal_%": round(100 * max(r[0] for r in rr) / SIM_LONG, 1), "border_%": round(100 * max(r[1] for r in rr) / SIM_LONG, 1),
        "P": [float(x) for x in best["Q"]] + [1.0] + [float(x) for x in g], "method": "sim",
    })
    out.pop("limits_b", None)
    return out
