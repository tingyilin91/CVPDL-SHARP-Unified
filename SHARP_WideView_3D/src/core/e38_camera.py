"""E38-C: one camera plan per photo -- what the orbit turns about, about which axis, and how far.

Three rules, each with one default, shared by every version (SHARP, v5, newest, exaggerated...):

R1 subject (CAM_SUBJECT): the object a viewer reads as the photo's subject.  score = sqrt(area) x centrality x
   completeness x nearness:
     centrality   exp(-(d / 0.3)^2), d = centroid distance from the photo centre (fractions of width / height);
     completeness 0.3 per image border the mask touches, the bottom border excepted -- framing elements (branches,
                  eaves, a storefront at the edge) are cut by the frame, a subject standing in it is cut at most at
                  its feet (7C207129: the storefront at the right edge was chosen instead of the tower in the middle);
     nearness     sqrt(z_nearest_object / z): the foreground subject over the backdrop behind it (7C208688).
   The best object below 2 % of the photo -> the central window (middle third) at its median depth instead
   (7C208750: the torii gates are no object, the pivot was a 1 % passer-by off to the left).
R2 axis (CAM_AXIS): the turn is about the world's vertical through the subject (a turntable), not the camera's own y
   axis.  A camera tilted by p and turned by a about its own y axis also rolls the view by about a x sin(p) (a table
   seen from 30 deg above rolls 6 deg at 12 deg: a test photo looked skewed).  Vertical = the vertical vanishing point
   (tools/e38_gravity.py, OpenCV LSD) when most near-vertical edges agree; otherwise the dominant support plane (floor,
   table, ground) of SHARP's depth when it covers >= 20 % of the photo; otherwise the camera's y axis (as before).
R3 angle (CAM_BUDGET): the largest turn (<= ORBIT_MAX) at which the view still shows mostly what the photo saw.
   Rendered from SHARP at +-angle (384 px), a pixel is "hidden" when its surface point lies behind what the photo
   shows there (inverse depth > 10 % beyond it) or nothing is rendered, "outside" when it falls beyond the photo's
   border; what is already so at 0 deg is subtracted.  Turn as far as hidden <= CAM_U_HID of the view, hidden <=
   CAM_U_SUBJ of the subject's box and outside <= CAM_U_OUT.  Defaults = the worst levels among test photos judged
   acceptable at 12 deg (hidden 21 % / subject box 30 %, outside 20 %), so those keep 12 deg.
   A long lens on a far subject behind near branches turns a fraction of a degree (7C208115: at 12 deg about a
   castle 156 m away the camera moved 32 m and the branches 2.4 m away swept 51 frame widths).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "e38" / "cam"
VERSION = "e38c-v1"
CAM_SUBJECT = os.environ.get("CAM_SUBJECT", "1") == "1"
CAM_AXIS = os.environ.get("CAM_AXIS", "1") == "1"
CAM_BUDGET = os.environ.get("CAM_BUDGET", "1") == "1"
CAM_U_HID = float(os.environ.get("CAM_U_HID", "0.25"))    # hidden in the photo, whole view
CAM_U_SUBJ = float(os.environ.get("CAM_U_SUBJ", "0.30"))  # hidden in the photo, the subject's box
CAM_U_OUT = float(os.environ.get("CAM_U_OUT", "0.30"))    # beyond the photo's border (outpainted canvas)
ANGLES = [12, 10, 8, 6, 5, 4, 3, 2, 1.5, 1, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.06, 0.04, 0.02, 0.0]


def slug(stem):
    import re
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")


# ---------------------------------------------------------------- R1 subject
def subject(regs, d, ok, f_px, w, h):
    """-> (mask, name, table of scores).  d: SHARP depth on the photo (h, w), ok: alpha > 0.5."""
    rows = {}
    zs = {}
    for k, v in regs.items():
        if v.sum() < 50 or not (v & ok).any():
            continue
        zs[k] = float(np.median(d[v & ok]))
    if zs:
        znear = min(zs.values())
    for k, z in zs.items():
        v = regs[k]
        ys, xs = np.nonzero(v)
        area = float(v.mean())
        cd = float(np.hypot((xs.mean() - w / 2) / w, (ys.mean() - h / 2) / h))
        e = max(2, round(0.005 * max(w, h)))
        sides = {"left": xs.min() <= e, "right": xs.max() >= w - 1 - e, "top": ys.min() <= e, "bottom": ys.max() >= h - 1 - e}
        cut = sum(bool(sides[s]) for s in ("left", "right", "top"))
        sc = np.sqrt(area) * np.exp(-(cd / 0.3) ** 2) * 0.3 ** cut * np.sqrt(znear / z)
        rows[k] = {"score": round(float(sc), 4), "area_%": round(100 * area, 1), "centre_dist": round(cd, 3),
                   "cut": [s for s, b in sides.items() if b], "z": round(z, 2)}
    best = max(rows, key=lambda k: rows[k]["score"]) if rows else None
    if best is None or rows[best]["area_%"] < 2.0:
        m = np.zeros((h, w), bool)
        m[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = True
        return m, "centre", rows
    return regs[best], best, rows


# ---------------------------------------------------------------- R2 axis
def plane_down(d, ok, f_px, w, h):
    """Dominant support plane of the depth (normal within 50 deg of the camera's up) -> down vector or None."""
    rng = np.random.default_rng(0)  # same draws every call (deterministic per photo)
    s = max(1, int(round(max(w, h) / 256)))
    ys, xs = np.mgrid[0:h:s, 0:w:s]
    z = d[::s, ::s]
    m = ok[::s, ::s] & (z > 0)
    X = np.stack([(xs - w / 2) / f_px * z, (ys - h / 2) / f_px * z, z], -1)[m]
    if len(X) < 500:
        return None, {}
    zz = X[:, 2]
    best, bi = None, 0
    for _ in range(1500):
        p = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        if n[1] < 0:
            n = -n  # pointing down (+y)
        if n[1] < np.cos(np.radians(50)):
            continue
        dist = np.abs((X - p[0]) @ n)
        inl = dist < 0.015 * zz
        c = int(inl.sum())
        if c > bi:
            bi, best = c, inl
    if best is None:
        return None, {}
    P = X[best]
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
    if n[1] < 0:
        n = -n
    frac = bi / len(X)
    pitch = float(np.degrees(np.arcsin(-n[2])))
    roll = float(np.degrees(np.arctan2(-n[0], n[1])))
    info = {"plane_frac": round(frac, 3), "plane_pitch": round(pitch, 2), "plane_roll": round(roll, 2)}
    if frac >= 0.20 and abs(pitch) <= 50 and abs(roll) <= 15:
        return n, info
    return None, info


GRAVITY_PY = Path(os.environ.get("GRAVITY_PY", str(Path.home() / "miniforge3/envs/depthzoo/bin/python")))


def axis(stem, d, ok, f_px, w, h):
    gp = ROOT / "work" / "e38" / "gravity.json"
    vp = json.loads(gp.read_text()).get(stem) if gp.exists() else None
    gscript = ROOT / "tools" / "e38_gravity.py"   # optional dev-time helper, not part of this project
    if vp is None and GRAVITY_PY.exists() and gscript.exists():  # a new photo: run the vanishing-point step on it now
        import subprocess
        subprocess.run([str(GRAVITY_PY), str(ROOT / "tools" / "e38_gravity.py"), stem], cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        vp = json.loads(gp.read_text()).get(stem) if gp.exists() else None
    vp = vp or {}
    if vp.get("conf"):
        return np.array(vp["g"], float), {"axis": "vanishing point", "pitch": vp["pitch"], "roll": vp["roll"]}
    n, info = plane_down(d, ok, f_px, w, h)
    if n is not None:
        return n, {"axis": "support plane", "pitch": info["plane_pitch"], "roll": info["plane_roll"], **info}
    return np.array([0.0, 1.0, 0.0]), {"axis": "camera y (no estimate)", **info,
                                        "vp_rejected": {k: vp.get(k) for k in ("pitch", "roll", "inliers", "candidates")}}


def rot(g, deg):
    a = np.radians(deg)
    g = np.asarray(g, float) / np.linalg.norm(g)
    Kx = np.array([[0, -g[2], g[1]], [g[2], 0, -g[0]], [-g[1], g[0], 0]])
    return np.eye(3) * np.cos(a) + np.sin(a) * Kx + (1 - np.cos(a)) * np.outer(g, g)


def extr(P, g, deg):
    R = rot(g, deg)
    c = P + R @ (-P)
    E = np.eye(4)
    E[:3, :3] = R.T
    E[:3, 3] = -R.T @ c
    return E


# ---------------------------------------------------------------- R3 angle
_REF = {}


def unseen(g0, P, gdir, deg, f_px, w, h, box):
    """-> (hidden, outside, hidden in the subject's box): fractions of the view at `deg` whose surface the photo did
    not see -- behind what the photo shows there (inverse depth more than 10 % beyond it) or nothing rendered
    (hidden), or beyond the photo's border (outside: the outpainted canvas covers this, at the frame's edge)."""
    import lift_fill as lf
    import sharp_core as core
    s = 384 / max(w, h)
    W, H = round(w * s), round(h * s)
    fs = f_px * s
    K = core.intrinsics(fs, W / 2, H / 2)
    if _REF.get("id") != (id(g0), W, H, round(fs, 3)):  # (cleared per photo in plan(): ids are reused after del)
        _, a0, d0 = lf.render_full(g0, K, torch.eye(4, device="cuda"), W, H)
        _REF.update(id=(id(g0), W, H, round(fs, 3)), a0=a0, d0=d0)
    a0, d0 = _REF["a0"], _REF["d0"]
    E = torch.tensor(extr(P, gdir, deg), dtype=torch.float32, device="cuda")
    _, a1, d1 = lf.render_full(g0, K, E, W, H)
    ys, xs = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
    z = d1
    Xc = torch.stack([(xs + 0.5 - W / 2) / fs * z, (ys + 0.5 - H / 2) / fs * z, z], -1)
    R, t = E[:3, :3], E[:3, 3]
    Xw = (Xc - t) @ R  # R^T (Xc - t)
    zw = Xw[..., 2].clamp(min=1e-6)
    u = torch.nan_to_num(Xw[..., 0] / zw * fs + W / 2, nan=-1.0, posinf=-1.0, neginf=-1.0)
    v = torch.nan_to_num(Xw[..., 1] / zw * fs + H / 2, nan=-1.0, posinf=-1.0, neginf=-1.0)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (Xw[..., 2] > 0)
    ui = u.clamp(0, W - 1).long()
    vi = v.clamp(0, H - 1).long()
    dref = d0[vi, ui].clamp(min=1e-6)
    occl = inside & ((1 / zw) < (1 / dref) * 0.9)  # farther than the photo's surface there: hidden in the photo
    hid = (occl | (a1 < 0.5) | (inside & (a0[vi, ui] < 0.5))) & ~(~inside & (a1 >= 0.5))
    out = (~inside) & (a1 >= 0.5)
    x0, y0, x1, y1 = (int(round(c_ * s)) for c_ in box)
    sub = hid[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
    return float(hid.float().mean()), float(out.float().mean()), float(sub.float().mean()) if sub.numel() else 0.0


def plan(stem, img, g0, f_px, w, h, regs, use_cache=True):
    import lift_fill as lf
    import sharp_core as core
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    cf = OUT / f"{slug(stem)}.json"
    key = f"{VERSION}|{int(CAM_SUBJECT)}{int(CAM_AXIS)}{int(CAM_BUDGET)}|{CAM_U_HID}|{CAM_U_SUBJ}|{CAM_U_OUT}|{w}x{h}"
    import hashlib  # the plan depends on the masks: recomputed when they change (convert_full: masks v2 come later)
    fp = hashlib.md5(json.dumps(sorted((k, int(v.sum())) for k, v in regs.items())).encode()).hexdigest()[:12]
    if use_cache and cf.exists():
        c = json.loads(cf.read_text())
        if c.get("key") == key and c.get("regs_fp", fp) == fp:
            return c
    _REF.clear()
    s = min(1.0, 1024 / max(w, h))  # depth / masks at <= 1024 px (the photo itself can be 33 MP)
    wd, hd, fd = round(w * s), round(h * s), f_px * s
    K = core.intrinsics(fd, wd / 2, hd / 2)
    _, a, d = lf.render_full(g0, K, torch.eye(4, device="cuda"), wd, hd)
    a = a.squeeze().float().cpu().numpy()
    d = d.squeeze().float().cpu().numpy()
    ok = a > 0.5
    rd = {k: np.array(Image.fromarray(v).resize((wd, hd), Image.NEAREST)) for k, v in regs.items()}
    m, name, rows = subject(rd, d, ok, fd, wd, hd)
    ys, xs = np.nonzero(m)
    z = float(np.median(d[m & ok])) if (m & ok).any() else float(np.median(d[ok]))
    P = np.array([(xs.mean() - wd / 2) * z / fd, (ys.mean() - hd / 2) * z / fd, z])
    if CAM_AXIS:
        gdir, ainfo = axis(stem, d, ok, fd, wd, hd)
    else:
        gdir, ainfo = np.array([0.0, 1.0, 0.0]), {"axis": "camera y (off)"}
    box = [int(np.percentile(xs, 2) / s), int(np.percentile(ys, 2) / s), int(np.percentile(xs, 98) / s), int(np.percentile(ys, 98) / s)]
    tab = {}
    amax = ANGLES[-1]
    b0 = unseen(g0, P, gdir, 0.0, f_px, w, h, box)  # already "unseen" at 0 deg (low-alpha sky: 7C203685 14 %)
    for ang in ANGLES:
        u = [unseen(g0, P, gdir, sgn * ang, f_px, w, h, box) for sgn in (-1, 1)]
        uh, uo, us = (max(0.0, max(x[i] for x in u) - b0[i]) for i in range(3))
        tab[ang] = [round(uh, 4), round(uo, 4), round(us, 4)]
        if not CAM_BUDGET or (uh <= CAM_U_HID and us <= CAM_U_SUBJ and uo <= CAM_U_OUT):
            amax = max(amax, ang)
            if not os.environ.get("CAM_FULLTAB"):
                break
    from e36_side_orbit import ORBIT_MAX
    amax = min(amax, ORBIT_MAX)
    res = {"key": key, "regs_fp": fp, "stem": stem, "subject": name, "P": [round(float(x), 5) for x in P], "z": round(z, 3),
           "g": [round(float(x), 5) for x in gdir], **ainfo, "angle_max": amax, "scale": round(amax / ORBIT_MAX, 5),
           "unseen_0deg": [round(x, 4) for x in b0], "unseen_by_angle [hidden, outside, hidden in subject box]": tab, "box": box, "scores": rows}
    cf.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main() -> int:
    import e36_side_orbit as so  # sets the V5 env defaults
    import e36_inview as ei
    import compare_page as cp
    import layered_scene as ls
    import sharp_core as core
    from PIL import Image
    meta = json.loads((cp.PHOTOS / "intrinsics.json").read_text())
    stems = [k for k in meta if not sys.argv[1:] or any(k.startswith(p) for p in sys.argv[1:])]
    model = core.load_model()
    for stem in stems:
        m = meta[stem]
        img = np.array(Image.open(cp.PHOTOS / f"{stem}.png").convert("RGB"))
        h, w, f_px = m["h"], m["w"], float(m["f_px"])
        old_ = ls.CACHE
        if (so.PIVOT_MASKS / cp.slug(stem) / "masks.npz").exists():
            ls.CACHE = so.PIVOT_MASKS
        try:
            regs = {k: v for k, v in ei.regions(stem, img).items() if k != "rest"}
        finally:
            ls.CACHE = old_
        with torch.no_grad():
            g0 = core.predict(model, img, f_px)
            r = plan(stem, img, g0, f_px, w, h, regs, use_cache=False)
        print(stem[:24], json.dumps({k: r.get(k) for k in ("subject", "z", "axis", "pitch", "roll", "angle_max")} if r else None,
                                     ensure_ascii=False), flush=True)
        del g0
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
