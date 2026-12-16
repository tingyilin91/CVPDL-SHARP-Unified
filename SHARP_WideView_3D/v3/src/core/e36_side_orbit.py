"""E36-S: camera orbiting the main object -- plain SHARP vs v5 vs v5 + generated object sides (SIDE_GEN).

Pivot = the largest object's centre (its mask on the photo, back-projected at SHARP's median depth there); the input
camera turns about the vertical axis through it (0 deg = the photo's own view; ORBIT_AIM=1 = the old re-aimed camera).  One row per method, one column per angle.

    python src/core/e36_side_orbit.py 7C203576 [more stems] [--deg -24 -12 0 12 24]
      -> results/demo/sideorbit_<stem>.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

V5 = dict(SCENE_SPEC="auto", RELIEF="0", FINE_GAMMA="1", ORDER_GAP="0", FLAT_TEST="1", HIDE_ALL="1",
          DEBUG_NO_SIDES="1", SOFT_EDGES="0", KEEP_BAND="1", INVIEW_GUARD="1", GLASS_PATH="0")
for k, v in V5.items():
    os.environ.setdefault(k, v)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import compare_page as cp  # noqa: E402
import layered_scene as ls  # noqa: E402
import lift_fill as lf  # noqa: E402
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402
import unified_scene as us  # noqa: E402
from demo_methods import look_at  # noqa: E402


def pivot(stem, img, g0, f_px, w, h):
    import e36_inview as ei
    # E37c: every version turns about the same subject, taken from the newest masks (mask v2) when they exist --
    # SHARP / v5 used to read the older masks of their own cache, the newest version mask v2.
    old_ = ls.CACHE
    if (PIVOT_MASKS / cp.slug(stem) / "masks.npz").exists():
        ls.CACHE = PIVOT_MASKS
    try:
        regs = {k: v for k, v in ei.regions(stem, img).items() if k != "rest"}
    finally:
        ls.CACHE = old_
    if CAM_RULE == "e38":  # E38-C: subject / vertical axis / angle budget (tools/e38_camera.py), cached per photo
        import e38_camera as ec
        r = ec.plan(stem, img, g0, f_px, w, h, regs)
        pivot.scale = float(r["scale"])
        pivot.info = {k: r.get(k) for k in ("subject", "z", "axis", "pitch", "roll", "angle_max")}
        print("pivot", json.dumps(pivot.info, ensure_ascii=False), flush=True)
        return np.array([*r["P"], r["scale"], *r["g"]], float)
    # no object found (a vending machine, a street): turn about the photo's centre at its median depth
    m = max(regs.values(), key=lambda v: v.sum()) if regs else np.ones((h, w), bool)
    K = core.intrinsics(f_px, w / 2, h / 2)
    _, a, d = lf.render_full(g0, K, torch.eye(4, device="cuda"), w, h)
    # E37c (default; ORBIT_PIVOT=largest = before): turn about the NEAREST object among those at least 1/3 the largest one's area.
    # Reason: content nearer than the pivot sweeps across the screen by f*t*(1/z_near - 1/z_pivot), so a far pivot
    # (7C208688: the fox was not detected and the largest "object" was the tree crown behind it) throws the near
    # subject out of the frame; far content is already bounded by FAR_CAP.
    if ORBIT_PIVOT == "near" and len(regs) > 1:
        amax = max(v.sum() for v in regs.values())
        zmed = {k: float(d[torch.from_numpy(v).cuda() & (a > 0.5)].float().median()) for k, v in regs.items()
                if v.sum() >= amax / 3 and int((torch.from_numpy(v).cuda() & (a > 0.5)).sum()) > 50}
        if zmed:
            m = regs[min(zmed, key=zmed.get)]
    ys, xs = np.nonzero(m)
    zm = d[torch.from_numpy(m).cuda() & (a > 0.5)].float()
    z = float(zm.median())
    # E37b: how far the camera may turn about this subject.  SHARP's depth of a subject is uncertain by about its
    # depth spread (p10-p90 inside its mask); turning by angle t moves that spread sideways by spread x sin t on screen.
    # Turning is limited so that this stays within ORBIT_SPREAD x the subject's width -- a near subject (a person,
    # a statue) turns the full ORBIT_MAX, a far subject through a long lens turns less (7C208115: Himeji castle ~1 km
    # away, depth spread 10x its width, scattered into blobs at +-6 deg in SHARP, v5 and the new version alike).
    # Returned as a 4th entry: the factor every requested angle is multiplied by (no object found: 1).
    sc = 1.0
    if regs and zm.numel() > 50:
        q1, q9 = (float(v) for v in torch.quantile(zm[::max(1, zm.numel() // 200000)], torch.tensor([0.1, 0.9], device=zm.device)))
        wid = float(np.percentile(xs, 95) - np.percentile(xs, 5)) * z / f_px
        smax = ORBIT_SPREAD * wid / max(q9 - q1, 1e-6)
        if smax < np.sin(np.radians(ORBIT_MAX)):
            sc = float(np.degrees(np.arcsin(smax)) / ORBIT_MAX)
    pivot.scale = sc
    if regs and zm.numel() > 50:
        pivot.info = {"subject": next(k_ for k_, v_ in regs.items() if v_ is m), "area_%": round(100 * float(m.mean()), 1),
                      "z_med": round(z, 2), "z_p10_p90": [round(q1, 2), round(q9, 2)], "width": round(wid, 2), "scale": round(sc, 3)}
        print("pivot", json.dumps(pivot.info), flush=True)
    return np.array([(xs.mean() - w / 2) * z / f_px, (ys.mean() - h / 2) * z / f_px, z, sc])


pivot.scale = 1.0
ORBIT_MAX = float(os.environ.get("ORBIT_MAX", "12"))  # the largest angle shown (deg)
PIVOT_MASKS = ls.ROOT / os.environ.get("PIVOT_MASKS", "results/layered_m2")  # E37c: masks the pivot is chosen from
ORBIT_PIVOT = os.environ.get("ORBIT_PIVOT", "near")  # E37c: "near" = nearest object >= 1/3 largest area (default); "largest" = before
ORBIT_SPREAD = float(os.environ.get("ORBIT_SPREAD", "0"))  # E37b tried, OFF: depth spread x sin(turn) <= this x subject width (0: off)
if ORBIT_SPREAD <= 0:
    ORBIT_SPREAD = 1e9


ORBIT_AIM = os.environ.get("ORBIT_AIM", "0") == "1"  # E36-T: 1 = the old camera (re-aimed at the pivot)
CAM_RULE = os.environ.get("CAM_RULE", "e38")  # E38-C (default): tools/e38_camera.py; "e37" = before (nearest object, camera y, 12 deg)


def cam(P, deg):
    """The input camera turned by `deg` about the vertical axis through P (0 deg = the input view).

    ORBIT_AIM=1: the camera looked straight at P instead (before E36-T) -- a pan towards the object, so even 0 deg was
    not the photo's framing and an off-centre object pulled the frame past the outpainted border (black edge)."""
    g = np.array([0.0, 1.0, 0.0])  # turn axis (down): the camera's y axis unless E38-C found the world's vertical
    if len(P) > 3:  # E37b: this photo's turn limit (pivot)
        if len(P) >= 7:
            g = np.asarray(P[4:7], float)
        deg, P = deg * float(P[3]), np.asarray(P[:3])
    import e38_camera as ec
    R = ec.rot(g, deg)
    c = P + R @ (-P)
    if ORBIT_AIM:
        return look_at(c, P)
    E = np.eye(4)
    E[:3, :3] = R.T
    E[:3, 3] = -R.T @ c
    return torch.tensor(E, dtype=torch.float32, device="cuda")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--deg", type=float, nargs="+", default=[-12, -9, -6, -3, 0, 3, 6, 9, 12])
    ap.add_argument("--frames", type=Path, default=None, help="also save every frame: <dir>/<stem>/<method>_<i>.jpg")
    ap.add_argument("--runs", nargs="+", default=None, help="only these versions (sharp / v5 always render)")
    a = ap.parse_args()
    meta = json.loads((cp.PHOTOS / "intrinsics.json").read_text())
    model = core.load_model()
    for stem in [k for k in meta if any(k.startswith(p) for p in a.photos)]:
        m = meta[stem]
        img = np.array(Image.open(cp.PHOTOS / f"{stem}.png").convert("RGB"))
        h, w, f_px = m["h"], m["w"], float(m["f_px"])
        ls.SIDE_GEN, ls.NORMAL_SRC = False, ""
        v5, g0, _ = us.build(model, stem, img, w, h, f_px)
        ver = {}
        spec = json.loads((ls.SEG / ls.spec_name(stem)).read_text())
        runs = [("general", dict(SIDE_GEN=True, NORMAL_SRC="general")),
                ("character", dict(SIDE_GEN=True, NORMAL_SRC="character")),
                # E36-S3: exaggerated thickness + the objects behind pushed back (layers part when turning)
                ("exaggerated", dict(SIDE_GEN=True, NORMAL_SRC="character", NORMAL_GAIN=3.0, NORMAL_CAP=0.6, ORDER_GAP=0.08))]
        if any(o.get("kind") == "glass" for o in spec["objects"]):  # E36-S3: the old transparent-object path
            runs.append(("glass", dict(GLASS=True)))
            runs.append(("bubble", dict(GLASS=True, DOME=True)))  # E17v2 dome canopy (GLASS_DOME)
            # E36-G: details as in E17v2 (top-hat only, no growth: 39 % instead of 77 % of the canopy), with / without
            # the canopy film (veil)
            runs.append(("bubble2", dict(GLASS=True, DOME=True, ENV={"DET_GROW": "0"})))
            runs.append(("bubble3", dict(GLASS=True, DOME=True, ENV={"DET_GROW": "0", "GLASS_VEIL": "0"})))
        import parts_layers as pl
        if any(pl.find(stem, o["name"]) for o in spec["objects"]):  # E36-L: See-through part layers
            runs.append(("layered", dict(SIDE_GEN=True, NORMAL_SRC="character", PARTS_SRC="seethrough")))
        # E36-R: the same, with the outline cells following their object (layered_scene.RING_FOLLOW)
        runs += [(k + "2", {**c, "RING_FOLLOW": 8}) for k, c in runs if k in ("exaggerated", "layered")]
        # E36-H: hidden parts redrawn by SDXL (layered_scene.HIDDEN_REDRAW = strength)
        runs += [(f"layered_h{round(10 * v)}", {**c, "HIDDEN_REDRAW": v}) for k, c in runs if k == "layered" for v in (0.6, 0.8)]
        # E36-U: the object behind continues under the one in front (+ the redrawn hidden parts for layered)
        runs += [(k + "_u", {**c, "UNDERLAY": 40, **({"HIDDEN_REDRAW": 0.8} if k == "layered" else {})})
                 for k, c in runs if k in ("exaggerated", "layered")]
        # E36-O: outline cells move with the object they outline (layered_scene.OUTLINE_FOLLOW)
        runs += [(k + "_o", {**c, "OUTLINE_FOLLOW": 3}) for k, c in runs if k == "exaggerated"]
        # E36-X: objects and background from separate SHARP passes (layered_scene.SEPARATE)
        runs += [(k + "_x", {**c, "SEPARATE": True}) for k, c in runs if k == "exaggerated"]
        # E36-C: relief soft-capped at the distance to the outline (no head deeper than wide)
        runs += [(k + "_c", {**c, "DT_CAP": 1.0}) for k, c in runs if k == "exaggerated"]
        if a.runs:
            runs = [r for r in runs if r[0] in a.runs]
        base = {k: getattr(ls, k) for k in ("SIDE_GEN", "NORMAL_SRC", "NORMAL_GAIN", "NORMAL_CAP", "ORDER_GAP", "PARTS_SRC", "PARTS_SPAN", "RING_FOLLOW", "HIDDEN_REDRAW", "UNDERLAY", "OUTLINE_FOLLOW", "SEPARATE", "DT_CAP")}
        for src, cfg in runs:
            for k, v in base.items():
                setattr(ls, k, v)
            os.environ["GLASS_PATH"] = "1" if cfg.pop("GLASS", False) else "0"
            os.environ["GLASS_DOME"] = "1" if cfg.pop("DOME", False) else "0"
            env_run = cfg.pop("ENV", {})
            env_old = {k: os.environ.get(k) for k in env_run}
            os.environ.update(env_run)
            for k, v in cfg.items():
                setattr(ls, k, v)
            ver[src], _, st = us.build(model, stem, img, w, h, f_px)
            for k, v in env_old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            if st.get("path") == "glass_layers":
                print(stem, src, "glass", json.dumps({k: v for k, v in st.items() if k in (
                    "detail_%_of_glass", "shell_gaussians", "film_gaussians", "plate_gaussians", "shell_scale_q10_50_90",
                    "behind_depth_med")}), flush=True)
            print(stem, src, json.dumps({k: v for k, v in st.get("shape", {}).items()}, ensure_ascii=False,
                                         default=str)[:900], json.dumps(st.get("normals", {}), default=str), flush=True)
        for k, v in base.items():
            setattr(ls, k, v)
        os.environ["GLASS_PATH"] = "0"
        os.environ["GLASS_DOME"] = "0"
        P = pivot(stem, img, g0, f_px, w, h)
        sc = int(os.environ.get("FRAME_LONG", "640")) / max(w, h)  # frame size (page zoom: 1280)
        W, H = round(w * sc), round(h * sc)
        K = core.intrinsics(f_px * sc, W / 2, H / 2)
        rows = []
        if a.frames:
            fd = a.frames / cp.slug(stem)
            fd.mkdir(parents=True, exist_ok=True)
            (fd / "orbit.json").write_text(json.dumps({"deg": list(a.deg), "scale": round(float(P[3]), 5), **(pivot.info or {})}, ensure_ascii=False))
            print(stem, "orbit scale", round(float(P[3]), 3), flush=True)
        for key, lab, g in [("sharp", "SHARP", g0), ("v5", "v5", v5)] + [(k, k, ver[k]) for k, _ in runs]:
            tiles = []
            for i, d in enumerate(a.deg):
                col, _ = core.render(g, K, cam(P, d), W, H)
                t = Image.fromarray(rf.to_u8(col))
                if a.frames:
                    t.save(fd / f"{key}_{i}.jpg", quality=84)
                    t = t.copy()
                dr = ImageDraw.Draw(t)
                dr.rectangle((0, 0, 150, 22), fill="white")
                dr.text((5, 5), f"{lab}  {d:+.0f} deg", fill="black")
                tiles.append(t)
            rows.append(tiles)
        sheet = Image.new("RGB", (len(a.deg) * (W + 6), len(rows) * (H + 6)), "white")
        for r, tiles in enumerate(rows):
            for c, t in enumerate(tiles):
                sheet.paste(t, (c * (W + 6), r * (H + 6)))
        out = ls.ROOT / "work" / "demo" / f"sideorbit_{cp.slug(stem)}.jpg"
        sheet.save(out, quality=88)
        print("->", out, flush=True)
        del v5, ver, g0
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
