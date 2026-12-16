"""L20 driver : SHARP -> rigid shapes -> object/background separation + behind plate -> generated object sides.
  1 prepare   : SHARP, L11 surface fixes, objects that need separation (by reveal width at THETA)
  2 plates    : objects removed by an edit model (Qwen-Image-Edit-2511), registered + tone-matched to the photo
  3 separate  : background-looking hidden Gaussians and rubber sheet removed; plate lifted by SHARP (depth injected)
  4 sides     : per object a side shell behind its silhouette (shape class decides the cross-section); at +-SIDE_YAW
                the visible shell area is generated (FLUX.1 Fill, mask = that area only) and lifted by SHARP with the
                shell depth injected; only Gaussians hidden at 0 deg are kept, so the input view never changes.
Usage: python l20_run.py <slug> [...]       env: L20_TAG (output folder), L20_SIDE_YAW (deg)
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF))
import l20_base as Bz  # noqa: E402
import l20_obj as O  # noqa: E402
import l20_side as SD  # noqa: E402
import l16_ldi as L16  # noqa: E402
from l14_genab import L, C12  # noqa: E402

TAG = os.environ.get("L20_TAG", "run")
SIDE_VIEWS = [(-float(os.environ.get("L20_SIDE_YAW", "25")), 0.0), (float(os.environ.get("L20_SIDE_YAW", "25")), 0.0)]
ZOOM_VIEWS = ((-28, 0), (28, 0), (0, 15), (-20, -10))


def render_np(g, d, E):
    col, al, dep = L.lf.render_full(g, Bz.K_of(d), E, d["W"], d["H"])
    un = (col / al.clamp(min=0.3)[None]).clamp(0, 1)
    col = torch.where((al > 0.3)[None], un, col)
    im = (col.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    return im, al.cpu().numpy(), dep.cpu().numpy()


def stage_separate(slug, c, sharp):
    d = c["d"]
    sel = c["sel"]
    if not sel:
        c["g_out"] = c["g1"]
        return
    P_img = c["plate"]
    g2, drop, sst = O.separate(c["g1"], d, sel, c["Zb"], P_img)
    A0, Z0 = c["A0"], c["Z0"]
    valid0 = np.isfinite(Z0) & (Z0 > 1e-3) & (A0 > 0.5)
    c["zanchor"] = zanchor = float(np.percentile(Z0[valid0], 1))
    gm = L.core.predict(sharp, P_img, d["f_d"], cx=d["cx"], cy=d["cy"])
    Am, Zm = O.render0(gm, d)
    del gm
    reg, un = c["region"], c["union"]
    known = (~reg) & valid0 & (Am > 0.5) & np.isfinite(Zm) & (Zm > 1e-3) & ~ndimage.binary_dilation(un, iterations=3)
    r = np.where(known, Z0 / np.where(known, Zm, 1.0), 1.0)
    rf = O.harmonic(r, known, ~known)
    Zp = np.where(np.isfinite(Zm) & (Zm > 1e-3), Zm, c["Zb"] / np.maximum(rf, 1e-3)) * rf
    if os.environ.get("L20_BGFIT", "0") == "1":
        # R13: SHARP on the photo can flatten a misty/plain background to one far depth in blotches; SHARP on the
        # object-free plate sees the ground properly. Fit photo ~ plate (log-log, robust) and pull outliers to it.
        bgm = ~ndimage.binary_dilation(un, iterations=3) & valid0
        fit = O.bg_fit(Z0, Zm, bgm)
        if fit is not None and fit[2] >= 0.3:
            a, b, share = fit
            Zfit = np.exp(a) * np.clip(np.nan_to_num(Zm, nan=1.0), 1e-3, None) ** b
            g2, binfo = O.bg_correct(g2, d, Z0, Zfit, bgm)
            okm = np.isfinite(Zm) & (Zm > 1e-3)
            Zp = np.where(okm, Zfit, Zp)
            c["bgfit"] = dict(a=round(a, 3), b=round(b, 3), inliers=round(share, 2), **binfo)
        else:
            c["bgfit"] = dict(skipped=None if fit is None else round(fit[2], 2))
    Zp = np.where(un, np.maximum(Zp, Z0 * 1.03), Zp)
    gb = L16.predict_injected_snapped(sharp, P_img, d["f_d"], d["cx"], d["cy"], Zp, z_min_anchor=zanchor)
    ub, vb, _, inbb = O.proj(gb, d)
    keep_b = inbb & torch.from_numpy(ndimage.binary_dilation(un, iterations=3)).cuda()[vb, ub]
    gB = O.sub(gb, keep_b)
    c.update(g2=g2, gB=gB, Zp=Zp, g_out=O.cat(g2, gB),
             info=dict(skeleton=c.get("rst"), objects=sst, bgfit=c.get("bgfit"), plate_pts=int(keep_b.sum()), dropped=int(drop.sum()), align=c.get("align")))
    if c.get("bgfit", {}).get("moved"):
        c["A0"], c["Z0"] = O.render0(g2, d)       # R13: later stages (border lift, filters) see the corrected depth


def stage_side_masks(slug, c):
    """Shell geometry + per side view: what is rendered there, the shell's visible area, the depth to inject."""
    d = c["d"]
    c["side"] = []
    if not c["sel"]:
        return
    shells, info = [], {}
    for o in c["sel"]:
        sh, inf = SD.build_shell(d, c["g2"], o, c["Z0"], c["Zp"])
        info[o["name"]] = inf
        if sh is not None:
            shells.append(sh)
    c["info"]["shell"] = info
    if not shells:
        return
    gs = O.cat(*shells)
    c["g_shell"] = O.cat(c["g_out"], gs)
    if os.environ.get("L20_SIDEGEN", "1") != "1":
        return
    for (yaw, pitch) in SIDE_VIEWS:
        E = C12.cam_2d(d["P"], yaw, pitch, 0.0)
        im, A, Z = render_np(c["g_out"], d, E)
        _, As, Zs = render_np(gs, d, E)
        side = (As > 0.4) & ((A < 0.5) | (Zs < Z * 0.985))
        side = ndimage.binary_opening(side, iterations=1)
        lab, n = ndimage.label(side)
        if n:
            sizes = ndimage.sum(side, lab, range(1, n + 1))
            side = np.isin(lab, np.nonzero(sizes >= 40)[0] + 1)
        side = ndimage.binary_closing(side, iterations=2)
        if side.sum() < 40:
            continue
        Zi = np.where(side, Zs, Z)
        bad = ~np.isfinite(Zi) | (Zi <= 1e-3)
        if bad.any():
            ii = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            Zi = Zi[ii[0], ii[1]]
        c["side"].append(dict(yaw=yaw, pitch=pitch, E=E, im=im, mask=side, Zi=Zi.astype(np.float32)))


def stage_side_gen(cs):
    jobs = [(s, k) for s, c in cs.items() for k in range(len(c.get("side", [])))]
    if not jobs:
        return
    prompts = {s: f"{', '.join(o['name'] for o in c['sel'])}, seen from the side. natural photograph, same lighting, "
                  f"same material and texture." for s, c in cs.items() if c.get("side")}
    embs = L.F1.embed(prompts)
    gen = L.F1.Fill()
    for s, k in jobs:
        v = cs[s]["side"][k]
        t0 = time.time()
        v["gen"] = gen.fill(np.ascontiguousarray(v["im"]), ndimage.binary_dilation(v["mask"], iterations=2), embs[s],
                            long=1280, steps=24, guidance=30.0, seed=0)
        cs[s].setdefault("t_side", 0.0)
        cs[s]["t_side"] += time.time() - t0
    gen.release()
    del gen
    gc.collect()
    torch.cuda.empty_cache()


def stage_side_lift(slug, c, sharp):
    d = c["d"]
    adds = []
    n_pts = []
    for v in c.get("side", []):
        if "gen" not in v:
            continue
        gk = L16.predict_injected_snapped(sharp, v["gen"], d["f_d"], d["cx"], d["cy"], v["Zi"], z_min_anchor=c["zanchor"])
        gw = L16.extract_masked_stratum(gk, v["mask"], None, v["E"], d["f_d"], d["cx"], d["cy"])
        gw = L16.filter_world_visibility(gw, c["Z0"], c["A0"], d["f_d"], d["cx"], d["cy"])
        adds.append(gw)
        n_pts.append(int(gw.mean_vectors.shape[1]))
    c["info"]["side_pts"] = n_pts
    c["g_side"] = O.cat(c["g_out"], *adds) if adds else None


def outputs(slug, c):
    d = c["d"]
    od = Bz.OUT / TAG / slug
    od.mkdir(parents=True, exist_ok=True)
    cols = [("SHARP", d["g"]), ("L20 separate", c["g_out"])]
    if c.get("g_shell") is not None:
        cols.append(("L20 +shell (mirror)", c["g_shell"]))
    if c.get("g_side") is not None:
        cols.append(("L20 +sides (FLUX)", c["g_side"]))
    if c.get("plate") is not None:
        Image.fromarray(c["plate"]).save(od / "plate.jpg", quality=90)
    for i, v in enumerate(c.get("side", [])):
        if "gen" in v:
            ov = v["gen"].copy()
            e = v["mask"] & ~ndimage.binary_erosion(v["mask"])
            ov[e] = [255, 0, 255]
            Image.fromarray(np.concatenate([v["im"], ov], 1)).save(od / f"side_{i}.jpg", quality=88)
    ims, lbs = [], []
    for (y, p) in ((-20, 0), (20, 0), (-20, 10), (20, -10), (0, 12)):
        for nm, gg in cols:
            ims.append(Bz.render(gg, d, y, p)[0])
            lbs.append(f"{nm} yaw {y:+d} pitch {p:+d}")
    Bz.grid(ims, lbs, len(cols), 520).save(od / "compare.jpg", quality=88)
    if c["sel"]:
        ys_, xs_ = np.nonzero(c["union"])
        cy0, cy1, cx0, cx1 = ys_.min(), ys_.max(), xs_.min(), xs_.max()
        ph, pw = int(0.25 * (cy1 - cy0)), int(0.35 * (cx1 - cx0))
        box = (max(0, cx0 - pw), max(0, cy0 - ph), min(d["W"], cx1 + pw), min(d["H"], cy1 + ph))
        zims, zlbs = [], []
        for (y, p) in ZOOM_VIEWS:
            for nm, gg in cols:
                im = Bz.render(gg, d, y, p, bg=(40, 40, 40))[0]
                zims.append(im[box[1]:box[3], box[0]:box[2]])
                zlbs.append(f"{nm} yaw {y:+d} pitch {p:+d}")
        Bz.grid(zims, zlbs, len(cols), 420).save(od / "zoom.jpg", quality=88)
    gfin = c.get("g_side") if c.get("g_side") is not None else (c.get("g_shell") if c.get("g_shell") is not None else c["g_out"])
    torch.save([t.detach().cpu() for t in gfin], od / "g_final.pt")
    from l14_genab import save_ply
    save_ply(gfin.to("cpu"), d["f_d"], (d["H"], d["W"]), od / "scene.ply")
    st = dict(slug=slug, selected=[(o["name"], o["reveal_px"]) for o in c["sel"]], info=c.get("info", {}),
              t=dict(prep=round(c["t_prep"], 1), plate=round(c.get("t_plate", 0), 1), side=round(c.get("t_side", 0), 1),
                     rest=round(c.get("t_rest", 0), 1)))
    st["total_s"] = round(sum(st["t"].values()), 1)
    (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, default=str))
    print(f"[L20 {TAG}] {slug}: total {st['total_s']}s sel={st['selected']} side_pts={st['info'].get('side_pts')}", flush=True)


def main():
    slugs = sys.argv[1:]
    sharp = L.core.load_model()
    cs = {s: O.prepare(s, sharp) for s in slugs}
    sharp.cpu(); torch.cuda.empty_cache()
    O.plates(cs)
    sharp.cuda()
    for s, c in cs.items():
        t0 = time.time()
        stage_separate(s, c, sharp)
        if os.environ.get("L20_SIDES", "1") == "1":
            stage_side_masks(s, c)
        c["t_rest"] = time.time() - t0
    sharp.cpu(); torch.cuda.empty_cache()
    stage_side_gen(cs)
    sharp.cuda()
    for s, c in cs.items():
        t0 = time.time()
        if c["sel"]:
            stage_side_lift(s, c, sharp)
        c["t_rest"] += time.time() - t0
        outputs(s, c)


if __name__ == "__main__":
    main()
