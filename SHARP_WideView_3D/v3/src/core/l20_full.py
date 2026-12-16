"""L20 full run : skeleton fix -> separation + Qwen plate -> border generation -> object back layer + generated
sides. Columns written: SHARP | L20 no generation | L20 full.  Usage: python l20_full.py <slug> [...]  (env L20_TAG)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l20_base as Bz  # noqa: E402
import l20_obj as O  # noqa: E402
import l20_run as R  # noqa: E402
import l20_gen as G  # noqa: E402
from l14_genab import L, save_ply  # noqa: E402

TAG = os.environ.get("L20_TAG", "full")
VIEWS = ((-28, 0), (-20, 0), (20, 0), (28, 0), (0, 12), (0, -12), (-20, 10), (20, -10))


def assemble(c):
    g_main = c["g_out"]
    if c.get("g_border") is not None and os.environ.get("L20_EDGETRIM", "1") == "1":
        g_main, c.setdefault("info", {})["edge_trim"] = O.trim_edge_spill(g_main, c["d"], [c[k] for k in ("g_back", "g_border") if c.get(k) is not None])
    parts = [g_main] + [c[k] for k in ("g_back", "g_border") if c.get(k) is not None]
    return O.cat(*parts)


def outputs(s, c):
    d = c["d"]
    od = Bz.OUT / TAG / s
    od.mkdir(parents=True, exist_ok=True)
    gfin = c["gfin"] if c.get("gfin") is not None else assemble(c)
    diag = os.environ.get("L20_DIAG", "1") == "1"      # R16: production runs skip the 24 diagnostic renders
    if diag:
        cols = [("SHARP", d["g"]), ("L20 no gen", c["g_out"]), ("L20 full", gfin)]
        ims, lbs = [], []
        for (y, p) in VIEWS:
            for nm, gg in cols:
                ims.append(Bz.render(gg, d, y, p)[0])
                lbs.append(f"{nm} yaw {y:+d} pitch {p:+d}")
        Bz.grid(ims, lbs, 3, 520).save(od / "compare.jpg", quality=86)
    Image.fromarray(c["can"]["gen"]).save(od / "border_canvas.jpg", quality=88)
    if c["can"].get("gen_raw") is not None:       # R09: keep raw FLUX canvases + plate for offline tone checks
        Image.fromarray(c["can"]["gen_raw"]).save(od / "border_canvas_raw.png")
    if c.get("can2") is not None and c["can2"].get("gen_raw") is not None:
        Image.fromarray(c["can2"]["gen_raw"]).save(od / "border_canvas2_raw.png")
    if c.get("plate") is not None:
        Image.fromarray(c["plate"]).save(od / "plate.png")
    if c.get("can2") is not None:
        Image.fromarray(c["can2"]["gen"]).save(od / "border_canvas2.jpg", quality=85)
    for i, v in enumerate(c.get("sides", [])):
        if "gen" in v:
            ov = v["gen"].copy()
            from scipy import ndimage
            e = v["mask"] & ~ndimage.binary_erosion(v["mask"])
            ov[e] = [255, 0, 255]
            Image.fromarray(np.concatenate([v["im"], ov], 1)).save(od / f"side_{i}.jpg", quality=86)
    im0 = Bz.render(gfin, d, 0, 0)[0].astype(np.float32)
    ref = Bz.render(d["g"], d, 0, 0)[0].astype(np.float32)
    torch.save([t.detach().cpu() for t in gfin], od / "g_final.pt")
    if diag:
        torch.save([t.detach().cpu() for t in c["g_out"]], od / "g_nogen.pt")
    save_ply(gfin.to("cpu"), d["f_d"], (d["H"], d["W"]), od / "scene.ply")
    t = dict(prep=round(c["t_prep"], 1), plate=round(c.get("t_plate", 0), 1), border=round(c.get("t_border", 0), 1),
             side=round(c.get("t_side", 0), 1), rest=round(c.get("t_rest", 0), 1),
             resid=round(c.get("t_resid", 0), 1))
    st = dict(wall=c.get("wall"), slug=s, selected=[(o["name"], o["reveal_px"]) for o in c["sel"]], info=c.get("info", {}), t=t,
              total_s=round(sum(t.values()), 1), diff0_vs_sharp=round(float(np.abs(im0 - ref).mean()), 2))
    (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, default=str))
    print(f"[L20 {TAG}] {s}: t={t} diff0={st['diff0_vs_sharp']} back={c['info'].get('back')} "
          f"border={c['info'].get('border_pts')} recol={c['info'].get('side_recolored')}", flush=True)


def offload(cs, dev):
    """Per-photo splats off the GPU while a generator is loaded (7 photos x several layers do not fit next to FLUX)."""
    for c in cs.values():
        c["d"]["g"] = c["d"]["g"].to(dev)
        for k in ("g1", "g2", "gB", "g_out", "g_back", "g_border", "gfin"):
            if c.get(k) is not None:
                c[k] = c[k].to(dev)
    torch.cuda.empty_cache()


T_START = time.time()


def cache_flags(s):
    import l13_mvfix as M13
    return dict(parse=(L.ROOT / "work/fast_ext/l11/parse" / s / "parse.json").exists(),
                plan=(M13.S1_OUT / s / "stats.json").exists(),
                scene=(Bz.OUT / "cache" / f"{s}.pt").exists(),
                plate=any((Bz.OUT / "plate_cache").glob(f"{s}__*.png")))


def main():
    slugs = sys.argv[1:]
    flags = {s: cache_flags(s) for s in slugs}
    sharp = L.core.load_model()
    cs = {s: O.prepare(s, sharp) for s in slugs}
    sharp.cpu(); offload(cs, "cpu")
    O.plates(cs)
    sharp.cuda(); offload(cs, "cuda")
    for s, c in cs.items():
        t0 = time.time()
        c.setdefault("info", {})
        if c["sel"]:
            R.stage_separate(s, c, sharp)
            G.back_layers(c)
            G.side_prep(c)
        else:
            c["g_out"] = c["g1"]
        G.canvas_prep(c)
        c["t_rest"] = time.time() - t0
    sharp.cpu(); offload(cs, "cpu")
    G.flux_batch(cs)
    sharp.cuda(); offload(cs, "cuda")
    for s, c in cs.items():
        t0 = time.time()
        G.border_lift(c, sharp)
        G.recolor(c)
        c["gfin"] = assemble(c)
        c["t_rest"] += time.time() - t0
    if os.environ.get("L20_RESID", "0") == "1":          # R14: residual holes at extreme views
        import l20_resid as RS
        for views in RS.ROUNDS:
            for c in cs.values():
                RS.masks(c, views)
            sharp.cpu(); offload(cs, "cpu")
            RS.gen(cs)
            sharp.cuda(); offload(cs, "cuda")
            for c in cs.values():
                t0 = time.time()
                RS.lift(c, sharp)
                c["t_resid"] = c.get("t_resid", 0.0) + time.time() - t0
    wall = time.time() - T_START
    for s, c in cs.items():
        c["wall"] = dict(process_s=round(wall, 1), photos=len(cs), per_photo_s=round(wall / len(cs), 1),
                         cached_before_run=flags[s])
        outputs(s, c)


if __name__ == "__main__":
    main()
