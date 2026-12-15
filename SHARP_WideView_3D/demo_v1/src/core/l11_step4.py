"""L11 Step 4: full chain S0-S7 on the Step-1 plan: geometry -> rubber cut -> reveal -> completion -> lift -> render.
Render tag l11s4 (same trajectory as l11s1_w = raw SHARP).
Usage: ./genfill.sh tools/fast_ext/l11_step4.py input/A.JPG ...
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("L8_AUTOCAM", "1")
import numpy as np
import torch
from PIL import Image

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402
import l11_reveal as RV  # noqa: E402
import l11_fill as FL  # noqa: E402
import l11_camera as CAM  # noqa: E402
import l11_parse as PA  # noqa: E402
import l11_geom as GEO  # noqa: E402
from scipy import ndimage  # noqa: E402

SOFT_SIG = 3.0   # blur sigma (px) above which a depth step counts as out of focus
RAMP_T = float(os.environ.get("L11_RAMP", "0.5"))   # near-margin parallax gradient (px/px) treated as a step
from l11_step2 import crop_work  # noqa: E402
from l11_core import prepare  # noqa: E402
from l11_step1 import vlm_scene  # noqa: E402

OUT = L.ROOT / "work" / "fast_ext" / "l11" / "s4"
TAG = os.environ.get("L11_TAG", "l11s4")
USE_FLUX = os.environ.get("L11_FLUX", "1") == "1"


def main():
    stems = [L.intake(a) or a for a in sys.argv[1:]]
    PA.ask(stems, L.load_photo_auto, crop_work)
    state = {"model": L.core.load_model()}
    sam = L.Sam()
    for stem in stems:
        t0 = time.time()
        C = prepare(stem, state["model"], sam, log=lambda s: None)
        del C["gw_raw"]
        slug, W, H, f_d, cx, cy, b = C["slug"], C["W"], C["H"], C["f_d"], C["cxd"], C["cyd"], C["b"]
        soft = ndimage.binary_dilation(GEO.blur_blocks(C["img_s"]) >= SOFT_SIG, iterations=4)
        G, cut = RV.cut_rubber(C["g"], C["Dn"], f_d, cx, cy, b, soft=soft if os.environ.get("L11_SOFT", "1") == "1" else None)
        cut["soft_edge_%"] = round(100 * float((soft & RV.edges(C["Dn"], f_d, b)[0]).mean()), 3)
        border = cut.pop("_border")
        cut["border_dropped"] = int(border.sum())
        G_full = G
        del C["g"]
        pad_x, pad_y = RV.pad_widths(C["Dn"], f_d, cx, cy, C["P"], C["theta"])
        Dbg, unknown, bl = RV.back_layer(C["Dn"], C["valid"], C["objs"], f_d, b, C["plan"]["D_Q"], pad_x, pad_y)
        if os.environ.get("L11_GSTEP", "1") == "1":   # gap-fraction + visibility rule (a ratio rule tore round objects)
            gs = FL.guesses_near_steps(G_full, f_d, cx, cy, W, H, ratio=float(os.environ.get("L11_GSTEP_R", "1.2")),
                                       win=int(os.environ.get("L11_GSTEP_W", "81")),
                                       b=b if os.environ.get("L11_GSTEP_PX", "1") == "1" else None).to(border.device)
            cut["guesses_steps"] = int((gs & ~border).sum())
            border = border | gs
        if os.environ.get("L11_GAP", "0") == "1":
            gg = FL.guesses_in_gap(G_full, f_d, cx, cy, W, H).to(border.device)
            cut["guesses_gap"] = int((gg & ~border).sum())
            border = border | gg
        if os.environ.get("L11_GUESS", "1") == "1":
            gb = FL.guesses_behind(G_full, unknown[pad_y:pad_y + H, pad_x:pad_x + W]).to(border.device)
            cut["guesses_behind"] = int((gb & ~border).sum())
            border = border | gb      # dropped before reveal prediction AND from the final scene
        G = L.lf.subset(G_full, torch.nonzero(~border)[:, 0])     # frame-border splats: replaced by the lifted band
        if os.environ.get("L11_DBGPAD") == "1":
            Dn_ = C["Dn"]; e3_ = max(2, round(0.03 * W))
            print("DBG D_Q", C["plan"]["D_Q"], "Dn left col pct", np.percentile(Dn_[:, :e3_], [2, 25, 50, 75, 98]).round(3),
                  "pad left pct", np.percentile(Dbg[pad_y:pad_y + H, :pad_x], [2, 50, 98]).round(3),
                  "Dn edge p99.9", np.percentile(np.concatenate([Dn_[:, :3].ravel(), Dn_[:, -3:].ravel()]), [50, 99, 99.9]).round(3))
            E_ = RV.view_E(C["P"], C["theta"], -1).cpu().numpy().astype(np.float64)
            for col in (0, pad_x // 2, pad_x - 1, pad_x, pad_x + 5):
                ys_ = np.arange(0, Dbg.shape[0], 40); d_ = Dbg[ys_, col]; u_ = col - pad_x; v_ = ys_ - pad_y
                X_ = np.stack([(u_ - cx) / f_d + 0 * v_, (v_ - cy) / f_d, np.ones_like(d_)], 1) / d_[:, None]
                Xc_ = X_ @ E_[:3, :3].T + E_[:3, 3]
                print("DBG col", col, "-> u", np.round(Xc_[:, 0] / Xc_[:, 2] * f_d + cx, 1)[:8])
        reveal, vst = RV.predict_reveal(G, Dbg, unknown, pad_x, pad_y, f_d, cx, cy, W, H, C["P"], C["theta"])
        reveal = FL.solidify(reveal, pad_x, pad_y, H, W)
        if os.environ.get("L11_DIAG") == "1":
            dd_ = OUT / slug; dd_.mkdir(parents=True, exist_ok=True)
            for nm_, a_ in (("Dbg", Dbg), ("Dn", C["Dn"])):
                q_ = np.clip((a_ - np.percentile(a_, 1)) / (np.percentile(a_, 99) - np.percentile(a_, 1) + 1e-9), 0, 1)
                Image.fromarray((q_ * 255).astype(np.uint8)).save(dd_ / f"diag_{nm_}.png")
            Image.fromarray((unknown * 255).astype(np.uint8)).save(dd_ / "diag_unknown.png")
        if os.environ.get("L11_ZONE", "1") == "1":
            # backgrounds behind objects stayed SHARP-blurry because only predicted HOLES were filled.
            # The whole band behind every near surface that can be exposed at +-theta (distance to the step <= its
            # parallax shift) gets the objects-removed fill as one continuous layer at the back depth.
            sh = (C["Dn"] - Dbg[pad_y:pad_y + H, pad_x:pad_x + W]) * f_d * b
            nearz = sh >= 1.0
            dist = ndimage.distance_transform_edt(nearz)
            zone = nearz & (dist <= sh * 1.15 + 2)
            zc = np.zeros_like(reveal)
            zc[pad_y:pad_y + H, pad_x:pad_x + W] = zone
            cut["zone_%"] = round(100 * float(zone.mean()), 2)
            reveal = reveal | zc
        Dnear, near_m = RV.near_pads(C["Dn"], C["valid"], Dbg, f_d, b, pad_x, pad_y)
        if near_m.any():
            rn, vstn = RV.predict_reveal(G, Dnear, near_m, pad_x, pad_y, f_d, cx, cy, W, H, C["P"], C["theta"])
            reveal_n = FL.solidify(rn, pad_x, pad_y, H, W) & near_m
        else:
            reveal_n, vstn = near_m, []
        G = G_full
        del G_full
        t_geo = time.time() - t0
        Hc, Wc = Dbg.shape
        canvas = np.zeros((Hc, Wc, 3), np.uint8)
        canvas[pad_y:pad_y + H, pad_x:pad_x + W] = C["img_s"]
        M, pads = FL.fill_mask(reveal, C["objs"], C["Dn"], Dbg, C["valid"], f_d, b, pad_x, pad_y)
        sc = vlm_scene(slug)
        bgd = str(sc.get("border_extensions") or sc.get("background") or "the surrounding scene").strip(" .")
        sty = "realistic photograph, natural texture and contrast, exact matching colour and lighting, continuous texture and straight lines, no new objects."
        scene_bg = str(sc.get("background") or "").strip(" .")
        # one-word side answers ('water') read as textures on their own (FLUX drew droplets on glass): the side is
        # always given inside the whole scene's description
        prompts = {k: (f"{scene_bg}. " if scene_bg else "") + f"Continuing beyond the {k} edge of the photo: "
                      f"{PA.side_prompt(C['parse'], k, bgd)}. {sty}" for k in ("left", "right", "top", "bottom")}
        prompt = prompts

        def release():
            nonlocal G
            del state["model"]
            G = G.to("cpu")
            torch.cuda.empty_cache()
            L._trim()

        def restore():
            nonlocal G
            state["model"] = L.core.load_model()
            G = G.to("cuda")

        M_in = M & ~pads
        side_txt = {k: PA.side_prompt(C['parse'], k, bgd) for k in ("left", "right", "top", "bottom")}
        comp, compB, judge = FL.inpaint4(canvas, M_in, pads, pad_x, pad_y, H, W, scene_bg or bgd, USE_FLUX, release, restore, print)
        nreg, eblur = len(judge.get("A", [])), None
        fd_rep = None
        if os.environ.get("L11_FILLDEPTH", "1") == "1":
            Dm, fd_rep = FL.fill_depth(comp, C["Dn"], C["valid"], pad_x, pad_y, H, W, Dbg)
            if Dm is not None and os.environ.get("L11_DIAG") == "1":
                dd_ = OUT / slug; dd_.mkdir(parents=True, exist_ok=True)
                q_ = np.clip((Dm - np.percentile(Dm, 1)) / (np.percentile(Dm, 99) - np.percentile(Dm, 1) + 1e-9), 0, 1)
                Image.fromarray((q_ * 255).astype(np.uint8)).save(dd_ / "fill_depth.png")
            if Dm is not None:
                # near margin = generated content that is really nearer than the back layer, at ITS OWN depth
                near_m = pads & ((Dm - Dbg) * f_d * b >= 1.0)
                Dnear = np.where(near_m, Dm, Dbg)
                # the whole near margin is new content: lift all of it (lifting only predicted-reveal blocks left
                # rectangular gaps where the far layer's different content showed through)
                reveal_n = near_m
                if RAMP_T > 0:
                    # a steep depth ramp in the near margin is a step, not a surface: per-pixel splats on it spread
                    # into rows of lines at +-theta (seen on boxes and poles).  Leave it to the far layer.
                    gy_, gx_ = np.gradient(Dm)
                    ramp = ndimage.binary_dilation(np.hypot(gx_, gy_) * f_d * b > RAMP_T, iterations=1)
                    cut["near_ramp_px"] = int((reveal_n & ramp).sum())
                    reveal_n = reveal_n & ~ramp
        comp_far = np.where(near_m[..., None], compB, comp)   # behind a near margin: the objects-removed continuation
        t_fill = time.time() - t0 - t_geo
        S = CAM.LONG / max(C["img"].shape[:2])
        if os.environ.get("L11_LIFT", "direct") == "direct":
            g_add = FL.direct_splats(comp_far, Dbg, reveal, f_d, cx, cy, pad_x, pad_y, C["Dn"], canvas)
            g_far_ = g_add
            g_near_ = None
            if reveal_n.any():
                g_near_ = FL.direct_splats(comp, Dnear, reveal_n, f_d, cx, cy, pad_x, pad_y, C["Dn"], canvas)
                g_add = L.lf.concat(g_add, g_near_)
        else:
            g_add = FL.lift_reveal(state["model"], comp, Dbg, reveal, C["f"], S, cx, cy, pad_x, pad_y, Dn=C["Dn"])
        G_obs, ndrop = FL.drop_hidden_guesses(G, reveal, pad_x, pad_y, f_d, cx, cy, W, H, border.to(G.mean_vectors.device))
        final = G_obs if g_add is None else L.lf.concat(G_obs, g_add)
        if os.environ.get("L11_SAVE") == "1":
            od_ = OUT / slug; od_.mkdir(parents=True, exist_ok=True)
            torch.save({"obs": [x.detach().cpu() for x in G_obs], "add": None if g_add is None else [x.detach().cpu() for x in g_add],
                        "f_d": f_d, "cx": cx, "cy": cy, "W": W, "H": H, "P": np.asarray(C["P"]),
                        "theta": C["theta"], "img_s": C["img_s"], "f": C["f"]}, od_ / "splats.pt")
        K = L.core.intrinsics(f_d, cx, cy)
        cov = []
        for fr in RV.SAMPLE_FRAC:
            _, a, _ = L.lf.render_full(final, K, RV.view_E(C["P"], C["theta"], fr), W, H)
            cov.append((round(100 * float((a < 0.5).float().mean()), 3), round(100 * float((a < 0.95).float().mean()), 3)))
        c0, _, _ = L.lf.render_full(final, K, torch.eye(4, device="cuda"), W, H)
        c0 = (L.linearRGB2sRGB(c0.clamp(0, 1)) * 255).byte().cpu().numpy() if hasattr(L, "linearRGB2sRGB") else None
        th = C["theta"]
        if os.environ.get("L11_DIAG") == "1":
            od_ = OUT / slug; od_.mkdir(parents=True, exist_ok=True)
            for nm, gg in (("obs", G_obs), ("add", g_add), ("all", final), ("far", g_far_), ("near", g_near_)):
                if gg is None:
                    continue
                for fr in (-1, 1):
                    c_, a_, _ = L.lf.render_full(gg, K, RV.view_E(C["P"], th, fr), W, H)
                    im = (c_.clamp(0, 1) ** (1 / 2.2) * 255).byte().cpu().numpy().squeeze()
                    if im.shape[0] == 3:
                        im = np.moveaxis(im, 0, -1)
                    Image.fromarray(im).save(od_ / f"diag_{nm}_{'m' if fr < 0 else 'p'}.jpg", quality=90)
        if os.environ.get("L11_NORENDER") == "1":
            pass
        else:
          L.render_crop(final, C["info"], C["P"], C["f"], [float(x) for x in np.linspace(-th, th, 29)], L.Z1 / slug / TAG, TAG)
        od = OUT / slug
        od.mkdir(parents=True, exist_ok=True)
        dbg = comp.copy()
        edge = reveal ^ np.asarray(Image.fromarray(reveal.astype(np.uint8)).filter(__import__("PIL.ImageFilter", fromlist=["x"]).MinFilter(3))).astype(bool)
        dbg[edge] = (255, 0, 255)
        Image.fromarray(comp).save(od / "completed.jpg", quality=88)
        Image.fromarray(dbg).save(od / "completed_reveal.jpg", quality=85)
        Image.fromarray((M * 255).astype(np.uint8)).save(od / "mask.png")
        psnr0 = None
        if c0 is not None:
            mse = float(np.mean((c0.astype(np.float32) - C["img_s"].astype(np.float32)) ** 2))
            psnr0 = round(10 * np.log10(255 ** 2 / max(mse, 1e-6)), 2)
        st = {"slug": slug, "theta": th, "b": b, "cut": cut, "back_layer": bl, "views": vst, "pad": [pad_x, pad_y],
              "reveal_%": round(100 * float(reveal.mean()), 2), "near_reveal_%": round(100 * float(reveal_n.mean()), 2), "views_near": vstn, "mask_%": round(100 * float(M.mean()), 2),
              "flux_regions": nreg, "judge": judge, "fill_depth": fd_rep, "upright": C["dbg"].get("upright"),
              "objects": [(o["name"], o.get("role"), o.get("shape"), o.get("upright")) for o in C["objs"]], "added": 0 if g_add is None else int(g_add.mean_vectors.shape[1]),
              "dropped_l2": ndrop, "holes_a05_a095_%": cov, "psnr0_vs_photo": psnr0, "prompt": prompt,
              "t_geo": round(t_geo, 1), "t_fill": round(t_fill, 1), "seconds": round(time.time() - t0, 1)}
        (od / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
        print(f"DONE {slug} th={th} reveal={st['reveal_%']}% mask={st['mask_%']}% flux={nreg} added={st['added']} "
              f"drop={ndrop} holes={cov} psnr0={psnr0} | geo {st['t_geo']}s fill {st['t_fill']}s total {st['seconds']}s", flush=True)
        del C, G, G_obs, final, g_add
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
