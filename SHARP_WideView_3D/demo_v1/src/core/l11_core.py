"""L11 shared preparation: photo -> SHARP -> objects/shapes -> geometry (Step 2 rules) -> plan.  Used by Step 3+."""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from PIL import Image

import l8_layers as L
import l11_camera as CAM
import l11_geom as GEO
import l11_parse as PA
from l11_step1 import vlm_scene
from l11_step2 import OUT as S2OUT, S1, crop_work


GEO_UPRIGHT = True


def prepare(stem: str, model, sam, log=print) -> dict:
    info = L.load_photo_auto(stem)
    slug = info["slug"]
    s1 = json.loads((S1 / slug / "stats.json").read_text())
    pw = s1["plan_world"]
    if os.environ.get("L11_THETA"):
        # the planned arc was often 2-4 deg, where SHARP itself does not break and nothing differs.
        # Fixed angle for every photo (same pivot/axis); the generation must carry what the budgets used to avoid.
        deg = float(os.environ["L11_THETA"])
        pw = dict(pw, theta_deg=deg, b=float(np.radians(deg) * pw["R_h"]))
    img, cx, cy = crop_work(info)
    hw, ww = img.shape[:2]
    f = float(info["f_px"])
    gw = L.core.predict(model, img, f, cx=cx, cy=cy)
    S = CAM.LONG / max(ww, hw)
    W, H = round(ww * S), round(hw * S)
    f_d, cxd, cyd = f * S, cx * S, cy * S
    K = L.core.intrinsics(f_d, cxd, cyd)
    _, a0, z0 = L.lf.render_full(gw, K, torch.eye(4, device="cuda"), W, H)
    z0, a0 = z0.cpu().numpy(), a0.cpu().numpy()
    valid = (a0 > 0.5) & np.isfinite(z0) & (z0 > 0)
    z0 = np.where(valid, z0, np.nanmax(np.where(valid, z0, np.nan)))
    D = 1.0 / z0
    img_s = np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
    parse = PA.load(slug)
    if parse is not None:
        objs = PA.objects(parse, img, sam, W, H)
    else:
        objs = CAM.objects_from_vlm(vlm_scene(slug), img, sam)
        shp = json.loads((S2OUT / slug / "vlm_shape.json").read_text())
        for o in objs:
            o["m_s"] = np.asarray(Image.fromarray(o["m"].astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        used = set()
        for o in objs:
            for i, nm in enumerate(shp["names"]):
                if i not in used and nm == o["name"]:
                    used.add(i)
                    r = shp["shapes"].get(str(i), {})
                    o["shape"], o["sharp"] = r.get("shape", "organic"), r.get("sharp", True)
                    break
    D_s = 1.0 / pw["z_s"]
    CAM.flag_occluders(objs, D, D_s)
    b = float(pw["b"])
    Dn, dbg = GEO.geometry(D, valid, img_s, objs, f_d, cxd, cyd, b, D_s, log)
    up = []
    if GEO_UPRIGHT:
        Dn, up = GEO.straighten_upright(Dn, valid, objs, s1["gravity"]["axis"], f_d, cxd, cyd, b, log)
    dbg["upright"] = up
    g2, frac = GEO.apply_ratio(gw, z0, D, Dn, f_d, cxd, cyd, dbg["snaps"])
    g2, occ = GEO.compress_occluders(g2, objs, Dn, b, f_d, cxd, cyd)
    return {"info": info, "slug": slug, "img": img, "img_s": img_s, "f": f, "cx": cx, "cy": cy, "W": W, "H": H,
            "f_d": f_d, "cxd": cxd, "cyd": cyd, "K": K, "z0": z0, "valid": valid, "D": D, "Dn": Dn, "dbg": dbg,
            "objs": objs, "b": b, "D_s": D_s, "plan": pw, "P": np.asarray(pw["P"], float),
            "theta": float(pw["theta_deg"]), "g": g2, "occ": occ, "gw_raw": gw, "parse": parse}
