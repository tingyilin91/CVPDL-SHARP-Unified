"""Module 1 / Step A (HANDOFF_NEXT_AI_1207 §5.1): letterbox crop + bilateral depth-normal variational fusion,
the fused depth handed to SHARP before it builds its Gaussians.

    python src/core/m1_dn.py prep <prefixes...>     # SHARP pass 1 + Marigold normals -> cache
    python src/core/m1_dn.py run  <prefixes...>     # fusion + SHARP pass 2 + renders + metrics

Steps (all automatic, one set of constants for every photo):
  1.1 letterbox: border rows / columns whose pixels are one flat colour (std < 3/255) and near black or white are cut
      off before SHARP; the principal point moves with the crop (cx' = cx - x0, cy' = cy - y0), so the Gaussians stay
      in the original camera frame and SHARP's depth normalisation (initializer._rescale_depth, min depth -> 1) never
      sees the flat bar.
  1.2 observations on SHARP's 768 x 768 Gaussian grid of the cropped picture: l0 = log z (SHARP layer 1) and the
      Marigold normals N (OpenCV frame, facing the camera).  The models' own sign conventions are not trusted: the x /
      y signs of N are chosen to agree with the normals of SHARP's own surface on its smooth part.
      Normal -> log-depth gradient (perspective camera, P = Z (u - cx, v - cy, f) / f, N . dP/du = 0):
          dl/du = -n_x / (f n_z + (u - cx) n_x + (v - cy) n_y),   dl/dv = -n_y / (same)
  1.3 weights (continuous, from the image and the geometry only; see `weights`)
  1.4 l* = argmin sum w_data (l - l0)^2 + lam * w_edge * |grad l - g_N|^2   (conjugate gradients on the GPU)
      Z* = exp(l*) goes to SHARP before its initializer.
Outputs results/fast_ext/m1/<slug>/ (cache.npz, maps, frames, metrics.json) and results/fast_ext/m1/ply/.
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
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
for p in (str(SELF), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as FC  # noqa: E402
import sharp_core as core  # noqa: E402

OUT = ROOT / "work" / "fast_ext" / "m1"
N = core.INTERNAL // 2  # SHARP's Gaussian grid (768)
SIX = ["7C203576", "7C203584", "64898957", "NIKKE", "7C208688", "976013"]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# ----------------------------------------------------------------------------------------------- 1.1 letterbox
def letterbox_box(img: np.ndarray, std_max: float = 3.0, dark: float = 16.0, light: float = 239.0,
                  max_frac: float = 0.34) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) of the picture inside flat black / white border bars (empty bars -> the whole image)."""
    h, w = img.shape[:2]
    L = img.astype(np.float32)

    def flat(line: np.ndarray) -> bool:
        m = line.reshape(-1, 3).mean(0)
        return float(line.reshape(-1, 3).std(0).max()) < std_max and (m.max() <= dark or m.min() >= light)

    y0 = 0
    while y0 < h * max_frac and flat(L[y0]):
        y0 += 1
    y1 = h
    while y1 > h * (1 - max_frac) and flat(L[y1 - 1]):
        y1 -= 1
    x0 = 0
    while x0 < w * max_frac and flat(L[y0:y1, x0]):
        x0 += 1
    x1 = w
    while x1 > w * (1 - max_frac) and flat(L[y0:y1, x1 - 1]):
        x1 -= 1
    # a bar thinner than 0.5 % of the side is a frame line, not a letterbox
    if y0 < 0.005 * h:
        y0 = 0
    if h - y1 < 0.005 * h:
        y1 = h
    if x0 < 0.005 * w:
        x0 = 0
    if w - x1 < 0.005 * w:
        x1 = w
    return y0, y1, x0, x1


# ----------------------------------------------------------------------------------------------- 1.2 normals
class Marigold:
    def __init__(self):
        from diffusers import MarigoldNormalsPipeline
        self.pipe = MarigoldNormalsPipeline.from_pretrained(str(ROOT / "checkpoints" / "marigold-normals"), variant="fp16",
                                                            torch_dtype=torch.float16).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def __call__(self, img: np.ndarray, steps: int = 4) -> np.ndarray:
        out = self.pipe(Image.fromarray(img), num_inference_steps=steps, ensemble_size=1, processing_resolution=768,
                        match_input_resolution=True, generator=torch.Generator("cuda").manual_seed(0))
        return np.asarray(out.prediction)[0].astype(np.float32)  # H W 3, model convention

    def release(self):
        del self.pipe
        gc.collect()
        torch.cuda.empty_cache()


def grid_coords(w: int, h: int, n: int, cx: float, cy: float, dev="cuda"):
    """Pixel coordinates (u - cx, v - cy) of the n x n grid cell centres stretched over a w x h picture."""
    u = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * (w / n) - cx
    v = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * (h / n) - cy
    return u[None, :].expand(n, n), v[:, None].expand(n, n)


def depth_normals(z: torch.Tensor, f: float, w: int, h: int, cx: float, cy: float) -> torch.Tensor:
    """Normals of the surface z (n x n grid over a w x h picture), OpenCV frame, facing the camera (n_z < 0)."""
    n = z.shape[0]
    uu, vv = grid_coords(w, h, n, cx, cy, z.device)
    P = torch.stack([uu / f * z, vv / f * z, z], -1)
    dx = torch.zeros_like(P)
    dy = torch.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    nr = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    return torch.where(nr[..., 2:3] > 0, -nr, nr)


def orient_normals(nm: torch.Tensor, nd: torch.Tensor, smooth: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Flip Marigold's x / y so they agree with SHARP's own surface normals on its smooth part; z toward the camera."""
    sx = float((nm[..., 0] * nd[..., 0])[smooth].sum())
    sy = float((nm[..., 1] * nd[..., 1])[smooth].sum())
    o = nm.clone()
    if sx < 0:
        o[..., 0] = -o[..., 0]
    if sy < 0:
        o[..., 1] = -o[..., 1]
    o[..., 2] = -o[..., 2].abs()
    return F.normalize(o, dim=-1), {"flip_x": sx < 0, "flip_y": sy < 0, "agree_x": round(abs(sx) / max(1, int(smooth.sum())), 3),
                                    "agree_y": round(abs(sy) / max(1, int(smooth.sum())), 3)}


def to_grid(a: np.ndarray, n: int = N) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda().permute(2, 0, 1)[None]
    return F.interpolate(t, size=(n, n), mode="area")[0].permute(1, 2, 0)


def normal_gradient(nrm: torch.Tensor, f: float, w: int, h: int, cx: float, cy: float, nz_min: float = 0.15,
                    gmax: float = 0.08) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-depth gradient per grid cell implied by the normals (dl per cell along x and y)."""
    n = nrm.shape[0]
    uu, vv = grid_coords(w, h, n, cx, cy, nrm.device)
    nx, ny, nz = nrm.unbind(-1)
    den = f * nz + uu * nx + vv * ny  # = f * (N . ray), negative when the surface faces the camera
    lim = -nz_min * torch.sqrt(f * f + uu * uu + vv * vv)  # |cos(N, ray)| >= nz_min
    den = torch.minimum(den, lim)
    gx = (-nx / den * (w / n)).clamp(-gmax, gmax)
    gy = (-ny / den * (h / n)).clamp(-gmax, gmax)
    return gx, gy


# ----------------------------------------------------------------------------------------------- 1.3 / 1.4 fusion
# One set of constants for every photo (log-depth units per grid cell; s0 = cell size / f = the log-depth step of a
# 45-degree surface per cell, so the gradient disagreement is measured in "slope" units, independent of the lens).
SIG_L = float(os.environ.get("M1_SIG_L", "0.03"))     # a per-cell log-depth step this far from the normals' = an edge
SIG_N2 = float(os.environ.get("M1_SIG_N2", "0.1"))    # 1 - cos(angle) between neighbouring normals, edge scale
ALPHA_G = float(os.environ.get("M1_ALPHA_G", "0.5"))  # w_data falls with (smoothed gradient disagreement / s0)^2
W_MIN = float(os.environ.get("M1_W_MIN", "0.003"))
LAM = float(os.environ.get("M1_LAM", "10"))           # normals govern ~sqrt(LAM / w_data) cells: 3 where SHARP agrees, 58 where not
DENT_SIG = float(os.environ.get("M1_DENT_SIG", "0.01"))  # SHARP 1 % behind the normals' surface: trust falls to 1/e
FAR_K = 10.0                                          # sky: z > FAR_K * P10(z) keeps SHARP (E09c rule)


def _dx(a):
    return a[:, 1:] - a[:, :-1]


def _dy(a):
    return a[1:] - a[:-1]


def _dxT(p, n):
    o = torch.zeros((p.shape[0], n), device=p.device, dtype=p.dtype)
    o[:, 1:] += p
    o[:, :-1] -= p
    return o


def _dyT(p, n):
    o = torch.zeros((n, p.shape[1]), device=p.device, dtype=p.dtype)
    o[1:] += p
    o[:-1] -= p
    return o


def _gauss(a: torch.Tensor, sig: float) -> torch.Tensor:
    r = max(1, int(3 * sig))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=a.device, dtype=a.dtype) / sig) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(a[None, None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))[0, 0]


def weights(l0: torch.Tensor, nm: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor, s0: float) -> dict:
    """w_edge on the x / y links, w_data per cell, and the relief scale kappa (SHARP's log-depth slope per unit of the
    normals' slope, fitted on links that are not edges: the normals give the shape, SHARP the amount of relief)."""
    n = l0.shape[0]
    ls = _gauss(l0, 2.0)
    gxl, gyl = 0.5 * (gx[:, 1:] + gx[:, :-1]), 0.5 * (gy[1:] + gy[:-1])
    ax, ay = _dx(ls), _dy(ls)
    okx, oky = ax.abs() < 0.01, ay.abs() < 0.01
    num = float((ax * gxl)[okx].sum() + (ay * gyl)[oky].sum())
    den = float((gxl * gxl)[okx].sum() + (gyl * gyl)[oky].sum())
    kappa_fit = num / max(den, 1e-12)
    # never less relief than the normals' own (physical, for this lens), keep SHARP's when it has more (exaggerated
    # depth is wanted; NIKKE fits 0.5 = SHARP flatter than its normals, the castle 3.9 = SHARP deeper on a telephoto)
    kappa = float(np.clip(kappa_fit, 1.0, 4.0))
    tx, ty = kappa * gxl, kappa * gyl
    # edges: a log-depth step the (scaled) normals do not explain, or a crease / silhouette in the normals
    rx, ry = _dx(l0) - tx, _dy(l0) - ty
    cx_ = (nm[:, 1:] * nm[:, :-1]).sum(-1)
    cy_ = (nm[1:] * nm[:-1]).sum(-1)
    wex = torch.exp(-rx ** 2 / (2 * SIG_L ** 2)) * torch.exp(-(1 - cx_) / SIG_N2)
    wey = torch.exp(-ry ** 2 / (2 * SIG_L ** 2)) * torch.exp(-(1 - cy_) / SIG_N2)
    # data trust: SHARP's smoothed slope against the normals' (on links that are not edges), in 45-degree units
    ex = torch.zeros_like(l0)
    ey = torch.zeros_like(l0)
    ex[:, :-1] = (ax - tx).abs() * (wex > 0.5)
    ey[:-1] = (ay - ty).abs() * (wey > 0.5)
    eg = _gauss(torch.maximum(ex, ey), 3.0) / s0
    wd = W_MIN + (1 - W_MIN) * torch.exp(-ALPHA_G * eg ** 2)
    z = l0.exp()
    far = z > FAR_K * torch.quantile(z.flatten()[:: max(1, z.numel() // 200000)], 0.10)
    wd = torch.where(far, torch.ones_like(wd), wd)
    wex = wex * ~(far[:, 1:] | far[:, :-1])
    wey = wey * ~(far[1:] | far[:-1])
    return {"wex": wex, "wey": wey, "wd": wd, "tx": tx, "ty": ty, "kappa": kappa, "kappa_fit": kappa_fit, "eg": eg, "far": far}


def solve(l0: torch.Tensor, W: dict, iters: int = 4000, tol: float = 1e-7) -> tuple[torch.Tensor, dict]:
    """Preconditioned conjugate gradients for (Wd + lam D^T We D) l = Wd l0 + lam D^T We t."""
    n = l0.shape[0]
    wd, wex, wey = W["wd"], W["wex"] * LAM, W["wey"] * LAM

    def A(x):
        return wd * x + _dxT(wex * _dx(x), n) + _dyT(wey * _dy(x), n)

    b = wd * l0 + _dxT(wex * W["tx"], n) + _dyT(wey * W["ty"], n)
    dg = wd.clone()
    dg[:, 1:] += wex
    dg[:, :-1] += wex
    dg[1:] += wey
    dg[:-1] += wey
    x = l0.clone()
    r = b - A(x)
    z = r / dg
    p = z.clone()
    rz = (r * z).sum()
    bn = float(b.norm())
    it = 0
    for it in range(iters):
        Ap = A(p)
        a = rz / (p * Ap).sum()
        x = x + a * p
        r = r - a * Ap
        if it % 50 == 0 and float(r.norm()) < tol * bn:
            break
        z = r / dg
        rz2 = (r * z).sum()
        p = z + (rz2 / rz) * p
        rz = rz2
    return x, {"cg_iters": it + 1, "cg_rel_res": float(r.norm()) / bn}


def fuse(cache: dict) -> tuple[torch.Tensor, dict, dict]:
    """cache (prep) -> (Z* on the 768 grid, weight maps, stats)."""
    z0 = torch.from_numpy(cache["z0"]).cuda().float()
    nm = torch.from_numpy(cache["nm"]).cuda().float()
    f, cx, cy, wv, hv = [float(v) for v in cache["cam"][:5]]
    l0 = z0.clamp(min=1e-4).log()
    gx, gy = normal_gradient(nm, f, int(wv), int(hv), cx, cy)
    s0 = (wv / N) / f
    t0 = sync()
    W = weights(l0, nm, gx, gy, s0)
    # dent (handoff e_dent): a reflection or highlight only ever shows a mirror image BEHIND the surface, so SHARP's
    # depth farther than the surface its normals integrate to is distrusted; nearer is kept.  The envelope is the
    # normals-only integration (w_data = W_MIN except sky), anchored to SHARP's depth at scales above ~58 cells.
    wd_g = W["wd"]
    W["wd"] = torch.where(W["far"], torch.ones_like(wd_g), torch.full_like(wd_g, W_MIN))
    lN, _ = solve(l0, W)
    edent = _gauss((l0 - lN).clamp(min=0), 2.0)
    W["edent"] = edent
    W["wd"] = torch.where(W["far"], wd_g, W_MIN + (1 - W_MIN) * torch.exp(-ALPHA_G * W["eg"] ** 2 - (edent / DENT_SIG) ** 2))
    ls, st = solve(l0, W)
    st.update({"t_fuse": round(sync() - t0, 3), "kappa": round(W["kappa"], 3), "kappa_fit": round(W["kappa_fit"], 3),
               "dent_%": round(100 * float((edent > DENT_SIG).float().mean()), 1), "s0": s0,
               "wd_low_%": round(100 * float((W["wd"] < 0.2).float().mean()), 1),
               "edge_x_%": round(100 * float((W["wex"] < 0.2).float().mean()), 1),
               "far_%": round(100 * float(W["far"].float().mean()), 1),
               "dl_abs_p50": round(float((ls - l0).abs().median()), 4), "dl_abs_p99": round(float((ls - l0).abs().quantile(0.99)), 4)})
    return ls.exp(), W, st


# ----------------------------------------------------------------------------------------------- prep (cache)
def prep(stems: list[str]):
    model = core.load_model()
    store = core.capture_monodepth(model)
    mg = Marigold()
    for stem in stems:
        info = FC.load_photo_and_camera(stem)
        img, f_px, w, h = info["img"], info["f_px"], info["w"], info["h"]
        y0, y1, x0, x1 = letterbox_box(img)
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        hv, wv = crop.shape[:2]
        cx, cy = w / 2 - x0, h / 2 - y0
        t0 = sync()
        g0 = core.predict(model, crop, f_px, cx, cy)
        t_sharp = sync() - t0
        hw = N * N
        z0 = g0.mean_vectors[0, :hw, 2].view(N, N).float()
        t0 = sync()
        nm_raw = mg(crop)
        t_norm = sync() - t0
        nm = F.normalize(to_grid(nm_raw), dim=-1)
        nd = depth_normals(z0, f_px, wv, hv, cx, cy)
        l0 = z0.clamp(min=1e-4).log()
        gl = torch.zeros_like(l0)
        gl[:, :-1] = (l0[:, 1:] - l0[:, :-1]).abs()
        gl[:-1] = torch.maximum(gl[:-1], (l0[1:] - l0[:-1]).abs())
        smooth = gl < 0.01
        # Marigold's convention (x right, y up, z toward the viewer) -> OpenCV; agreement with SHARP's own normals
        # is recorded as a check only (on a far telephoto scene SHARP's surface is too noisy to vote: castle agree 0.0)
        nm_o = F.normalize(nm * torch.tensor([1.0, -1.0, -1.0], device=nm.device), dim=-1)
        nm_o[..., 2] = -nm_o[..., 2].abs()
        _, ost = orient_normals(nm, nd, smooth)
        d = OUT / info["slug"]
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "cache.npz", z0=z0.cpu().numpy(), nm=nm_o.cpu().numpy().astype(np.float32),
                            nd=nd.cpu().numpy().astype(np.float16), crop=np.array([y0, y1, x0, x1]),
                            cam=np.array([f_px, cx, cy, wv, hv, w, h], np.float64))
        meta = {"stem": stem, "crop": [y0, y1, x0, x1], "letterbox_cut_%": round(100 * (1 - hv * wv / (h * w)), 2),
                "t_sharp1": round(t_sharp, 3), "t_normals": round(t_norm, 3), "orient": ost}
        (d / "prep.json").write_text(json.dumps(meta, indent=1))
        print(info["slug"], json.dumps(meta), flush=True)
        del g0
        torch.cuda.empty_cache()
    mg.release()


# ----------------------------------------------------------------------------------------------- visuals
def relief(z: torch.Tensor, cam) -> np.ndarray:
    """Grey clay shading of a depth grid seen from the input camera (same light as e41_fast.clay)."""
    f, cx, cy, wv, hv = [float(v) for v in cam[:5]]
    nr = depth_normals(z, f, int(wv), int(hv), cx, cy)
    Lt = F.normalize(torch.tensor([-0.45, -0.55, -0.70], device=z.device), dim=0)
    v = 0.18 + 0.82 * (nr * Lt).sum(-1).abs()
    return (v.clamp(0, 1) * 235).byte().cpu().numpy()


def fuse_cmd(stems):
    for stem in stems:
        slug = FC.cp.slug(stem)
        d = OUT / slug
        c = dict(np.load(d / "cache.npz"))
        Z, W, st = fuse(c)
        z0 = torch.from_numpy(c["z0"]).cuda()
        hv, wv = int(c["cam"][4]), int(c["cam"][3])
        sz = (wv * 512 // max(wv, hv), hv * 512 // max(wv, hv))
        tiles = [Image.fromarray(relief(z0, c["cam"])).resize(sz, Image.BILINEAR),
                 Image.fromarray(relief(Z, c["cam"])).resize(sz, Image.BILINEAR),
                 Image.fromarray((W["wd"].clamp(0, 1) * 255).byte().cpu().numpy()).resize(sz, Image.BILINEAR),
                 Image.fromarray(((W["wex"][:, :-0 or None].clamp(0, 1)) * 255).byte().cpu().numpy()).resize(sz, Image.BILINEAR)]
        sh = Image.new("L", (sz[0] * 4, sz[1]))
        for i, t in enumerate(tiles):
            sh.paste(t, (i * sz[0], 0))
        sh.save(d / "fuse.jpg", quality=85)
        np.save(d / "zstar.npy", Z.cpu().numpy())
        print(slug, json.dumps(st), flush=True)


# ----------------------------------------------------------------------------------------------- run (3D + renders)
VARIANTS = ["sharp", "sharp_lb", "m1_align", "m1_override"]
# Tried and dropped (numbers in experiments/LOG.md "M1 Step A"; code kept in the scratchpad copy only):
#   slide (SHARP's own Gaussians moved along their rays onto Z*): 0-deg PSNR -4 to -15 dB (layer order flips)
#   DepthAlignment fed iteratively (2 / 4 passes): follows 0.11-0.94 but grain rises like override
#   override + splats turned onto the fused normal: grain unchanged (18.7 vs 19.4)
#   override + first-pass sizes: grain 6.9 but 0-deg PSNR 24 (size / opacity pairs broken)
#   override + 3x3 median of sizes: grain 57, worse


@torch.no_grad()
def grain(g, info) -> float:
    """E41 Q16 measure: mean |log d - median5(log d)| of the 0-degree rendered depth on surfaces (alpha > 0.5, away from
    depth edges) x 1e4 -- the pebbly clay look."""
    import lift_fill as lf
    _, al, dep = lf.render_full(g, info["K"], FC.orbit_extrinsic(info["P"], 0.0), info["W"], info["H"])
    ld = dep.clamp(min=1e-4).log()
    pad = F.pad(ld[None, None], (2, 2, 2, 2), mode="replicate")
    med = pad.unfold(2, 5, 1).unfold(3, 5, 1).reshape(*ld.shape, 25).median(-1).values
    dev = (ld - med).abs()
    gy, gx = torch.gradient(F.avg_pool2d(ld[None, None], 5, 1, 2)[0, 0])
    ok = (al > 0.5) & (torch.hypot(gx, gy) < 0.01) & ~torch.from_numpy(info["letterbox_render"]).cuda()
    return round(float(dev[ok].mean()) * 1e4, 2)


def run(stems, variants=VARIANTS):
    import e41_fast as E41
    from sharp.utils.gaussians import save_ply
    model = core.load_model()
    ovr = E41.MonoOverride(model)
    allm = json.loads((OUT / "metrics.json").read_text()) if (OUT / "metrics.json").exists() else {}
    for stem in stems:
        info = FC.load_photo_and_camera(stem)
        slug, img, f_px, w, h = info["slug"], info["img"], info["f_px"], info["w"], info["h"]
        d = OUT / slug
        c = dict(np.load(d / "cache.npz"))
        y0, y1, x0, x1 = [int(v) for v in c["crop"]]
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        cx, cy = w / 2 - x0, h / 2 - y0
        prepj = json.loads((d / "prep.json").read_text())
        Z, W, fst = fuse(c)
        z0 = torch.from_numpy(c["z0"]).cuda().float()
        res = allm.setdefault(slug, {})
        for v in variants:
            t0 = sync()
            if v == "sharp":
                g = core.predict(model, img, f_px)
                passes = 1
            elif v == "sharp_lb":
                g = core.predict(model, crop, f_px, cx, cy)
                passes = 1
            elif v == "m1_align":
                g = core.predict(model, crop, f_px, cx, cy, depth=Z)
                passes = 2
            elif v == "m1_override":
                ovr.ratio = E41.grid_up((Z / z0).clamp(0.02, 50))
                g = core.predict(model, crop, f_px, cx, cy)
                ovr.ratio = None
                passes = 2
            dt = sync() - t0
            # follow: how much of the fused change (log Z* - log z0) the built scene actually carries
            follow = None
            if v.startswith("m1"):
                zg = g.mean_vectors[0, :N * N, 2].view(N, N).float()
                want = (Z.log() - z0.log())
                got = (zg.log() - z0.log())
                follow = round(float((got * want).sum() / (want * want).sum().clamp(min=1e-12)), 3)
            vd = d / v
            vd.mkdir(parents=True, exist_ok=True)
            frames, alphas, _ = FC.render_orbit_frames(g, info)
            with torch.no_grad():
                for i, deg in enumerate(info["degs"]):
                    col, al, dep = E41.lf.render_full(g, info["K"], FC.orbit_extrinsic(info["P"], deg), info["W"], info["H"])
                    cl = E41.clay(dep, al, info["K"])
                    cl[info["letterbox_render"]] = 0
                    Image.fromarray(frames[i]).save(vd / f"c{i}.jpg", quality=88)
                    Image.fromarray(cl).save(vd / f"k{i}.jpg", quality=85)
            m = FC.evaluate_frames(frames, info, alphas=alphas)
            m["grain"] = grain(g, info)
            extra = 0.0 if v in ("sharp", "sharp_lb") else prepj["t_sharp1"] + prepj["t_normals"] + fst["t_fuse"]
            m.update({"time_s": round(dt + extra, 2), "passes": passes, "follow": follow})
            if v.startswith("m1"):
                m["fuse"] = fst
                (OUT / "ply").mkdir(parents=True, exist_ok=True)
                save_ply(g, f_px, (h, w), OUT / "ply" / f"{slug}_{v}.ply")
            res[v] = m
            print(slug, v, json.dumps({k: m[k] for k in ("time_s", "psnr_0", "detail_max_avg", "smeared_max_avg_%", "hole_max_avg_%", "follow", "grain")}), flush=True)
            del g
            torch.cuda.empty_cache()
        (OUT / "metrics.json").write_text(json.dumps(allm, indent=1))
    ovr.remove()


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    stems = FC.resolve_stems(args or SIX)
    if cmd == "prep":
        prep(stems)
    elif cmd == "fuse":
        fuse_cmd(stems)
    elif cmd == "run":
        run(stems, os.environ.get("M1_VARIANTS", ",".join(VARIANTS)).split(","))
