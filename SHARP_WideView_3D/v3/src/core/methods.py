"""Registry of view-synthesis methods to compare in tools/eval_stereo.py.

A method takes the loaded SHARP model and one stereo sample and returns metric Gaussians in
the LEFT camera frame (OpenCV axes). The evaluator renders them into the right camera.

To try an idea, add a function here and decorate it with @register("name"), then run:
    ./eval.sh --method name
"""

from __future__ import annotations

from typing import Callable

import sharp_core as core

METHODS: dict[str, Callable] = {}


def register(name: str):
    def deco(fn):
        METHODS[name] = fn
        return fn
    return deco


@register("baseline")
def baseline(model, s, cfg):
    """Official SHARP with the dataset's focal length and principal point."""
    return core.predict(model, s.left, s.f_px, s.cx0, s.cy0, cfg.amp)


@register("baseline_center_pp")
def baseline_center_pp(model, s, cfg):
    """Official SHARP CLI behaviour: true focal length, principal point assumed at image center."""
    return core.predict(model, s.left, s.f_px, None, None, cfg.amp)


@register("baseline_exif30")
def baseline_exif30(model, s, cfg):
    """What happens with no EXIF: SHARP falls back to a 30 mm (35 mm-equivalent) focal length."""
    from sharp.utils.io import convert_focallength

    h, w = s.left.shape[:2]
    return core.predict(model, s.left, convert_focallength(w, h, 30.0), None, None, cfg.amp)


# ---------------------------------------------------------------------------------------------
# Depth helpers + ORACLE methods (use ground-truth depth: upper bounds only, not fair methods).
# ---------------------------------------------------------------------------------------------
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def gt_depth_internal(s) -> torch.Tensor:
    """GT left depth resized (nearest) to SHARP's internal grid, 1x1xNxN, NaN = unknown."""
    z = torch.from_numpy(s.depth())[None, None].cuda()
    return F.interpolate(z, size=(core.INTERNAL, core.INTERNAL), mode="nearest")


def depth_stats(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """Median scale gt/pred, AbsRel and AbsRel after median scaling (shape error only)."""
    m = torch.isfinite(gt) & (pred > 0)
    p, g = pred[m], gt[m]
    scale = float(torch.median(g / p))
    return {"depth_scale": round(scale, 4),
            "depth_absrel": round(float(((p - g).abs() / g).mean()), 4),
            "depth_absrel_scaled": round(float(((p * scale - g).abs() / g).mean()), 4)}


def predict_with_depth(model, s, cfg, depth=None):
    """SHARP on the left image; returns (Gaussians, SHARP's (aligned) layer-1 depth at NxN)."""
    store = core.capture_monodepth(model)
    g = core.predict(model, s.left, s.f_px, s.cx0, s.cy0, cfg.amp, depth=depth)
    return g, store["depth"]


@register("baseline_d")
def baseline_d(model, s, cfg):
    """Baseline that also logs SHARP's depth accuracy (depth_scale = median GT/pred)."""
    g, d = predict_with_depth(model, s, cfg)
    cfg.extra[s.name] = depth_stats(d, gt_depth_internal(s))
    return g


@register("oracle_scale")
def oracle_scale(model, s, cfg):
    """ORACLE: rescale SHARP's scene by the median GT/pred depth ratio (fixes global scale only)."""
    g, d = predict_with_depth(model, s, cfg)
    st = depth_stats(d, gt_depth_internal(s))
    cfg.extra[s.name] = st
    return core.scale_gaussians(g, st["depth_scale"])


def _gt_target(s, d):
    """Dense alignment target: GT depth, holes filled with SHARP's depth at the GT scale."""
    gt = gt_depth_internal(s)
    st = depth_stats(d, gt)
    return torch.where(torch.isfinite(gt), gt, d * st["depth_scale"]), st


@register("oracle_align")
def oracle_align(model, s, cfg):
    """ORACLE: feed GT depth into SHARP's learned DepthAlignment (local scale map)."""
    _, d0 = predict_with_depth(model, s, cfg)
    target, st0 = _gt_target(s, d0)
    g, d = predict_with_depth(model, s, cfg, depth=target)
    st = depth_stats(d, gt_depth_internal(s))
    cfg.extra[s.name] = {**{f"raw_{k}": v for k, v in st0.items()}, **st}
    return g


@register("oracle_align_scale")
def oracle_align_scale(model, s, cfg):
    """ORACLE: DepthAlignment to GT, then remove any remaining global scale error."""
    _, d0 = predict_with_depth(model, s, cfg)
    target, _ = _gt_target(s, d0)
    g, d = predict_with_depth(model, s, cfg, depth=target)
    st = depth_stats(d, gt_depth_internal(s))
    cfg.extra[s.name] = st
    return core.scale_gaussians(g, st["depth_scale"])


# ---------------------------------------------------------------------------------------------
# E03: aspect ratio. SHARP resizes any image to 1536x1536 (anisotropic stretch). Padding to a
# square keeps pixels isotropic at the cost of resolution on the short side.
# ---------------------------------------------------------------------------------------------
def _pad_square(img: np.ndarray, mode: str):
    h, w = img.shape[:2]
    n = max(h, w)
    top, left = (n - h) // 2, (n - w) // 2
    pad = ((top, n - h - top), (left, n - w - left), (0, 0))
    if mode == "gray":
        out = np.pad(img, pad, mode="constant", constant_values=127)
    else:
        out = np.pad(img, pad, mode=mode)
    return out, top, left


def _predict_padded(model, s, cfg, mode):
    img, top, left = _pad_square(s.left, mode)
    return core.predict(model, img, s.f_px, s.cx0 + left, s.cy0 + top, cfg.amp)


@register("pad_reflect")
def pad_reflect(model, s, cfg):
    """Pad the input to a square (reflect) before SHARP; same camera, larger virtual sensor."""
    return _predict_padded(model, s, cfg, "reflect")


@register("pad_gray")
def pad_gray(model, s, cfg):
    """Pad the input to a square with mid-gray before SHARP."""
    return _predict_padded(model, s, cfg, "gray")


# ---------------------------------------------------------------------------------------------
# E02: external metric depth (cached by tools/depth_zoo.py in the depthzoo env). No GT used;
# GT only appears in the logged depth statistics.
# ---------------------------------------------------------------------------------------------
DEPTH_CACHE = core.ROOT / "data" / "depth_cache"


def ext_depth_internal(s, model_name: str) -> torch.Tensor:
    """External depth for the left image, resized to SHARP's internal grid (1x1xNxN, NaN invalid)."""
    z = torch.from_numpy(np.load(DEPTH_CACHE / model_name / f"{s.name}.npy"))[None, None].cuda().float()
    z = torch.where(torch.isfinite(z) & (z > 0), z, torch.nan)
    return F.interpolate(z, size=(core.INTERNAL, core.INTERNAL), mode="nearest")


def _gt_stats(s, d) -> dict:
    """depth_stats against GT when the sample has GT (benchmarks), {} for plain photos (demo)."""
    return depth_stats(d, gt_depth_internal(s)) if hasattr(s, "depth") else {}


def _ext_stats(s, d_sharp, ext):
    m = torch.isfinite(ext) & (d_sharp > 0)
    scale = float(torch.median(ext[m] / d_sharp[m]))
    st = {"ext_over_sharp": round(scale, 4)}
    if hasattr(s, "depth"):
        e = depth_stats(ext, gt_depth_internal(s))
        st = {"ext_depth_scale": e["depth_scale"], "ext_absrel": e["depth_absrel"],
              "ext_absrel_scaled": e["depth_absrel_scaled"], **st}
    return scale, st


def make_ext_methods(model_name: str):
    @register(f"ext_{model_name}_scale")
    def ext_scale(model, s, cfg):
        """SHARP rescaled globally so its median depth matches the external metric depth."""
        g, d = predict_with_depth(model, s, cfg)
        scale, st = _ext_stats(s, d, ext_depth_internal(s, model_name))
        cfg.extra[s.name] = st
        return core.scale_gaussians(g, scale)

    @register(f"ext_{model_name}_align")
    def ext_align(model, s, cfg):
        """External metric depth fed into SHARP's learned DepthAlignment (local scale map)."""
        _, d0 = predict_with_depth(model, s, cfg)
        ext = ext_depth_internal(s, model_name)
        scale, st = _ext_stats(s, d0, ext)
        target = torch.where(torch.isfinite(ext), ext, d0 * scale)
        g, d = predict_with_depth(model, s, cfg, depth=target)
        cfg.extra[s.name] = {**st, **_gt_stats(s, d)}
        return g


for _name in ("moge2", "da3metric", "depthpro"):
    make_ext_methods(_name)


# ---------------------------------------------------------------------------------------------
# E04: cost-effective generative fill with LaMa (tools/inpaint.py).
# ---------------------------------------------------------------------------------------------
def _outpaint(model, s, cfg, frac: float, mode: str, depth_fn=None):
    """Extend the input by `frac` of its size on every side (LaMa or reflect), then run SHARP with
    the same camera (principal point shifted). The renderer only ever looks at the real camera."""
    import inpaint

    h, w = s.left.shape[:2]
    my, mx = round(frac * h), round(frac * w)
    img, _ = inpaint.pad_with_mask(s.left, (my, my, mx, mx), mode)
    return core.predict(model, img, s.f_px, s.cx0 + mx, s.cy0 + my, cfg.amp)


@register("outpaint_reflect8")
def outpaint_reflect8(model, s, cfg):
    """Control for outpaint_lama8: same 8% margins, filled by mirror padding."""
    return _outpaint(model, s, cfg, 0.08, "reflect")


@register("outpaint_lama8")
def outpaint_lama8(model, s, cfg):
    """LaMa outpainting of an 8% margin on every side before SHARP."""
    return _outpaint(model, s, cfg, 0.08, "lama")


def layer2_fill(model, s, g, tau: float = 0.05, k: int = 33, raise_opacity: bool = False):
    """Recolour SHARP's 2nd ("behind") Gaussian layer near depth edges with a LaMa background fill.

    On SHARP's 768x768 grid: a layer-1 pixel is "foreground near an edge" if its depth is more than
    tau below the farthest depth within a k x k window. LaMa inpaints those pixels in the photo
    (a guess of the hidden background), and the layer-2 Gaussians there (only where layer 2 really
    sits behind layer 1) take the inpainted colour.
    """
    import inpaint
    from sharp.utils import color_space as cs

    n_all = g.mean_vectors.shape[1]
    hw = n_all // 2
    n = int(round(hw ** 0.5))
    z = g.mean_vectors[0, :, 2]
    z0, z1 = z[:hw].view(n, n), z[hw:].view(n, n)
    zmax = F.max_pool2d(z0[None, None], k, 1, k // 2)[0, 0]
    fg = z0 < (1 - tau) * zmax
    sel = fg & (z1 > z0 * (1 + tau))
    h, w = s.left.shape[:2]
    mask = F.interpolate(fg[None, None].float(), size=(h, w), mode="nearest")[0, 0].bool().cpu().numpy()
    bg = inpaint.lama_inpaint(s.left, mask)
    bgt = torch.from_numpy(bg).cuda().permute(2, 0, 1)[None].float() / 255.0
    lin = cs.sRGB2linearRGB(F.interpolate(bgt, size=(n, n), mode="area")[0].permute(1, 2, 0))  # n x n x 3
    colors = g.colors.clone()
    c1 = colors[0, hw:].view(n, n, 3)
    c1[sel] = lin[sel]
    opac = g.opacities.clone()
    stats = {"l2_sel_%": round(100 * float(sel.float().mean()), 2),
             "l2_opacity_sel": round(float(g.opacities[0, hw:].view(n, n)[sel].mean()) if sel.any() else 0.0, 3)}
    if raise_opacity:
        o1 = opac[0, hw:].view(n, n)
        o1[sel] = torch.maximum(o1[sel], torch.full_like(o1[sel], 0.95))
    from sharp.utils.gaussians import Gaussians3D
    return Gaussians3D(mean_vectors=g.mean_vectors, singular_values=g.singular_values,
                       quaternions=g.quaternions, colors=colors, opacities=opac), stats


@register("l2fill_lama")
def l2fill_lama(model, s, cfg):
    """Baseline SHARP + LaMa recolouring of the behind layer near depth edges."""
    g, d = predict_with_depth(model, s, cfg)
    g, st = layer2_fill(model, s, g)
    cfg.extra[s.name] = st
    return g


@register("l2fill_lama_op")
def l2fill_lama_op(model, s, cfg):
    """As l2fill_lama, and make the recoloured behind-layer Gaussians opaque."""
    g, d = predict_with_depth(model, s, cfg)
    g, st = layer2_fill(model, s, g, raise_opacity=True)
    cfg.extra[s.name] = st
    return g


# ---------------------------------------------------------------------------------------------
# E05: tiled high-resolution inference. SHARP always sees 1536x1536 and outputs 2x768x768
# Gaussians, so a 3000-px photo gets ~1 Gaussian per 4 px. Run SHARP on overlapping crops
# (same camera, shifted principal point), keep each crop's Gaussians from its core region, and
# keep crops depth-consistent by aligning each to the full-image depth via DepthAlignment.
# ---------------------------------------------------------------------------------------------
def _grid_source_xy(n_total: int, x0: int, y0: int, tw: int, th: int):
    """Image (x, y) of the pixel each Gaussian was predicted from (2 layers of n x n, row-major)."""
    hw = n_total // 2
    n = int(round(hw ** 0.5))
    idx = torch.arange(n_total, device="cuda") % hw
    row, col = idx // n, idx % n
    return x0 + (col.float() + 0.5) / n * tw, y0 + (row.float() + 0.5) / n * th


def _ramp(v, starts, size, i):
    """Cross-fade weight of tile i along one axis: 1 in its core, linear 0..1 across overlaps."""
    w = torch.ones_like(v)
    if i > 0:  # overlap with the previous tile: [starts[i], starts[i-1] + size]
        a, b = starts[i], starts[i - 1] + size
        w = torch.minimum(w, ((v - a) / max(b - a, 1)).clamp(0, 1))
    if i < len(starts) - 1:  # overlap with the next tile: [starts[i+1], starts[i] + size]
        a, b = starts[i + 1], starts[i] + size
        w = torch.minimum(w, ((b - v) / max(b - a, 1)).clamp(0, 1))
    return w


def tiled_predict(model, s, cfg, tiles=(2, 2), overlap=0.15, full_depth=None, blend=False):
    """Predict with an nx x ny grid of overlapping crops. full_depth: HxW metric depth used as the
    alignment target for every crop (default: SHARP's own full-image depth). blend=True keeps the
    Gaussians of both tiles in each overlap and cross-fades their opacities (no hard seam)."""
    from sharp.utils.gaussians import Gaussians3D

    h, w = s.left.shape[:2]
    if full_depth is None:
        _, d = predict_with_depth(model, s, cfg)
        full_depth = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=True)[0, 0]
    nx, ny = tiles
    tw, th = int(np.ceil(w / (nx - (nx - 1) * overlap))), int(np.ceil(h / (ny - (ny - 1) * overlap)))
    xs = np.linspace(0, w - tw, nx).round().astype(int) if nx > 1 else [0]
    ys = np.linspace(0, h - th, ny).round().astype(int) if ny > 1 else [0]
    # core regions: split overlaps at their middle
    def bounds(starts, size, total):
        b = [0]
        for a, c in zip(starts[:-1], starts[1:]):
            b.append((c + a + size) / 2)
        return b + [total]
    bx, by = bounds(list(xs), tw, w), bounds(list(ys), th, h)
    parts = []
    for j, y0 in enumerate(ys):
        for i, x0 in enumerate(xs):
            crop = s.left[y0:y0 + th, x0:x0 + tw]
            dep = full_depth[y0:y0 + th, x0:x0 + tw]
            g = core.predict(model, crop, s.f_px, s.cx0 - x0, s.cy0 - y0, cfg.amp, depth=dep)
            gx, gy = _grid_source_xy(g.mean_vectors.shape[1], x0, y0, crop.shape[1], crop.shape[0])
            if blend:
                wgt = _ramp(gx, list(xs), crop.shape[1], i) * _ramp(gy, list(ys), crop.shape[0], j)
                keep = wgt > 0.02
                g = g._replace(opacities=g.opacities * wgt[None])
            else:
                keep = (gx >= bx[i]) & (gx < bx[i + 1]) & (gy >= by[j]) & (gy < by[j + 1])
            parts.append(Gaussians3D(*[v[:, keep] for v in g]))
    return Gaussians3D(*[torch.cat([getattr(p, f) for p in parts], 1) for f in Gaussians3D._fields])


@register("tiled2x2")
def tiled2x2(model, s, cfg):
    """2x2 overlapping crops aligned to SHARP's own full-image depth (4x the Gaussians)."""
    return tiled_predict(model, s, cfg, (2, 2))


# ---------------------------------------------------------------------------------------------
# E02c: how much metric information is needed? Simulated sensors built from GT depth
# (ORACLE-derived, but realistic amounts of information):
#   lidar_align : phone-LiDAR-like 256x192 depth (box-downsampled GT + 2% noise) -> DepthAlignment
#   sparse100_scale : 100 random GT depth points -> one global scale (e.g. SfM points / ToF spots)
# ---------------------------------------------------------------------------------------------
def _lidar_like(s, res=(192, 256), noise=0.02, seed=0):
    gt = torch.from_numpy(s.depth())[None, None].cuda()
    valid = torch.isfinite(gt).float()
    z = torch.nan_to_num(gt, nan=0.0)
    num = F.adaptive_avg_pool2d(z * valid, res)
    den = F.adaptive_avg_pool2d(valid, res)
    low = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.nan)
    g = torch.Generator(device="cuda").manual_seed(seed)
    low = low * (1 + noise * torch.randn(low.shape, device="cuda", generator=g))
    return F.interpolate(torch.nan_to_num(low, nan=0.0), size=(core.INTERNAL, core.INTERNAL), mode="bilinear",
                         align_corners=False), F.interpolate((torch.isfinite(low)).float(), size=(core.INTERNAL, core.INTERNAL),
                                                             mode="bilinear", align_corners=False)


@register("lidar_align")
def lidar_align(model, s, cfg):
    """Simulated phone LiDAR (256x192, 2% noise) fed to SHARP's DepthAlignment."""
    _, d0 = predict_with_depth(model, s, cfg)
    low, w = _lidar_like(s)
    ok = w > 0.99
    scale = float(torch.median(low[ok] / d0[ok]))
    target = torch.where(ok, low / w.clamp(min=1e-6), d0 * scale)
    g, d = predict_with_depth(model, s, cfg, depth=target)
    cfg.extra[s.name] = {"lidar_scale": round(scale, 4), **depth_stats(d, gt_depth_internal(s))}
    return g


@register("sparse100_scale")
def sparse100_scale(model, s, cfg):
    """100 random GT depth points -> global median scale of SHARP's scene."""
    g, d = predict_with_depth(model, s, cfg)
    gt = gt_depth_internal(s)
    m = torch.isfinite(gt) & (d > 0)
    idx = torch.nonzero(m.flatten())[:, 0]
    pick = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:100].to(idx.device)]
    scale = float(torch.median(gt.flatten()[pick] / d.flatten()[pick]))
    cfg.extra[s.name] = {"sparse_scale": round(scale, 4)}
    return core.scale_gaussians(g, scale)


@register("ext_ens_scale")
def ext_ens_scale(model, s, cfg):
    """Global scale from the geometric mean of Depth Pro and DA3-Metric (the two best scale
    estimators in E02), applied to SHARP's scene."""
    g, d = predict_with_depth(model, s, cfg)
    logs = []
    st = {}
    for name in ("depthpro", "da3metric"):
        sc, _ = _ext_stats(s, d, ext_depth_internal(s, name))
        logs.append(np.log(sc))
        st[f"{name}_over_sharp"] = round(sc, 4)
    scale = float(np.exp(np.mean(logs)))
    cfg.extra[s.name] = {**st, "ens_scale": round(scale, 4)}
    return core.scale_gaussians(g, scale)


@register("lidar_ratio_align")
def lidar_ratio_align(model, s, cfg):
    """Simulated LiDAR, edge-preserving: upsample only the low-res ratio LiDAR / SHARP-depth and
    multiply SHARP's own full-res depth by it, so depth edges stay SHARP's (fixes the jagged edges
    that plain bilinear-upsampled LiDAR causes in lidar_align)."""
    _, d0 = predict_with_depth(model, s, cfg)
    res = (192, 256)
    gt = torch.from_numpy(s.depth())[None, None].cuda()
    valid = torch.isfinite(gt).float()
    num = F.adaptive_avg_pool2d(torch.nan_to_num(gt, nan=0.0) * valid, res)
    den = F.adaptive_avg_pool2d(valid, res)
    low = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.nan)
    gen = torch.Generator(device="cuda").manual_seed(0)
    low = low * (1 + 0.02 * torch.randn(low.shape, device="cuda", generator=gen))
    d_low = F.adaptive_avg_pool2d(d0, res)
    ratio = low / d_low
    ok = torch.isfinite(ratio)
    med = float(torch.median(ratio[ok]))
    ratio = torch.where(ok, ratio, torch.full_like(ratio, med))
    ratio = F.avg_pool2d(F.pad(ratio, (1, 1, 1, 1), mode="replicate"), 3, 1)  # light smoothing
    target = d0 * F.interpolate(ratio, size=d0.shape[-2:], mode="bilinear", align_corners=False)
    g, d = predict_with_depth(model, s, cfg, depth=target)
    cfg.extra[s.name] = {"lidar_scale": round(med, 4), **depth_stats(d, gt_depth_internal(s))}
    return g


def _ratio_target(d0, ext, res=(48, 64)):
    """SHARP depth times a smooth low-res correction ratio ext/SHARP (edges stay SHARP's)."""
    e = torch.nan_to_num(ext, nan=0.0)
    v = torch.isfinite(ext).float()
    num = F.adaptive_avg_pool2d(e, res)
    den = F.adaptive_avg_pool2d(v, res)
    low = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.nan)
    ratio = low / F.adaptive_avg_pool2d(d0, res)
    ok = torch.isfinite(ratio)
    med = float(torch.median(ratio[ok]))
    ratio = torch.where(ok, ratio, torch.full_like(ratio, med))
    ratio = F.avg_pool2d(F.pad(ratio, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return d0 * F.interpolate(ratio, size=d0.shape[-2:], mode="bilinear", align_corners=False), med


def make_ext_ratio(model_name: str):
    @register(f"ext_{model_name}_ratio")
    def ext_ratio(model, s, cfg):
        """External depth as a smooth 64x48 local scale correction of SHARP's depth, then DepthAlignment."""
        _, d0 = predict_with_depth(model, s, cfg)
        target, med = _ratio_target(d0, ext_depth_internal(s, model_name))
        g, d = predict_with_depth(model, s, cfg, depth=target)
        cfg.extra[s.name] = {"ext_over_sharp": round(med, 4), **_gt_stats(s, d)}
        return g


for _name in ("depthpro", "da3metric"):
    make_ext_ratio(_name)


# ---------------------------------------------------------------------------------------------
# Wave 4: sparse metric points (e.g. AR/SfM tracks, ToF spots) beyond a single global scale.
#   sparse100_ratio_align : 100 GT points -> smooth local scale map (Gaussian-kernel regression
#                           of log GT/SHARP, shrunk to the global median) -> DepthAlignment
#   sparse100_dp_align    : Depth Pro's shape, its global scale fixed by the 100 points -> align
#   sparse100_dpratio     : Depth Pro as a smooth ratio map (ext_depthpro_ratio), scale fixed by
#                           the 100 points
# ---------------------------------------------------------------------------------------------
def _sparse_points(s, d, n=100, seed=0):
    """n random valid GT pixels on the internal grid: (flat indices, GT depth there)."""
    gt = gt_depth_internal(s)
    m = torch.isfinite(gt) & (d > 0)
    idx = torch.nonzero(m.flatten())[:, 0]
    pick = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))[:n].to(idx.device)]
    return pick, gt.flatten()[pick]


def _kernel_logratio(pick, logr, n_grid, res=96, sigma=0.1, lam=1.0):
    """Nadaraya-Watson regression of log ratios on a res x res grid (unit square coordinates),
    shrunk towards the median with pseudo-weight lam; bilinearly upsampled to n_grid."""
    py = (pick // n_grid).float() / n_grid
    px = (pick % n_grid).float() / n_grid
    g = (torch.arange(res, device=logr.device).float() + 0.5) / res
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    d2 = (gy.reshape(-1, 1) - py[None]) ** 2 + (gx.reshape(-1, 1) - px[None]) ** 2
    w = torch.exp(-d2 / (2 * sigma ** 2))
    med = logr.median()
    low = ((w * logr[None]).sum(1) + lam * med) / (w.sum(1) + lam)
    low = low.view(1, 1, res, res)
    return F.interpolate(low, size=(n_grid, n_grid), mode="bilinear", align_corners=False), float(med)


@register("sparse100_ratio_align")
def sparse100_ratio_align(model, s, cfg):
    """100 GT depth points -> smooth local scale map of SHARP's depth -> DepthAlignment."""
    _, d0 = predict_with_depth(model, s, cfg)
    pick, gtv = _sparse_points(s, d0)
    logr = torch.log(gtv / d0.flatten()[pick])
    lr, med = _kernel_logratio(pick, logr, d0.shape[-1])
    g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
    return g


@register("sparse100_dp_align")
def sparse100_dp_align(model, s, cfg):
    """Depth Pro depth, globally rescaled by 100 GT points, fed to DepthAlignment."""
    _, d0 = predict_with_depth(model, s, cfg)
    ext = ext_depth_internal(s, "depthpro")
    ext = torch.where(torch.isfinite(ext), ext, d0 * float(torch.nanmedian(ext / d0)))
    pick, gtv = _sparse_points(s, d0)
    sc = float(torch.median(gtv / ext.flatten()[pick]))
    g, d = predict_with_depth(model, s, cfg, depth=ext * sc)
    cfg.extra[s.name] = {"dp_sparse_scale": round(sc, 4), **_gt_stats(s, d)}
    return g


@register("sparse100_dpratio")
def sparse100_dpratio(model, s, cfg):
    """Depth Pro as a smooth 64x48 ratio correction of SHARP's depth, global scale from 100 GT points."""
    _, d0 = predict_with_depth(model, s, cfg)
    target, _ = _ratio_target(d0, ext_depth_internal(s, "depthpro"))
    pick, gtv = _sparse_points(s, d0)
    sc = float(torch.median(gtv / target.flatten()[pick]))
    g, d = predict_with_depth(model, s, cfg, depth=target * sc)
    cfg.extra[s.name] = {"dpr_sparse_scale": round(sc, 4), **_gt_stats(s, d)}
    return g


# ---------------------------------------------------------------------------------------------
# Wave 5 (E04b): outpainting WITHOUT losing resolution. outpaint_* shrink the real photo inside
# SHARP's fixed 1536 input (worse visible region). Here the original prediction is kept whole, and
# only the Gaussians whose source pixel lies in the outpainted margin are taken from a second
# prediction on the padded photo. That second prediction is depth-aligned to the first: its
# DepthAlignment target is the original depth in the interior and its own (rescaled) depth in
# the margin, so the margin geometry continues the interior at the seam.
# ---------------------------------------------------------------------------------------------
def _outpaint_merge(model, s, cfg, frac: float, mode: str):
    import inpaint
    from sharp.utils.gaussians import Gaussians3D

    h, w = s.left.shape[:2]
    my, mx = round(frac * h), round(frac * w)
    g0, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    img, _ = inpaint.pad_with_mask(s.left, (my, my, mx, mx), mode)
    H, W = img.shape[:2]
    store = core.capture_monodepth(model)
    core.predict(model, img, s.f_px, s.cx0 + mx, s.cy0 + my, cfg.amp)
    d1 = store["depth"].clone()
    n = d1.shape[-1]
    y0, y1 = round(my / H * n), round((my + h) / H * n)
    x0, x1 = round(mx / W * n), round((mx + w) / W * n)
    inner = F.interpolate(d0, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)
    r = float(torch.median(inner / d1[..., y0:y1, x0:x1]))
    target = d1 * r
    target[..., y0:y1, x0:x1] = inner
    g1 = core.predict(model, img, s.f_px, s.cx0 + mx, s.cy0 + my, cfg.amp, depth=target)
    gx, gy = _grid_source_xy(g1.mean_vectors.shape[1], 0, 0, W, H)
    margin = (gx < mx) | (gx >= mx + w) | (gy < my) | (gy >= my + h)
    cfg.extra[s.name] = {"margin_scale": round(r, 4), "margin_gauss_%": round(100 * float(margin.float().mean()), 2)}
    return Gaussians3D(*[torch.cat([a, b[:, margin]], 1) for a, b in zip(g0, g1)])


@register("opmerge_lama8")
def opmerge_lama8(model, s, cfg):
    """Original SHARP + Gaussians of a depth-aligned LaMa-outpainted (8%) prediction, margin only."""
    return _outpaint_merge(model, s, cfg, 0.08, "lama")


@register("opmerge_reflect8")
def opmerge_reflect8(model, s, cfg):
    """Control for opmerge_lama8 with mirror padding."""
    return _outpaint_merge(model, s, cfg, 0.08, "reflect")


# ---------------------------------------------------------------------------------------------
# Wave 6 (E04c): synthesize a background layer instead of recolouring SHARP's 2nd layer.
# l2fill_lama showed SHARP's behind-layer is nearly transparent near depth edges (opacity ~0.05,
# 0.2% of pixels qualify), so recolouring it changes nothing. Here new, opaque, isotropic Gaussians
# are added behind every foreground-edge pixel (layered-depth-image inpainting, cf. 3D Photo
# Inpainting, Shih et al. 2020): position = the pixel's ray at the local background depth (max
# depth in a k x k window), colour = LaMa fill of the foreground band. They are hidden from the
# input view and only show up where a new view disoccludes the background.
# ---------------------------------------------------------------------------------------------
def bg_layer(s, g, tau: float = 0.05, k: int = 33, fill: str = "lama", size: float = 0.7,
             edge_jump: float | None = None):
    """edge_jump=None: every pixel more than tau in front of the k x k max depth (v1; also flags
    slanted surfaces). edge_jump=j (v2): only such pixels within k//2 of a real depth discontinuity,
    i.e. a 4-neighbour more than j farther away."""
    import inpaint
    from sharp.utils import color_space as cs
    from sharp.utils.gaussians import Gaussians3D

    hw = g.mean_vectors.shape[1] // 2
    n = int(round(hw ** 0.5))
    mu0 = g.mean_vectors[0, :hw]
    z0 = mu0[:, 2].view(n, n)
    zbg = F.max_pool2d(z0[None, None], k, 1, k // 2)[0, 0]
    fg = z0 < (1 - tau) * zbg
    if edge_jump is not None:
        zp = F.pad(z0[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        nb = torch.stack([zp[1:-1, 2:], zp[1:-1, :-2], zp[2:, 1:-1], zp[:-2, 1:-1]]).amax(0)
        edge = nb > z0 * (1 + edge_jump)
        near = F.max_pool2d(edge[None, None].float(), k, 1, k // 2)[0, 0] > 0
        fg = fg & near
    h, w = s.left.shape[:2]
    if fill == "lama":
        mask = F.interpolate(fg[None, None].float(), size=(h, w), mode="nearest")[0, 0].bool().cpu().numpy()
        bg = inpaint.lama_inpaint(s.left, mask)
    else:  # "copy": the photo itself (control: same geometry, no generative colour)
        bg = s.left
    bgt = torch.from_numpy(np.ascontiguousarray(bg)).cuda().permute(2, 0, 1)[None].float() / 255.0
    lin = cs.sRGB2linearRGB(F.interpolate(bgt, size=(n, n), mode="area")[0].permute(1, 2, 0))
    sel = fg.flatten()
    ratio = (zbg / z0).flatten()[sel][:, None]
    mu = mu0[sel] * ratio
    sigma = size * zbg.flatten()[sel] * max(w, h) / n / s.f_px  # ~ one grid cell at the bg depth
    new = Gaussians3D(mean_vectors=mu[None], singular_values=sigma[:, None].repeat(1, 3)[None],
                      quaternions=g.quaternions[:, :hw][:, sel], colors=lin.reshape(-1, 3)[sel][None],
                      opacities=torch.full_like(g.opacities[:, :hw][:, sel], 0.95))
    out = Gaussians3D(*[torch.cat([a, b], 1) for a, b in zip(g, new)])
    return out, {"bg_new_%": round(100 * float(sel.float().mean()), 2)}


@register("bglayer_lama")
def bglayer_lama(model, s, cfg):
    """SHARP + an opaque LaMa-coloured background layer behind foreground edges."""
    g, _ = predict_with_depth(model, s, cfg)
    g, st = bg_layer(s, g)
    cfg.extra[s.name] = st
    return g


@register("bglayer_copy")
def bglayer_copy(model, s, cfg):
    """Control for bglayer_lama: same new background Gaussians, coloured with the photo itself."""
    g, _ = predict_with_depth(model, s, cfg)
    g, st = bg_layer(s, g, fill="copy")
    cfg.extra[s.name] = st
    return g


# ---------------------------------------------------------------------------------------------
# Wave 7 (E05b): tiling is the first pure-SHARP gain (tiled2x2: DISTS -8.5%, LPIPS -2.5%).
# Finer grid, and tiling combined with the best practical depth fixes.
# ---------------------------------------------------------------------------------------------
@register("tiled3x3")
def tiled3x3(model, s, cfg):
    """3x3 overlapping crops aligned to SHARP's own full-image depth (9x the Gaussians)."""
    return tiled_predict(model, s, cfg, (3, 3))


def _full_res(d, s):
    h, w = s.left.shape[:2]
    return F.interpolate(d, size=(h, w), mode="bilinear", align_corners=True)[0, 0]


@register("tiled2x2_dpalign")
def tiled2x2_dpalign(model, s, cfg):
    """Tiles aligned to the Depth-Pro-aligned full-image depth (ext_depthpro_align + tiled2x2)."""
    _, d0 = predict_with_depth(model, s, cfg)
    ext = ext_depth_internal(s, "depthpro")
    scale, st = _ext_stats(s, d0, ext)
    _, d = predict_with_depth(model, s, cfg, depth=torch.where(torch.isfinite(ext), ext, d0 * scale))
    d = d.clone()
    cfg.extra[s.name] = {**st, **_gt_stats(s, d)}
    return tiled_predict(model, s, cfg, (2, 2), full_depth=_full_res(d, s))


@register("tiled2x2_sparse100")
def tiled2x2_sparse100(model, s, cfg):
    """tiled2x2 with the global scale fixed by 100 GT depth points (sensor-assisted)."""
    _, d = predict_with_depth(model, s, cfg)
    d = d.clone()
    pick, gtv = _sparse_points(s, d)
    sc = float(torch.median(gtv / d.flatten()[pick]))
    cfg.extra[s.name] = {"sparse_scale": round(sc, 4)}
    return core.scale_gaussians(tiled_predict(model, s, cfg, (2, 2), full_depth=_full_res(d, s)), sc)


@register("bglayer2_lama")
def bglayer2_lama(model, s, cfg):
    """bglayer_lama restricted to real depth discontinuities (4-neighbour jump > 5%)."""
    g, _ = predict_with_depth(model, s, cfg)
    g, st = bg_layer(s, g, edge_jump=0.05)
    cfg.extra[s.name] = st
    return g


@register("bglayer2_copy")
def bglayer2_copy(model, s, cfg):
    """Control for bglayer2_lama coloured with the photo itself."""
    g, _ = predict_with_depth(model, s, cfg)
    g, st = bg_layer(s, g, fill="copy", edge_jump=0.05)
    cfg.extra[s.name] = st
    return g


# ---------------------------------------------------------------------------------------------
# Wave 11: tiling stacks with depth fixes (tiled2x2_dpalign 0.3235, tiled2x2_sparse100 DISTS 0.0771),
# so combine it with the two best sensor-assisted depth fixes.
# ---------------------------------------------------------------------------------------------
def _lidar_ratio_target(s, d0, res=(192, 256), noise=0.02):
    gt = torch.from_numpy(s.depth())[None, None].cuda()
    valid = torch.isfinite(gt).float()
    num = F.adaptive_avg_pool2d(torch.nan_to_num(gt, nan=0.0) * valid, res)
    den = F.adaptive_avg_pool2d(valid, res)
    low = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.nan)
    gen = torch.Generator(device="cuda").manual_seed(0)
    low = low * (1 + noise * torch.randn(low.shape, device="cuda", generator=gen))
    ratio = low / F.adaptive_avg_pool2d(d0, res)
    ok = torch.isfinite(ratio)
    med = float(torch.median(ratio[ok]))
    ratio = torch.where(ok, ratio, torch.full_like(ratio, med))
    ratio = F.avg_pool2d(F.pad(ratio, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return d0 * F.interpolate(ratio, size=d0.shape[-2:], mode="bilinear", align_corners=False), med


@register("tiled2x2_sparse100_ratio")
def tiled2x2_sparse100_ratio(model, s, cfg):
    """sparse100_ratio_align's aligned depth as the target for 2x2 tiles."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    pick, gtv = _sparse_points(s, d0)
    lr, med = _kernel_logratio(pick, torch.log(gtv / d0.flatten()[pick]), d0.shape[-1])
    _, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    d = d.clone()
    cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
    return tiled_predict(model, s, cfg, (2, 2), full_depth=_full_res(d, s))


@register("tiled2x2_lidar_ratio")
def tiled2x2_lidar_ratio(model, s, cfg):
    """lidar_ratio_align's aligned depth as the target for 2x2 tiles."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    target, med = _lidar_ratio_target(s, d0)
    _, d = predict_with_depth(model, s, cfg, depth=target)
    d = d.clone()
    cfg.extra[s.name] = {"lidar_scale": round(med, 4), **_gt_stats(s, d)}
    return tiled_predict(model, s, cfg, (2, 2), full_depth=_full_res(d, s))


# ---------------------------------------------------------------------------------------------
# Wave 13: sensor sensitivity curves (how much / how good metric information is needed) and a
# stricter background layer.
# ---------------------------------------------------------------------------------------------
def make_sparse_ratio(n: int):
    @register(f"sparse{n}_ratio_align")
    def sparse_ratio(model, s, cfg):
        """n GT depth points -> smooth local scale map of SHARP's depth -> DepthAlignment."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        pick, gtv = _sparse_points(s, d0, n=n)
        lr, med = _kernel_logratio(pick, torch.log(gtv / d0.flatten()[pick]), d0.shape[-1])
        g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
        cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
        return g


for _n in (10, 30, 300, 1000):
    make_sparse_ratio(_n)


def make_lidar_ratio(tag: str, res, noise):
    @register(f"lidar_ratio_{tag}")
    def lidar_ratio(model, s, cfg):
        """lidar_ratio_align with a different simulated sensor resolution / noise level."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        target, med = _lidar_ratio_target(s, d0, res=res, noise=noise)
        g, d = predict_with_depth(model, s, cfg, depth=target)
        cfg.extra[s.name] = {"lidar_scale": round(med, 4), **_gt_stats(s, d)}
        return g


make_lidar_ratio("n05", (192, 256), 0.05)
make_lidar_ratio("n10", (192, 256), 0.10)
make_lidar_ratio("lowres", (48, 64), 0.02)


@register("bglayer3_lama")
def bglayer3_lama(model, s, cfg):
    """Background layer only right behind strong depth discontinuities (jump > 15%, band 8 px)."""
    g, _ = predict_with_depth(model, s, cfg)
    g, st = bg_layer(s, g, tau=0.10, k=17, edge_jump=0.15)
    cfg.extra[s.name] = st
    return g



# ---------------------------------------------------------------------------------------------
# Wave 14: tiling with cross-faded overlaps (wave 11: hard tile cores cost LPIPS/PSNR once the
# depth is accurate).
# ---------------------------------------------------------------------------------------------
@register("tiled2x2_blend")
def tiled2x2_blend(model, s, cfg):
    """tiled2x2 with opacity cross-fade in the tile overlaps."""
    return tiled_predict(model, s, cfg, (2, 2), blend=True)


@register("tiled2x2_sparse100_ratio_blend")
def tiled2x2_sparse100_ratio_blend(model, s, cfg):
    """tiled2x2_sparse100_ratio with opacity cross-fade in the tile overlaps."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    pick, gtv = _sparse_points(s, d0)
    lr, med = _kernel_logratio(pick, torch.log(gtv / d0.flatten()[pick]), d0.shape[-1])
    _, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    d = d.clone()
    cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
    return tiled_predict(model, s, cfg, (2, 2), full_depth=_full_res(d, s), blend=True)


# ---------------------------------------------------------------------------------------------
# Wave 15: noise-robust LiDAR ratio. lidar_ratio_n05 (5% per-pixel noise) lost a lot of DISTS
# because the 3x3-smoothed ratio map carries the noise into the depth. Average the noisy
# 256x192 sensor down to 64x48 before forming the ratio (16 samples per cell -> noise / 4).
# ---------------------------------------------------------------------------------------------
def make_lidar_ratio_pooled(tag: str, noise: float):
    @register(f"lidar_ratio_{tag}_pool")
    def lidar_ratio_pool(model, s, cfg):
        """Noisy 256x192 simulated LiDAR, averaged to 64x48 before the ratio map."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        gt = torch.from_numpy(s.depth())[None, None].cuda()
        valid = torch.isfinite(gt).float()
        res = (192, 256)
        num = F.adaptive_avg_pool2d(torch.nan_to_num(gt, nan=0.0) * valid, res)
        den = F.adaptive_avg_pool2d(valid, res)
        low = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.nan)
        gen = torch.Generator(device="cuda").manual_seed(0)
        low = low * (1 + noise * torch.randn(low.shape, device="cuda", generator=gen))
        ok = torch.isfinite(low).float()
        low4 = F.avg_pool2d(torch.nan_to_num(low, nan=0.0), 4) / F.avg_pool2d(ok, 4).clamp(min=1e-6)
        low4 = torch.where(F.avg_pool2d(ok, 4) > 0.5, low4, torch.nan)
        ratio = low4 / F.adaptive_avg_pool2d(d0, low4.shape[-2:])
        okr = torch.isfinite(ratio)
        med = float(torch.median(ratio[okr]))
        ratio = torch.where(okr, ratio, torch.full_like(ratio, med))
        ratio = F.avg_pool2d(F.pad(ratio, (1, 1, 1, 1), mode="replicate"), 3, 1)
        target = d0 * F.interpolate(ratio, size=d0.shape[-2:], mode="bilinear", align_corners=False)
        g, d = predict_with_depth(model, s, cfg, depth=target)
        cfg.extra[s.name] = {"lidar_scale": round(med, 4), **_gt_stats(s, d)}
        return g


make_lidar_ratio_pooled("n05", 0.05)
make_lidar_ratio_pooled("n10", 0.10)


# ---------------------------------------------------------------------------------------------
# E09 (wave 17): edge-aware ratio map. The 64x48 ratio map is bilinearly upsampled, so near depth
# edges the correction of one surface bleeds onto the other (reviewer photo: Depth Pro puts the sky at
# ~7 m, the low-res ratio pulls sky Gaussians in front of the castle roof). Here the per-pixel
# log(ext/SHARP) on a 192x192 grid is smoothed by a joint bilateral filter guided by SHARP's own
# log depth, so each surface only averages with neighbours at a similar depth.
# ---------------------------------------------------------------------------------------------
def _guided_logratio(d0, ext, res=192, rad=8, dil=2, sigma_s=8.0, sigma_d=0.1, lam=1.0):
    """Edge-aware log(ext / SHARP) at d0's resolution (1x1xNxN) and the global median ratio."""
    v = torch.isfinite(ext) & (ext > 0)
    e = torch.where(v, ext, torch.zeros_like(ext))
    num = F.adaptive_avg_pool2d(e, res)
    den = F.adaptive_avg_pool2d(v.float(), res)
    le = torch.log(num / den.clamp(min=1e-6))
    ld = F.adaptive_avg_pool2d(torch.log(d0.clamp(min=1e-6)), res)
    lr = le - ld
    ok = (den > 0.5) & torch.isfinite(lr)
    med = float(torch.median(lr[ok])) if ok.any() else 0.0
    k, pad = 2 * rad + 1, rad * dil

    def U(x):
        return F.unfold(x, k, dilation=dil, padding=pad)  # (1, k*k, res*res), kx fastest

    off = torch.arange(-rad, rad + 1, device=d0.device, dtype=torch.float32) * dil
    ws = torch.exp(-(off[:, None] ** 2 + off[None, :] ** 2) / (2 * sigma_s ** 2)).reshape(1, -1, 1)
    wd = torch.exp(-(U(ld) - ld.reshape(1, 1, -1)) ** 2 / (2 * sigma_d ** 2))
    W = ws * wd * U(ok.float())
    num_r = (W * U(torch.where(ok, lr, torch.zeros_like(lr)))).sum(1) + lam * med
    out = (num_r / (W.sum(1) + lam)).reshape(1, 1, res, res)
    return F.interpolate(out, size=d0.shape[-2:], mode="bilinear", align_corners=False), float(np.exp(med))


@register("ext_depthpro_gratio")
def ext_depthpro_gratio(model, s, cfg):
    """Depth Pro as an edge-aware (SHARP-depth-guided) local scale correction, then DepthAlignment."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    lr, med = _guided_logratio(d0, ext_depth_internal(s, "depthpro"))
    g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    cfg.extra[s.name] = {"ext_over_sharp": round(med, 4), **_gt_stats(s, d)}
    return g


def _lidar_lowres(s, noise, res=(192, 256), seed=0):
    """Simulated phone LiDAR: box-downsampled GT (NaN where mostly invalid) times (1 + noise*N(0,1))."""
    gt = torch.from_numpy(s.depth())[None, None].cuda()
    valid = torch.isfinite(gt).float()
    num = F.adaptive_avg_pool2d(torch.nan_to_num(gt, nan=0.0) * valid, res)
    den = F.adaptive_avg_pool2d(valid, res)
    low = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.nan)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return low * (1 + noise * torch.randn(low.shape, device="cuda", generator=gen))


def make_lidar_gratio(tag: str, noise: float):
    @register(f"lidar_gratio_{tag}")
    def lidar_gratio(model, s, cfg):
        """Simulated LiDAR as an edge-aware (SHARP-depth-guided) ratio map, then DepthAlignment."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        ext = F.interpolate(_lidar_lowres(s, noise), size=d0.shape[-2:], mode="nearest")
        lr, med = _guided_logratio(d0, ext)
        g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
        cfg.extra[s.name] = {"lidar_scale": round(med, 4), **_gt_stats(s, d)}
        return g


make_lidar_gratio("n02", 0.02)
make_lidar_gratio("n10", 0.10)


# ---------------------------------------------------------------------------------------------
# Wave 18: edge-aware ratio maps everywhere (E09 showed lidar_gratio_n02 0.1650 vs 0.1783).
# ---------------------------------------------------------------------------------------------
def _kernel_logratio_guided(pick, logr, d0, res=192, sigma=0.1, sigma_d=0.15, lam=0.5):
    """_kernel_logratio with an extra SHARP-depth-similarity weight: each grid cell only borrows
    from sparse points at a similar depth, so the scale of one surface does not bleed onto another."""
    n_grid = d0.shape[-1]
    py = (pick // n_grid).float() / n_grid
    px = (pick % n_grid).float() / n_grid
    g = (torch.arange(res, device=logr.device).float() + 0.5) / res
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    d2 = (gy.reshape(-1, 1) - py[None]) ** 2 + (gx.reshape(-1, 1) - px[None]) ** 2
    ld_grid = F.adaptive_avg_pool2d(torch.log(d0.clamp(min=1e-6)), res).reshape(-1, 1)
    ld_pts = torch.log(d0.flatten()[pick].clamp(min=1e-6))[None]
    w = torch.exp(-d2 / (2 * sigma ** 2)) * torch.exp(-(ld_grid - ld_pts) ** 2 / (2 * sigma_d ** 2))
    med = logr.median()
    low = (((w * logr[None]).sum(1) + lam * med) / (w.sum(1) + lam)).view(1, 1, res, res)
    return F.interpolate(low, size=(n_grid, n_grid), mode="bilinear", align_corners=False), float(med)


@register("sparse100_gratio")
def sparse100_gratio(model, s, cfg):
    """100 GT depth points -> edge-aware (SHARP-depth-guided) local scale map -> DepthAlignment."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    pick, gtv = _sparse_points(s, d0)
    lr, med = _kernel_logratio_guided(pick, torch.log(gtv / d0.flatten()[pick]), d0)
    g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
    return g


def make_lidar_gratio_sd(tag: str, noise: float, sigma_d: float):
    @register(f"lidar_gratio_{tag}")
    def lidar_gratio_sd(model, s, cfg):
        """lidar_gratio with a different depth-similarity bandwidth sigma_d (log depth)."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        ext = F.interpolate(_lidar_lowres(s, noise), size=d0.shape[-2:], mode="nearest")
        lr, med = _guided_logratio(d0, ext, sigma_d=sigma_d)
        g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
        cfg.extra[s.name] = {"lidar_scale": round(med, 4), **_gt_stats(s, d)}
        return g


make_lidar_gratio_sd("n02_sd05", 0.02, 0.05)
make_lidar_gratio_sd("n02_sd20", 0.02, 0.20)


@register("tiled2x2_lidar_gratio")
def tiled2x2_lidar_gratio(model, s, cfg):
    """lidar_gratio_n02's aligned depth as the target for 2x2 tiles."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    ext = F.interpolate(_lidar_lowres(s, 0.02), size=d0.shape[-2:], mode="nearest")
    lr, med = _guided_logratio(d0, ext)
    _, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    d = d.clone()
    cfg.extra[s.name] = {"lidar_scale": round(med, 4), **_gt_stats(s, d)}
    return tiled_predict(model, s, cfg, (2, 2), full_depth=_full_res(d, s))


# ---------------------------------------------------------------------------------------------
# Wave 19: far-field / sky rule. On the castle photo SHARP puts the sky at ~1100 m and the castle at
# ~25-40 m, Depth Pro puts the sky at ~7.5 m (just behind the castle at 3-6 m). Monocular metric
# models are unreliable that far away, so where SHARP itself sees a >= 10x depth jump over the
# near content (sky / very far background) we drop the external depth and keep SHARP's relative
# depth with the global (foreground) scale. Indoor scenes never trigger it.
# ---------------------------------------------------------------------------------------------
@register("ext_depthpro_gratio_sky")
def ext_depthpro_gratio_sky(model, s, cfg):
    """ext_depthpro_gratio, but pixels SHARP puts >= 10x farther than its 10th-percentile depth
    keep SHARP's depth times the global ratio (no external depth for sky / far background)."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    ext = ext_depth_internal(s, "depthpro")
    far = d0 > 10.0 * torch.quantile(d0.flatten(), 0.1)
    lr, med = _guided_logratio(d0, torch.where(far, torch.full_like(ext, float("nan")), ext))
    g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    cfg.extra[s.name] = {"ext_over_sharp": round(med, 4), "far_pct": round(100 * float(far.float().mean()), 2),
                         **_gt_stats(s, d)}
    return g


# ---------------------------------------------------------------------------------------------
# Wave 20: depth bandwidth of the edge-aware ratio (wave 18: sigma_d 0.05 < 0.10 < 0.20 in LPIPS).
# ---------------------------------------------------------------------------------------------
make_lidar_gratio_sd("n02_sd025", 0.02, 0.025)
make_lidar_gratio_sd("n10_sd05", 0.10, 0.05)


@register("sparse100_gratio_sd05")
def sparse100_gratio_sd05(model, s, cfg):
    """sparse100_gratio with a narrower depth bandwidth (sigma_d 0.05 instead of 0.15)."""
    _, d0 = predict_with_depth(model, s, cfg)
    d0 = d0.clone()
    pick, gtv = _sparse_points(s, d0)
    lr, med = _kernel_logratio_guided(pick, torch.log(gtv / d0.flatten()[pick]), d0, sigma_d=0.05)
    g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
    cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
    return g


# ---------------------------------------------------------------------------------------------
# Wave 22: is the sparse-point gain robust to where the 100 points land? Other random seeds.
# ---------------------------------------------------------------------------------------------
def make_sparse_seed(seed: int):
    @register(f"sparse100_ratio_align_s{seed}")
    def sparse_ratio_seed(model, s, cfg):
        """sparse100_ratio_align with another random draw of the 100 points."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        pick, gtv = _sparse_points(s, d0, seed=seed)
        lr, med = _kernel_logratio(pick, torch.log(gtv / d0.flatten()[pick]), d0.shape[-1])
        g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
        cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
        return g

    @register(f"sparse100_gratio_s{seed}")
    def sparse_gratio_seed(model, s, cfg):
        """sparse100_gratio with another random draw of the 100 points."""
        _, d0 = predict_with_depth(model, s, cfg)
        d0 = d0.clone()
        pick, gtv = _sparse_points(s, d0, seed=seed)
        lr, med = _kernel_logratio_guided(pick, torch.log(gtv / d0.flatten()[pick]), d0)
        g, d = predict_with_depth(model, s, cfg, depth=d0 * torch.exp(lr))
        cfg.extra[s.name] = {"sparse_scale": round(float(np.exp(med)), 4), **_gt_stats(s, d)}
        return g


for _seed in (1, 2):
    make_sparse_seed(_seed)
