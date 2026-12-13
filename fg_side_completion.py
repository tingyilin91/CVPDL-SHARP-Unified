"""Stage 1: Training-Free Foreground Object 360° Side Completion (SHARP + Zero123++ v1.2).

Modularized from jameshsu1973/sharp-side-completion (pipeline/complete_object.py) so it can
run seamlessly as Stage 1 of the unified FG-BG decoupled pipeline:
  - Reuses the caller's SHARP G0 and predictor (with CPU offload while Zero123++ runs on GPU).
  - Accepts an optional provided object mask (e.g. WildRGB-D GT mask or SAM mask), falling back
    to rembg (u2net) largest connected foreground component.
  - Performs known-pose coarse alignment, ring-closure depth k selection, 3-round constrained
    joint ICP, linear-RGB color transfer, azimuth view partitioning, and 3% front-surface dedup.
  - Returns merged `g_fg` along with exact `point_tags` (0=original G0, 1=Stage-1 FG side)
    and estimated 3D object center `c0` (reused as the orbit pivot in Stage 2).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from sharp.cli.predict import predict_image
from sharp.utils.gaussians import Gaussians3D, apply_transform, save_ply

from cvpdl_utils import squeeze_gs

LOGGER = logging.getLogger(__name__)

AZIMUTHS = [30, 90, 150, 210, 270, 330]  # relative to input view
ELEVATIONS = [20, -10, 20, -10, 20, -10]  # absolute
ZP_FOV_DEG = 30.0


@dataclass
class ForegroundCompletionResult:
    g_fg: Gaussians3D             # G0 + newly added FG side Gaussians (on device)
    point_tags: torch.Tensor      # (N_total,) int64: 0=original G0, 1=Stage-1 FG completed
    n_orig: int
    n_fg_added: int
    per_view_added: list[int]
    mask0: np.ndarray             # (H, W) bool object mask on Frame 0
    front0: torch.Tensor          # (N_orig,) bool mask of visible object front surface in G0
    c0: torch.Tensor              # (3,) estimated 3D object center in Frame-0 camera coords
    up: torch.Tensor              # (3,) object vertical axis in Frame-0 camera coords
    half_w: float
    height: float
    align_metrics: dict
    timings: dict


# ---------------------------------------------------------------------------
# Helpers (matching jameshsu1973/sharp-side-completion)
# ---------------------------------------------------------------------------
def _subset(g: Gaussians3D, m: torch.Tensor) -> Gaussians3D:
    return Gaussians3D(*(t[:, m] for t in g))


def _concat(gs: list[Gaussians3D]) -> Gaussians3D:
    return Gaussians3D(*(torch.cat(ts, dim=1) for ts in zip(*gs)))


def extract_rembg_mask(rgb: np.ndarray, session=None) -> np.ndarray:
    """Largest connected foreground component from rembg, as bool HxW."""
    import rembg

    if session is None:
        session = rembg.new_session("u2net")
    alpha = np.asarray(rembg.remove(Image.fromarray(rgb), session=session, only_mask=True))
    lab, n = ndimage.label(alpha > 127)
    if n == 0:
        raise RuntimeError("rembg 未偵測到任何前景物體")
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _project(xyz: torch.Tensor, f_px: float, w: int, h: int):
    z = xyz[:, 2].clamp(min=1e-4)
    u = (f_px * xyz[:, 0] / z + w / 2.0).long()
    v = (f_px * xyz[:, 1] / z + h / 2.0).long()
    inb = (xyz[:, 2] > 1e-4) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u.clamp(0, w - 1), v.clamp(0, h - 1), inb


def _front_depth_map(xyz: torch.Tensor, f_px: float, w: int, h: int, cell: int = 4):
    u, v, inb = _project(xyz, f_px, w, h)
    gw, gh = (w + cell - 1) // cell, (h + cell - 1) // cell
    idx = (v // cell) * gw + (u // cell)
    zb = torch.full((gw * gh,), float("inf"), device=xyz.device)
    if inb.any():
        zb.scatter_reduce_(0, idx[inb], xyz[inb, 2], reduce="amin")
    return zb, (gw, cell)


def _lookup(zb: torch.Tensor, grid: tuple[int, int], xyz: torch.Tensor, f_px: float, w: int, h: int):
    gw, cell = grid
    u, v, inb = _project(xyz, f_px, w, h)
    return zb[(v // cell) * gw + (u // cell)], u, v, inb


def _object_front(g: Gaussians3D, mask: np.ndarray, f_px: float, tol: float = 0.06) -> torch.Tensor:
    h, w = mask.shape
    xyz = g.mean_vectors[0]
    m_t = torch.from_numpy(mask).to(xyz.device)
    u, v, inb = _project(xyz, f_px, w, h)
    in_mask = inb & m_t[v, u] & (g.opacities[0] > 0.1)
    zb, grid = _front_depth_map(xyz[in_mask], f_px, w, h)
    zf, *_ = _lookup(zb, grid, xyz, f_px, w, h)
    med = xyz[in_mask, 2].median()
    return in_mask & (xyz[:, 2] <= zf + tol * med)


def _object_stats(xyz: torch.Tensor) -> dict:
    n = min(len(xyz), 200_000)
    samp = xyz[torch.randperm(len(xyz), device=xyz.device)[:n]]
    q = torch.quantile(samp, torch.tensor([0.05, 0.5, 0.95], device=xyz.device), dim=0)
    lo, med, hi = q
    return dict(
        cx=med[0],
        cy=(lo[1] + hi[1]) / 2.0,
        zf=med[2],
        half_w=(hi[0] - lo[0]) / 2.0,
        height=hi[1] - lo[1],
    )


def _cam_to_obj_rotation(az_deg: float, el_deg: float, device: torch.device) -> torch.Tensor:
    a, e = math.radians(az_deg), math.radians(el_deg)
    p = torch.tensor(
        [math.sin(a) * math.cos(e) * -1.0, -math.sin(e), -math.cos(a) * math.cos(e)],
        device=device,
        dtype=torch.float32,
    )
    f = -p / p.norm()
    down = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
    r = torch.linalg.cross(down, f)
    r = r / r.norm()
    d = torch.linalg.cross(f, r)
    return torch.stack([r, d, f], dim=1)


def _initial_transform(st: dict, st0: dict, k: float, az: float, el: float, el0: float, device: torch.device):
    s = st0["height"] / st["height"].clamp(min=1e-4)
    c = torch.stack([st["cx"], st["cy"], st["zf"] + k * st["half_w"]])
    c0 = torch.stack([st0["cx"], st0["cy"], st0["zf"] + k * st0["half_w"]])
    r_v = _cam_to_obj_rotation(az, el, device)
    r_0 = _cam_to_obj_rotation(0.0, el0, device)
    lin = r_0.T @ r_v * s
    off = c0 - lin @ c
    return torch.cat([lin, off[:, None]], dim=1), c0


def _apply_np(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ m[:, :3].T + m[:, 3]


def _yaw_procrustes(p: np.ndarray, q: np.ndarray, c: np.ndarray, up: np.ndarray, max_scale_dev: float):
    e1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    pp, qq = p - c, q - c
    mp, mq = pp.mean(0), qq.mean(0)
    p0, q0 = pp - mp, qq - mq
    a, b, a2, b2 = p0 @ e1, p0 @ e2, q0 @ e1, q0 @ e2
    th = math.atan2(float((a * b2 - b * a2).sum()), float((a * a2 + b * b2).sum()))
    k = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
    r = np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * k @ k
    s = float(np.clip((q0 * (p0 @ r.T)).sum() / max(float((p0**2).sum()), 1e-8), 1 - max_scale_dev, 1 + max_scale_dev))
    t = mq - s * r @ mp
    return np.concatenate([s * r, (c - s * r @ c + t)[:, None]], axis=1)


def _constrained_icp(src, ref, c, up, tau0, tau1, iters=20, max_scale_dev=0.05):
    tree = cKDTree(ref)
    m = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)
    for it in range(iters):
        tau = tau0 * (tau1 / tau0) ** (it / max(1, iters - 1))
        cur = _apply_np(m, src)
        dist, j = tree.query(cur, distance_upper_bound=tau)
        ok = np.isfinite(dist)
        if ok.sum() < 300:
            break
        step = _yaw_procrustes(cur[ok], ref[j[ok]], c, up, 0.02)
        m = np.concatenate([step[:, :3] @ m[:, :3], (step[:, :3] @ m[:, 3] + step[:, 3])[:, None]], axis=1)
        s_tot = np.cbrt(np.linalg.det(m[:, :3]))
        if abs(s_tot - 1) > max_scale_dev:
            fix = np.clip(s_tot, 1 - max_scale_dev, 1 + max_scale_dev) / s_tot
            m = np.concatenate([fix * m[:, :3], (fix * (m[:, 3] - c) + c)[:, None]], axis=1)
    return m


def _overlap_stats(p: np.ndarray, q: np.ndarray, tau: float):
    dist, _ = cKDTree(q).query(p, distance_upper_bound=tau)
    ok = np.isfinite(dist)
    return (float(np.median(dist[ok])) if ok.any() else float("nan")), float(ok.mean())


def _sample(x: torch.Tensor, n: int) -> np.ndarray:
    k = min(len(x), n)
    return x[torch.randperm(len(x), device=x.device)[:k]].cpu().numpy()


def _joint_refine(view_objs, transforms, ref0, c0, up, height, device: torch.device, rounds: int = 3):
    srcs = [_sample(g.mean_vectors[0], 15_000) for g in view_objs]
    ts = [t.cpu().numpy() for t in transforms]
    c, u = c0.cpu().numpy(), up.cpu().numpy()
    for r in range(rounds):
        cur = [_apply_np(t, s) for t, s in zip(ts, srcs)]
        new = []
        for i in range(6):
            ref = np.concatenate([ref0, cur[(i - 1) % 6][::2], cur[(i + 1) % 6][::2]])
            corr = _constrained_icp(cur[i], ref, c, u, tau0=(0.12 if r == 0 else 0.05) * height, tau1=0.02 * height)
            new.append(
                np.concatenate([corr[:, :3] @ ts[i][:, :3], (corr[:, :3] @ ts[i][:, 3] + corr[:, 3])[:, None]], axis=1)
            )
        ts = new
    return [torch.from_numpy(t).float().to(device) for t in ts]


def _consistency_report(view_objs, transforms, ref0, height, tag: str) -> dict:
    pts = []
    for g, m in zip(view_objs, transforms):
        p = _sample(g.mean_vectors[0], 15_000)
        mn = m.cpu().numpy()
        pts.append(p @ mn[:, :3].T + mn[:, 3])
    tau = 0.05 * height
    rows = [_overlap_stats(pts[i], pts[(i + 1) % 6], tau) for i in range(6)]
    near = [_overlap_stats(ref0, pts[i], tau) for i in (0, 5)]
    res = float(np.mean([r[0] for r in rows]) * 1000.0)
    ov = float(np.mean([r[1] for r in rows]) * 100.0)
    res0 = float(np.mean([r[0] for r in near]) * 1000.0)
    LOGGER.info("[Stage1:%s] neighbour residual=%.2f mm, overlap=%.1f%% | input vs ±30° residual=%.2f mm", tag, res, ov, res0)
    return dict(neighbour_residual_mm=round(res, 2), neighbour_overlap_pct=round(ov, 1), input_residual_mm=round(res0, 2))


def _match_colors(view_objs: list[Gaussians3D], ref_colors: torch.Tensor) -> list[Gaussians3D]:
    mu_r, sd_r = ref_colors.mean(0), ref_colors.std(0)
    out = []
    for g in view_objs:
        col = g.colors[0]
        mu_s, sd_s = col.mean(0), col.std(0).clamp(min=1e-4)
        new = ((col - mu_s) / sd_s * sd_r + mu_r).clamp(0.0, 1.0)
        out.append(g._replace(colors=new[None]))
    return out


def _merge_fg_views(
    g0: Gaussians3D,
    front0: torch.Tensor,
    mask0: np.ndarray,
    f0: float,
    view_objs: list[Gaussians3D],
    transforms: list[torch.Tensor],
    c0: torch.Tensor,
    up: torch.Tensor,
    half_w: float,
    partition: bool = True,
    dedup_dist: float = 0.0,
) -> tuple[Gaussians3D, list[int]]:
    device = g0.mean_vectors.device
    h0, w0 = mask0.shape
    m0 = torch.from_numpy(ndimage.binary_erosion(mask0, iterations=2)).to(device)
    zb, grid_ = _front_depth_map(g0.mean_vectors[0, front0], f0, w0, h0)
    margin = 0.05 * half_w

    def horiz_dir(x: torch.Tensor) -> torch.Tensor:
        d = x - c0
        d = d - (d @ up)[..., None] * up
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    cam_dirs = torch.stack([horiz_dir(m[:, 3]) for m in transforms])
    tree = cKDTree(g0.mean_vectors[0, front0].cpu().numpy()) if dedup_dist > 0 else None
    added = []
    for i, (g, m) in enumerate(zip(view_objs, transforms)):
        go = apply_transform(g, m)
        xyz = go.mean_vectors[0]
        zf, u, v, inb = _lookup(zb, grid_, xyz, f0, w0, h0)
        keep = inb & m0[v, u] & (xyz[:, 2] > zf + margin)
        if partition:
            keep &= (horiz_dir(xyz) @ cam_dirs.T).argmax(dim=1) == i
        if tree is not None and keep.any():
            dist, _ = tree.query(xyz.cpu().numpy(), distance_upper_bound=dedup_dist)
            keep &= torch.from_numpy(~np.isfinite(dist)).to(device)
        added.append(_subset(go, keep))
    return _concat([g0] + added), [int(a.mean_vectors.shape[1]) for a in added]


# ---------------------------------------------------------------------------
# Main Stage 1 Entry Point
# ---------------------------------------------------------------------------
def run_foreground_side_completion(
    g0: Gaussians3D,
    rgb0: np.ndarray,
    f0: float,
    sharp_net: torch.nn.Module,
    sharp_predictor: torch.nn.Module,
    out_dir: Path,
    object_mask_np: np.ndarray | None = None,
    input_elev: float | None = None,
    zp_steps: int = 36,
    seed: int = 0,
    dedup_ratio: float = 0.03,
    regenerate: bool = False,
) -> ForegroundCompletionResult:
    """Run Stage 1 (Zero123++ + 6-view Recursive SHARP + Joint ICP + Partition Merge) on `g0`."""
    if g0.mean_vectors.ndim == 2:
        g0 = Gaussians3D(*(t[None] for t in g0))
    device = g0.mean_vectors.device
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    h0, w0 = rgb0.shape[:2]
    timings: dict[str, float] = {}
    t_all = time.time()

    cache_path = out_dir / "fg_cache.pt"
    if cache_path.exists() and not regenerate:
        LOGGER.info("[Stage1] 載入快取的 Zero123++ 6 視角 3DGS: %s", cache_path)
        c = torch.load(cache_path, weights_only=False)
        mask0 = c["mask0"]
        view_objs = [Gaussians3D(*g).to(device) for g in c["view_objs"]]
        timings.update(c.get("timings", {}))
    else:
        import rembg
        from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

        rb = rembg.new_session("u2net")
        if object_mask_np is not None:
            mask0 = (object_mask_np > 0).astype(bool)
            if mask0.shape != (h0, w0):
                import cv2

                mask0 = cv2.resize(mask0.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask0 = extract_rembg_mask(rgb0, session=rb)
        Image.fromarray((mask0 * 255).astype(np.uint8)).save(out_dir / "fg_mask_input.png")

        # Park SHARP on CPU while Zero123++ runs (~5.0 GB VRAM peak)
        t0 = time.time()
        sharp_net.to("cpu")
        torch.cuda.empty_cache()

        pipe = DiffusionPipeline.from_pretrained(
            "sudo-ai/zero123plus-v1.2",
            custom_pipeline="sudo-ai/zero123plus-pipeline",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing"
        )
        pipe.to(device)

        ys, xs = np.nonzero(mask0)
        side = int(max(np.ptp(ys), np.ptp(xs)) / 0.85)
        cy, cx = (int(ys.min()) + int(ys.max())) // 2, (int(xs.min()) + int(xs.max())) // 2
        rgba = np.zeros((side, side, 4), np.uint8)
        for yy in range(side):
            sy = cy - side // 2 + yy
            if 0 <= sy < h0:
                x_lo, x_hi = max(0, cx - side // 2), min(w0, cx - side // 2 + side)
                dst = slice(x_lo - (cx - side // 2), x_hi - (cx - side // 2))
                rgba[yy, dst, :3] = rgb0[sy, x_lo:x_hi]
                rgba[yy, dst, 3] = mask0[sy, x_lo:x_hi] * 255
        cond = Image.fromarray(rgba, "RGBA").resize((320, 320), Image.LANCZOS)
        cond.save(out_dir / "zp_input.png")

        LOGGER.info("[Stage1] 執行 Zero123++ v1.2 生成 6 個環繞視角 (%d steps)...", zp_steps)
        grid = pipe(cond, num_inference_steps=zp_steps, generator=torch.Generator(device).manual_seed(seed)).images[0]
        grid.save(out_dir / "zp_grid.png")
        del pipe
        torch.cuda.empty_cache()
        timings["zero123pp"] = round(time.time() - t0, 2)

        vw, vh = grid.size[0] // 2, grid.size[1] // 3
        views = [
            np.asarray(grid.crop(((i % 2) * vw, (i // 2) * vh, (i % 2 + 1) * vw, (i // 2 + 1) * vh)).convert("RGB"))
            for i in range(6)
        ]

        # Run SHARP on each of the 6 generated views
        t0 = time.time()
        sharp_net.to(device)
        fz = (vw / 2.0) / math.tan(math.radians(ZP_FOV_DEG / 2.0))
        view_objs = []
        for vi, v_img in enumerate(views):
            gv = predict_image(sharp_predictor, v_img, fz, device)
            v_mask = extract_rembg_mask(v_img, session=rb)
            view_objs.append(_subset(gv, _object_front(gv, v_mask, fz)))
            LOGGER.info("[Stage1] Zero123++ 視角 %d/6 SHARP 重建完成 (%d pts)", vi + 1, int(view_objs[-1].mean_vectors.shape[1]))
        timings["sharp_6views"] = round(time.time() - t0, 2)

        torch.save(
            dict(
                mask0=mask0,
                view_objs=[tuple(t.to("cpu") for t in g) for g in view_objs],
                timings=timings,
            ),
            cache_path,
        )

    # Alignment + Constrained Joint ICP + Color Transfer + Partition Merge
    t0 = time.time()
    front0 = _object_front(g0, mask0, f0)
    st0 = _object_stats(g0.mean_vectors[0, front0])
    sts = [_object_stats(g.mean_vectors[0]) for g in view_objs]
    height = float(st0["height"])
    half_w = float(st0["half_w"])
    LOGGER.info("[Stage1] 前景物體深度=%.2f m, 高度=%.1f cm", float(st0["zf"]), height * 100.0)

    ref0 = _sample(g0.mean_vectors[0, front0], 30_000)
    srcs = {i: _sample(view_objs[i].mean_vectors[0], 30_000) for i in (0, 5)}
    elevs = [input_elev] if input_elev is not None else [0.0, 10.0, 20.0, 30.0]

    best = None
    for el0 in elevs:
        for sign in (1, -1):
            for k in np.linspace(0.2, 2.0, 10):
                err = 0.0
                for i in (0, 5):
                    m, _ = _initial_transform(sts[i], st0, float(k), sign * AZIMUTHS[i], ELEVATIONS[i], el0, device)
                    err += float(np.median(cKDTree(_apply_np(m.cpu().numpy(), srcs[i])).query(ref0)[0]))
                if best is None or err < best[0]:
                    best = (err, sign, float(k), el0)
    _, sign, k_near, el0 = best

    # Ring closure across all 6 views to select k
    ring_src = [_sample(g.mean_vectors[0], 10_000) for g in view_objs]
    tau_ring = 0.05 * height
    ring_scores = []
    for k in np.linspace(0.3, 1.8, 16):
        pts = [
            _apply_np(
                _initial_transform(sts[i], st0, float(k), sign * AZIMUTHS[i], ELEVATIONS[i], el0, device)[0].cpu().numpy(),
                ring_src[i],
            )
            for i in range(6)
        ]
        ov = float(np.mean([_overlap_stats(pts[i], pts[(i + 1) % 6], tau_ring)[1] for i in range(6)]))
        ring_scores.append((ov, float(k)))
    ring_ov, k = max(ring_scores)
    LOGGER.info("[Stage1] 環形閉合選 k: %.2f -> %.2f (overlap=%.1f%%, sign=%+d, el0=%.0f°)", k_near, k, ring_ov * 100.0, sign, el0)

    coarse, c0 = [], None
    for i in range(6):
        m, c0 = _initial_transform(sts[i], st0, k, sign * AZIMUTHS[i], ELEVATIONS[i], el0, device)
        coarse.append(m)
    assert c0 is not None
    up = _cam_to_obj_rotation(0.0, el0, device)[1]

    align_metrics = {"coarse": _consistency_report(view_objs, coarse, ref0, height, "coarse")}
    refined = _joint_refine(view_objs, coarse, ref0, c0, up, height, device=device, rounds=3)
    align_metrics["icp"] = _consistency_report(view_objs, refined, ref0, height, "ICP")
    timings["align_icp"] = round(time.time() - t0, 2)

    t0 = time.time()
    view_objs_cm = _match_colors(view_objs, g0.colors[0, front0])
    g_fg, per_view_added = _merge_fg_views(
        g0=g0,
        front0=front0,
        mask0=mask0,
        f0=f0,
        view_objs=view_objs_cm,
        transforms=refined,
        c0=c0,
        up=up,
        half_w=half_w,
        partition=True,
        dedup_dist=float(dedup_ratio) * height,
    )
    timings["merge_fg"] = round(time.time() - t0, 2)
    timings["stage1_total"] = round(time.time() - t_all, 2)

    n_orig = int(squeeze_gs(g0)[0].shape[0])
    n_fg_added = int(sum(per_view_added))
    point_tags = torch.cat(
        [
            torch.zeros(n_orig, dtype=torch.long, device=device),
            torch.ones(n_fg_added, dtype=torch.long, device=device),
        ],
        dim=0,
    )
    save_ply(g_fg.to("cpu"), f0, (h0, w0), out_dir / "stage1_fg_completed.ply")
    LOGGER.info("[Stage1] 前景 360° 補全完成！新增 %d 點 %s (耗時 %.1fs)", n_fg_added, per_view_added, timings["stage1_total"])

    return ForegroundCompletionResult(
        g_fg=g_fg,
        point_tags=point_tags,
        n_orig=n_orig,
        n_fg_added=n_fg_added,
        per_view_added=per_view_added,
        mask0=mask0,
        front0=front0,
        c0=c0,
        up=up,
        half_w=half_w,
        height=height,
        align_metrics=align_metrics,
        timings=timings,
    )
