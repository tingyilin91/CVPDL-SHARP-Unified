"""Shared utilities for CVPDL multi-view Recursive SHARP fusion & evaluation."""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Color space & tensor helpers
# ---------------------------------------------------------------------------
def srgb_to_linear(img: torch.Tensor) -> torch.Tensor:
    """Convert sRGB [0, 1] tensor to linear RGB [0, 1]."""
    img = img.clamp(0.0, 1.0)
    return torch.where(
        img <= 0.04045,
        img / 12.92,
        torch.pow((img + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(img: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB [0, 1] tensor to sRGB [0, 1]."""
    img = img.clamp(0.0, 1.0)
    return torch.where(
        img <= 0.0031308,
        img * 12.92,
        1.055 * torch.pow(img.clamp(min=1e-8), 1.0 / 2.4) - 0.055,
    )


def squeeze_gs(gs):
    """Extract (N, C) tensors from a Gaussians3D object regardless of batch dim."""
    if gs.mean_vectors.ndim == 3:
        return (
            gs.mean_vectors[0],
            gs.singular_values[0],
            gs.quaternions[0],
            gs.colors[0],
            gs.opacities[0],
        )
    return (
        gs.mean_vectors,
        gs.singular_values,
        gs.quaternions,
        gs.colors,
        gs.opacities,
    )


def rebuild_gs(template, means, scales, quats, colors, opacities):
    """Repack (N, C) tensors into Gaussians3D preserving batch dim convention."""
    if template.mean_vectors.ndim == 3:
        return template._replace(
            mean_vectors=means[None],
            singular_values=scales[None],
            quaternions=quats[None],
            colors=colors[None],
            opacities=opacities[None],
        )
    return template._replace(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=colors,
        opacities=opacities,
    )


def subset_gs(gs, keep_mask: torch.Tensor):
    """Slice a Gaussians3D object with a 1D boolean/index mask."""
    m, s, q, c, o = squeeze_gs(gs)
    return rebuild_gs(gs, m[keep_mask], s[keep_mask], q[keep_mask], c[keep_mask], o[keep_mask])


def concat_gaussians(
    orig,
    new_means: torch.Tensor,
    new_scales: torch.Tensor,
    new_quats: torch.Tensor,
    new_colors: torch.Tensor,
    new_opacities: torch.Tensor,
):
    """Concatenate new Gaussian tensors onto an existing Gaussians3D."""
    has_batch = orig.mean_vectors.ndim == 3
    if has_batch:
        new_means = new_means[None]
        new_scales = new_scales[None]
        new_quats = new_quats[None]
        new_colors = new_colors[None]
        new_opacities = new_opacities[None]
        cat_dim = 1
    else:
        cat_dim = 0

    return orig._replace(
        mean_vectors=torch.cat([orig.mean_vectors, new_means], dim=cat_dim),
        singular_values=torch.cat([orig.singular_values, new_scales], dim=cat_dim),
        quaternions=torch.cat([orig.quaternions, new_quats], dim=cat_dim),
        colors=torch.cat([orig.colors, new_colors], dim=cat_dim),
        opacities=torch.cat([orig.opacities, new_opacities], dim=cat_dim),
    )


# ---------------------------------------------------------------------------
# Rotation / Quaternion helpers
# ---------------------------------------------------------------------------
def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Convert a (3, 3) rotation matrix to a unit quaternion (w, x, y, z)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = torch.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = torch.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = torch.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = torch.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = torch.stack([w, x, y, z])
    return F.normalize(q, dim=-1)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two (..., 4) quaternions in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def build_intrinsics(f_px: float, width: int, height: int, device, cx: float | None = None, cy: float | None = None) -> torch.Tensor:
    """Build 4x4 pinhole intrinsics matrix."""
    cx_val = (width - 1) / 2.0 if cx is None else float(cx)
    cy_val = (height - 1) / 2.0 if cy is None else float(cy)
    return torch.tensor(
        [
            [float(f_px), 0.0, cx_val, 0.0],
            [0.0, float(f_px), cy_val, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )


def make_orbit_w2c(
    pivot: torch.Tensor,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    device=None,
) -> torch.Tensor:
    """Create a 4x4 OpenCV W2C extrinsics orbiting the input camera around `pivot`.

    Input camera starts at origin looking along +Z (OpenCV: x right, y down, z forward).
    Positive yaw orbits camera to the right around vertical axis (y); positive pitch moves up.
    """
    dev = pivot.device if device is None else device
    p = pivot.to(dev).float()
    ay = math.radians(yaw_deg)
    ap = math.radians(pitch_deg)

    # Rotate camera position (0 - p) around pivot
    cy, sy = math.cos(ay), math.sin(ay)
    ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=dev, dtype=torch.float32)
    cp, sp = math.cos(ap), math.sin(ap)
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], device=dev, dtype=torch.float32)

    r_orbit = ry @ rx
    cam_pos = p + r_orbit @ (-p)

    # Look at pivot from cam_pos (OpenCV: +z forward, +y down, +x right)
    forward = p - cam_pos
    forward = forward / forward.norm().clamp(min=1e-8)
    down = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float32)
    right = torch.linalg.cross(down, forward)
    if right.norm() < 1e-6:
        right = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
    right = right / right.norm()
    down = torch.linalg.cross(forward, right)
    down = down / down.norm()

    # C2W rotation has columns [right, down, forward]; W2C is its transpose
    r_c2w = torch.stack([right, down, forward], dim=1)
    r_w2c = r_c2w.T
    t_w2c = -(r_w2c @ cam_pos)

    w2c = torch.eye(4, device=dev, dtype=torch.float32)
    w2c[:3, :3] = r_w2c
    w2c[:3, 3] = t_w2c
    return w2c


# ---------------------------------------------------------------------------
# 3D streaky detection & frustum projection
# ---------------------------------------------------------------------------
def get_streaky_mask_3d(
    scales: torch.Tensor,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
) -> torch.Tensor:
    """Detect elongated/oversized streaky Gaussians in 3D space."""
    s_max = scales.max(dim=-1).values
    s_min = scales.min(dim=-1).values.clamp(min=1e-6)
    ratio = s_max / s_min
    scale_limit = torch.quantile(s_max, max_scale_percentile / 100.0)
    return (ratio > ratio_thresh) | (s_max > scale_limit)


def filter_streaky_gaussians(
    gaussians,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
):
    """Return a shallow copy with streaky Gaussian opacities zeroed out (for mask detection)."""
    scales = getattr(gaussians, "singular_values", None)
    if scales is None:
        scales = getattr(gaussians, "scales")

    is_streaky = get_streaky_mask_3d(scales, ratio_thresh, max_scale_percentile)
    LOGGER.info(
        "偵測到拉絲 Gaussian 數量: %d / %d (%.2f%%)",
        int(is_streaky.sum().item()),
        is_streaky.numel(),
        100.0 * is_streaky.float().mean().item(),
    )

    new_opacities = gaussians.opacities.clone()
    new_opacities[is_streaky] = 0.0
    if dataclasses.is_dataclass(gaussians):
        return dataclasses.replace(gaussians, opacities=new_opacities)
    if hasattr(gaussians, "_replace"):
        return gaussians._replace(opacities=new_opacities)
    g_copy = copy.copy(gaussians)
    g_copy.opacities = new_opacities
    return g_copy


def points_in_mask_frustum(
    means_world: torch.Tensor,
    ext_w2c: torch.Tensor,
    intr: torch.Tensor,
    mask_u8: np.ndarray,
    min_z: float = 0.05,
) -> torch.Tensor:
    """Return boolean mask (N,) of 3D world points whose 2D projection lands in mask_u8 > 127."""
    h, w = mask_u8.shape[:2]
    device = means_world.device

    pts_cam = (means_world @ ext_w2c[:3, :3].T) + ext_w2c[:3, 3]
    z = pts_cam[:, 2].clamp(min=1e-4)
    u = (pts_cam[:, 0] * intr[0, 0] / z) + intr[0, 2]
    v = (pts_cam[:, 1] * intr[1, 1] / z) + intr[1, 2]

    u_idx = u.round().long()
    v_idx = v.round().long()
    in_b = (pts_cam[:, 2] > min_z) & (u_idx >= 0) & (u_idx < w) & (v_idx >= 0) & (v_idx < h)

    mask_t = torch.from_numpy(mask_u8 > 127).to(device)
    in_mask = torch.zeros(len(means_world), dtype=torch.bool, device=device)
    v_ids = torch.where(in_b)[0]
    if len(v_ids) > 0:
        in_mask[v_ids] = mask_t[v_idx[v_ids], u_idx[v_ids]]
    return in_mask


# ---------------------------------------------------------------------------
# 2D Mask processing & compositing
# ---------------------------------------------------------------------------
def postprocess_mask(
    mask_bool: np.ndarray,
    open_ksize: int = 3,
    dilate_ksize: int = 11,
) -> np.ndarray:
    """Morphological opening (denoise) followed by dilation (cover soft edges)."""
    mask_u8 = mask_bool.astype(np.uint8) * 255
    if open_ksize > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
    if dilate_ksize > 0:
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
        mask_u8 = cv2.dilate(mask_u8, k_dilate, iterations=1)
    return mask_u8


def clean_mask(
    mask_u8: np.ndarray,
    close_ksize: int = 31,
    min_area: int = 0,
    dilate_ksize: int = 0,
) -> np.ndarray:
    """Fill honeycomb holes via closing, optionally drop tiny specks and dilate."""
    out = mask_u8.copy()
    if close_ksize > 0:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k_close)
    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        filtered = np.zeros_like(out)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                filtered[labels == i] = 255
        out = filtered
    if dilate_ksize > 0:
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
        out = cv2.dilate(out, k_dilate, iterations=1)
    return out


def overlay_mask_red(rgb: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Overlay binary mask as translucent red on RGB uint8 image."""
    vis = rgb.copy()
    red_layer = np.zeros_like(rgb)
    red_layer[..., 0] = 255
    m = mask_u8 > 127
    vis[m] = (vis[m] * (1.0 - alpha) + red_layer[m] * alpha).astype(np.uint8)
    return vis


def composite_inpaint(
    orig_rgb: np.ndarray,
    inpaint_rgb: np.ndarray,
    mask_u8: np.ndarray,
    feather_ksize: int = 9,
) -> np.ndarray:
    """Blend inpainted pixels inside mask onto orig_rgb so non-masked pixels stay pristine."""
    if inpaint_rgb.shape[:2] != orig_rgb.shape[:2]:
        inpaint_rgb = cv2.resize(
            inpaint_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4
        )
    if mask_u8.shape[:2] != orig_rgb.shape[:2]:
        mask_u8 = cv2.resize(
            mask_u8, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    m = (mask_u8 > 127).astype(np.float32)
    if feather_ksize > 1:
        k = feather_ksize if feather_ksize % 2 == 1 else feather_ksize + 1
        soft = cv2.GaussianBlur(m, (k, k), 0)[..., None]
    else:
        soft = m[..., None]
    blended = inpaint_rgb.astype(np.float32) * soft + orig_rgb.astype(np.float32) * (1.0 - soft)
    return np.clip(blended, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Recursive SHARP alignment & deduplication
# ---------------------------------------------------------------------------
def compute_scale_and_fov_alignment(
    d_orig: np.ndarray,
    d_new: np.ndarray,
    mask_clean: np.ndarray,
    orig_intr: torch.Tensor,
    orig_wh: tuple[int, int],
    new_f_px: float,
    new_wh: tuple[int, int],
) -> tuple[float, float, float]:
    """Compute robust depth scale_factor and X/Y focal-length FOV correction ratios.

    Returns (scale_factor, fov_ratio_x, fov_ratio_y).
    When new_gs was predicted with the exact target focal length & aspect ratio,
    fov_ratio_x == fov_ratio_y == 1.0.
    """
    if d_new.shape != d_orig.shape:
        d_new = cv2.resize(d_new, (d_orig.shape[1], d_orig.shape[0]), interpolation=cv2.INTER_LINEAR)

    valid = (
        (mask_clean < 127)
        & (d_orig > 0.1)
        & (d_new > 0.1)
        & np.isfinite(d_orig)
        & np.isfinite(d_new)
    )
    scale_factor = float(np.median(d_orig[valid] / d_new[valid])) if np.any(valid) else 1.0

    w_t, h_t = orig_wh
    nW, nH = new_wh
    f_tx = float(orig_intr[0, 0].item())
    f_ty = float(orig_intr[1, 1].item())

    # Normalized ray ratio: (nf_px / nW) / (f_tx / w_t)
    fov_ratio_x = (float(new_f_px) / max(nW, 1)) / max(f_tx / max(w_t, 1), 1e-6)
    fov_ratio_y = (float(new_f_px) / max(nH, 1)) / max(f_ty / max(h_t, 1), 1e-6)
    return scale_factor, fov_ratio_x, fov_ratio_y


def extract_and_transform_new_gaussians(
    new_gs_gpu,
    new_f_px: float,
    new_wh: tuple[int, int],
    mask_clean: np.ndarray,
    ext_w2c: torch.Tensor,
    scale_factor: float,
    fov_ratio_x: float = 1.0,
    fov_ratio_y: float = 1.0,
    min_z: float = 0.05,
    min_opacity: float = 0.02,
):
    """Crop Gaussians inside mask from `new_gs_gpu`, align scale + FOV, and transform to world frame."""
    device = ext_w2c.device
    nW, nH = new_wh
    m_new, s_new, q_new, c_new, o_new = squeeze_gs(new_gs_gpu)

    z_cam = m_new[:, 2].clamp(min=1e-4)
    u = (m_new[:, 0] * new_f_px / z_cam) + (nW - 1) / 2.0
    v = (m_new[:, 1] * new_f_px / z_cam) + (nH - 1) / 2.0

    mask_for_new = cv2.resize(mask_clean, (nW, nH), interpolation=cv2.INTER_NEAREST)
    mask_tensor = torch.from_numpy(mask_for_new > 127).to(device)

    u_idx = u.round().long()
    v_idx = v.round().long()
    in_bounds = (
        (m_new[:, 2] > min_z)
        & (o_new > min_opacity)
        & (u_idx >= 0)
        & (u_idx < nW)
        & (v_idx >= 0)
        & (v_idx < nH)
    )

    keep = torch.zeros(len(m_new), dtype=torch.bool, device=device)
    valid_ids = torch.where(in_bounds)[0]
    if len(valid_ids) > 0:
        keep[valid_ids] = mask_tensor[v_idx[valid_ids], u_idx[valid_ids]]

    m_keep = m_new[keep].clone()
    s_keep = s_new[keep].clone()
    q_keep = q_new[keep].clone()
    c_keep = c_new[keep].clone()
    o_keep = o_new[keep].clone()

    if len(m_keep) == 0:
        return m_keep, s_keep, q_keep, c_keep, o_keep

    # Apply depth scale + focal-length FOV correction in camera frame
    m_keep[:, 0] = m_keep[:, 0] * (scale_factor * fov_ratio_x)
    m_keep[:, 1] = m_keep[:, 1] * (scale_factor * fov_ratio_y)
    m_keep[:, 2] = m_keep[:, 2] * scale_factor
    avg_fov = 0.5 * (fov_ratio_x + fov_ratio_y)
    s_keep = s_keep * (scale_factor * ((avg_fov * avg_fov) ** (1.0 / 3.0)))

    # Camera frame -> World frame (C2W = inv(W2C))
    c2w = torch.linalg.inv(ext_w2c)
    R_c2w = c2w[:3, :3]
    t_c2w = c2w[:3, 3]
    q_c2w = rotmat_to_quat_wxyz(R_c2w)

    m_world = (m_keep @ R_c2w.T) + t_c2w
    q_world = F.normalize(quat_mul_wxyz(q_c2w[None], q_keep), dim=-1)
    return m_world, s_keep, q_world, c_keep, o_keep


def deduplicate_points(
    existing_xyz: torch.Tensor,
    candidate_xyz: torch.Tensor,
    min_dist: float,
    max_existing_samples: int = 400_000,
) -> torch.Tensor:
    """Return boolean keep mask for `candidate_xyz` dropping points closer than `min_dist` to `existing_xyz`."""
    if min_dist <= 0.0 or len(existing_xyz) == 0 or len(candidate_xyz) == 0:
        return torch.ones(len(candidate_xyz), dtype=torch.bool, device=candidate_xyz.device)

    from scipy.spatial import cKDTree

    ref = existing_xyz
    if len(ref) > max_existing_samples:
        idx = torch.randperm(len(ref), device=ref.device)[:max_existing_samples]
        ref = ref[idx]

    tree = cKDTree(ref.detach().cpu().numpy())
    dist, _ = tree.query(candidate_xyz.detach().cpu().numpy(), distance_upper_bound=min_dist)
    keep_np = ~np.isfinite(dist)
    return torch.from_numpy(keep_np).to(candidate_xyz.device)


# ---------------------------------------------------------------------------
# Front-surface visibility protection & 3% proximity deduplication
# (Inspired by sharp-side-completion Opt #6 to preserve 0°–15° fidelity)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class FrontSurfaceRef:
    """Reference of original G0's visible front surface as seen from Frame 0."""

    zb0: torch.Tensor               # (gw * gh,) coarse min-depth z-buffer on device
    gw: int
    cell: int
    ext0: torch.Tensor              # (4, 4) W2C
    intr0: torch.Tensor             # (4, 4)
    w0: int
    h0: int
    is_front0_orig: torch.Tensor    # (N_orig,) bool mask of pristine front-visible G0 points
    front_xyz: torch.Tensor         # (K, 3) world coords of front-visible G0 points (object front if mask given)
    obj_mask_t: torch.Tensor | None # (h0, w0) bool mask of foreground object on Frame 0, if available
    ref_scale: float                # characteristic scale (object height if mask given, else 0.25 * med_z)
    med_z: float


def build_front_surface_reference(
    orig_gs_gpu,
    ext0: torch.Tensor,
    intr0: torch.Tensor,
    w0: int,
    h0: int,
    ratio_thresh: float = 15.0,
    max_scale_percentile: float = 99.5,
    cell: int = 4,
    front_tol: float = 0.04,
    object_mask_np: np.ndarray | None = None,
) -> FrontSurfaceRef:
    """Build coarse z-buffer and front-visible point cloud of unmodified original G0 at Frame 0."""
    m_o, s_o, _, _, o_o = squeeze_gs(orig_gs_gpu)
    device = m_o.device
    ext = ext0[0] if ext0.ndim == 3 else ext0
    intr = intr0[0] if intr0.ndim == 3 else intr0

    is_streaky = get_streaky_mask_3d(s_o, ratio_thresh=ratio_thresh, max_scale_percentile=max_scale_percentile)
    good = (~is_streaky) & (o_o > 0.1)

    pts_cam = (m_o @ ext[:3, :3].T) + ext[:3, 3]
    z = pts_cam[:, 2].clamp(min=1e-4)
    u = (pts_cam[:, 0] * intr[0, 0] / z + intr[0, 2]).long()
    v = (pts_cam[:, 1] * intr[1, 1] / z + intr[1, 2]).long()
    inb = (pts_cam[:, 2] > 0.05) & (u >= 0) & (u < w0) & (v >= 0) & (v < h0)
    u_c = u.clamp(0, w0 - 1)
    v_c = v.clamp(0, h0 - 1)

    gw = (w0 + cell - 1) // cell
    gh = (h0 + cell - 1) // cell
    grid_idx = (v_c // cell) * gw + (u_c // cell)

    valid_z_pts = good & inb
    zb0 = torch.full((gw * gh,), float("inf"), device=device)
    if valid_z_pts.any():
        zb0.scatter_reduce_(0, grid_idx[valid_z_pts], pts_cam[valid_z_pts, 2], reduce="amin")
        med_z = float(pts_cam[valid_z_pts, 2].median().item())
    else:
        med_z = 2.0

    zf = zb0[grid_idx]
    is_front0 = valid_z_pts & (pts_cam[:, 2] <= zf + front_tol * med_z)
    front_xyz = m_o[is_front0]
    obj_mask_t: torch.Tensor | None = None

    # When an object mask is known, focus the 3% proximity dedup on the object's front surface
    # so continuous background extensions (table/wall) are not over-pruned.
    ref_scale = 0.25 * med_z
    if object_mask_np is not None and is_front0.any():
        mh, mw = object_mask_np.shape[:2]
        if (mh, mw) != (h0, w0):
            mask_r = cv2.resize(object_mask_np.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        else:
            mask_r = object_mask_np > 0
        obj_mask_t = torch.from_numpy(mask_r).to(device)
        in_obj = is_front0 & obj_mask_t[v_c, u_c]
        if in_obj.sum() > 100:
            obj_pts = m_o[in_obj]
            front_xyz = obj_pts
            samp = obj_pts[torch.randperm(len(obj_pts), device=device)[:100_000]]
            q_lo, q_hi = torch.quantile(samp, torch.tensor([0.05, 0.95], device=device), dim=0)
            obj_height = float((q_hi[1] - q_lo[1]).item())
            if obj_height > 1e-3:
                ref_scale = obj_height

    return FrontSurfaceRef(
        zb0=zb0,
        gw=gw,
        cell=cell,
        ext0=ext,
        intr0=intr,
        w0=w0,
        h0=h0,
        is_front0_orig=is_front0,
        front_xyz=front_xyz,
        obj_mask_t=obj_mask_t,
        ref_scale=ref_scale,
        med_z=med_z,
    )


def filter_candidates_against_front_surface(
    candidate_xyz: torch.Tensor,
    front_ref: FrontSurfaceRef,
    protect_front_z: bool = True,
    obj_z_margin_ratio: float = 0.005,
    bg_z_tol_ratio: float = 0.03,
    front_dedup_ratio: float = 0.03,
) -> tuple[torch.Tensor, dict]:
    """Filter newly generated world-space points against Frame-0's visible front surface.

    1. `protect_front_z`:
       - Inside foreground object mask (if known): strictly drop points floating in front of
         or on top of Frame-0's visible object surface (`z < zf0 + obj_z_margin`).
       - Outside foreground object mask (continuous background/table): use a NEGATIVE tolerance
         (`z < zf0 - bg_z_tol`) so smooth background continuations with `z ≈ zf0` are preserved
         while blatant foreground-blocking floaters are still removed.
    2. `front_dedup_ratio`: Drop points within `front_dedup_ratio * front_ref.ref_scale` of
       `front_ref.front_xyz` (object front surface when mask is known, matching sharp-side-completion's 3%).
    """
    n = len(candidate_xyz)
    device = candidate_xyz.device
    if n == 0:
        return torch.ones(0, dtype=torch.bool, device=device), {"dropped_front_z": 0, "dropped_front_dedup": 0}

    keep = torch.ones(n, dtype=torch.bool, device=device)
    dropped_z = 0
    dropped_dedup = 0

    if protect_front_z and front_ref.obj_mask_t is not None:
        pts_cam = (candidate_xyz @ front_ref.ext0[:3, :3].T) + front_ref.ext0[:3, 3]
        z = pts_cam[:, 2].clamp(min=1e-4)
        u = (pts_cam[:, 0] * front_ref.intr0[0, 0] / z + front_ref.intr0[0, 2]).long()
        v = (pts_cam[:, 1] * front_ref.intr0[1, 1] / z + front_ref.intr0[1, 2]).long()
        inb = (pts_cam[:, 2] > 0.05) & (u >= 0) & (u < front_ref.w0) & (v >= 0) & (v < front_ref.h0)
        u_c = u.clamp(0, front_ref.w0 - 1)
        v_c = v.clamp(0, front_ref.h0 - 1)
        grid_idx = (v_c // front_ref.cell) * front_ref.gw + (u_c // front_ref.cell)
        zf = front_ref.zb0[grid_idx]
        has_surface = inb & torch.isfinite(zf)

        # Only enforce front-Z occlusion strictly inside the foreground object mask;
        # never z-clip outside obj_mask where zf may be a distant background wall.
        in_obj_proj = front_ref.obj_mask_t[v_c, u_c]
        blocks_front = has_surface & in_obj_proj & (pts_cam[:, 2] < zf + obj_z_margin_ratio * front_ref.med_z)

        dropped_z = int(blocks_front.sum().item())
        keep &= ~blocks_front

    if front_dedup_ratio > 0.0 and keep.any() and len(front_ref.front_xyz) > 0:
        min_dist = float(front_dedup_ratio) * front_ref.ref_scale
        kept_ids = torch.where(keep)[0]
        dedup_ok = deduplicate_points(front_ref.front_xyz, candidate_xyz[kept_ids], min_dist=min_dist)
        dropped_dedup = int((~dedup_ok).sum().item())
        keep[kept_ids] = dedup_ok

    return keep, {"dropped_front_z": dropped_z, "dropped_front_dedup": dropped_dedup}


# ---------------------------------------------------------------------------
# VRAM-friendly FP16 SHARP wrapper
# ---------------------------------------------------------------------------
class HalfPrecisionSharp(torch.nn.Module):
    """Run SHARP predictor under fp16 autocast (saves ~2.2 GB VRAM) and return fp32 Gaussians."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, *inputs):
        from sharp.utils.gaussians import Gaussians3D

        with torch.autocast("cuda", dtype=torch.float16):
            out = self.net(*inputs)
        out = Gaussians3D(*(t.float() for t in out))
        if not all(torch.isfinite(t).all() for t in out):
            LOGGER.warning("fp16 SHARP produced non-finite values; falling back to fp32.")
            out = self.net(*inputs)
        return out


# ---------------------------------------------------------------------------
# Preview / fallback z-buffer renderer (when gsplat is unavailable, e.g. Windows)
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_zbuffer_preview(
    g,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    extrinsics: torch.Tensor | None = None,
    min_opacity: float = 0.25,
    bg: float = 0.0,
    color_space: str = "linearRGB",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimal z-buffer point-splat preview renderer returning (rgb_u8 HxWx3, depth HxW, alpha HxW)."""
    m, scl, _, rgb, op = squeeze_gs(g)
    dev = m.device
    keep = op > min_opacity
    xyz, rgb, scl = m[keep], rgb[keep], scl[keep]

    if extrinsics is not None:
        ext = extrinsics[0] if extrinsics.ndim == 3 else extrinsics
        xyz = xyz @ ext[:3, :3].T + ext[:3, 3]

    intr = intrinsics[0] if intrinsics.ndim == 3 else intrinsics
    fx, fy = float(intr[0, 0].item()), float(intr[1, 1].item())
    cx, cy = float(intr[0, 2].item()), float(intr[1, 2].item())

    z = xyz[:, 2]
    ok = z > 1e-3
    xyz, rgb, scl, z = xyz[ok], rgb[ok], scl[ok], z[ok]
    if len(xyz) == 0:
        img = torch.full((height, width, 3), int(bg * 255), dtype=torch.uint8)
        depth = torch.zeros((height, width), dtype=torch.float32)
        alpha = torch.zeros((height, width), dtype=torch.float32)
        return img, depth, alpha

    u = (fx * xyz[:, 0] / z + cx).round().long()
    v = (fy * xyz[:, 1] / z + cy).round().long()
    radius = (0.5 * (fx + fy) * scl.max(dim=1).values / z).clamp(max=1.5).round().long()

    zbuf = torch.full((height * width,), float("inf"), device=dev)
    entries = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r = max(abs(dx), abs(dy))
            mask_r = radius >= r
            uu, vv = u[mask_r] + dx, v[mask_r] + dy
            inb = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            idx = vv[inb] * width + uu[inb]
            pid = mask_r.nonzero(as_tuple=True)[0][inb]
            entries.append((idx, pid))

    idx = torch.cat([e[0] for e in entries])
    pid = torch.cat([e[1] for e in entries])
    zbuf.scatter_reduce_(0, idx, z[pid], reduce="amin")
    win = z[pid] <= zbuf[idx]

    img = torch.full((height * width, 3), bg, device=dev)
    win_cols = rgb[pid[win]]
    if color_space == "linearRGB":
        win_cols = linear_to_srgb(win_cols)
    img[idx[win]] = win_cols.clamp(0.0, 1.0)

    covered = torch.isfinite(zbuf)
    depth = torch.where(covered, zbuf, torch.zeros_like(zbuf)).view(height, width).cpu()
    alpha = covered.float().view(height, width).cpu()
    rgb_u8 = (img.view(height, width, 3) * 255.0).byte().cpu()
    return rgb_u8, depth, alpha


def get_anchor_indices(trajectory: Iterable) -> list[int]:
    """Select the 4 extreme trajectory viewpoints (leftmost, rightmost, bottommost, topmost)."""
    pts = np.array(
        [p.detach().cpu().numpy() if torch.is_tensor(p) else np.asarray(p) for p in trajectory]
    )
    pts = pts.reshape(len(pts), -1)
    indices = {
        int(np.argmin(pts[:, 0])),  # left
        int(np.argmax(pts[:, 0])),  # right
        int(np.argmin(pts[:, 1])),  # down
        int(np.argmax(pts[:, 1])),  # up
    }
    return sorted(indices)
