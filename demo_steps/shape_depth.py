"""Step 3: shape-based depth fix, applied per whole surface.

Every move happens along the source camera's rays (x, y, z all scaled by the same factor),
so the source view's pixels never change; Gaussian sizes scale by the same factor so their
pixel footprint is unchanged too.
  - disc objects: ellipse fit on the mask outline -> exact perspective disc normal
  - planes / boxes / buildings: RANSAC plane on the surface's front points
  - far field (sky, distant mountains, horizon): pushed far away so it only moves with rotation
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ellipse:
    cx: float
    cy: float
    a: float  # semi-axis along `theta`
    b: float
    theta: float  # radians


def fit_ellipse(uv: np.ndarray) -> Ellipse:
    """Direct least-squares ellipse fit (Fitzgibbon et al. 1999, Halir-Flusser form)."""
    uv = np.asarray(uv, dtype=np.float64)
    mu = uv.mean(0)
    s = uv.std() + 1e-12
    x, y = (uv[:, 0] - mu[0]) / s, (uv[:, 1] - mu[1]) / s
    D1 = np.stack([x * x, x * y, y * y], 1)
    D2 = np.stack([x, y, np.ones_like(x)], 1)
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2] / 2.0, -M[1], M[0] / 2.0])
    _, vecs = np.linalg.eig(M)
    vecs = np.real(vecs)
    cond = 4 * vecs[0] * vecs[2] - vecs[1] ** 2
    a1 = vecs[:, np.argmax(cond)]
    A, B, C = a1
    Dd, Ee, Ff = T @ a1
    # undo normalisation: conic in (x', y') with x' = (u - mu)/s
    Cn = np.array([[A, B / 2, Dd / 2], [B / 2, C, Ee / 2], [Dd / 2, Ee / 2, Ff]])
    Tn = np.array([[1 / s, 0, -mu[0] / s], [0, 1 / s, -mu[1] / s], [0, 0, 1]])
    return _ellipse_from_conic(Tn.T @ Cn @ Tn)


def _ellipse_from_conic(C: np.ndarray) -> Ellipse:
    A, B2, D2 = C[0, 0], C[0, 1], C[0, 2]
    Cc, E2, F = C[1, 1], C[1, 2], C[2, 2]
    Q = np.array([[A, B2], [B2, Cc]])
    centre = np.linalg.solve(Q, -np.array([D2, E2]))
    k = -(F + np.array([D2, E2]) @ centre)
    vals, vecs = np.linalg.eigh(Q / k)
    axes = 1.0 / np.sqrt(np.abs(vals))
    theta = float(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return Ellipse(float(centre[0]), float(centre[1]), float(axes[0]), float(axes[1]), theta)


def ellipse_conic(e: Ellipse) -> np.ndarray:
    """3x3 symmetric conic matrix C with [u v 1] C [u v 1]^T = 0 on the ellipse (normalised to |C| scale 1)."""
    c, s = np.cos(e.theta), np.sin(e.theta)
    R = np.array([[c, -s], [s, c]])
    Q = R @ np.diag([1 / e.a**2, 1 / e.b**2]) @ R.T
    ctr = np.array([e.cx, e.cy])
    C = np.zeros((3, 3))
    C[:2, :2] = Q
    C[:2, 2] = C[2, :2] = -Q @ ctr
    C[2, 2] = ctr @ Q @ ctr - 1.0
    return C / np.abs(C).max()


def disc_normal_candidates(C: np.ndarray, K: np.ndarray) -> list[np.ndarray]:
    """The two disc normals consistent with image conic C (perspective circle pose).

    The ellipse back-projects to an oblique cone x^T Q x = 0 with Q = K^T C K. With eigenvalues
    l1 >= l2 > 0 > l3 the circle's plane normal is +-sqrt((l1-l2)/(l1-l3)) e1 + sqrt((l2-l3)/(l1-l3)) e3.
    Normals are returned facing the camera (n . ray_to_centre < 0).
    """
    Q = K.T @ C @ K
    vals, vecs = np.linalg.eigh(Q)
    if (vals > 0).sum() == 1:  # make two eigenvalues positive
        vals, vecs = -vals[::-1], vecs[:, ::-1]
    order = np.argsort(-vals)
    l1, l2, l3 = vals[order]
    e1, e3 = vecs[:, order[0]], vecs[:, order[2]]
    a = np.sqrt(max(l1 - l2, 0.0) / (l1 - l3))
    b = np.sqrt(max(l2 - l3, 0.0) / (l1 - l3))
    centre_ray = e3 if e3[2] > 0 else -e3  # cone axis is close to e3
    out = []
    for sgn in (1.0, -1.0):
        n = sgn * a * e1 + b * e3
        n /= np.linalg.norm(n)
        if n @ centre_ray > 0:
            n = -n
        out.append(n)
    return out


def choose_normal(candidates: list[np.ndarray], prior: np.ndarray | None) -> np.ndarray:
    """Pick the candidate closest (up to sign) to a prior direction, e.g. 'up' for upright objects."""
    if prior is None:
        return candidates[0]
    p = prior / np.linalg.norm(prior)
    return max(candidates, key=lambda n: abs(float(n @ p)))


def fit_plane_ransac(
    pts: np.ndarray, thresh: float, iters: int = 300, seed: int = 0, min_inlier_frac: float = 0.0
) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC plane n.p + d = 0 (unit n), refined by least squares on inliers."""
    pts = np.asarray(pts, dtype=np.float64)
    rng = np.random.default_rng(seed)
    best = None
    if len(pts) < 3:
        raise ValueError("need >= 3 points for a plane")
    for _ in range(iters):
        p = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        d = -n @ p[0]
        inl = np.abs(pts @ n + d) < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < max(3, min_inlier_frac * len(pts)):
        raise ValueError("RANSAC found no plane")
    q = pts[best]
    c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][-1]  # full U would be N x N
    d = -n @ c
    inl = np.abs(pts @ n + d) < thresh
    if n[2] > 0:  # face the camera, consistent sign
        n, d = -n, -d
    return n, float(d), inl


def plane_offset_for_normal(pts: np.ndarray, normal: np.ndarray) -> float:
    """Robust plane offset for a fixed normal: d = -median(n . p)."""
    n = normal / np.linalg.norm(normal)
    return float(-np.median(pts @ n))


def snap_to_plane_along_rays(
    xyz: np.ndarray, scales: np.ndarray, normal: np.ndarray, d: float, max_rel_change: float = 0.3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move each point along its source ray onto plane n.p + d = 0.

    Points whose depth would change by more than `max_rel_change` (relative) stay put.
    Returns (new_xyz, new_scales, ratio) where ratio is the per-point depth factor applied (1 = unchanged).
    """
    n = normal / np.linalg.norm(normal)
    xyz = np.asarray(xyz, dtype=np.float64)
    denom = xyz @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = -d / denom  # p' = ratio * p lies on the plane
    ok = np.isfinite(ratio) & (ratio > 0) & (np.abs(ratio - 1.0) <= max_rel_change + 1e-12)
    ratio = np.where(ok, ratio, 1.0)
    return xyz * ratio[:, None], np.asarray(scales) * ratio[:, None], ratio


def scale_surface(xyz: np.ndarray, scales: np.ndarray, factor: float) -> tuple[np.ndarray, np.ndarray]:
    """Move/scale a whole surface together along rays (source view unchanged)."""
    return np.asarray(xyz) * factor, np.asarray(scales) * factor


def push_to_far(xyz: np.ndarray, scales: np.ndarray, far_depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Far-field layer: place every point at depth `far_depth` along its ray."""
    xyz = np.asarray(xyz, dtype=np.float64)
    ratio = far_depth / np.maximum(xyz[:, 2], 1e-9)
    return xyz * ratio[:, None], np.asarray(scales) * ratio[:, None]
