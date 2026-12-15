"""Step 4: camera path — pivot on the subject, horizontal arc about the gravity axis, fixed +-12 deg.

The source camera (identity pose) is rotated rigidly about the line through `pivot` along the
gravity direction, so the subject stays at the same screen position and turns as a whole.
With gravity = camera +y (OpenCV "down") and a pivot on the optical axis this equals the
repo's existing `make_orbit_w2c(pivot, yaw)`.
"""

from __future__ import annotations

import math

import numpy as np

CAMERA_DOWN = np.array([0.0, 1.0, 0.0])


def axis_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Right-handed rotation about `axis` (Rodrigues)."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    a = math.radians(angle_deg)
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * (Kx @ Kx)


def orbit_w2c(pivot: np.ndarray, gravity_down: np.ndarray, yaw_deg: float) -> np.ndarray:
    """4x4 OpenCV world-to-camera for the source camera orbited by `yaw_deg` about the gravity axis."""
    p = np.asarray(pivot, dtype=np.float64)
    R = axis_rotation(gravity_down, yaw_deg)
    centre = p + R @ (-p)
    r_c2w = R  # source camera orientation is identity
    w2c = np.eye(4)
    w2c[:3, :3] = r_c2w.T
    w2c[:3, 3] = -(r_c2w.T @ centre)
    return w2c


def orbit_yaws(max_deg: float = 12.0, n: int = 6) -> list[float]:
    """Symmetric yaws in [-max, max] without 0 (n is rounded up to even)."""
    half = max(1, int(math.ceil(n / 2)))
    pos = [max_deg * (i + 1) / half for i in range(half)]
    return sorted([-y for y in pos] + pos)


def orbit_poses(pivot: np.ndarray, gravity_down: np.ndarray, max_deg: float = 12.0, n: int = 6) -> list[tuple[float, np.ndarray]]:
    return [(y, orbit_w2c(pivot, gravity_down, y)) for y in orbit_yaws(max_deg, n)]


def gravity_or_default(g: np.ndarray | None) -> np.ndarray:
    """Use an estimated gravity ('down' in camera coords) if given, else the camera's own +y axis."""
    if g is None:
        return CAMERA_DOWN.copy()
    g = np.asarray(g, dtype=np.float64)
    n = np.linalg.norm(g)
    if not np.isfinite(n) or n < 1e-8:
        return CAMERA_DOWN.copy()
    g = g / n
    return g if g[1] >= 0 else -g  # 'down' should point roughly along +y in OpenCV


def video_w2c(pivot: np.ndarray, gravity_down: np.ndarray | None, yaw_deg: float) -> np.ndarray:
    """Pose for the orbit video: the same gravity-axis arc that step 6 predicted reveals for.

    The repo's `make_orbit_w2c` turns about the camera's own y axis, which differs from the
    planned path on photos taken from above, so the video could show unplanned holes.
    """
    return orbit_w2c(pivot, gravity_or_default(gravity_down), yaw_deg)
