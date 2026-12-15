import math

import numpy as np

from demo_steps.camera_path import orbit_poses, orbit_w2c
from demo_steps.geometry import intrinsics, project


def _reference_make_orbit_w2c(pivot, yaw_deg):
    """numpy copy of cvpdl_utils.make_orbit_w2c (pitch=0) for comparison."""
    ay = math.radians(yaw_deg)
    cy, sy = math.cos(ay), math.sin(ay)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cam = pivot + ry @ (-pivot)
    fwd = (pivot - cam) / np.linalg.norm(pivot - cam)
    right = np.cross([0, 1.0, 0], fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r_c2w = np.stack([right, down, fwd], axis=1)
    w2c = np.eye(4)
    w2c[:3, :3] = r_c2w.T
    w2c[:3, 3] = -(r_c2w.T @ cam)
    return w2c


def test_matches_existing_orbit_when_gravity_is_camera_y():
    pivot = np.array([0.0, 0.0, 2.5])
    for yaw in (-12, -5, 7, 12):
        assert np.allclose(orbit_w2c(pivot, np.array([0, 1.0, 0]), yaw), _reference_make_orbit_w2c(pivot, yaw), atol=1e-9)


def test_tilted_gravity_horizontal_arc_and_pivot_fixed():
    pivot = np.array([0.3, 0.2, 3.0])
    g = np.array([0.0, 0.9, 0.35])  # camera pitched down
    g /= np.linalg.norm(g)
    K = intrinsics(500, 640, 480)
    uv0, _ = project(pivot[None], K)
    for yaw, w2c in orbit_poses(pivot, g, max_deg=12, n=7):
        R, t = w2c[:3, :3], w2c[:3, 3]
        c = -R.T @ t
        assert abs(np.linalg.norm(c - pivot) - np.linalg.norm(pivot)) < 1e-9  # on circle around pivot
        assert abs((c - pivot) @ g - (-pivot) @ g) < 1e-9  # height along gravity unchanged
        uv, _ = project(pivot[None], K, w2c)
        assert np.abs(uv - uv0).max() < 1e-6  # subject stays put on screen
    yaws = [y for y, _ in orbit_poses(pivot, g, max_deg=12, n=7)]
    assert min(yaws) == -12 and max(yaws) == 12 and 0 not in yaws
