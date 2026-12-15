import numpy as np

from demo_steps.geometry import intrinsics, project
from demo_steps.shape_depth import (
    choose_normal,
    disc_normal_candidates,
    ellipse_conic,
    fit_ellipse,
    fit_plane_ransac,
    plane_offset_for_normal,
    push_to_far,
    snap_to_plane_along_rays,
)

K = intrinsics(500.0, 640, 480)


def _angle_deg(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1)))


def _circle(center, normal, radius, n=240):
    normal = normal / np.linalg.norm(normal)
    t1 = np.cross(normal, [1.0, 0.0, 0.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(normal, t1)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return center + radius * (np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2)


def test_fit_ellipse_recovers_axis_aligned_ellipse():
    th = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    uv = np.stack([320 + 80 * np.cos(th), 200 + 30 * np.sin(th)], axis=1)
    e = fit_ellipse(uv)
    assert abs(e.cx - 320) < 1e-6 and abs(e.cy - 200) < 1e-6
    assert abs(max(e.a, e.b) - 80) < 1e-6 and abs(min(e.a, e.b) - 30) < 1e-6
    C = ellipse_conic(e)
    h = np.c_[uv, np.ones(len(uv))]
    assert np.abs(np.einsum("ni,ij,nj->n", h, C, h)).max() < 1e-6


def test_disc_normal_from_perspective_ellipse_within_2deg():
    n_true = np.array([0.0, -0.8, -0.6])  # table-top disc seen from above, normal toward camera
    pts = _circle(np.array([0.1, 0.15, 2.0]), n_true, 0.2)
    uv, _ = project(pts, K)
    cands = disc_normal_candidates(ellipse_conic(fit_ellipse(uv)), K)
    assert min(_angle_deg(c, n_true) for c in cands) < 2.0
    best = choose_normal(cands, prior=np.array([0.0, -1.0, 0.0]))  # upright: normal close to "up"
    assert _angle_deg(best, n_true) < 2.0


def test_ransac_plane_with_30pct_outliers():
    rng = np.random.default_rng(0)
    n = np.array([0.1, -0.9, -0.3])
    n /= np.linalg.norm(n)
    d = 1.5
    xy = rng.uniform(-1, 1, size=(700, 2))
    z = -(d + n[0] * xy[:, 0] + n[1] * xy[:, 1]) / n[2]
    inl = np.c_[xy, z]
    out = rng.uniform(-1, 4, size=(300, 3))
    normal, off, mask = fit_plane_ransac(np.r_[inl, out], thresh=0.01, iters=400, seed=1)
    assert _angle_deg(normal, n) < 0.5
    assert mask[:700].mean() > 0.99 and mask[700:].mean() < 0.1
    assert abs(abs(off) - d) < 1e-2


def test_snap_to_plane_keeps_source_view_pixels():
    rng = np.random.default_rng(2)
    n = np.array([0.0, -0.8, -0.6])
    uv = rng.uniform([100, 100], [500, 400], size=(500, 2))
    noisy_z = rng.uniform(2.0, 2.6, size=500)
    from demo_steps.geometry import unproject

    xyz = unproject(uv, noisy_z, K)
    scales = np.full((500, 3), 0.01)
    d = plane_offset_for_normal(xyz, n)
    new_xyz, new_scales, ratio = snap_to_plane_along_rays(xyz, scales, n, d, max_rel_change=1.0)
    uv2, _ = project(new_xyz, K)
    assert np.abs(uv2 - uv).max() < 1e-4
    assert np.abs(new_xyz @ (n / np.linalg.norm(n)) + d).max() < 1e-9
    # Gaussian sizes follow depth so the pixel footprint is unchanged
    assert np.allclose(new_scales[:, 0] / new_xyz[:, 2], scales[:, 0] / xyz[:, 2])


def test_snap_respects_max_relative_change():
    xyz = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 4.0]])
    n = np.array([0.0, 0.0, -1.0])
    new_xyz, _, ratio = snap_to_plane_along_rays(xyz, np.ones((2, 3)), n, 2.0, max_rel_change=0.5)
    # plane z=2: first point would move 100% (> 50%) so it stays; second moves 50% -> allowed
    assert np.allclose(new_xyz[0], xyz[0]) and np.allclose(new_xyz[1], [0, 0, 2.0])


def test_far_field_keeps_pixels_and_has_tiny_parallax():
    rng = np.random.default_rng(3)
    from demo_steps.geometry import unproject

    uv = rng.uniform([0, 0], [640, 100], size=(200, 2))
    xyz = unproject(uv, rng.uniform(3, 6, size=200), K)
    scales = np.full((200, 3), 0.02)
    far_xyz, far_scales = push_to_far(xyz, scales, far_depth=500.0)
    uv2, z2 = project(far_xyz, K)
    assert np.abs(uv2 - uv).max() < 1e-6 and np.allclose(z2, 500.0)
    w2c = np.eye(4)
    w2c[0, 3] = -0.2  # camera moved 0.2 to the right
    uv3, _ = project(far_xyz, K, w2c)
    assert np.abs(uv3 - uv2).max() < 0.5
    assert np.allclose(far_scales[:, 0] / 500.0, scales[:, 0] / xyz[:, 2])


def test_fit_plane_ransac_many_points_no_n_by_n_alloc():
    # Real scenes give ~200k table points; a full SVD would allocate an N x N matrix (hundreds of GiB).
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, (200_000, 2))
    pts = np.c_[xy, 0.5 * xy[:, 0] + 2.0 + rng.normal(0, 1e-3, len(xy))]
    normal, _, mask = fit_plane_ransac(pts, thresh=0.01, iters=50, seed=0)
    n = np.array([0.5, 0.0, -1.0]) / np.sqrt(1.25)
    assert abs(abs(normal @ n) - 1) < 1e-4 and mask.mean() > 0.99


def test_plane_fit_many_points_does_not_build_n_by_n():
    # 5070 Ti run: 188k table points made svd allocate an N x N matrix (263 GiB).
    rng = np.random.default_rng(0)
    n = 200_000
    xy = rng.uniform(-1, 1, size=(n, 2))
    pts = np.c_[xy[:, 0], np.full(n, 0.5), 2.0 + xy[:, 1]] + rng.normal(0, 1e-3, size=(n, 3))
    nrm, d, inl = fit_plane_ransac(pts, thresh=0.01, iters=20)
    assert abs(abs(nrm[1]) - 1.0) < 1e-3
    assert inl.mean() > 0.99
