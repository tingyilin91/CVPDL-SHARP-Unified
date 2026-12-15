import numpy as np

from demo_steps.geometry import intrinsics, pixel_grid, project, unproject
from demo_steps.rubber_sheet import cut_rubber_sheet, orbit_baseline, parallax_px

W, H, F = 64, 48, 60.0
K = intrinsics(F, W, H)


def _two_layer_scene():
    uv = pixel_grid(H, W)
    z = np.where(uv[:, 0] < 32, 1.0, 3.0)
    xyz = unproject(uv, z, K)
    scales = np.full((len(uv), 3), 0.004)
    # SHARP-style rubber sheet: Gaussians at intermediate depth spanning the seam
    seam = pixel_grid(H, W)
    seam = seam[(seam[:, 0] >= 31) & (seam[:, 0] <= 33)]
    bxyz = unproject(seam, np.full(len(seam), 2.0), K)
    bscl = np.full((len(seam), 3), 0.2)
    return np.r_[xyz, bxyz], np.r_[scales, bscl], len(uv)


def test_parallax_and_baseline():
    assert np.isclose(parallax_px(1.0, 3.0, 60.0, 0.1), 60 * 0.1 * (1 - 1 / 3))
    assert np.isclose(orbit_baseline(np.array([0, 0, 2.0]), 12.0), 2 * 2.0 * np.sin(np.radians(6)))


def test_bridge_points_snap_to_foreground_and_are_capped():
    xyz, scales, n_base = _two_layer_scene()
    new_xyz, new_scales, cut = cut_rubber_sheet(xyz, scales, K, W, H, baseline=0.1, window=3, cap_px=2.0)
    bridge = np.arange(n_base, len(xyz))
    assert set(bridge).issubset(set(cut.tolist()))
    assert np.allclose(new_xyz[bridge, 2], 1.0, atol=1e-6)
    uv0, _ = project(xyz, K)
    uv1, _ = project(new_xyz, K)
    assert np.abs(uv1 - uv0).max() < 1e-6  # source view unchanged
    assert (new_scales[bridge].max(axis=1) <= 2.0 * new_xyz[bridge, 2] / F + 1e-9).all()


def test_points_away_from_discontinuity_untouched():
    xyz, scales, n_base = _two_layer_scene()
    new_xyz, new_scales, _ = cut_rubber_sheet(xyz, scales, K, W, H, baseline=0.1, window=3, cap_px=2.0)
    u = project(xyz[:n_base], K)[0][:, 0]
    far = (u < 26) | (u > 38)
    assert np.array_equal(new_xyz[:n_base][far], xyz[:n_base][far])
    assert np.array_equal(new_scales[:n_base][far], scales[:n_base][far])
    bg = u >= 32  # background-side points are never pulled forward
    assert np.array_equal(new_xyz[:n_base][bg], xyz[:n_base][bg])


def test_small_parallax_means_no_cut():
    xyz, scales, _ = _two_layer_scene()
    new_xyz, _, cut = cut_rubber_sheet(xyz, scales, K, W, H, baseline=0.01, window=3, min_shift_px=1.0)
    assert len(cut) == 0 and np.array_equal(new_xyz, xyz)  # shift 0.4 px < 1 px
