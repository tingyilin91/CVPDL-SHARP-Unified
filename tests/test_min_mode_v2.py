"""Minimal mode, second laptop run (2026-12-15): the seam band covered 78% of the cup photo.

seam_band took any smooth slope (the table) for a depth edge, and the band leaked through SHARP's
semi-transparent splats at 0 deg (19995 px changed). Edges must be real jumps, the band stays within
width_px of them, an oversized band is flagged, and seam points sit only where SHARP is opaque at 0 deg.
"""

import numpy as np

from demo_steps.geometry import intrinsics, pixel_grid, unproject
from demo_steps.seam_fill import band_warning, depth_jumps, front_alpha, seam_band

W, H, F = 538, 359, 448.5
BASE = 2 * 1.0 * np.sin(np.radians(12) / 2)  # orbit baseline at pivot depth 1, +-12 deg


def _tilted(a=0.0, b=1.2, c=0.25):
    """Table-like plane: inverse depth is affine in the image, depth runs ~0.6 (bottom) .. 3.2 (top)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    inv = c + b * (v / H) + a * (u / W)
    return 1.0 / inv


def test_tilted_plane_has_no_seam():
    d = _tilted()
    assert not depth_jumps(d, F, BASE).any()
    band, bg, w = seam_band(d, F, BASE)
    assert not band.any() and w == 0


def test_step_on_a_slope_gives_band_only_at_the_step():
    d = _tilted()
    box = (200, 100, 340, 300)
    d[box[1] : box[3], box[0] : box[2]] = 0.5 * d[box[1] : box[3], box[0] : box[2]]  # object twice as close
    band, bg, w = seam_band(d, F, BASE)
    assert band.any() and w <= 20
    inside = np.zeros((H, W), bool)
    inside[box[1] : box[3], box[0] : box[2]] = True
    assert not (band & ~inside).any()  # near side only, never on the table
    core = np.zeros((H, W), bool)
    core[box[1] + w + 2 : box[3] - w - 2, box[0] + w + 2 : box[2] - w - 2] = True
    assert not (band & core).any()
    assert band.sum() < 0.15 * H * W
    ok = band & np.isfinite(bg)
    assert np.all(bg[ok] > d[ok] * 1.5)  # background depth, not the object's


def test_width_cap_on_a_large_gap():
    d = np.full((H, W), 3.0)
    d[100:300, 200:340] = 0.4  # parallax far beyond 20 px
    band, _, w = seam_band(d, F, BASE, max_px=20)
    assert w == 20
    rows, cols = np.nonzero(band)
    dist = np.minimum.reduce([cols - 200, 339 - cols, rows - 100, 299 - rows])
    assert dist.max() <= 20


def test_band_warning():
    small = np.zeros((H, W), bool)
    small[:10] = True
    big = np.zeros((H, W), bool)
    big[: H // 2] = True
    assert band_warning(small, 0.15) is None
    assert "15%" in band_warning(big, 0.15)


def test_front_alpha_counts_only_points_in_front():
    K = intrinsics(F, W, H)
    uv = pixel_grid(H, W)
    xyz = unproject(uv, np.full(len(uv), 1.0), K)
    op = np.full(len(uv), 0.5)
    limit = np.full((H, W), 2.0)
    a = front_alpha(np.r_[xyz, xyz], np.r_[op, op], K, W, H, limit)
    assert np.allclose(a, 0.75)  # two layers of 0.5
    assert np.allclose(front_alpha(xyz, op, K, W, H, np.full((H, W), 0.9)), 0.0)  # behind the limit


def test_zero_view_change_split_by_region():
    from demo_steps.coverage import zero_view_regions

    a = np.zeros((40, 50, 3), np.uint8)
    b = a.copy()
    b[1, 20] = 9  # frame border
    b[20, 20] = 9  # next to the seam
    b[30, 40] = 9  # elsewhere
    seam = np.zeros((40, 50), bool)
    seam[18, 18] = True
    rep = zero_view_regions(a, b, seam, border_px=4, seam_pad=4)
    assert rep == dict(changed_px_border=1, changed_px_seam=1, changed_px_other=1)


def _cup_photo_depth(noise=0.0, speckle=0.0, seed=0):
    """Laptop-size stand-in for the cup photo: wall, sloping table, cylinder cup standing on it, cork on top."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.full((H, W), 2.5)
    t = v >= 140
    inv = 1 / 2.5 + (1.0 - 1 / 2.5) * (v - 140) / (300 - 140)  # table: 2.5 at v=140, 1.0 under the cup's base
    d[t] = 1.0 / inv[t]
    x = (u - 270) / 70.0
    cup = (np.abs(x) < 1) & (v >= 100) & (v < 300)
    d[cup] = 1.0 - 0.07 * np.sqrt(np.clip(1 - x[cup] ** 2, 0, 1))  # cylinder, nearest in the middle
    cork = (np.abs(u - 270) < 22) & (v >= 72) & (v < 100)
    d[cork] = 0.95
    rng = np.random.default_rng(seed)
    d = d * (1 + noise * rng.standard_normal((H, W)))
    sp = rng.random((H, W)) < speckle
    d[sp] = d[sp] * rng.uniform(1.1, 1.5, int(sp.sum()))  # single back splats peeking through, as in the z-buffer
    return d, cup | cork


def test_cup_photo_band_stays_small_with_noise():
    """Laptop v2 run: band_frac 0.43 on the cup photo (noise and single back splats read as edges)."""
    for noise, speckle in ((0.0, 0.0), (0.015, 0.0), (0.0, 0.03), (0.03, 0.05)):
        d, obj = _cup_photo_depth(noise, speckle)
        band, _, w = seam_band(d, F, BASE)
        assert 0.02 < band.mean() < 0.10, (noise, speckle, band.mean())
        assert (band & ~obj).mean() < 0.01, (noise, speckle)  # the table and wall stay out
        assert w <= 20


def test_band_width_follows_each_edge():
    d = np.full((H, W), 1.12)
    d[100:300, 60:160] = 1.0  # small step: ~10 px parallax -> ~12 px band
    d[100:300, 360:460] = 0.4  # big step -> capped width
    band, _, w = seam_band(d, F, BASE, min_px=10, max_px=20)
    assert w == 20
    assert band[150:250, 60 + 5].any()
    assert not band[100 + 14 : 300 - 14, 60 + 14 : 160 - 14].any()  # the small step's band stays ~12 px
    assert band[150:250, 360 + 15].any()  # the big step's band reaches further
