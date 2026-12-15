import numpy as np

from demo_steps.geometry import intrinsics, pixel_grid, project, unproject
from demo_steps.layer_lift import enforce_behind, extrapolate_canvas_depth, fill_back_depth, lift_pixels

W, H, F = 64, 48, 60.0
K = intrinsics(F, W, H)


def test_fill_back_depth_recovers_slanted_background():
    u = np.arange(W)[None, :].repeat(H, 0).astype(float)
    bg = 3.0 + 0.01 * u
    depth = bg.copy()
    hole = np.zeros((H, W), bool)
    hole[10:30, 20:40] = True
    depth[hole] = 1.0  # foreground object in front
    filled = fill_back_depth(depth, hole)
    assert np.allclose(filled[hole], bg[hole], atol=1e-9)
    assert np.array_equal(filled[~hole], depth[~hole])


def test_enforce_behind_never_nearer():
    gen = np.array([1.0, 5.0, 2.9])
    behind = np.array([3.0, 3.0, 3.0])
    assert np.array_equal(enforce_behind(gen, behind), [3.0, 5.0, 3.0])


def test_lift_one_gaussian_per_pixel_on_its_ray():
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[..., 0] = 255
    depth = np.full((H, W), 2.0)
    mask = np.zeros((H, W), bool)
    mask[5:15, 7:19] = True
    g = lift_pixels(rgb, depth, mask, K, scale_mult=0.6)
    assert len(g["means"]) == mask.sum()
    uv, z = project(g["means"], K)
    vs, us = np.nonzero(mask)
    assert np.allclose(uv, np.stack([us, vs], 1)) and np.allclose(z, 2.0)
    assert np.allclose(g["scales"], 0.6 * 2.0 / F)
    assert np.allclose(g["colors"], [[1.0, 0.0, 0.0]])  # sRGB 255 -> linear 1.0
    assert g["quats"].shape == (mask.sum(), 4) and np.allclose(g["quats"][:, 0], 1.0)


def test_canvas_depth_extrapolates_plane():
    n = np.array([0.2, -0.3, -1.0])
    n /= np.linalg.norm(n)
    d = 3.0
    uv = pixel_grid(H, W)
    from demo_steps.geometry import pixel_rays

    r = pixel_rays(uv, K)
    z = -d / (r @ n)
    depth = z.reshape(H, W)
    margins = dict(left=5, right=6, top=3, bottom=4)
    canvas, Kc = extrapolate_canvas_depth(depth, margins, K)
    assert canvas.shape == (H + 7, W + 11)
    assert np.allclose(canvas[3 : 3 + H, 5 : 5 + W], depth)
    cuv = pixel_grid(*canvas.shape)
    zc = -d / (pixel_rays(cuv, Kc) @ n)
    assert np.allclose(canvas.ravel(), zc, rtol=1e-6)


def test_fill_back_depth_handles_rows_with_nothing_known():
    depth = np.full((H, W), 4.0)
    hole = np.zeros((H, W), bool)
    hole[:10] = True  # e.g. sky rows with no near points at all
    depth[hole] = np.inf
    filled = fill_back_depth(depth, hole)
    assert np.isfinite(filled).all() and np.allclose(filled[hole], 4.0)
