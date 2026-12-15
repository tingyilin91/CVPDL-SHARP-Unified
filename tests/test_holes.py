"""Regression tests for disocclusion holes seen on the RTX 3070 laptop run (2026-12-15).

That run lifted only 3992 of 9569 revealed back-layer pixels: the 3% dedup removed the rest,
so the band the camera reveals first stayed empty. SHARP_DEMO step 8 merges generated pixels
directly. These tests render the end poses of the +-12 deg path and count uncovered pixels.
"""

import numpy as np

from demo_steps.camera_path import orbit_poses, orbit_w2c, video_w2c
from demo_steps.canvas_inpaint import CanvasCompleter
from demo_steps.core import LayeredConfig, SceneArrays, grid_dedup, run_layered_core
from demo_steps.geometry import intrinsics, local_min_max, pixel_grid, unproject, zbuffer_depth
from demo_steps.reveal import footprint_radius_px
from demo_steps.scene_parse import SceneItem, SceneLayout

W, H, F = 200, 134, 167.0  # same f/W as the laptop input (538 px, f 448.5)
BOX = (75, 37, 125, 112)  # u0, v0, u1, v1


def _scene(z_front: float, z_wall: float, kind: str):
    K = intrinsics(F, W, H)
    uv = pixel_grid(H, W)
    u, v = uv[:, 0], uv[:, 1]
    front = (u >= BOX[0]) & (u < BOX[2]) & (v >= BOX[1]) & (v < BOX[3])
    z = np.where(front, z_front, z_wall)
    xyz = unproject(uv, z, K)
    n = len(xyz)
    sc = SceneArrays(
        means=xyz,
        scales=np.full((n, 3), 0.6 * z[:, None] / F),
        quats=np.tile([1.0, 0, 0, 0], (n, 1)),
        colors=np.full((n, 3), 0.3),
        opacities=np.full(n, 0.9),
        f_px=F,
        width=W,
        height=H,
    )
    masks = [front.reshape(H, W), (~front).reshape(H, W)]
    layout = SceneLayout(
        items=[SceneItem("thing", kind, "box", True, BOX), SceneItem("wall", "surface", "plane", True, (0, 0, W, H))],
        edges={},
        background="a plain grey wall",
    )
    return sc, layout, masks, K


def _flux(rgb, mask, prompt, seed):
    return rgb.copy()


def _run(z_front, z_wall, kind="object", **cfg_kw):
    sc, layout, masks, K = _scene(z_front, z_wall, kind)
    pivot = np.array([0.0, 0.0, z_front])
    cfg = LayeredConfig(**cfg_kw)
    completer = CanvasCompleter(backend=_flux, seeds=(0,), prefill=None)
    rgb = np.full((H, W, 3), 90, np.uint8)
    res = run_layered_core(sc, rgb, layout, masks, completer, pivot, gravity=None, cfg=cfg, dedup_fn=grid_dedup)
    return res, K, pivot, cfg


def _interior_holes(scene, K, pivot, cfg):
    """Uncovered pixels at the two end poses, away from the outpainted frame border."""
    r = footprint_radius_px(scene.means, scene.scales, F)
    out = []
    for yaw in (-cfg.orbit_deg, cfg.orbit_deg):
        d = zbuffer_depth(scene.means, K, W, H, w2c=orbit_w2c(pivot, np.array([0.0, 1.0, 0.0]), yaw), radius_px=r)
        out.append(int((~np.isfinite(d[10:-10, 20:-20])).sum()))
    return out


def test_back_layer_is_not_deduped_by_default():
    res, K, pivot, cfg = _run(1.0, 1.2)  # object close to the wall: the laptop's cup in front of corks
    assert res.report["layer_B"]["n_dedup_dropped"] == 0
    assert res.report["layer_B"]["n_lifted"] == int(res.images["inpaint_B_mask"].sum())  # whole mask, none dropped
    assert _interior_holes(res.scene, K, pivot, cfg) == [0, 0]


def test_dedup_switch_still_drops_for_ablation():
    res, *_ = _run(1.0, 1.2, dedup_generated=True)
    assert res.report["layer_B"]["n_dedup_dropped"] > 0


def test_occluder_not_labelled_object_is_filled():
    # Qwen may call a foreground thing a surface; its disocclusion must still be filled
    res, K, pivot, cfg = _run(1.0, 1.6, kind="surface")
    assert res.report["edge_band"]["revealed_px"] > 0
    assert _interior_holes(res.scene, K, pivot, cfg) == [0, 0]


def test_edge_band_lies_on_the_near_side():
    res, *_ = _run(1.0, 1.6, kind="surface")
    band = res.images["edge_band"]
    u0, v0, u1, v1 = BOX
    inside = np.zeros((H, W), bool)
    inside[v0:v1, u0:u1] = True
    assert band.any() and not (band & ~inside).any()


def test_diagnostics_are_written():
    res, *_ = _run(1.0, 1.6)
    for key in ("holes_yaw-12", "holes_yaw+12", "rubber_cut", "revealed_mask", "edge_band"):
        assert key in res.images, key
    assert set(res.report["holes_px"]) == {"-12", "+12"}
    assert all(v >= 0 for v in res.report["holes_px"].values())


def test_video_uses_the_reveal_path():
    pivot = np.array([0.1, -0.2, 1.5])
    g = np.array([0.0, 0.9, 0.44])  # photo taken from above: gravity tilted
    g = g / np.linalg.norm(g)
    for yaw, w2c in orbit_poses(pivot, g, 12.0, 6):
        assert np.allclose(video_w2c(pivot, g, yaw), w2c)
    assert np.allclose(video_w2c(pivot, None, 7.0), orbit_w2c(pivot, np.array([0.0, 1.0, 0.0]), 7.0))


def test_local_min_max_matches_brute_force():
    rng = np.random.default_rng(1)
    d = rng.uniform(1, 5, (23, 31))
    d[rng.random(d.shape) < 0.2] = np.inf
    for r in (1, 4):
        lo, hi = local_min_max(d, r)
        for y in range(d.shape[0]):
            for x in range(d.shape[1]):
                win = d[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
                fin = win[np.isfinite(win)]
                assert lo[y, x] == (fin.min() if fin.size else np.inf)
                assert hi[y, x] == (fin.max() if fin.size else -np.inf)


def _floor_scene(w=538, h=359, f=448.5):
    """Laptop-sized frame: a cup in front of a floor that recedes towards the top."""
    K = intrinsics(f, w, h)
    uv = pixel_grid(h, w)
    u, v = uv[:, 0], uv[:, 1]
    box = (200, 100, 340, 300)
    front = (u >= box[0]) & (u < box[2]) & (v >= box[1]) & (v < box[3])
    z = np.where(front, 1.0, 0.9 + (h - v) / h * 1.2)
    xyz = unproject(uv, z, K)
    n = len(xyz)
    sc = SceneArrays(xyz, np.full((n, 3), 0.6 * z[:, None] / f), np.tile([1.0, 0, 0, 0], (n, 1)),
                     np.full((n, 3), 0.3), np.full(n, 0.9), f, w, h)
    layout = SceneLayout(items=[SceneItem("cup", "object", "cylinder", True, box), SceneItem("floor", "surface", "plane", True, (0, 0, w, h))],
                         edges={}, background="a wooden floor")
    return sc, layout, [front.reshape(h, w), (~front).reshape(h, w)]


def _border_holes(pct):
    sc, layout, masks = _floor_scene()
    h, w = masks[0].shape
    cfg = LayeredConfig(outpaint_depth_pct=pct)
    completer = CanvasCompleter(backend=_flux, seeds=(0,), prefill=None)
    rgb = np.full((h, w, 3), 90, np.uint8)
    res = run_layered_core(sc, rgb, layout, masks, completer, np.array([0.0, 0.0, 1.0]), None, cfg, dedup_fn=grid_dedup)
    border = np.ones((h, w), bool)
    border[10:-10, 10:-10] = False
    return sum(int((res.images[k] & border).sum()) for k in ("holes_yaw-12", "holes_yaw+12"))


def test_outpaint_margin_covers_the_farthest_edge():
    assert _border_holes(50.0) > 0  # the old median edge depth leaves the far side of the frame open
    assert _border_holes(95.0) == 0
