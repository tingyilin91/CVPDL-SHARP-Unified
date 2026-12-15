"""'SHARP untouched, only fill what it lacks' (James, 2026-12-15, after the LaMa laptop run).

The LaMa run left a ghost cup (whole-object removal), and the per-pixel back layer shattered into
stripes at +-12 deg, while SHARP alone was clean except the frame-edge strip and thin edge streaks.
Minimal mode keeps every SHARP Gaussian as is, outpaints only the frame edge, and fills a thin
seam band on the near side of depth edges (LaMa on that band only, background depth, bigger splats).
"""

import numpy as np

from demo_steps import TAG_GENERATED
from demo_steps.camera_path import orbit_w2c
from demo_steps.canvas_inpaint import CanvasCompleter
from demo_steps.core import LayeredConfig, SceneArrays, grid_dedup, run_layered_core
from demo_steps.coverage import zero_view_diff
from demo_steps.geometry import intrinsics, pixel_grid, unproject, zbuffer_depth
from demo_steps.reveal import footprint_radius_px
from demo_steps.scene_parse import SceneItem, SceneLayout

W, H, F = 538, 359, 448.5  # the laptop's cup photo
BOX = (200, 100, 340, 300)
DOWN = np.array([0.0, 1.0, 0.0])


def _scene(z_front=1.0, z_wall=1.12, opacity=0.999, edge_ring=0, edge_opacity=0.5):
    K = intrinsics(F, W, H)
    uv = pixel_grid(H, W)
    u, v = uv[:, 0], uv[:, 1]
    front = (u >= BOX[0]) & (u < BOX[2]) & (v >= BOX[1]) & (v < BOX[3])
    z = np.where(front, z_front, z_wall)
    xyz = unproject(uv, z, K)
    n = len(xyz)
    rng = np.random.default_rng(0)
    sc = SceneArrays(xyz, np.full((n, 3), 0.6 * z[:, None] / F), np.tile([1.0, 0, 0, 0], (n, 1)),
                     rng.uniform(0, 1, (n, 3)), np.full(n, opacity), F, W, H)
    if edge_ring:  # semi-transparent splats along the object's outline, as SHARP has at soft edges
        r = edge_ring
        inner = (u >= BOX[0] + r) & (u < BOX[2] - r) & (v >= BOX[1] + r) & (v < BOX[3] - r)
        sc.opacities[front & ~inner] = edge_opacity
    layout = SceneLayout(items=[SceneItem("cup", "object", "cylinder", True, BOX), SceneItem("wall", "surface", "plane", True, (0, 0, W, H))],
                         edges={"left": "wall", "right": "wall", "top": "wall", "bottom": "table"}, background="a wall")
    return sc, layout, [front.reshape(H, W), (~front).reshape(H, W)], K


class _Rec:
    def __init__(self, fill):
        self.calls, self.fill = [], fill

    def prepare(self, prompts):
        self.calls.append(("prepare", tuple(prompts)))

    def __call__(self, rgb, mask, prompt, seed):
        self.calls.append(("gen", prompt, int(mask.sum())))
        out = rgb.copy()
        out[mask] = self.fill
        return out


MIN = dict(shape_depth=False, far_field=False, cut_rubber_sheet=False, back_layer=False, edge_band=False,
           seam_fill=True, gen_scale_mult=1.5, outpaint_smooth_px=7, outpaint_depth_bias=0.02, outpaint_edge_guard=True)


def _two_colour_rgb():
    """Object red, background blue: seam points must come out blue (background), never red."""
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = (30, 30, 200)
    rgb[BOX[1] : BOX[3], BOX[0] : BOX[2]] = (200, 30, 30)
    return rgb


def _run(cfg=None, rgb=None, **kw):
    sc, layout, masks, K = _scene(**kw)
    orig = SceneArrays(*(np.copy(getattr(sc, f)) for f in ("means", "scales", "quats", "colors", "opacities")), F, W, H)
    flux, lama = _Rec((90, 90, 90)), _Rec((10, 200, 10))
    res = run_layered_core(
        sc, np.full((H, W, 3), 90, np.uint8) if rgb is None else rgb, layout, masks,
        CanvasCompleter(backend=flux, seeds=(0,), prefill=None, color_fix=False), np.array([0.0, 0.0, 1.0]), None,
        LayeredConfig(**dict(MIN, **(cfg or {}))), dedup_fn=grid_dedup,
        remover=CanvasCompleter(backend=lama, seeds=(0,), prefill=None, color_fix=False),
    )
    return res, orig, K, flux, lama


def test_sharp_gaussians_untouched():
    res, orig, *_ = _run()
    n0 = len(orig.means)
    for f in ("means", "scales", "quats", "colors", "opacities"):
        assert np.array_equal(getattr(res.scene, f)[:n0], getattr(orig, f)), f
    assert (res.tags[:n0] == 0).all() and (res.tags[n0:] == TAG_GENERATED).all()
    assert res.report["n_added"] > 0


def test_zero_degree_view_identical_to_sharp():
    res, orig, K, *_ = _run()
    d_sharp = zbuffer_depth(orig.means, K, W, H, radius_px=footprint_radius_px(orig.means, orig.scales, F))
    d_ours = zbuffer_depth(res.scene.means, K, W, H, radius_px=footprint_radius_px(res.scene.means, res.scene.scales, F))
    assert np.array_equal(d_sharp, d_ours)


def test_seam_band_is_thin_and_on_the_near_side():
    res, *_ = _run()
    band = res.images["seam_band"]
    u0, v0, u1, v1 = BOX
    inside = np.zeros((H, W), bool)
    inside[v0:v1, u0:u1] = True
    assert band.any() and not (band & ~inside).any()
    w = res.report["seam"]["width_px"]
    assert 10 <= w <= 20
    assert not band[v0 + w + 1 : v1 - w - 1, u0 + w + 1 : u1 - w - 1].any()  # no whole-object removal


def test_seam_needs_no_model_and_flux_only_outpaints():
    """v4: seam colour comes from the background side, so LaMa is not called at all."""
    res, _, _, flux, lama = _run()
    assert not [c for c in lama.calls if c[0] == "gen"]
    assert res.report["seam"]["coloured_from"] == "background"
    assert len([c for c in flux.calls if c[0] == "gen"]) == 1


def test_seam_points_take_background_colour_not_the_object():
    """Laptop v3 video: seam points carried the cup's blue and the cork's beige at background depth (ghost cup)."""
    from demo_steps.layer_lift import srgb_to_linear

    res, orig, *_ = _run(rgb=_two_colour_rgb())
    n0, n = len(orig.means), res.report["seam"]["n_lifted"]
    assert n > 0
    c = res.scene.colors[n0 : n0 + n]
    blue = srgb_to_linear(np.array([30, 30, 200]) / 255.0)
    red = srgb_to_linear(np.array([200, 30, 30]) / 255.0)
    assert np.all(np.abs(c - blue).max(axis=1) < 0.02)
    assert np.all(np.abs(c - red).max(axis=1) > 0.3)
    chk = res.report["seam"]["color_check"]
    assert chk["d_to_bg"] < 5 and chk["d_to_fg"] > 200


def test_seam_depth_is_background_and_smooth():
    res, orig, K, *_ = _run()
    n_seam = res.report["seam"]["n_lifted"]
    n0 = len(orig.means)
    z = res.scene.means[n0 : n0 + n_seam, 2]
    assert n_seam == int(res.images["seam_band"].sum())
    assert np.all(z >= 1.12) and np.all(z < 1.12 * 1.05)


def test_no_cracks_at_the_path_ends():
    res, _, K, *_ = _run()
    r = footprint_radius_px(res.scene.means, res.scene.scales, F)
    for yaw in (-12.0, 12.0):
        d = zbuffer_depth(res.scene.means, K, W, H, w2c=orbit_w2c(np.array([0.0, 0.0, 1.0]), DOWN, yaw), radius_px=r)
        assert int((~np.isfinite(d)).sum()) == 0, yaw


def test_zero_view_diff():
    a = np.zeros((4, 5, 3), np.uint8)
    b = a.copy()
    b[1, 2] = (30, 0, 0)
    rep = zero_view_diff(a, b)
    assert rep["max_abs"] == 30 and rep["changed_px"] == 1 and abs(rep["mean_abs"] - 30 / 60) < 1e-9


def test_seam_skips_semi_transparent_sharp_splats():
    """Laptop: 19995 px changed at 0 deg where seam points showed through soft SHARP edges."""
    res, *_ = _run(edge_ring=2)
    band = res.images["seam_band"]
    u0, v0, u1, v1 = BOX
    soft = np.zeros((H, W), bool)
    soft[v0 : v1, u0 : u1] = True
    soft[v0 + 2 : v1 - 2, u0 + 2 : u1 - 2] = False
    near_soft = np.zeros((H, W), bool)
    near_soft[max(v0 - 3, 0) : v1 + 3, max(u0 - 3, 0) : u1 + 3] = True
    near_soft[v0 + 5 : v1 - 5, u0 + 5 : u1 - 5] = False
    assert band.any() and not (band & near_soft).any()
    seam = res.report["seam"]
    assert seam["kept_px"] == int(band.sum()) < seam["band_px"]
    assert seam["zero_view_est"]["leak_px"] == 0


def test_zero_view_leak_is_estimated_when_not_filtered():
    res, *_ = _run(cfg=dict(seam_min_alpha=0.0), opacity=0.9)
    est = res.report["seam"]["zero_view_est"]
    assert est["leak_px"] == res.report["seam"]["kept_px"] > 0
    assert 20 < est["max_leak_u8"] < 30  # (1 - 0.9) * 0.95 * 255


def test_oversized_band_is_flagged():
    res, *_ = _run(cfg=dict(seam_max_frac=0.001))
    assert any("seam" in w for w in res.report["warnings"])


def test_soft_edges_still_nearly_crack_free():
    res, orig, K, *_ = _run(edge_ring=2)
    holes = []
    for g in (res.scene, orig):
        r = footprint_radius_px(g.means, g.scales, F)
        d = zbuffer_depth(g.means, K, W, H, w2c=orbit_w2c(np.array([0.0, 0.0, 1.0]), DOWN, 12.0), radius_px=r)
        holes.append(int((~np.isfinite(d)).sum()))
    assert holes[0] < 0.005 * holes[1]  # a few px next to the soft outline, vs ~20k for SHARP alone


def test_border_softness_is_reported():
    res, *_ = _run(opacity=0.9)
    assert res.report["layer_A"]["border_soft_px"] > 0
    res, *_ = _run()
    assert res.report["layer_A"]["border_soft_px"] == 0


def test_outpaint_does_not_show_through_soft_frame_edges():
    """Laptop v3: changed_px_border 3840 at 0 deg (outpaint splats spilling into soft SHARP edges)."""
    res, *_ = _run(opacity=0.9)
    assert res.report["layer_A"]["border_soft_px"] > 0
    assert res.report["layer_A"]["zero_view_est"]["leak_px"] == 0
    off, *_ = _run(cfg=dict(outpaint_edge_guard=False), opacity=0.9)
    assert off.report["layer_A"]["zero_view_est"]["leak_px"] > 0


def test_outpaint_guard_keeps_the_path_ends_covered():
    res, orig, K, *_ = _run(opacity=0.9)
    r = footprint_radius_px(res.scene.means, res.scene.scales, F)
    for yaw in (-12.0, 12.0):
        d = zbuffer_depth(res.scene.means, K, W, H, w2c=orbit_w2c(np.array([0.0, 0.0, 1.0]), DOWN, yaw), radius_px=r)
        assert int((~np.isfinite(d)).sum()) < 0.01 * W * H, yaw
