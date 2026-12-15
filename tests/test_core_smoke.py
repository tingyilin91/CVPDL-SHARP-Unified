"""CPU smoke test: fake SHARP scene + fake VLM layout + fake FLUX, through steps 3-8."""

import numpy as np

from demo_steps import TAG_FAR_FIELD, TAG_G0, TAG_GENERATED
from demo_steps.canvas_inpaint import CanvasCompleter
from demo_steps.core import LayeredConfig, SceneArrays, grid_dedup, run_layered_core
from demo_steps.geometry import intrinsics, pixel_grid, project, unproject
from demo_steps.scene_parse import SceneItem, SceneLayout

W, H, F = 96, 72, 90.0


def _fake_sharp_scene():
    K = intrinsics(F, W, H)
    uv = pixel_grid(H, W)
    u, v = uv[:, 0], uv[:, 1]
    sky = v < 12
    obj = (u >= 36) & (u < 60) & (v >= 30) & (v < 60)
    rng = np.random.default_rng(0)
    z = np.where(obj, 1.5 + rng.normal(0, 0.01, len(u)), 4.0)  # noisy object front, flat wall
    z = np.where(sky, 6.0, z)
    xyz = unproject(uv, z, K)
    n = len(xyz)
    scene = SceneArrays(
        means=xyz,
        scales=np.full((n, 3), 0.6 * z[:, None] / F),
        quats=np.tile([1.0, 0, 0, 0], (n, 1)),
        colors=np.full((n, 3), 0.3),
        opacities=np.full(n, 0.9),
        f_px=F,
        width=W,
        height=H,
    )
    masks = [obj.reshape(H, W), sky.reshape(H, W), (~obj & ~sky).reshape(H, W)]
    layout = SceneLayout(
        items=[
            SceneItem("box", "object", "box", True, (36, 30, 60, 60)),
            SceneItem("sky", "far", "plane", False, (0, 0, W, 12)),
            SceneItem("wall", "surface", "plane", True, (0, 12, W, H)),
        ],
        edges={"left": "wall", "right": "wall", "top": "sky", "bottom": "floor"},
        background="a plain grey wall",
    )
    return scene, layout, masks


def _fake_flux(rgb, mask, prompt, seed):
    out = rgb.copy()
    out[mask] = (90, 90, 90) if seed == 1 else (250, 0, 0)
    return out


def test_layered_core_end_to_end_on_cpu():
    scene, layout, masks = _fake_sharp_scene()
    n0 = len(scene.means)
    uv0, _ = project(scene.means, scene.K)
    rgb = np.full((H, W, 3), 90, np.uint8)
    completer = CanvasCompleter(backend=_fake_flux, seeds=(0, 1), prefill=None)
    pivot = np.array([0.0, 0.0, 1.8])
    res = run_layered_core(scene, rgb, layout, masks, completer, pivot, gravity=None, cfg=LayeredConfig(), dedup_fn=grid_dedup)
    rep = res.report

    # original points keep their source-view pixels (only moved along rays)
    uv1, _ = project(res.scene.means[:n0], scene.K)
    assert np.abs(uv1 - uv0).max() < 1e-6
    # far field: sky pushed far and tagged
    assert rep["far_field"]["n"] == masks[1].sum()
    assert (res.tags[:n0][masks[1].ravel()] == TAG_FAR_FIELD).all()
    # rubber sheet + reveal + margins happened
    assert rep["revealed_px"] > 0 and rep["revealed_px"] < rep["object_px"]
    assert rep["margins"]["left"] > 0 and rep["margins"]["right"] > 0
    # both generated layers: the seed with matching colour wins
    assert rep["layer_B"]["chosen_seed"] == 1 and rep["layer_A"]["chosen_seed"] == 1
    added = res.tags[n0:]
    assert len(added) == rep["n_added"] > 0 and set(np.unique(added)) <= {TAG_GENERATED, TAG_FAR_FIELD}
    # outpainted sky beyond the top edge continues the far field
    ga_tags = added[rep["layer_B"]["n_lifted"] :]
    assert (ga_tags == TAG_FAR_FIELD).any() and (ga_tags == TAG_GENERATED).any()
    # back layer: generated points behind the object are never nearer than the wall behind it
    gb = res.scene.means[n0 : n0 + rep["layer_B"]["n_lifted"]]
    assert (gb[:, 2] >= 1.5 * 1.02 - 1e-9).all() and np.allclose(gb[:, 2], 4.0, rtol=0.05)
    # arrays stay consistent
    for a in (res.scene.scales, res.scene.quats, res.scene.colors):
        assert len(a) == len(res.scene.means)
    assert len(res.scene.opacities) == len(res.tags) == len(res.scene.means)


def test_switches_turn_steps_off():
    scene, layout, masks = _fake_sharp_scene()
    means0 = scene.means.copy()
    cfg = LayeredConfig(shape_depth=False, far_field=False, cut_rubber_sheet=False, back_layer=False, outpaint=False)
    res = run_layered_core(scene, np.zeros((H, W, 3), np.uint8), layout, masks, None, np.array([0, 0, 1.8]), cfg=cfg)
    assert np.array_equal(res.scene.means, means0) and (res.tags == TAG_G0).all()
    assert "far_field" not in res.report and "rubber_sheet" not in res.report


def test_grid_dedup_drops_near_duplicates():
    ex = np.array([[0.0, 0.0, 1.0]])
    cand = np.array([[0.001, 0.0, 1.0], [5.0, 5.0, 5.0]])
    assert grid_dedup(ex, cand, 0.01).tolist() == [False, True]


class _RecordingFlux:
    """Records the order of calls: all prompts must be known before the first generation,
    so T5 can encode them on the CPU once and be freed before FLUX's transformer loads."""

    def __init__(self):
        self.calls = []

    def prepare(self, prompts):
        self.calls.append(("prepare", tuple(prompts)))

    def __call__(self, rgb, mask, prompt, seed):
        self.calls.append(("gen", prompt))
        return _fake_flux(rgb, mask, prompt, seed)


def test_prompts_prepared_before_first_generation():
    scene, layout, masks = _fake_sharp_scene()
    rgb = np.full((H, W, 3), 90, np.uint8)
    flux = _RecordingFlux()
    completer = CanvasCompleter(backend=flux, seeds=(0, 1), prefill=None)
    run_layered_core(scene, rgb, layout, masks, completer, np.array([0.0, 0.0, 1.8]), gravity=None, cfg=LayeredConfig(), dedup_fn=grid_dedup)
    assert flux.calls[0][0] == "prepare"
    gen_prompts = {p for kind, p in flux.calls if kind == "gen"}
    assert gen_prompts == set(flux.calls[0][1]) and len(gen_prompts) == 2
    assert [k for k, _ in flux.calls].count("prepare") == 1
