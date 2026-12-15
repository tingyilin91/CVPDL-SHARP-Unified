"""Laptop rerun 2026-12-15: FLUX Fill at full strength painted a new vase where the cup was, and
the back layer was lifted only on the reveal check's 6-pose grid, so it rendered as stripes.

- layer B (object removed) can come from a separate remover (LaMa) while FLUX keeps outpaint
- every pixel behind the object is lifted, not only the sampled reveal pixels
- coverage_report summarises gsplat alpha maps (the z-buffer hole map missed the streaks)
"""

import numpy as np

from demo_steps.canvas_inpaint import CanvasCompleter
from demo_steps.core import LayeredConfig, grid_dedup, run_layered_core
from demo_steps.coverage import coverage_report

from test_core_smoke import H, W, _fake_flux, _fake_sharp_scene


class _Recorder:
    def __init__(self, fill):
        self.calls, self.fill = [], fill

    def prepare(self, prompts):
        self.calls.append(("prepare", tuple(prompts)))

    def __call__(self, rgb, mask, prompt, seed):
        self.calls.append(("gen", prompt))
        out = rgb.copy()
        out[mask] = self.fill
        return out


def _run(remover=True, **cfg_kw):
    scene, layout, masks = _fake_sharp_scene()
    rgb = np.full((H, W, 3), 90, np.uint8)
    flux = _Recorder((90, 90, 90))
    lama = _Recorder((10, 200, 10))
    completer = CanvasCompleter(backend=flux, seeds=(0,), prefill=None, color_fix=False)
    rem = CanvasCompleter(backend=lama, seeds=(0,), prefill=None, color_fix=False) if remover else None
    res = run_layered_core(scene, rgb, layout, masks, completer, np.array([0.0, 0.0, 1.8]), gravity=None,
                           cfg=LayeredConfig(**cfg_kw), dedup_fn=grid_dedup, remover=rem)
    return res, flux, lama


def test_remover_fills_the_object_layer_and_flux_only_outpaints():
    res, flux, lama = _run()
    img_b = res.images["inpaint_B_object_removed"]
    mask_b = res.images["inpaint_B_mask"]
    assert (img_b[mask_b] == (10, 200, 10)).all()
    assert [k for k, _ in lama.calls] == ["gen"]
    gens = [p for k, p in flux.calls if k == "gen"]
    assert len(gens) == 1  # outpaint only
    assert flux.calls[0][0] == "prepare" and flux.calls[0][1] == tuple(gens)
    assert res.report["layer_B"]["removed_with"] == "remover"


def test_without_remover_flux_does_both():
    res, flux, _ = _run(remover=False)
    assert len([p for k, p in flux.calls if k == "gen"]) == 2
    assert res.report["layer_B"]["removed_with"] == "flux"


def test_back_layer_lifted_on_every_masked_pixel():
    res, *_ = _run()
    rep = res.report
    mask_b = res.images["inpaint_B_mask"]
    assert rep["layer_B"]["n_lifted"] == int(mask_b.sum())
    assert rep["layer_B"]["n_lifted"] > rep["revealed_px"]  # not just the sampled reveal pixels


def test_reveal_only_lifting_kept_for_ablation():
    res, *_ = _run(lift_whole_mask=False)
    assert res.report["layer_B"]["n_lifted"] == res.report["revealed_px"]


def test_coverage_report_counts_low_alpha():
    a = np.ones((10, 20))
    a[2:4, 5:9] = 0.2  # 8 px streak
    b = np.ones((10, 20))
    rep, maps = coverage_report({"-12": a, "+12": b}, thresh=0.5)
    assert rep["-12"]["low_alpha_px"] == 8 and rep["+12"]["low_alpha_px"] == 0
    assert abs(rep["-12"]["low_alpha_frac"] - 8 / 200) < 1e-9
    assert maps["-12"].dtype == np.uint8 and maps["-12"][2, 5] == round(0.2 * 255)
