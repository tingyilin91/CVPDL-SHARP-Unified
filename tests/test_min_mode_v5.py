"""v5: seam colours (laptop v4 run, 2026-12-15).

v4 still drew cup-blue and cork-beige seam points at +12 deg (d_to_bg 224, d_to_fg 10.4).
Cause, reproduced here: SHARP's soft outline makes the 0-deg alpha filter drop the band's outer
pixels, the colour spread could only travel through the kept pixels, never reached them, and the
fallback kept the original (object) colour. Also guarded: SHARP's depth edge can sit a few px
inside the object's colour outline, so the first "far" pixels still show the object.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from demo_steps.canvas_inpaint import CanvasCompleter
from demo_steps.core import LayeredConfig, grid_dedup, run_layered_core
from demo_steps.seam_fill import background_colour_fill, colour_reference
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from test_min_mode import BOX, MIN, H, W, _Rec, _scene  # noqa: E402

RED, BLUE = (200, 30, 30), (30, 30, 200)


def _rgb(grow=0):
    """Object red, background blue; the red outline is `grow` px larger than the depth box (< 0: smaller)."""
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = BLUE
    rgb[BOX[1] - grow : BOX[3] + grow, BOX[0] - grow : BOX[2] + grow] = RED
    return rgb


def _colour_box_mask(grow):
    m = np.zeros((H, W), bool)
    m[BOX[1] - grow : BOX[3] + grow, BOX[0] - grow : BOX[2] + grow] = True
    return m


def _run(rgb, cfg=None, mask_grow=None, **kw):
    sc, layout, masks, K = _scene(**kw)
    if mask_grow is not None:  # SAM follows the colour outline, not SHARP's depth edge
        m = _colour_box_mask(mask_grow)
        masks = [m, ~m]
    res = run_layered_core(
        sc, rgb, layout, masks,
        CanvasCompleter(backend=_Rec((90, 90, 90)), seeds=(0,), prefill=None, color_fix=False), np.array([0.0, 0.0, 1.0]), None,
        LayeredConfig(**dict(MIN, **(cfg or {}))), dedup_fn=grid_dedup,
        remover=CanvasCompleter(backend=_Rec((10, 200, 10)), seeds=(0,), prefill=None, color_fix=False),
    )
    return res


def _lifted_seam_colours(res):
    s = res.report["seam"]
    img = res.images["inpaint_seam"]
    assert s["n_lifted"] > 0
    return s, img


def _frac_near(img, mask, colour, tol=30):
    px = img[mask].astype(np.int64)
    return float((np.abs(px - np.array(colour)).max(axis=1) <= tol).mean())


def test_soft_outline_seam_is_background_not_object():
    """The v4 laptop failure: kept pixels sit behind a dropped soft outline."""
    res = _run(_rgb(), edge_ring=2)
    s, img = _lifted_seam_colours(res)
    raw = res.images["seam_band_raw"]
    kept = res.images["seam_band"]
    assert kept.sum() < raw.sum()  # the outline really was filtered out
    cc = s["color_check"]
    assert cc["d_to_bg"] < 20 and cc["d_to_fg"] > 150, cc
    assert s["n_unreached"] == 0


@pytest.mark.parametrize("grow", [3, 4, 5])
def test_colour_outline_wider_than_depth_edge_backoff_alone(grow):
    """Depth edge 3-5 px inside the red outline, no help from the masks: backoff must skip the red rim."""
    res = _run(_rgb(grow), cfg=dict(seam_ref_mask_px=-1))
    s, img = _lifted_seam_colours(res)
    assert s["color_check"]["d_to_bg"] < 20, s["color_check"]
    assert s["color_check"]["d_to_fg"] > 150, s["color_check"]


@pytest.mark.parametrize("grow", [3, 5])
def test_colour_outline_wider_than_depth_edge_mask_alone(grow):
    """Same misalignment, no backoff: the object mask (colour outline) keeps the red rim out."""
    res = _run(_rgb(grow), cfg=dict(seam_ref_backoff_px=0), mask_grow=grow)
    s, _ = _lifted_seam_colours(res)
    assert s["color_check"]["d_to_bg"] < 20 and s["color_check"]["d_to_fg"] > 150, s["color_check"]


def test_without_backoff_and_masks_the_rim_leaks_red():
    """Control: the misalignment really is a failure mode when both guards are off."""
    res = _run(_rgb(5), cfg=dict(seam_ref_backoff_px=0, seam_ref_mask_px=-1))
    cc = res.report["seam"]["color_check"]
    assert cc["d_to_bg"] > 60, cc


def test_colour_outline_inside_depth_edge_still_background():
    res = _run(_rgb(-4), mask_grow=-4)
    s, _ = _lifted_seam_colours(res)
    assert s["color_check"]["d_to_bg"] < 20, s["color_check"]


def test_unreached_band_pixels_are_dropped_not_kept_as_object_colour():
    band = np.zeros((40, 40), bool)
    band[10:20, 10:20] = True
    ref = np.zeros_like(band)  # nothing to take colours from
    rgb = np.full((40, 40, 3), RED, np.uint8)
    out, coloured = background_colour_fill(rgb, band, ref, steps=30)
    assert not coloured.any()
    res = _run(_rgb(), cfg=dict(seam_ref_mask_px=400))  # masks swallow every far-side pixel
    s = res.report["seam"]
    assert s["colour_ref_px"] == 0 and s["n_lifted"] == 0 and s["n_unreached"] > 0


def test_colour_spreads_through_the_raw_band_to_isolated_pixels():
    band_raw = np.zeros((30, 30), bool)
    band_raw[:, 10:20] = True
    kept = np.zeros_like(band_raw)
    kept[:, 16:20] = True  # far from the reference, cut off by dropped pixels
    ref = np.zeros_like(band_raw)
    ref[:, 2:8] = True
    rgb = np.zeros((30, 30, 3), np.uint8)
    rgb[:, :10] = BLUE
    rgb[:, 10:] = RED
    _, coloured_v4 = background_colour_fill(rgb, kept, ref, steps=40)
    assert not coloured_v4.any()  # v4 behaviour: never reached
    out, coloured = background_colour_fill(rgb, kept, ref, steps=40, through=band_raw | (~ref & ~kept))
    assert coloured[kept].all() and (out[kept] == BLUE).all()


def test_colour_reference_backoff_and_mask():
    ref = np.zeros((30, 30), bool)
    ref[:, :12] = True
    edges = np.zeros_like(ref)
    edges[:, 12] = True
    obj = np.zeros_like(ref)
    obj[:, 13:] = True
    r = colour_reference(ref, edges, None, backoff_px=4, mask_px=0)
    assert r[:, :8].all() and not r[:, 8:].any()
    r = colour_reference(ref, edges, obj, backoff_px=0, mask_px=6)
    assert r[:, :7].all() and not r[:, 7:].any()


def test_summary_prints_reference_pixels(tmp_path):
    import json

    from min_summary import build_summary

    st = tmp_path / "stage2_layered"
    st.mkdir()
    (st / "layered_report.json").write_text(json.dumps(dict(seam=dict(
        band_px=10, kept_px=5, n_lifted=4, coloured_from="background", ref_px=900, colour_ref_px=600, n_unreached=1,
        color_check=dict(seam_mean_rgb=[1, 2, 3], d_to_bg=5.0, d_to_fg=200.0)))))
    text = build_summary(tmp_path, 0, 0, tmp_path / "p.txt", tmp_path / "r.log")
    assert "ref_px=900" in text and "colour_ref_px=600" in text and "n_unreached=1" in text
