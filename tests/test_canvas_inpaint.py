import numpy as np

from demo_steps.canvas_inpaint import CanvasCompleter, make_outpaint_canvas, match_color_stats, seam_score


def _ref():
    img = np.zeros((40, 60, 3), np.uint8)
    img[...] = (100, 150, 200)
    mask = np.zeros((40, 60), bool)
    mask[10:30, 20:40] = True
    return img, mask


def test_seam_prefers_matching_colour():
    img, mask = _ref()
    good, bad = img.copy(), img.copy()
    good[mask] = (102, 148, 201)
    bad[mask] = (10, 240, 30)
    assert seam_score(good, img, mask) < seam_score(bad, img, mask)


def test_completer_picks_best_seed_and_keeps_known_pixels():
    img, mask = _ref()

    def backend(rgb, m, prompt, seed):
        out = rgb.copy()
        out[m] = (100, 150, 200) if seed == 7 else (0, 0, 0)
        out[0, 0] = (1, 2, 3)  # backends may touch unmasked pixels; completer must restore them
        return out

    comp = CanvasCompleter(backend=backend, seeds=(1, 7), prefill=lambda rgb, m: rgb)
    out, info = comp.complete(img, mask, prompt="wall")
    assert info["chosen_seed"] == 7
    assert np.array_equal(out[~mask], img[~mask])


def test_outpaint_canvas_layout():
    img, _ = _ref()
    canvas, m = make_outpaint_canvas(img, dict(left=3, right=4, top=2, bottom=1))
    assert canvas.shape == (43, 67, 3)
    assert np.array_equal(canvas[2:42, 3:63], img) and not m[2:42, 3:63].any() and m.sum() == 43 * 67 - 40 * 60


def test_colour_stats_match_surrounding_band():
    img, mask = _ref()
    cand = img.copy()
    cand[mask] = (130, 180, 230)
    fixed = match_color_stats(cand, img, mask, band=4)
    assert np.abs(fixed[mask].astype(float).mean(0) - [100, 150, 200]).max() < 1.5
