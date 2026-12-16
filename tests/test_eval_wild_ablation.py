"""eval-wild v2 (2026-12-16): common-coverage metric, final+dedup ablation row, rerun of scenes that
lack the new numbers, and failure messages that name where the error was raised (scene_024 failed
with a bare 'KeyError: None')."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_wild_utils import (  # noqa: E402
    composite_outside, dedup_counts, dedup_report, evaluate_targets, masked_psnr, run_scenes, scene_done, summary_table,
)

METHODS = ["sharp", "demo", "dedup"]
LABELS = {"sharp": "SHARP", "demo": "final", "dedup": "final+dedup"}


def _targets():
    return [dict(target_angle=a, angle=a, fid=a, rgb=np.full((4, 6, 3), 100, np.uint8)) for a in (5, 12, 30)]


def _render(method, t):
    """SHARP misses the right two columns, final covers all, dedup misses the top row."""
    cov = np.ones((4, 6), bool)
    if method == "sharp":
        cov[:, 4:] = False
    if method == "dedup":
        cov[0] = False
    rgb = np.where(cov[..., None], 100 + t["target_angle"] * (2 if method == "sharp" else 1), 0)
    return rgb.astype(np.uint8), cov


def _score(pred, covered, gt):
    d = float(np.abs(pred.astype(float) - gt.astype(float)).mean())
    return dict(lpips=d / 100.0, dists=d / 200.0, psnr=40.0 - d, coverage=float(covered.mean()))


def test_common_scope_uses_pixels_sharp_and_final_both_cover():
    seen = []

    def common(pred, mask, gt):
        seen.append(mask.copy())
        return _score(np.where(mask[..., None], pred, gt), mask, gt)

    recs = evaluate_targets(_targets(), METHODS, _render, {"full_frame": _score}, common=("sharp", "demo"), common_scorer=common)
    want = np.ones((4, 6), bool)
    want[:, 4:] = False
    assert all((m == want).all() for m in seen) and len(seen) == 9  # same mask for all three methods
    r = recs[1]
    assert r["common"]["demo"]["coverage"] == pytest.approx(16 / 24)
    assert r["common"]["sharp"]["lpips"] == pytest.approx(0.24 * 16 / 24)  # holes no longer count
    assert r["full_frame"]["sharp"]["lpips"] > r["common"]["sharp"]["lpips"]


def test_composite_and_masked_psnr():
    gt = np.full((2, 3, 3), 50, np.uint8)
    pred = np.zeros((2, 3, 3), np.uint8)
    pred[0] = 60
    mask = np.zeros((2, 3), bool)
    mask[0] = True
    comp = composite_outside(pred, gt, mask)
    assert (comp[0] == 60).all() and (comp[1] == 50).all()
    assert masked_psnr(pred, gt, mask) == pytest.approx(10 * np.log10(255.0 ** 2 / 100.0))
    assert masked_psnr(pred, gt, np.zeros((2, 3), bool)) is None


def test_old_results_are_redone_and_complete_ones_skipped(tmp_path):
    path = tmp_path / "results.json"
    full = dict(targets=evaluate_targets(_targets(), METHODS, _render, {"full_frame": _score}, common=("sharp", "demo"),
                                         common_scorer=lambda p, m, g: _score(p, m, g)), dedup=dict(total=5), seconds=1.0)
    old = dict(targets=evaluate_targets(_targets(), ["sharp", "demo"], _render, {"full_frame": _score}), seconds=1.0)
    path.write_text(json.dumps({"s/a": full, "s/b": old}))
    done = scene_done(METHODS, scopes=("full_frame", "common"))
    assert done(full) and not done(old)
    assert done(dict(targets=[], seconds=1.0, note="no target frames"))  # nothing to redo
    calls = []
    run_scenes(["s/a", "s/b", "s/c"], path, lambda s: (calls.append(s), full)[1], done=done)
    assert calls == ["s/b", "s/c"]


def test_failure_message_names_where_it_was_raised(tmp_path):
    def inner():
        return {}[None]

    def process(scene):
        return inner()

    run_scenes(["s/x"], tmp_path / "results.json", process, log=lambda *_: None)
    err = json.loads((tmp_path / "errors.json").read_text())["s/x"]
    assert err.startswith("KeyError: None") and "test_eval_wild_ablation.py" in err and "inner" in err


def test_dedup_counts_from_the_layered_report():
    rep = {"layer_B": {"n_lifted": 70, "n_dedup_dropped": 30}, "seam": {"n_lifted": 20, "n_dedup_dropped": 3},
           "layer_A": {"n_lifted": 900, "n_dedup_dropped": 100}}
    assert dedup_counts(rep) == dict(total=133, generated=1123, frac=pytest.approx(133 / 1123), layer_B=30, seam=3, layer_A=100)
    assert dedup_counts({"layer_A": {"n_lifted": 10}}) == dict(total=0, generated=10, frac=0.0, layer_A=0)


def test_summary_has_both_scopes_two_diffs_and_dedup_line():
    res = {}
    for i in range(2):
        recs = evaluate_targets(_targets(), METHODS, _render, {"full_frame": _score}, common=("sharp", "demo"),
                                common_scorer=lambda p, m, g: _score(np.where(m[..., None], p, g), m, g))
        res[f"scenes/scene_{16 + i:03d}"] = dict(targets=recs, dedup=dict(total=100 + i, generated=1000, frac=0.1 + i / 1000), seconds=10.0)
    pairs = [("demo", "sharp"), ("dedup", "demo")]
    text = summary_table(res, METHODS, [5, 12, 30], labels=LABELS, diffs=pairs) + "\n" + \
        summary_table(res, METHODS, [5, 12, 30], labels=LABELS, scope="common", diffs=pairs, rows=False)
    lines = text.splitlines()
    assert any("common" in ln and "LPIPS" in ln for ln in lines)
    assert sum(1 for ln in lines if "final-SHARP" in ln) == 6 and sum(1 for ln in lines if "final+dedup-final" in ln) == 6
    assert sum(1 for ln in lines if ln.startswith("scene_016")) == 9  # per-scene rows only in the full-frame table
    rep = dedup_report(res)
    assert "final+dedup" in rep and "dropped" in rep and "100" in rep and "101" in rep


def test_laptop_eval_wires_the_new_parts():
    src = (Path(__file__).resolve().parents[1] / "eval_wild_min.py").read_text(encoding="utf-8")
    assert 'METHODS = ["sharp", "demo", "dedup"]' in src
    assert "dataclasses.replace(layered_cfg, dedup_generated=True)" in src
    assert 'common=("sharp", "demo"), common_scorer=score_common' in src
    assert 'scene_done(methods, scopes=("full_frame", "common"))' in src
    assert "scene_layout.json" in src  # the dedup run reuses final's scene parse
