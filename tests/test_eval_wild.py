"""WildRGB-D small-angle eval (2026-12-15): SHARP vs the final minimal mode at ~5/12/30 deg.

The GPU parts (SHARP, the layered pipeline, gsplat, LPIPS/DISTS) run on the laptop; these tests
cover the scene list, resume after a crash, per-target scoring with a fake renderer, the table
and the +-12 deg still.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_wild_utils import compose_still, evaluate_targets, parse_scenes, run_scenes, summary_table  # noqa: E402


def test_parse_scenes_ranges_and_names():
    assert parse_scenes("16-25") == [f"scene_{i:03d}" for i in range(16, 26)]
    assert parse_scenes("scene_019, 25,30-31") == ["scene_019", "scene_025", "scene_030", "scene_031"]
    assert parse_scenes("16-17,16") == ["scene_016", "scene_017"]
    with pytest.raises(ValueError):
        parse_scenes("25-16")


def _fake_targets(scene_i):
    tg = []
    for a, off in ((5, 0.4), (12, -0.7), (30, 1.1)):
        if scene_i == 2 and a == 5:
            continue  # no frame near 5 deg in this scene
        tg.append(dict(target_angle=a, angle=a + off, fid=100 + a, rgb=np.full((8, 10, 3), 100, np.uint8)))
    return tg


def _fake_render(method, target):
    """SHARP gets further off with angle, final a little less; both cover the frame."""
    err = target["target_angle"] * (2 if method == "sharp" else 1)
    return np.clip(target["rgb"].astype(int) + err, 0, 255).astype(np.uint8), np.ones(target["rgb"].shape[:2], bool)


def _fake_score(pred, covered, gt):
    d = float(np.abs(pred.astype(float) - gt.astype(float)).mean())
    return dict(lpips=d / 100.0, dists=d / 200.0, psnr=40.0 - d, ssim=1.0 - d / 100.0, coverage=float(covered.mean()))


def test_evaluate_targets_keeps_the_actual_angle_and_scores_every_method():
    recs = evaluate_targets(_fake_targets(0), ["sharp", "demo"], _fake_render, {"full_frame": _fake_score})
    assert [r["target_angle"] for r in recs] == [5, 12, 30]
    assert [r["angle"] for r in recs] == [5.4, 11.3, 31.1]
    assert recs[1]["full_frame"]["sharp"]["lpips"] == pytest.approx(0.24)
    assert recs[1]["full_frame"]["demo"]["lpips"] == pytest.approx(0.12)
    assert set(recs[0]) >= {"target_angle", "angle", "fid", "full_frame"}


def test_run_scenes_resumes_after_a_crash(tmp_path):
    path = tmp_path / "results.json"
    scenes = ["scene_016", "scene_017", "scene_018", "scene_019"]
    calls = []

    def process(scene):
        calls.append(scene)
        if scene == "scene_018":
            raise SystemExit("killed")  # a hard crash: nothing after it runs in this process
        return dict(targets=[], seconds=1.0)

    with pytest.raises(SystemExit):
        run_scenes(scenes, path, process)
    assert list(json.loads(path.read_text())) == ["scene_016", "scene_017"]  # saved after every scene

    calls.clear()
    res = run_scenes(scenes, path, lambda s: (calls.append(s), dict(targets=[], seconds=1.0))[1])
    assert calls == ["scene_018", "scene_019"]  # finished scenes are not run again
    assert list(res) == scenes


def test_run_scenes_records_a_failed_scene_and_goes_on(tmp_path):
    path = tmp_path / "results.json"

    def process(scene):
        if scene == "scene_017":
            raise RuntimeError("CUDA out of memory")
        return dict(targets=[], seconds=1.0)

    res = run_scenes(["scene_016", "scene_017", "scene_018"], path, process)
    assert list(res) == ["scene_016", "scene_018"]
    err = json.loads((tmp_path / "errors.json").read_text())
    assert "out of memory" in err["scene_017"]
    # the next run retries it and clears the error
    res = run_scenes(["scene_016", "scene_017", "scene_018"], path, lambda s: dict(targets=[], seconds=1.0))
    assert list(res) == ["scene_016", "scene_018", "scene_017"]
    assert json.loads((tmp_path / "errors.json").read_text()) == {}


def _results():
    out = {}
    for i in range(3):
        recs = evaluate_targets(_fake_targets(i), ["sharp", "demo"], _fake_render, {"full_frame": _fake_score})
        out[f"scene_{16 + i:03d}"] = dict(targets=recs, seconds=300.0 + i)
    return out


def test_summary_table_rows_and_mean_std():
    text = summary_table(_results(), ["sharp", "demo"], [5, 12, 30], labels={"sharp": "SHARP", "demo": "final"})
    lines = text.splitlines()
    rows = [ln for ln in lines if ln.startswith("scene_")]
    assert len(rows) == 2 * (3 * 3 - 1)  # scene x angle x method, scene_018 has no 5 deg frame
    assert any(ln.startswith("scene_016") and " 5 " in ln and "5.4" in ln and "SHARP" in ln for ln in rows)
    mean_12 = [ln for ln in lines if ln.startswith("mean") and " 12 " in ln and "final" in ln]
    assert len(mean_12) == 1 and "0.120±0.000" in mean_12[0] and "n=3" in mean_12[0]
    mean_5 = [ln for ln in lines if ln.startswith("mean") and " 5 " in ln and "SHARP" in ln]
    assert "n=2" in mean_5[0]
    delta = [ln for ln in lines if "final-SHARP" in ln and " 30 " in ln]
    assert len(delta) == 1 and "-0.300" in delta[0] and "better 3/3" in delta[0]
    assert any("missing" in ln and "scene_018" in ln and "5" in ln for ln in lines)
    assert any("LPIPS" in ln and "DISTS" in ln and "PSNR" in ln for ln in lines)


def test_summary_std_is_the_sample_std():
    res = _results()
    res["scene_016"]["targets"][1]["full_frame"]["demo"]["lpips"] = 0.18  # 12 deg: 0.18, 0.12, 0.12
    text = summary_table(res, ["sharp", "demo"], [5, 12, 30], labels={"sharp": "SHARP", "demo": "final"})
    line = [ln for ln in text.splitlines() if ln.startswith("mean") and " 12 " in ln and "final" in ln][0]
    assert f"0.140±{np.std([0.18, 0.12, 0.12], ddof=1):.3f}" in line


def test_compose_still_lays_out_methods_by_yaw():
    imgs = {("SHARP", -12.0): np.zeros((6, 8, 3), np.uint8), ("SHARP", 12.0): np.full((6, 8, 3), 50, np.uint8),
            ("final", -12.0): np.full((6, 8, 3), 100, np.uint8), ("final", 12.0): np.full((6, 8, 3), 150, np.uint8)}
    out = compose_still(imgs, ["SHARP", "final"], [-12.0, 12.0], labels=False)
    assert out.shape == (12, 16, 3)
    assert out[0, 0, 0] == 0 and out[0, 8, 0] == 50 and out[6, 0, 0] == 100 and out[6, 8, 0] == 150


def test_laptop_script_settings():
    p = Path(__file__).resolve().parents[1] / "scripts" / "run_eval_wild.cmd"
    raw = p.read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")  # CRLF only, for cmd.exe
    text = raw.decode()
    for line in ('set "DATA=data\\wildrgbd"', 'set "SCENES=16-25"', 'set "ANGLES=5,12,30"'):
        assert line in text
    assert "eval_wild_min.py --preset demo-8gb-min" in text and "--summary-only" in text
