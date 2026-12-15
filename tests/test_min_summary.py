"""The one-shot laptop script prints a short summary instead of logs (saves the laptop session's quota)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from min_summary import build_summary  # noqa: E402


def test_summary_has_the_numbers_to_judge(tmp_path):
    st = tmp_path / "stage2_layered"
    st.mkdir()
    (st / "coverage_gsplat.json").write_text(json.dumps({
        "SHARP": {"-12": {"low_alpha_px": 8693}, "+12": {"low_alpha_px": 4575}},
        "ours": {"-12": {"low_alpha_px": 517}, "+12": {"low_alpha_px": 239}},
        "zero_view_diff": {"mean_abs": 0.0, "max_abs": 0.0, "changed_px": 0, "changed_px_border": 0, "changed_px_seam": 0, "changed_px_other": 0},
    }))
    (st / "layered_report.json").write_text(json.dumps({
        "seam": {"width_px": 14, "band_px": 9000, "band_frac": 0.046, "kept_px": 8000, "n_lifted": 8000, "zero_view_est": {"leak_px": 0},
                 "coloured_from": "background", "color_check": {"seam_mean_rgb": [90, 90, 200], "d_to_bg": 3.1, "d_to_fg": 180.0}},
        "layer_A": {"n_lifted": 100, "border_soft_px": 3, "zero_view_est": {"leak_px": 0, "n_dropped": 12}}, "margins": {"left": 1}, "warnings": [],
    }))
    (tmp_path / "pytest.txt").write_text("....\n88 passed in 12.0s\n")
    text = build_summary(tmp_path, 0, 0, tmp_path / "pytest.txt", tmp_path / "run.log")
    for s in ("pytest=0 run=0", "88 passed", "SHARP: -12=8693, +12=4575", "ours: -12=517", "changed_px=0", "kept_px=8000",
              "border_soft_px=3", "warnings: none", "d_to_bg=3.1", "d_to_fg=180.0", "n_dropped': 12"):
        assert s in text, s
    assert len(text.splitlines()) <= 11


def test_summary_on_failure_shows_log_tail(tmp_path):
    (tmp_path / "stage2_layered").mkdir()
    (tmp_path / "pytest.txt").write_text("1 failed, 87 passed\n")
    assert "pytest=1 run=skipped" in build_summary(tmp_path, 1, None, tmp_path / "pytest.txt", tmp_path / "run.log")
    (tmp_path / "run.log").write_text("\n".join(f"line {i}" for i in range(50)) + "\nCUDA out of memory\n")
    text = build_summary(tmp_path, 0, 1, tmp_path / "pytest.txt", tmp_path / "run.log")
    assert "CUDA out of memory" in text and "line 10" not in text
