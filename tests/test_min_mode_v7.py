"""v7 (laptop v6 run, 2026-12-15): keep A+B's streak removal and hole coverage, lose the cork blobs.

Laptop v6 at +12 deg, border-strip holes: no seam 299, A 186, A+B 186. A and A+B are equal, so
removing off-frame Gaussians opens no holes; the 113 px are closed by seam points. The seam also
draws dark blobs where nothing was missing. v7 keeps a seam point only where the scene without
seam points has a hole somewhere on the orbit, and the pipeline reports where the holes are.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from demo_steps.alpha_render import alpha_map  # noqa: E402
from demo_steps.camera_path import orbit_w2c  # noqa: E402
from demo_steps.core import variant_keep  # noqa: E402
from demo_steps.coverage import hole_location  # noqa: E402
from demo_steps.geometry import intrinsics  # noqa: E402
from test_min_mode import BOX, F, H, W  # noqa: E402
from test_min_mode_v6 import DOWN, _render, _run_v6, _tiny  # noqa: E402

TARGET = dict(seam_target=True)
PIV = np.array([0.0, 0.0, 1.0])


def test_alpha_map_matches_the_splat_renderer():
    means, scales, quats, colors, opac, K, kinds, *_ = _tiny()
    from test_min_mode_v6 import TH, TW

    for yaw in (0.0, 12.0, -12.0):
        w2c = None if yaw == 0.0 else orbit_w2c(np.array([0.0, 0.0, 1.0]), DOWN, yaw)
        _, ref = _render(means, scales, quats, colors, opac, K, TW, TH, w2c)
        a = alpha_map(means, scales, quats, opac, K, TW, TH, w2c=w2c)
        assert np.abs(a - ref).max() < 1e-6


def test_alpha_map_only_mask_gives_the_same_values_there():
    means, scales, quats, colors, opac, K, kinds, *_ = _tiny()
    from test_min_mode_v6 import TH, TW

    only = np.zeros((TH, TW), bool)
    only[10:20, 30:40] = True
    w2c = orbit_w2c(np.array([0.0, 0.0, 1.0]), DOWN, 12.0)
    full = alpha_map(means, scales, quats, opac, K, TW, TH, w2c=w2c)
    part = alpha_map(means, scales, quats, opac, K, TW, TH, w2c=w2c, only=only)
    assert np.allclose(part[only], full[only]) and (part[~only] == 0).all()


def _holes(res, keep, yaw):
    K = intrinsics(F, W, H)
    s = res.scene
    return alpha_map(s.means[keep], s.scales[keep], s.quats[keep], s.opacities[keep], K, W, H, w2c=orbit_w2c(PIV, DOWN, yaw)) < 0.5


def test_final_closes_the_same_holes_as_the_full_seam():
    res, *_ = _run_v6(cfg=TARGET, streaks=True)
    v = variant_keep(res.groups, res.keep, res.final_keep)
    assert list(v) == ["no_seam", "A_only", "A_B", "B_only", "final"]
    for yaw in (-12.0, 12.0):
        h_b, h_ab, h_fin = _holes(res, v["B_only"], yaw), _holes(res, v["A_B"], yaw), _holes(res, v["final"], yaw)
        assert h_b.sum() > 300  # without seam points the cup's side opens a hole
        assert (h_fin & ~h_ab).sum() == 0  # final misses no hole that the full seam closes
        assert h_fin.sum() <= h_ab.sum()


def test_final_drops_the_seam_points_that_fill_nothing():
    res, *_ = _run_v6(cfg=TARGET)
    seam = res.groups == 1
    st = res.report["seam_target"]
    assert 0 < st["n_kept"] < st["n_seam"] == seam.sum()
    assert res.final_keep[seam].sum() == st["n_kept"]
    # a horizontal orbit never uncovers what is behind the cup's top and bottom edges
    K = intrinsics(F, W, H)
    uv = res.scene.means[seam] @ K.T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    above_below = ((v < BOX[1]) | (v >= BOX[3])) & (u > BOX[0] + 25) & (u < BOX[2] - 25)
    assert above_below.sum() > 0
    assert not res.final_keep[np.flatnonzero(seam)[above_below]].any()


def test_final_is_streak_free_and_keeps_everything_else():
    res, n0, n_extra, _ = _run_v6(cfg=TARGET, streaks=True)
    fk, g = res.final_keep, res.groups
    assert not fk[n0:n0 + n_extra].any()  # streaks and off-frame splats stay removed
    assert fk[:n0].all() and fk[g == 2].all()  # SHARP and the outpaint untouched
    assert np.array_equal(fk & (g != 1), res.keep & (g != 1))


def test_final_leaves_the_source_view_alone():
    res, *_ = _run_v6(cfg=TARGET)
    v = variant_keep(res.groups, res.keep, res.final_keep)
    K = intrinsics(F, W, H)
    s = res.scene
    # the seam points it keeps sit behind opaque SHARP Gaussians at 0 deg
    seam_k = v["final"] & (res.groups == 1)
    front = v["final"] & (res.groups == 0)
    a_front = alpha_map(s.means[front], s.scales[front], s.quats[front], s.opacities[front], K, W, H)
    uv = s.means[seam_k] @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    vv = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    assert a_front[vv, u].min() >= 0.99


def test_without_seam_target_final_equals_a_b():
    res, *_ = _run_v6(streaks=True)
    assert np.array_equal(res.final_keep, res.keep) and "seam_target" not in res.report
    assert list(variant_keep(res.groups, res.keep)) == ["no_seam", "A_only", "A_B"]


def test_hole_location_counts_by_side():
    h, w = 60, 100
    ones = np.ones((h, w))
    b_only = ones.copy()
    b_only[20:30, :5] = 0.0  # left strip: closed by the seam
    b_only[40, 50] = 0.0  # interior, also closed
    no_seam = b_only.copy()
    no_seam[40, 50] = 1.0  # ... but opened by streak removal
    final = ones.copy()
    final[25, 2] = 0.0  # one left pixel final still misses
    alphas = {n: {"-12": ones, "+12": a} for n, a in dict(no_seam=no_seam, A_B=ones, B_only=b_only, final=final).items()}
    loc = hole_location(alphas, {"left": 10, "right": 0}, 12.0, h, w)
    r = loc["+12"]
    assert r["closed_by_seam"] == 51 and r["closed_by_seam_side"]["left"] == 50 and r["closed_by_seam_side"]["interior"] == 1
    assert r["opened_by_streak_removal"] == 1 and r["final_vs_A_B"] == 1
    assert loc["-12"]["closed_by_seam"] == 0


def test_summary_reports_seam_target_and_hole_location(tmp_path):
    from min_summary import build_summary

    st = tmp_path / "stage2_layered"
    st.mkdir()
    var = {"low_alpha": {"-12": 1, "+12": 2}, "zero_view": {"changed_px": 3, "max_abs": 4},
           "edge": {"-12": {"hf": 1.5, "low_alpha": 5}, "+12": {"hf": 2.5, "low_alpha": 6}},
           "border": {"-12": {"hf": 3.5, "low_alpha": 7}, "+12": {"hf": 4.5, "low_alpha": 8}}}
    loc = {k: {"closed_by_seam": 113, "closed_by_seam_side": {"left": 0, "right": 100, "top": 0, "bottom": 13, "interior": 0},
               "opened_by_streak_removal": 0, "final_vs_A_B": 2} for k in ("-12", "+12")}
    cov = {"SHARP": {"-12": {"low_alpha_px": 8000}, "+12": {"low_alpha_px": 4000}},
           "ours": {"-12": {"low_alpha_px": 500}, "+12": {"low_alpha_px": 150}},
           "zero_view_diff": {"changed_px": 200, "max_abs": 13},
           "variants": {n: var for n in ("SHARP", "no_seam", "A_only", "A_B", "B_only", "final")},
           "hole_location": loc}
    (st / "coverage_gsplat.json").write_text(json.dumps(cov))
    (st / "layered_report.json").write_text(json.dumps(dict(seam_target=dict(n_seam=900, n_kept=120, hole_px={"+12": 40}))))
    text = build_summary(tmp_path, 0, 0, tmp_path / "p.txt", tmp_path / "r.log")
    lines = text.splitlines()
    assert sum(ln.startswith("variant final:") for ln in lines) == 1
    assert sum(ln.startswith("variant B_only:") for ln in lines) == 1
    assert "kept 120/900" in text
    hl = [ln for ln in lines if ln.startswith("holes vs A_B:")]
    assert len(hl) == 1 and "seam closes 113" in hl[0] and "right=100" in hl[0] and "streak removal opens 0" in hl[0]
    assert len(lines) <= 20


def test_preset_turns_on_seam_target():
    from test_cli_preset import _run

    cfg = _run(["--preset", "demo-8gb-min"])["cfg"]
    assert cfg.seam_target and cfg.streak_remove and cfg.compare_variants and cfg.seam_fill
    assert not _run(["--preset", "demo-8gb-min", "--no-seam-target"])["cfg"].seam_target
