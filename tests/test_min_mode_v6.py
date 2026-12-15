"""v6 (laptop v5 run, 2026-12-15): the seam points did more harm than good at +-12 deg.

James: replace the dotted streaks with the background we already generate.
A: seam colours from a generated background (LaMa with the objects masked), points no bigger than
   SHARP's neighbouring background splats.
B: remove SHARP Gaussians that become dotted streaks (in the gap at depth edges, or wholly outside
   the frame), only where the 0-deg view cannot change.
C: the pipeline renders no seam / A only / A+B side by side.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from demo_steps.camera_path import orbit_w2c  # noqa: E402
from demo_steps.canvas_inpaint import CanvasCompleter  # noqa: E402
from demo_steps.core import LayeredConfig, SceneArrays, grid_dedup, run_layered_core, variant_keep  # noqa: E402
from demo_steps.coverage import band_metrics, variant_metrics  # noqa: E402
from demo_steps.geometry import intrinsics, pixel_grid, unproject  # noqa: E402
from demo_steps.streaks import covariance, find_streaks, offframe, projected_sigma_px  # noqa: E402
from test_min_mode import BOX, MIN, F, H, W, _Rec, _scene  # noqa: E402

DOWN = np.array([0.0, 1.0, 0.0])
V6 = dict(seam_color="generated", streak_remove=True, seam_scale_mult=1.0, seam_scale_match=True)


# ---------- a tiny EWA splat renderer (alpha compositing, gsplat's 0.3 px^2 AA) ----------

def _render(means, scales, quats, colors, opac, K, w, h, w2c=None):
    m = np.asarray(means, float)
    cov = covariance(scales, quats)
    if w2c is not None:
        R = w2c[:3, :3]
        m = m @ R.T + w2c[:3, 3]
        cov = np.einsum("ij,njk,lk->nil", R, cov, R)
    z = m[:, 2]
    f = K[0, 0]
    u = f * m[:, 0] / z + K[0, 2]
    v = f * m[:, 1] / z + K[1, 2]
    J = np.zeros((len(m), 2, 3))
    J[:, 0, 0] = f / z
    J[:, 0, 2] = -f * m[:, 0] / z**2
    J[:, 1, 1] = f / z
    J[:, 1, 2] = -f * m[:, 1] / z**2
    c2 = np.einsum("nij,njk,nlk->nil", J, cov, J) + 0.3 * np.eye(2)
    inv = np.linalg.inv(c2)
    img = np.zeros((h, w, 3))
    T = np.ones((h, w))
    for i in np.argsort(z):
        if z[i] <= 0:
            continue
        r = int(np.ceil(3 * np.sqrt(np.linalg.eigvalsh(c2[i]).max())))
        u0, u1 = max(int(u[i]) - r, 0), min(int(u[i]) + r + 2, w)
        v0, v1 = max(int(v[i]) - r, 0), min(int(v[i]) + r + 2, h)
        if u0 >= u1 or v0 >= v1:
            continue
        yy, xx = np.mgrid[v0:v1, u0:u1]
        dx, dy = xx - u[i], yy - v[i]
        q = inv[i, 0, 0] * dx * dx + 2 * inv[i, 0, 1] * dx * dy + inv[i, 1, 1] * dy * dy
        a = np.minimum(opac[i] * np.exp(-0.5 * q), 0.999)
        a = np.where(q <= 9.0, a, 0.0)
        img[v0:v1, u0:u1] += (T[v0:v1, u0:u1] * a)[..., None] * colors[i]
        T[v0:v1, u0:u1] *= 1 - a
    return img, 1 - T


TW, TH, TF = 64, 48, 120.0
Z_NEAR, Z_FAR, Z_GAP = 1.0, 1.6, 1.3


def _ray_quat(p):
    """wxyz quaternion turning the z axis onto the viewing ray through p (SHARP stretches along rays)."""
    d = np.asarray(p, float) / np.linalg.norm(p)
    axis = np.cross([0.0, 0.0, 1.0], d)
    s, c = np.linalg.norm(axis), d[2]
    if s < 1e-12:
        return np.array([1.0, 0, 0, 0])
    ang = np.arctan2(s, c)
    return np.r_[np.cos(ang / 2), axis / s * np.sin(ang / 2)]
TBOX = (22, 14, 42, 34)


def _tiny():
    """Opaque box in front of a wall, plus streak Gaussians (along their rays) and off-frame splats."""
    K = intrinsics(TF, TW, TH)
    uv = pixel_grid(TH, TW)
    u, v = uv[:, 0], uv[:, 1]
    front = (u >= TBOX[0]) & (u < TBOX[2]) & (v >= TBOX[1]) & (v < TBOX[3])
    z = np.where(front, Z_NEAR, Z_FAR)
    means = unproject(uv, z, K)
    scales = np.repeat((0.6 * z / TF)[:, None], 3, 1)
    colors = np.where(front[:, None], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8])
    opac = np.full(len(z), 0.999)
    kinds = ["sharp"] * len(z)
    qs = [np.array([1.0, 0, 0, 0])] * len(z)

    def add(px, py, depth, sxy_px, sz, colour, op, kind):
        nonlocal means, scales, colors, opac
        p = unproject(np.array([[px, py]], float), np.array([depth]), K)
        means = np.r_[means, p]
        qs.append(_ray_quat(p[0]))
        scales = np.r_[scales, [[sxy_px * depth / TF, sxy_px * depth / TF, sz]]]
        colors = np.r_[colors, [colour]]
        opac = np.r_[opac, [op]]
        kinds.append(kind)

    for py in range(18, 30, 2):  # stretched along the ray, in the gap, 5-6 px behind the box's right edge
        add(36, py, Z_GAP, 0.3, 0.1, [1.0, 0.0, 1.0], 0.9, "hidden_streak")
        add(37, py, Z_GAP, 0.3, 0.1, [1.0, 0.0, 1.0], 0.9, "hidden_streak")
    for py in range(18, 30, 4):  # the same in front of the wall: visible at 0 deg, must stay
        add(46, py, Z_GAP, 0.3, 0.1, [1.0, 0.0, 1.0], 0.9, "visible_streak")
    zf = Z_FAR
    add(-12, 20, zf, 0.6, 0.6 * zf / TF, [1.0, 1.0, 0.0], 0.9, "offframe")
    add(TW + 12, 30, zf, 0.6, 0.6 * zf / TF, [1.0, 1.0, 0.0], 0.9, "offframe")
    add(-1, 25, zf, 0.6, 0.6 * zf / TF, [1.0, 1.0, 0.0], 0.9, "edge_partial")
    quats = np.array(qs)
    near = np.full((TH, TW), Z_NEAR)
    far = np.full((TH, TW), Z_FAR)
    return means, scales, quats, colors, opac, K, np.array(kinds), near, far


def test_finds_hidden_streaks_and_offframe_splats_only():
    means, scales, quats, colors, opac, K, kinds, near, far = _tiny()
    remove, rep = find_streaks(means, scales, quats, opac, K, TW, TH, np.ones(len(means), bool), near=near, far=far)
    assert remove[kinds == "hidden_streak"].all()
    assert not remove[kinds == "visible_streak"].any()
    assert remove[kinds == "offframe"].all() and not remove[kinds == "edge_partial"].any()
    assert not remove[kinds == "sharp"].any()
    assert rep["n_edge_removed"] == (kinds == "hidden_streak").sum()
    assert rep["n_edge_blocked_0deg"] == (kinds == "visible_streak").sum()
    assert rep["n_offframe_removed"] == 2 and rep["n_removed"] == remove.sum()


def test_removal_leaves_zero_degree_render_unchanged_and_clears_the_streak():
    means, scales, quats, colors, opac, K, kinds, near, far = _tiny()
    remove, _ = find_streaks(means, scales, quats, opac, K, TW, TH, np.ones(len(means), bool), near=near, far=far)
    k = ~remove
    a0, _ = _render(means, scales, quats, colors, opac, K, TW, TH)
    b0, _ = _render(means[k], scales[k], quats[k], colors[k], opac[k], K, TW, TH)
    assert np.abs(a0 - b0).max() * 255 < 0.5  # 0-deg view: same 8-bit image
    piv = np.array([0.0, 0.0, Z_NEAR])
    seen = 0.0
    for yaw in (-12.0, 12.0):
        w2c = orbit_w2c(piv, DOWN, yaw)
        a, _ = _render(means, scales, quats, colors, opac, K, TW, TH, w2c)
        b, _ = _render(means[k], scales[k], quats[k], colors[k], opac[k], K, TW, TH, w2c)
        seen = max(seen, np.abs(a - b).max())
    assert seen > 0.1  # the removed Gaussians did show off the source view


def test_offframe_uses_the_projected_footprint():
    means, scales, quats, colors, opac, K, kinds, *_ = _tiny()
    off = offframe(means, scales, quats, K, TW, TH)
    assert off[kinds == "offframe"].all() and not off[kinds == "edge_partial"].any() and not off[kinds == "sharp"].any()


def test_projected_sigma_of_an_isotropic_splat():
    m = np.array([[0.0, 0.0, 2.0]])
    s = np.full((1, 3), 0.01)
    q = np.array([[1.0, 0, 0, 0]])
    assert abs(projected_sigma_px(m, s, q, 100.0)[0] - 0.5) < 1e-9


# ---------- integration on the laptop-size scene ----------

def _run_v6(cfg=None, streaks=False, **kw):
    sc, layout, masks, K = _scene(**kw)
    n_sharp = len(sc.means)
    extra = []
    if streaks:  # stretched Gaussians in the gap, 4 px inside the cup's right edge, and two off-frame splats
        for py in range(BOX[1] + 30, BOX[3] - 30, 3):
            extra.append(((BOX[2] - 5, py), 1.06, (0.3, 0.3), 0.05))
        extra.append(((-20, 150), 1.12, (0.6, 0.6), 0.6 * 1.12 / F))
        extra.append(((W + 20, 150), 1.12, (0.6, 0.6), 0.6 * 1.12 / F))
        for (px, py), z, (sx, sy), sz in extra:
            p = unproject(np.array([[px, py]], float), np.array([z]), K)
            sc.means = np.r_[sc.means, p]
            sc.scales = np.r_[sc.scales, [[sx * z / F, sy * z / F, sz]]]
            sc.quats = np.r_[sc.quats, [_ray_quat(p[0])]]
            sc.colors = np.r_[sc.colors, [[1.0, 0.0, 1.0]]]
            sc.opacities = np.r_[sc.opacities, [0.9]]
    lama = _Rec((10, 200, 10))
    res = run_layered_core(
        sc, np.full((H, W, 3), 90, np.uint8), layout, masks,
        CanvasCompleter(backend=_Rec((90, 90, 90)), seeds=(0,), prefill=None, color_fix=False), np.array([0.0, 0.0, 1.0]), None,
        LayeredConfig(**{**MIN, **V6, **(cfg or {})}), dedup_fn=grid_dedup,
        remover=CanvasCompleter(backend=lama, seeds=(0,), prefill=None, color_fix=False),
    )
    return res, n_sharp, len(extra), lama


def test_seam_colour_comes_from_the_generated_background():
    from demo_steps.layer_lift import srgb_to_linear

    res, n0, _, lama = _run_v6()
    s = res.report["seam"]
    assert s["coloured_from"] == "generated" and s["n_lifted"] > 0
    gen = [c for c in lama.calls if c[0] == "gen"]
    assert len(gen) == 1
    obj_px = (BOX[2] - BOX[0]) * (BOX[3] - BOX[1])
    assert gen[0][2] >= obj_px  # the whole object is masked, LaMa cannot paint it back
    c = res.scene.colors[res.groups == 1]
    green = srgb_to_linear(np.array([10, 200, 10]) / 255.0)
    assert np.abs(c - green).max() < 0.02


def test_seam_points_no_bigger_than_sharp_background_splats():
    res, *_ = _run_v6()
    seam = res.groups == 1
    z = res.scene.means[seam, 2]
    sigma_px = res.scene.scales[seam].max(axis=1) * F / z  # on-axis footprint, as for the wall's splats
    assert sigma_px.max() <= 0.6 + 1e-6  # the wall's splats are 0.6 px
    assert res.report["seam"]["scale_px"]["max"] <= 0.6 + 1e-6


def test_groups_and_variants():
    res, n0, *_ = _run_v6()
    g = res.groups
    assert (g[:n0] == 0).all()
    assert (g == 1).sum() == res.report["seam"]["n_lifted"]
    assert (g == 2).sum() == res.report["layer_A"]["n_lifted"]
    v = variant_keep(res.groups, res.keep)
    assert list(v) == ["no_seam", "A_only", "A_B"]
    assert not v["no_seam"][g == 1].any() and v["no_seam"][g != 1].all()
    assert v["A_only"].all()
    assert np.array_equal(v["A_B"], res.keep)


def test_streak_removal_in_the_pipeline():
    res, n0, n_extra, _ = _run_v6(streaks=True)
    st = res.report["streaks"]
    removed = ~res.keep[:n0 + n_extra]
    assert removed[n0:].sum() == n_extra  # every injected streak and off-frame splat
    assert not removed[:n0].any()  # no ordinary SHARP Gaussian
    assert st["n_removed"] == n_extra and st["n_offframe_removed"] == 2
    assert res.keep[n0 + n_extra:].all()  # generated points are never removed
    assert res.images["streaks_removed"].any()


def test_no_streak_removal_keeps_everything():
    res, *_ = _run_v6(cfg=dict(streak_remove=False), streaks=True)
    assert res.keep.all() and "streaks" not in res.report


def test_generated_falls_back_to_background_without_a_remover():
    sc, layout, masks, K = _scene()
    res = run_layered_core(
        sc, np.full((H, W, 3), 90, np.uint8), layout, masks,
        CanvasCompleter(backend=_Rec((90, 90, 90)), seeds=(0,), prefill=None, color_fix=False), np.array([0.0, 0.0, 1.0]), None,
        LayeredConfig(**dict(MIN, **V6)), dedup_fn=grid_dedup, remover=None,
    )
    assert res.report["seam"]["coloured_from"] == "background"


def test_band_metrics_see_dots_but_not_a_smooth_fill():
    h, w = 40, 60
    region = np.zeros((h, w), bool)
    region[10:30, 10:50] = True
    smooth = np.full((h, w, 3), 120, np.uint8)
    dotted = smooth.copy()
    dotted[12:28:3, 12:48:3] = 20
    alpha = np.ones((h, w))
    alpha[15:18, 20:30] = 0.2
    a = band_metrics(smooth, np.ones((h, w)), region)
    b = band_metrics(dotted, alpha, region)
    assert a["hf"] == 0.0 and a["low_alpha"] == 0
    assert b["hf"] > 5.0 and b["low_alpha"] == 30


def test_variant_metrics_with_a_fake_renderer():
    h, w = 60, 80
    edges = np.zeros((h, w), bool)
    edges[20:40, 40] = True
    smooth = np.full((h, w, 3), 100, np.uint8)
    dotted = smooth.copy()
    dotted[22:38:3, 34:46:3] = 10  # streak dots next to the edge
    renders = {"SHARP": dotted, "fix": smooth}

    def render(name, yaw):
        img = smooth if yaw == 0.0 else renders[name]
        a = np.ones((h, w))
        if yaw != 0.0 and name == "SHARP":
            a[:, :4] = 0.0  # a hole in the frame strip
        return img, a

    out = variant_metrics({"SHARP": "SHARP", "fix": "fix"}, render, edges, 5, {"left": 4, "right": 0}, 12.0, h, w)
    assert list(out) == ["SHARP", "fix"]
    assert out["fix"]["zero_view"] == {"changed_px": 0, "max_abs": 0}
    assert out["SHARP"]["edge"]["+12"]["hf"] > out["fix"]["edge"]["+12"]["hf"] == 0.0
    assert out["SHARP"]["border"]["-12"]["low_alpha"] == h * 4 and out["fix"]["low_alpha"]["-12"] == 0


def test_summary_has_one_line_per_variant_and_the_streak_counts(tmp_path):
    from min_summary import build_summary

    st = tmp_path / "stage2_layered"
    st.mkdir()
    cov = {
        "SHARP": {"-12": {"low_alpha_px": 8000}, "+12": {"low_alpha_px": 4000}},
        "ours": {"-12": {"low_alpha_px": 500}, "+12": {"low_alpha_px": 150}},
        "zero_view_diff": {"changed_px": 200, "max_abs": 13},
        "variants": {
            name: {"low_alpha": {"-12": 1, "+12": 2}, "zero_view": {"changed_px": 3, "max_abs": 4},
                   "edge": {"-12": {"hf": 1.5, "low_alpha": 5}, "+12": {"hf": 2.5, "low_alpha": 6}},
                   "border": {"-12": {"hf": 3.5, "low_alpha": 7}, "+12": {"hf": 4.5, "low_alpha": 8}}}
            for name in ("SHARP", "no_seam", "A_only", "A_B")
        },
    }
    (st / "coverage_gsplat.json").write_text(json.dumps(cov))
    (st / "layered_report.json").write_text(json.dumps(dict(streaks=dict(n_edge_candidates=9, n_edge_removed=5, n_edge_blocked_0deg=4,
                                                                         n_offframe_removed=7, n_removed=12))))
    text = build_summary(tmp_path, 0, 0, tmp_path / "p.txt", tmp_path / "r.log")
    lines = text.splitlines()
    for name in ("no_seam", "A_only", "A_B"):
        assert sum(ln.startswith(f"variant {name}:") for ln in lines) == 1
    assert "edge_removed=5" in text and "offframe_removed=7" in text and "blocked_0deg=4" in text
    assert len(lines) <= 16


def test_preset_turns_on_v6():
    from test_cli_preset import _run

    cfg = _run(["--preset", "demo-8gb-min"])["cfg"]
    assert cfg.seam_color == "generated" and cfg.streak_remove and cfg.compare_variants
    assert cfg.seam_scale_mult == 1.0 and cfg.seam_scale_match


def test_smaller_seam_points_still_close_the_gaps_that_no_seam_leaves():
    from demo_steps.geometry import zbuffer_depth
    from demo_steps.reveal import footprint_radius_px

    res, *_ = _run_v6()
    K = intrinsics(F, W, H)
    holes = {}
    for name, k in variant_keep(res.groups, res.keep).items():
        m, s = res.scene.means[k], res.scene.scales[k]
        r = footprint_radius_px(m, s, F)
        holes[name] = [int((~np.isfinite(zbuffer_depth(m, K, W, H, w2c=orbit_w2c(np.array([0.0, 0.0, 1.0]), DOWN, y), radius_px=r))).sum())
                       for y in (-12.0, 12.0)]
    assert holes["A_B"] == [0, 0] and holes["A_only"] == [0, 0]
    assert min(holes["no_seam"]) > 500
