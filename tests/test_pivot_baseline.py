"""2026-12-16: a simple-fill baseline (SHARP + cv2.inpaint of its holes) for the full-resolution
rescoring, and a demo-page orbit that turns about the main subject instead of the scene median."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_page_utils import load_parse_items, pick_subject_mask, project_offset, subject_pivot  # noqa: E402
from demo_steps.camera_path import video_w2c  # noqa: E402
from eval_wild_utils import evaluate_targets, inpaint_holes, with_inpaint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ---------- baseline ----------

def test_with_inpaint_renders_sharp_once_and_fills_only_its_holes():
    calls = []

    def render(m, t):
        calls.append(m)
        cov = np.ones((4, 6), bool)
        cov[:, 4:] = False
        return np.where(cov[..., None], 120, 0).astype(np.uint8), cov

    def fill(rgb, holes):
        out = rgb.copy()
        out[holes] = 77
        return out

    r = with_inpaint(render, fill, base="sharp", name="inpaint")
    t = dict(fid=3)
    rgb_s, cov_s = r("sharp", t)
    rgb_i, cov_i = r("inpaint", t)
    assert calls == ["sharp"]  # SHARP rendered once for both rows
    assert (rgb_i[:, :4] == 120).all() and (rgb_i[:, 4:] == 77).all()
    assert (cov_i == cov_s).all()  # coverage stays SHARP's: the fill adds no geometry
    assert (rgb_s[:, 4:] == 0).all()  # SHARP's own render is not changed by the fill


def test_inpaint_row_scores_in_every_scope_next_to_the_others():
    def render(m, t):
        cov = np.ones((4, 6), bool)
        if m == "sharp":
            cov[:, 4:] = False
        return np.where(cov[..., None], 100, 0).astype(np.uint8), cov

    def score(pred, covered, gt):
        return dict(lpips=float(np.abs(pred.astype(float) - gt).mean()) / 100, coverage=float(np.asarray(covered).mean()))

    r = with_inpaint(render, lambda rgb, holes: np.where(holes[..., None], 90, rgb).astype(np.uint8))
    t = [dict(target_angle=12, angle=12.0, fid=1, rgb=np.full((4, 6, 3), 100, np.uint8))]
    rec = evaluate_targets(t, ["sharp", "inpaint", "demo"], r, {"full_frame": score}, common=("sharp", "demo"),
                           common_scorer=lambda p, m, g: score(np.where(m[..., None], p, g), m, g),
                           regions={"revealed": lambda cov: cov["demo"] & ~cov["sharp"]})[0]
    rv = rec["revealed"]
    assert set(rv) == {"sharp", "inpaint", "demo"}
    assert rv["sharp"]["lpips"] > rv["inpaint"]["lpips"] > rv["demo"]["lpips"] == 0.0


def test_inpaint_holes_with_opencv():
    pytest.importorskip("cv2")
    rgb = np.zeros((20, 30, 3), np.uint8)
    rgb[:, :] = (40, 80, 120)
    cov = np.ones((20, 30), bool)
    cov[8:12, 10:20] = False
    rgb[~cov] = 0
    for method in ("telea", "ns"):
        out = inpaint_holes(rgb, cov, method)
        assert (out[cov] == rgb[cov]).all()
        assert np.abs(out[~cov].astype(int) - (40, 80, 120)).max() <= 3


# ---------- subject pivot ----------

def _scene(w=160, h=120, f=140.0, subj_r=0.18, subj_c=(0.08, 0.05), subj_z=2.0, bg_z=10.0):
    """One point per pixel (as SHARP gives): a disc-shaped subject near the centre in front of a far wall."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    in_subj = ((u - cx) / w - subj_c[0]) ** 2 + ((v - cy) / w - subj_c[1]) ** 2 < subj_r ** 2
    z = np.where(in_subj, subj_z, bg_z)
    pts = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1).reshape(-1, 3)
    return pts, np.ones(len(pts)), in_subj, (w, h, f)


def _max_offset(pts_subj, pivot, w, h, f):
    c = pts_subj.mean(0)
    return max(abs(project_offset(c, video_w2c(pivot, None, y), f, w, h)[0]) for y in (-12.0, 12.0))


def test_scene_median_pivot_lands_on_the_wall_and_the_subject_leaves_the_middle():
    pts, op, subj, (w, h, f) = _scene()
    old = np.median(pts, 0)  # what the pipeline falls back to with no object mask
    assert old[2] == pytest.approx(10.0)
    assert _max_offset(pts[subj.reshape(-1)], old, w, h, f) > 0.3


@pytest.mark.parametrize("use_mask", [True, False])
def test_subject_pivot_keeps_the_subject_in_the_middle(use_mask):
    pts, op, subj, (w, h, f) = _scene()
    piv, src, sel = subject_pivot(pts, op, f, w, h, mask=subj if use_mask else None)
    assert src == ("mask" if use_mask else "centre")
    assert 1.8 < piv[2] < 2.6  # on the subject, not the wall
    assert sel.sum() > 0.8 * subj.sum() and (sel & ~subj.reshape(-1)).sum() < 0.05 * sel.sum()
    assert _max_offset(pts[sel], piv, w, h, f) < 0.15


def test_subject_pivot_portrait_photo_with_a_big_subject():
    pts, op, subj, (w, h, f) = _scene(w=90, h=140, f=120.0, subj_r=0.4, subj_c=(0.0, 0.0), subj_z=1.5, bg_z=6.0)
    piv, src, sel = subject_pivot(pts, op, f, w, h)
    assert src == "centre" and 1.4 < piv[2] < 2.2
    assert _max_offset(pts[sel], piv, w, h, f) < 0.15


def _tabletop(w=160, h=120, f=140.0, r=0.07, obj_z=3.0, tilt=0.35):
    """Camera tilted down at a table (depth grows continuously up the frame) with a small object on it."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    dy = (v - cy) / f
    ry = dy * np.cos(tilt) + np.sin(tilt)
    z = np.minimum(np.where(ry > 1e-3, 1.2 / np.maximum(ry, 1e-3), np.inf), 12.0)
    obj = ((u - cx) / w) ** 2 + ((v - cy - 5) / w) ** 2 < r ** 2
    z = np.where(obj, np.minimum(z, obj_z), z)
    pts = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1).reshape(-1, 3)
    return pts, np.ones(len(pts)), obj, (w, h, f)


@pytest.mark.parametrize("scene", ["small subject", "tabletop"])
def test_subject_pivot_small_subject_and_tabletop(scene):
    if scene == "small subject":
        pts, op, subj, (w, h, f) = _scene(subj_r=0.1, subj_c=(0.0, 0.1))
    else:
        pts, op, subj, (w, h, f) = _tabletop()
    piv, src, sel = subject_pivot(pts, op, f, w, h)
    assert src == "centre"
    assert _max_offset(pts[subj.reshape(-1)], piv, w, h, f) < 0.1


def test_pick_subject_mask_uses_central_objects_only():
    h, w = 100, 200
    centre = np.zeros((h, w), bool)
    centre[40:60, 80:120] = True
    corner = np.zeros((h, w), bool)
    corner[0:10, 0:15] = True
    big = np.ones((h, w), bool)
    m, why = pick_subject_mask([("object", centre), ("surface", big)], (h, w))
    assert why == "objects" and (m == centre).all()
    m, why = pick_subject_mask([("object", corner), ("surface", big)], (h, w))
    assert m is None and "centre" in why  # an object in the corner is not the subject
    m, why = pick_subject_mask([("surface", big)], (h, w))
    assert m is None and "no object" in why
    m, why = pick_subject_mask([("object", centre), ("object", corner)], (h, w))
    assert why == "objects" and (m == centre).all()  # off-centre objects are dropped, central ones kept


def test_load_parse_items_reads_the_cached_scene_parse(tmp_path):
    import json
    assert load_parse_items(tmp_path) == []
    (tmp_path / "scene_layout.json").write_text(json.dumps({"items": [{"label": "wheel", "kind": "surface"}, {"label": "cup", "kind": "object"}]}), encoding="utf-8")
    np.savez_compressed(tmp_path / "scene_masks.npz", m0=np.ones((4, 5), bool), m1=np.eye(4, 5, dtype=bool))
    got = load_parse_items(tmp_path)
    assert [k for k, _ in got] == ["surface", "object"] and got[1][1].shape == (4, 5)


def test_project_offset_centre_is_zero():
    du, dv = project_offset(np.array([0.0, 0.0, 3.0]), np.eye(4), 100.0, 64, 48)
    assert abs(du) < 1e-9 and abs(dv) < 1e-9


def test_laptop_script():
    raw = (ROOT / "scripts" / "run_pivot_baseline.cmd").read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode()
    assert "eval_wild_min.py --rescore" in text and "make_demo_page.py" in text and "--rerender" in text and "pytest" in text
