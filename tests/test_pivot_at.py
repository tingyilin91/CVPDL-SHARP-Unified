"""2026-12-17: a per-photo orbit pivot picked on the image (--pivot-at slug=u,v), for photos where the
scene parse finds no central object and the frame centre is not the subject (a gate filling the frame,
a kid on a wall, a row of torii)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_page_utils import (  # noqa: E402
    DEMO_PHOTOS, PIVOT_AT, orbit_drift, parse_pivot_at, pivot_at_pixel, pivot_pick_for, project_offset, select_photos,
    subject_pivot,
)
from demo_steps.camera_path import video_w2c  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _scene(w=160, h=120, f=140.0, subj_r=0.12, subj_c=(-0.3, 0.0), subj_z=2.0, bg_z=10.0):
    """One point per pixel: a disc-shaped subject left of centre (like the kid) in front of a far wall."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    in_subj = ((u - cx) / w - subj_c[0]) ** 2 + ((v - cy) / w - subj_c[1]) ** 2 < subj_r ** 2
    z = np.where(in_subj, subj_z, bg_z)
    pts = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1).reshape(-1, 3)
    return pts, np.ones(len(pts)), in_subj, (w, h, f)


def _uv(pts, w, h, f):
    p = pts.mean(0)
    return (p[0] * f / p[2] + (w - 1) / 2.0) / w, (p[1] * f / p[2] + (h - 1) / 2.0) / h


def test_picked_pixel_puts_the_pivot_on_the_subject_and_it_stays_put():
    pts, op, subj, (w, h, f) = _scene()
    s = subj.reshape(-1)
    u, v = _uv(pts[s], w, h, f)
    got = pivot_at_pixel(pts, op, f, w, h, u, v)
    assert got is not None
    piv, sel = got
    assert piv[2] == pytest.approx(2.0, abs=0.1)  # the subject's depth, not the wall's
    du, dv = project_offset(piv, np.eye(4), f, w, h)
    assert abs(du + 0.5 - u) < 0.01 and abs(dv + 0.5 - v) < 0.01  # the pivot sits on the picked pixel
    assert (sel & ~s).sum() < 0.05 * sel.sum() and sel.sum() > 0.3 * s.sum()
    assert orbit_drift(pts[s].mean(0), piv, None, f, w, h) < 0.03
    # the automatic rule takes the frame centre (the wall) and the subject slides across the frame
    piv_c, src, _ = subject_pivot(pts, op, f, w, h)
    assert src == "centre" and piv_c[2] > 5
    assert orbit_drift(pts[s].mean(0), piv_c, None, f, w, h) > 0.15


def test_pivot_is_fixed_on_screen_for_any_yaw():
    pts, op, subj, (w, h, f) = _scene()
    piv, _ = pivot_at_pixel(pts, op, f, w, h, 0.2, 0.5)
    assert orbit_drift(piv, piv, np.array([0.0, 1.0, 0.0]), f, w, h) < 1e-9


def test_picking_the_wall_gives_the_wall_depth():
    pts, op, subj, (w, h, f) = _scene()
    piv, _ = pivot_at_pixel(pts, op, f, w, h, 0.8, 0.5)
    assert piv[2] == pytest.approx(10.0, abs=0.3)


def test_pick_takes_the_nearer_layer_where_the_window_straddles_an_edge():
    pts, op, subj, (w, h, f) = _scene()
    s = subj.reshape(-1)
    u, v = _uv(pts[s], w, h, f)
    piv, _ = pivot_at_pixel(pts, op, f, w, h, u + 0.1, v)  # near the disc's right rim: half disc, half wall
    assert piv[2] < 3.0


def test_pick_near_the_frame_border_and_with_too_few_points():
    pts, op, subj, (w, h, f) = _scene()
    assert pivot_at_pixel(pts, op, f, w, h, 0.0, 1.0) is not None
    few = pts[:20]
    assert pivot_at_pixel(few, np.ones(len(few)), f, w, h, 0.5, 0.5) is None
    assert pivot_at_pixel(pts, np.zeros(len(pts)), f, w, h, 0.5, 0.5) is None  # transparent points do not count


def test_parse_pivot_at():
    assert parse_pivot_at(["a=0.5,0.8", " b = 0.2 , 0.30 "]) == {"a": (0.5, 0.8), "b": (0.2, 0.3)}
    assert parse_pivot_at([]) == {}
    for bad in ["a", "a=0.5", "a=0.5,0.6,0.7", "a=x,0.5", "a=1.2,0.5", "a=0.5,-0.1", "=0.5,0.5"]:
        with pytest.raises(ValueError):
            parse_pivot_at([bad])


def test_baked_picks_cover_the_three_photos_and_the_command_line_wins():
    slugs = {s for s, _, _ in DEMO_PHOTOS}
    assert set(PIVOT_AT) == {"7C204163", "w2_kidwall", "7C208750"} and set(PIVOT_AT) <= slugs
    assert all(0.0 <= a <= 1.0 and 0.0 <= b <= 1.0 for a, b in PIVOT_AT.values())
    assert pivot_pick_for("w2_kidwall", {}) == PIVOT_AT["w2_kidwall"]
    assert pivot_pick_for("w2_kidwall", {"w2_kidwall": (0.2, 0.4)}) == (0.2, 0.4)
    assert pivot_pick_for("7C200563", {}) is None  # the other photos keep the automatic rule


def test_only_limits_the_work_not_the_page():
    plist = [dict(slug=s) for s in ("a", "b", "c")]
    assert [p["slug"] for p in select_photos(plist, "c, a")] == ["a", "c"]
    assert select_photos(plist, "") == plist
    src = (ROOT / "make_demo_page.py").read_text(encoding="utf-8")
    assert "_write_page(out, all_photos, summary)" in src and "_write_page(out, plist, summary)" not in src


def test_make_demo_page_wires_the_pick():
    src = (ROOT / "make_demo_page.py").read_text(encoding="utf-8")
    assert '"--pivot-at"' in src and "multiple=True" in src
    assert "pivot_at_pixel(" in src and "pivot_pick_for(" in src and "orbit_drift(" in src


def test_laptop_script():
    raw = (ROOT / "scripts" / "run_pivot_at.cmd").read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    txt = raw.decode("ascii")
    assert "--only 7C204163,w2_kidwall,7C208750" in txt and "--rerender" in txt and "--pivot subject" in txt
    assert "pytest" in txt and "vcvars64.bat" in txt
    low = txt.lower()
    assert "git commit" not in low and "git push" not in low
