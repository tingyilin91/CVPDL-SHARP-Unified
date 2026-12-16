"""Proposal extras (2026-12-16): rescoring the WildRGB-D scenes from the cached .ply at full
resolution with SSIM and a newly-revealed-region score, and a SHARP_DEMO-style comparison page
(25 frames from -12 to +12 deg per method, side-by-side mp4, +-12 deg still)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo_page_utils import (  # noqa: E402
    DEMO_PHOTOS, DEMO_YAWS, build_html, extract_demo_images, list_photos, make_sprite, pingpong, side_by_side, split_sprite, tile_size,
)
from eval_wild_utils import METRICS, evaluate_targets, summary_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _render(method, t):
    cov = np.ones((4, 6), bool)
    if method == "sharp":
        cov[:, 4:] = False
    rgb = np.where(cov[..., None], 100 + (20 if method == "sharp" else 10), 0)
    return rgb.astype(np.uint8), cov


def _score(pred, covered, gt):
    d = float(np.abs(pred.astype(float) - gt.astype(float)).mean())
    return dict(lpips=d / 100.0, dists=d / 200.0, psnr=40.0 - d, ssim=1.0 - d / 255.0, coverage=float(covered.mean()))


def test_revealed_region_is_what_final_covers_and_sharp_does_not():
    seen = {}

    def masked(pred, mask, gt):
        seen.setdefault("m", mask.copy())
        return _score(np.where(mask[..., None], pred, gt), mask, gt)

    t = [dict(target_angle=12, angle=12.0, fid=1, rgb=np.full((4, 6, 3), 100, np.uint8))]
    regions = {"revealed": lambda cov: cov["demo"] & ~cov["sharp"]}
    rec = evaluate_targets(t, ["sharp", "demo"], _render, {"full_frame": _score}, regions=regions, common_scorer=masked)[0]
    want = np.zeros((4, 6), bool)
    want[:, 4:] = True
    assert (seen["m"] == want).all()
    assert rec["revealed_frac"] == pytest.approx(8 / 24, abs=1e-4)
    assert rec["revealed"]["demo"]["coverage"] == pytest.approx(8 / 24)
    assert rec["revealed"]["sharp"]["lpips"] > rec["revealed"]["demo"]["lpips"]  # SHARP has nothing there


def test_empty_region_is_left_out_not_scored():
    t = [dict(target_angle=5, angle=5.0, fid=1, rgb=np.full((4, 6, 3), 100, np.uint8))]
    calls = []
    rec = evaluate_targets(t, ["sharp", "demo"], lambda m, tt: (tt["rgb"], np.ones((4, 6), bool)), {"full_frame": _score},
                           regions={"revealed": lambda cov: cov["demo"] & ~cov["sharp"]},
                           common_scorer=lambda *a: calls.append(1))[0]
    assert rec["revealed"] == {} and rec["revealed_frac"] == 0.0 and not calls


def test_ssim_column_and_old_results_without_it():
    assert [k for k, _, _ in METRICS][:4] == ["lpips", "dists", "psnr", "ssim"]
    t = [dict(target_angle=12, angle=12.0, fid=1, rgb=np.full((4, 6, 3), 100, np.uint8))]
    rec = evaluate_targets(t, ["sharp", "demo"], _render, {"full_frame": _score})
    for m in ("sharp", "demo"):
        rec[0]["full_frame"][m].pop("ssim")  # results.json from before had no SSIM
    text = summary_table({"scenes/scene_016": dict(targets=rec, seconds=1.0)}, ["sharp", "demo"], [12])
    assert "SSIM" in text and "nan" not in text.lower()


def test_tile_size_matches_the_demo_sprites():
    assert tile_size(1536, 1024) == (330, 220)
    assert tile_size(1024, 1536) == (330, 495)
    assert len(DEMO_YAWS) == 25 and DEMO_YAWS[0] == -12 and DEMO_YAWS[12] == 0 and DEMO_YAWS[-1] == 12


def test_sprite_round_trip_5x5():
    frames = [np.full((3, 4, 3), i, np.uint8) for i in range(25)]
    sp = make_sprite(frames)
    assert sp.shape == (15, 20, 3)
    assert sp[0, 4, 0] == 1 and sp[3, 0, 0] == 5 and sp[14, 19, 0] == 24  # row-major, like pos(i) in the demo page
    back = split_sprite(sp)
    assert len(back) == 25 and all((b == f).all() for b, f in zip(back, frames))


def test_pingpong_and_side_by_side():
    assert pingpong(4) == [0, 1, 2, 3, 2, 1]
    a, b = np.zeros((2, 3, 3), np.uint8), np.full((2, 3, 3), 9, np.uint8)
    out = side_by_side([a, b], gap=1)
    assert out.shape == (2, 7, 3) and out[0, 4, 0] == 9


def test_list_photos_uses_the_demo_order_and_any_extra_photo(tmp_path):
    for n in ("w2_horses_o.jpg", "7C200563_o.jpg", "mine.png", "notes.txt"):
        (tmp_path / n).write_bytes(b"x")
    got = list_photos(tmp_path)
    assert [p["slug"] for p in got] == ["7C200563", "w2_horses", "mine"]
    assert got[0]["name"] == "轉輪" and got[2]["name"] == "mine"


def test_html_has_three_columns_and_no_inline_scripts_from_elsewhere():
    entries = [dict(slug="w2_horses", name="草原上的馬", ar=1.5, ref=True, page="https://commons.wikimedia.org/wiki/File:Horse_Whispers_(Unsplash).jpg"),
               dict(slug="mine", name="mine", ar=0.75, ref=False)]
    html = build_html(entries)
    assert html.startswith("<!DOCTYPE html>")
    assert '"slug": "w2_horses"' in html and '"ref": true' in html and '"ref": false' in html
    for suffix in ('"_0"', '"_1"', '"_ref"', "_o.jpg", "_t.jpg"):  # files next to index.html: <slug> + suffix
        assert suffix in html
    assert "SHARP 原版" in html and "SHARP_DEMO" in html and "我們的版本" in html
    assert "<script src" not in html and "http://" not in html
    assert html.count("Wikimedia") >= 1


def test_extract_demo_images_from_the_img_table():
    html = 'const IMG = {"sp2/ab_o.jpg":"data:image/jpeg;base64,/9j/AAEC", "sp2/ab_1.jpg":"data:image/jpeg;base64,/9j/AwQ="};'
    got = extract_demo_images(html)
    assert set(got) == {"ab_o.jpg", "ab_1.jpg"} and got["ab_o.jpg"][:2] == b"\xff\xd8"


@pytest.mark.skipif(not (ROOT / "SHARP_DEMO" / "SHARP_DEMO.html").exists(), reason="SHARP_DEMO.html not in this checkout")
def test_sharp_demo_html_has_every_photo_and_its_result_sprite():
    got = extract_demo_images((ROOT / "SHARP_DEMO" / "SHARP_DEMO.html").read_text(encoding="utf-8"))
    for slug, _, _ in DEMO_PHOTOS:
        for suf in ("_o", "_t", "_0", "_1"):
            assert got[f"{slug}{suf}.jpg"][:2] == b"\xff\xd8"


def test_laptop_script():
    raw = (ROOT / "scripts" / "run_proposal_extras.cmd").read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode()
    assert "eval_wild_min.py --rescore" in text and "make_demo_page.py" in text and "pytest" in text
    assert "outputs\\eval_wild_min" in text


def test_rescore_keeps_its_own_errors_file(tmp_path):
    from eval_wild_utils import errors_path, run_scenes
    assert errors_path(tmp_path / "results.json").name == "errors.json"
    assert errors_path(tmp_path / "results_fullres.json").name == "errors_fullres.json"
    (tmp_path / "errors.json").write_text('{"scenes/scene_024": "old"}', encoding="utf-8")

    def boom(scene):
        raise KeyError(None)

    run_scenes(["scenes/scene_024"], tmp_path / "results_fullres.json", boom, log=lambda *a: None)
    assert "old" in (tmp_path / "errors.json").read_text(encoding="utf-8")  # the 512 px run's file is left alone
    assert "KeyError" in (tmp_path / "errors_fullres.json").read_text(encoding="utf-8")
