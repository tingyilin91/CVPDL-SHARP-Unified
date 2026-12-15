"""eval-wild fix (2026-12-15): the laptop run failed every scene with KeyError 'cup/scene_016/metadata'
because zip entries carry a prefix (cup/scenes/scene_016/...). Requested names are now resolved
against the cup val list (hand scenes excluded, endswith match), as eval_wildrgbd_unified.py does.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_wild_utils import parse_scenes, resolve_scenes, run_scenes, scene_list_report, short_name  # noqa: E402


class FakeZip:
    """Stands in for RemoteSplitZip: only .read(name) -> bytes, entries carry the 'scenes/' prefix."""

    def __init__(self, val, hand=()):
        self.files = {
            "cup/nvs_list.json": json.dumps({"train": ["scenes/scene_001"], "val": list(val)}).encode(),
            "cup/types.json": json.dumps({"hand": list(hand)}).encode(),
        }
        for s in val:
            self.files[f"cup/{s}/metadata"] = b"{}"

    def read(self, name):
        return self.files[name]  # KeyError like the real zip for a wrong name


VAL = [f"scenes/scene_{i:03d}" for i in (3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 40)]


def test_prefixed_names_resolve_and_load_paths_exist():
    z = FakeZip(VAL, hand=["scenes/scene_018"])
    res = resolve_scenes(z, parse_scenes("16-25,99"))
    assert res["resolved"] == [f"scenes/scene_{i:03d}" for i in (16, 17, 19, 20, 21, 22, 23, 24, 25)]
    for s in res["resolved"]:
        z.read(f"cup/{s}/metadata")  # the path load_wildrgbd_scene reads now exists
    assert res["missing"] == {"scene_018": "hand scene (excluded like the unified eval)", "scene_099": "not in the cup val list"}
    assert res["val_index"]["scenes/scene_016"] == 1  # position in the val list after hand removal
    assert res["first_n"] == VAL[:1] + VAL[1:3] + VAL[4:11]  # what --scenes 10 would pick (hand removed)


def test_first_n_token_picks_the_val_list_head():
    z = FakeZip(VAL, hand=["scenes/scene_018"])
    assert parse_scenes("first:10") == ["first:10"]
    res = resolve_scenes(z, parse_scenes("first:3"))
    assert res["resolved"] == ["scenes/scene_003", "scenes/scene_016", "scenes/scene_017"]
    assert res["missing"] == {}


def test_report_names_the_full_names_and_compares_with_scenes_10():
    z = FakeZip(VAL)
    text = scene_list_report(resolve_scenes(z, parse_scenes("16-25")))
    assert "scenes/scene_016 (val #1)" in text
    assert "same as --scenes 10 (first 10 val scenes): no" in text
    z2 = FakeZip(VAL[1:11])
    assert "same as --scenes 10 (first 10 val scenes): yes" in scene_list_report(resolve_scenes(z2, parse_scenes("16-25")))
    assert short_name("scenes/scene_016") == "scene_016"


def test_old_bare_name_errors_are_dropped_on_rerun(tmp_path):
    path = tmp_path / "results.json"
    (tmp_path / "errors.json").write_text(json.dumps({"scene_016": "KeyError: 'cup/scene_016/metadata'"}))
    res = run_scenes(["scenes/scene_016"], path, lambda s: dict(targets=[], seconds=1.0))
    assert list(res) == ["scenes/scene_016"]
    assert json.loads((tmp_path / "errors.json").read_text()) == {}
