import numpy as np

from demo_steps.scene_parse import SceneItem, SceneLayout, layout_from_json, layout_to_json, parse_layout_json, sanity_check

REPLY = """Sure, here is the layout:
```json
{"items": [
  {"label": "mug", "kind": "object", "shape": "cylinder", "upright": true, "box": [400, 300, 600, 700]},
  {"label": "huge table", "kind": "object", "shape": "plane", "upright": false, "box": [0, 400, 1000, 1000]},
  {"label": "night sky", "kind": "surface", "shape": "plane", "upright": false, "box": [0, 0, 1000, 300]}
 ],
 "edges": {"left": "more table", "right": "a wall", "top": "sky", "bottom": "table"},
 "background": "wooden table in front of a white wall"}
```"""


def test_parse_reply_with_code_fence_and_normalised_boxes():
    lay = parse_layout_json(REPLY, width=200, height=100)
    assert [it.label for it in lay.items] == ["mug", "huge table", "night sky"]
    assert lay.items[0].box == (80.0, 30.0, 120.0, 70.0)
    assert lay.edges["right"] == "a wall" and "wooden" in lay.background


def test_parse_thinking_reply_with_repeated_json():
    # Qwen3.5 thinking mode: reasoning, </think>, and the JSON answer emitted twice (seen on a real run).
    one = '```json\n{"items": [{"label": "mug", "kind": "object", "shape": "cylinder", "upright": true, "box": [400, 300, 600, 700]}], "edges": {"left": "a {curly} wall"}, "background": "table"}\n```'
    reply = "Thinking about {the cup}...\n</think>\n\n" + one + "\n</think>\n\n" + one
    lay = parse_layout_json(reply, width=200, height=100)
    assert [it.label for it in lay.items] == ["mug"] and lay.edges["left"] == "a {curly} wall"


def test_sanity_check_large_object_becomes_surface_and_sky_far():
    lay = parse_layout_json(REPLY, width=200, height=100)
    masks = [np.zeros((100, 200), bool) for _ in lay.items]
    masks[0][30:70, 80:120] = True
    masks[1][40:100, :] = True  # 60% of the frame
    masks[2][:30, :] = True
    lay2, masks2 = sanity_check(lay, masks, big_frac=0.5)
    kinds = {it.label: it.kind for it in lay2.items}
    assert kinds == {"mug": "object", "huge table": "surface", "night sky": "far"}


def test_sanity_check_drops_empty_mask_and_bad_shape():
    lay = SceneLayout(items=[SceneItem("ghost", "object", "disc", True, (0, 0, 1, 1)), SceneItem("x", "object", "blob", True, (0, 0, 5, 5))], edges={}, background="")
    m = [np.zeros((10, 10), bool), np.ones((10, 10), bool) & (np.arange(10)[:, None] < 2)]
    lay2, m2 = sanity_check(lay, m)
    assert [it.label for it in lay2.items] == ["x"] and lay2.items[0].shape == "organic"


def test_json_round_trip():
    lay = parse_layout_json(REPLY, width=200, height=100)
    assert layout_from_json(layout_to_json(lay)) == lay


def test_parse_reply_with_thinking_and_duplicate_json():
    # Qwen3.5 on James's 5070 Ti: reasoning, then </think>, then the same JSON twice.
    one = '{"items": [{"label": "cup", "kind": "object", "shape": "cylinder", "upright": true, "box": [100, 200, 300, 600]}], "edges": {"left": "wall"}, "background": "kitchen"}'
    text = 'The user wants a layout. I think {"draft": 1} is wrong.\n</think>\n\n```json\n' + one + "\n```\n" + one + "\n"
    lay = parse_layout_json(text, 1000, 1000)
    assert [i.label for i in lay.items] == ["cup"]
    assert lay.background == "kitchen"


def test_parse_prefers_object_with_items():
    text = '{"note": "x"}\n{"items": [{"label": "table", "kind": "surface", "shape": "plane", "box": [0, 500, 1000, 1000]}]}'
    lay = parse_layout_json(text, 100, 100)
    assert [i.label for i in lay.items] == ["table"]
