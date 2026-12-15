"""Step 2: understand the picture first.

A VLM (Qwen3.5-4B by default) lists objects vs background surfaces, each object's shape
(disc / box / cylinder / organic / plane), whether it stands upright, and what lies beyond each
frame edge. SAM 2.1 cuts masks from its boxes. Every label then passes geometric checks.
The result is saved as scene_layout.json (+ masks.npz) so it can be cached or hand-edited.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

import numpy as np

SHAPES = ("disc", "box", "cylinder", "organic", "plane")
KINDS = ("object", "surface", "far")
FAR_KEYWORDS = ("sky", "cloud", "star", "mountain", "horizon", "distant", "skyline", "sea", "ocean")

PROMPT = """You are analysing one photo for 3D reconstruction. Reply with JSON only:
{"items": [{"label": str, "kind": "object" | "surface" | "far", "shape": "disc" | "box" | "cylinder" | "organic" | "plane",
            "upright": bool, "box": [x0, y0, x1, y1]}],
 "edges": {"left": str, "right": str, "top": str, "bottom": str},
 "background": str}
Rules: "object" = a separate thing that could be removed (cup, person, car, horse); "surface" = table, floor,
wall, road, building facade; "far" = sky, distant mountains, horizon. shape: round flat things (plates, wheels,
coins, clock faces, cup rims) are "disc"; boxes/books/buildings "box"; cans/bottles "cylinder"; people,
animals, plants "organic"; flat surfaces "plane". box uses integers 0-1000 relative to image width/height.
edges: what continues just beyond each image edge. background: one sentence describing the background
behind the objects, suitable as an image-generation prompt."""


@dataclass
class SceneItem:
    label: str
    kind: str
    shape: str
    upright: bool
    box: tuple[float, float, float, float]  # pixels, x0 y0 x1 y1


@dataclass
class SceneLayout:
    items: list[SceneItem]
    edges: dict[str, str] = field(default_factory=dict)
    background: str = ""


def _extract_json(text: str) -> dict:
    """First complete JSON object in the reply (after any reasoning block), preferring one with "items".

    Thinking models (e.g. Qwen3.5) emit reasoning + `</think>` and may repeat the JSON answer, so a
    first-"{"-to-last-"}" slice is not valid JSON.
    """
    t = text.rsplit("</think>", 1)[-1]
    t = re.sub(r"```(?:json)?", "", t)
    dec = json.JSONDecoder()
    first = None
    for m in re.finditer(r"\{", t):
        try:
            obj, _ = dec.raw_decode(t, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "items" in obj:
                return obj
            first = first if first is not None else obj
    if first is None:
        raise ValueError("no JSON object in VLM reply")
    return first


def parse_layout_json(text: str, width: int, height: int, box_scale: float = 1000.0) -> SceneLayout:
    """Parse the VLM's reply; boxes come as 0..box_scale relative coords and are converted to pixels."""
    d = _extract_json(text)
    items = []
    for it in d.get("items", []):
        b = it.get("box") or [0, 0, box_scale, box_scale]
        x0, y0, x1, y1 = (float(v) for v in b[:4])
        box = (
            float(np.clip(x0 / box_scale * width, 0, width)),
            float(np.clip(y0 / box_scale * height, 0, height)),
            float(np.clip(x1 / box_scale * width, 0, width)),
            float(np.clip(y1 / box_scale * height, 0, height)),
        )
        items.append(
            SceneItem(
                label=str(it.get("label", "thing")),
                kind=str(it.get("kind", "object")).lower(),
                shape=str(it.get("shape", "organic")).lower(),
                upright=bool(it.get("upright", False)),
                box=box,
            )
        )
    edges = {k: str(v) for k, v in (d.get("edges") or {}).items()}
    return SceneLayout(items=items, edges=edges, background=str(d.get("background", "")))


def sanity_check(
    layout: SceneLayout, masks: list[np.ndarray], big_frac: float = 0.5, top_frac: float = 0.05
) -> tuple[SceneLayout, list[np.ndarray]]:
    """Geometric checks on the VLM's labels.

    - empty masks are dropped
    - unknown shapes become "organic", unknown kinds "object"
    - an "object" covering more than `big_frac` of the frame is a background surface
    - sky / distant mountains / horizon touching the top of the frame are the far field
    """
    out_items, out_masks = [], []
    for it, m in zip(layout.items, masks):
        m = np.asarray(m, dtype=bool)
        if not m.any():
            continue
        shape = it.shape if it.shape in SHAPES else "organic"
        kind = it.kind if it.kind in KINDS else "object"
        if kind == "object" and m.mean() > big_frac:
            kind = "surface"
        top_rows = max(1, int(round(top_frac * m.shape[0])))
        if any(k in it.label.lower() for k in FAR_KEYWORDS) and m[:top_rows].any():
            kind = "far"
        if kind == "far" and not m[:top_rows].any():
            kind = "surface"  # far field must reach the top of the frame
        out_items.append(SceneItem(it.label, kind, shape, it.upright, tuple(it.box)))
        out_masks.append(m)
    return SceneLayout(out_items, dict(layout.edges), layout.background), out_masks


def layout_to_json(layout: SceneLayout) -> str:
    return json.dumps(asdict(layout), indent=2, ensure_ascii=False)


def layout_from_json(text: str) -> SceneLayout:
    d = json.loads(text)
    return SceneLayout(
        items=[SceneItem(i["label"], i["kind"], i["shape"], bool(i["upright"]), tuple(float(v) for v in i["box"])) for i in d["items"]],
        edges=dict(d.get("edges", {})),
        background=d.get("background", ""),
    )


def union_mask(masks: list[np.ndarray], layout: SceneLayout, kind: str, shape_hw: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape_hw, dtype=bool)
    for it, m in zip(layout.items, masks):
        if it.kind == kind:
            out |= m
    return out
