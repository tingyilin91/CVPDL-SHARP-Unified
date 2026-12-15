"""L12 Professional Cinematographer / VFX Matte-Painting Prompt Controller for FLUX.1 Fill.

Generates rich, technical, side-specific, purely positive prompts (materials, micro-textures,
linear perspective & line continuity, exact lighting/color temperature, and numerically verified
optical bokeh/sharpness) for ANY unseen photo using local Qwen3.5-4B + edge_sigma cross-check.
"""
from __future__ import annotations

import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402
import l11_fill as FL  # noqa: E402

PROMPT_CACHE = L.ROOT / "work" / "fast_ext" / "l12" / "prompts_v2"

DIRECTOR_ASK = """You are a senior VFX matte-painting supervisor preparing seamless ENVIRONMENT-ONLY scene-extension prompts for a high-resolution diffusion inpainting model.
Inspect what sits RIGHT AT the outermost 10% strip of the LEFT, RIGHT, TOP, and BOTTOM boundaries — especially how background materials change from left to right along TOP/BOTTOM, and from top to bottom along LEFT/RIGHT!
Reply with ONLY valid compact JSON in this exact schema:
{
  "lighting": "8-14 words describing PURE light direction, time of day, color temperature, and shadow softness ONLY — NEVER mention any object, structure, color of a foreground subject, gate, pillar, person, or animal",
  "optics": "8-12 words describing PURE photographic sharpness, exposure, and natural color grading ONLY — NEVER mention any object or foreground subject",
  "sides": {
    "left": {
      "materials": "12-20 words naming ONLY the background environment materials actually touching the outermost LEFT strip (top to bottom)",
      "geometry": "8-14 words describing horizon height, perspective lines, ground/path slope, or tree canopy continuing leftward",
      "continuation": "8-14 words describing ONLY the uninterrupted natural environment continuing leftward (NEVER duplicate or mirror foreground structures that do not touch the left edge)"
    },
    "right": {
      "materials": "12-20 words naming ONLY materials actually touching the outermost RIGHT strip (top to bottom)",
      "geometry": "...",
      "continuation": "..."
    },
    "top": {
      "materials": "12-20 words naming ONLY sky/canopy/background materials actually touching the outermost TOP strip (left to right)",
      "geometry": "...",
      "continuation": "..."
    },
    "bottom": {
      "materials": "12-20 words naming exact spatial layout from left to right actually touching the outermost BOTTOM strip (e.g. water on left continuing straight down, vertical wall face on center-right continuing straight down)",
      "geometry": "8-14 words describing strictly vertical/perspective downward continuation of each segment separately",
      "continuation": "8-14 words describing each bottom surface continuing straight down in its own spatial region"
    }
  }
}
STRICT RULES:
- Keep every field concise so each side's combined prompt stays under 60 words.
- Use ONLY concrete positive visual descriptions (what IS physically at that outermost boundary).
- NEVER write negative words ("no", "not", "without", "avoid", "empty", "missing").
- NEVER write meta words ("photo", "image", "picture", "edge", "border", "frame", "crop", "camera").
- CRITICAL TWO-CASE EXTENSION RULE:
  1. Pure background edge (no object cut off at that edge): extend ONLY the existing background environment (open sky, forest, water, ground, path, plain wall) — NEVER invent or add any new building, tower, landmark, gate, pillar, person, or animal where none exists at the boundary!
  2. Cut-off object touching an edge (an existing object/subject/wall/limb is literally sliced by that boundary): analyze its exact material, color, and anatomy/structure and complete ONLY that sliced object naturally while extending pure background everywhere else along that edge!
- NEVER mention any interior foreground subject in lighting/optics or in sides it does not touch!
- If two different surfaces meet along the bottom or top boundary (e.g. water on one side and a wall or path on the other), explicitly state each surface continues straight down in its own position; NEVER extend a wall across open water or sky.
"""

# Words that cause FLUX.1 Fill to draw picture frames or hallucinate negated objects
_NEG_PAT = re.compile(r"\b(?:no|not|without|avoid|never|none|missing)\s+[a-zA-Z0-9_-]+(?:\s+[a-zA-Z0-9_-]+)?", re.IGNORECASE)
_META_PAT = re.compile(r"\b(?:photo(?:graph|graphy)?|image|picture|edge|border|frame|framing|canvas|cropped?|camera)\b", re.IGNORECASE)


def sanitize_flux_prompt(text: str) -> str:
    s = _NEG_PAT.sub("", text or "")
    s = _META_PAT.sub("", s)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:")
    return s


def _optical_focus_phrase(img_s: np.ndarray, side: str) -> tuple[str, float]:
    """Numerically measure border optical blur (edge_sigma) and convert into exact lens focus prompt."""
    sig = float(FL.edge_sigma(img_s, side))
    if sig < 1.85:
        return "tack-sharp crisp fine micro-detail, deep focus f/8 lens clarity, realistic sharp texture", sig
    if sig < 3.0:
        return "natural crisp photographic detail with authentic realistic surface texture", sig
    return "soft natural shallow depth-of-field bokeh matching the surrounding background", sig


def get_professional_side_prompts(slug: str, img_s: np.ndarray, force: bool = False,
                                  exclude_nouns: list[str] | None = None) -> tuple[dict[str, str], dict]:
    """Return (side_prompts_dict, raw_director_json) for all 4 sides, cached per slug."""
    PROMPT_CACHE.mkdir(parents=True, exist_ok=True)
    cp = PROMPT_CACHE / f"{slug}.json"
    js = None
    if cp.exists() and not force:
        try:
            js = json.loads(cp.read_text())
        except Exception:
            js = None

    if not isinstance(js, dict) or "sides" not in js:
        from m2_vlm import VLM
        v = VLM()
        txt, _ = v.ask([img_s], DIRECTOR_ASK, think=False, max_new=1400)
        js = L._json_any(txt)
        if not isinstance(js, dict) or "sides" not in js:
            js = {"lighting": "natural ambient daylight with consistent exposure", "optics": "realistic natural color and fine authentic detail", "sides": {}, "_raw": txt}
        cp.write_text(json.dumps(js, indent=2, ensure_ascii=False))
        del v
        gc.collect()
        torch.cuda.empty_cache()

    # Build optional regex to strip foreground subject nouns so FLUX never duplicates the main subject into margins
    subj_pat = None
    if exclude_nouns:
        toks = set()
        for nm in exclude_nouns:
            for w in re.findall(r"[a-zA-Z]{4,}", str(nm).lower()):
                if w not in ("with", "from", "near", "dark", "light", "blue", "green", "white", "black", "grey", "gray", "brown", "wood", "wooden", "stone", "water", "tree", "trees", "grass", "snow", "wall", "road", "path", "concrete", "building"):
                    toks.add(re.escape(w))
        if toks:
            subj_pat = re.compile(r"\b(?:" + "|".join(sorted(toks)) + r")s?\b", re.IGNORECASE)

    def _clean(s: str) -> str:
        c = sanitize_flux_prompt(s)
        if subj_pat is not None:
            c = subj_pat.sub("", c)
            c = re.sub(r"\s*,\s*,+", ", ", c)
            c = re.sub(r"\s+", " ", c).strip(" ,.;:")
        return c

    lighting = _clean(str(js.get("lighting") or ""))
    optics = _clean(str(js.get("optics") or ""))
    sides_raw = js.get("sides") if isinstance(js.get("sides"), dict) else {}

    prompts: dict[str, str] = {}
    sigmas: dict[str, float] = {}
    gray_u = np.mean(img_s.astype(np.float32), axis=2)
    H_s, W_s = gray_u.shape
    strips = {
        "left": gray_u[:, :min(24, W_s)],
        "right": gray_u[:, max(0, W_s - 24):],
        "top": gray_u[:min(24, H_s), :],
        "bottom": gray_u[max(0, H_s - 24):, :],
    }
    for side in ("left", "right", "top", "bottom"):
        sd = sides_raw.get(side) if isinstance(sides_raw.get(side), dict) else {}
        mat = _clean(str(sd.get("materials") or ""))
        geo = _clean(str(sd.get("geometry") or ""))
        cont = _clean(str(sd.get("continuation") or ""))
        focus_txt, sig = _optical_focus_phrase(img_s, side)
        sigmas[side] = round(sig, 2)

        # Universal Low-Texture Border Guard (top/left/right): if >=80% of the actual 24px border strip is smooth plain
        # sky/fog/wall, NEVER feed structure/horizon nouns that cause FLUX to hallucinate towers, gates, or mountains!
        st_arr = strips[side]
        gx = np.abs(np.diff(st_arr, axis=1, prepend=st_arr[:, :1]))
        gy = np.abs(np.diff(st_arr, axis=0, prepend=st_arr[:1, :]))
        smooth_frac = float(((gx + gy) < 4.5).mean())
        if (side == "top" and smooth_frac >= 0.72) or (side in ("left", "right") and smooth_frac >= 0.82):
            prompts[side] = f"smooth uninterrupted open sky and soft natural atmosphere fading seamlessly outward, {lighting}, {focus_txt}"
        else:
            parts = [p for p in (cont, focus_txt, mat, geo, lighting, optics) if p]
            prompts[side] = ", ".join(parts)

    return prompts, {"director": js, "edge_sigmas": sigmas, "prompts": prompts}


if __name__ == "__main__":
    # Standalone smoke test: ./genfill.sh tools/fast_ext/l12_prompt.py 7C200563
    from l11_step2 import crop_work
    import l11_camera as CAM
    from PIL import Image
    for arg in sys.argv[1:]:
        info = L.load_photo_auto(L.intake(arg) or arg)
        img, _, _ = crop_work(info)
        S = CAM.LONG / max(img.shape[:2])
        img_s = np.asarray(Image.fromarray(img).resize((round(img.shape[1] * S), round(img.shape[0] * S)), Image.LANCZOS))
        pr, meta = get_professional_side_prompts(info["slug"], img_s, force=True)
        print(f"=== {info['slug']} sigmas={meta['edge_sigmas']} ===")
        for k, v in pr.items():
            print(f"  [{k}] {v}")
