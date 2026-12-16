"""M2-VLM: a reasoning vision-language model (Qwen3.5-4B, checkpoints/qwen3.5-4b, Apache-2.0) that looks at the
photo and at the generated side views, so the generator is told what to continue and its result is checked.

Three calls, all generic (the same prompts for every photo, no per-photo text):
  analyze(photo)          -> scene JSON: main subjects, every other thing with identity (people, faces, characters,
                             text, animals) with box + appearance, the background, front/back order
  check(photo, view, box) -> does the redrawn side view keep the same people / things, is anything new, are seams
                             visible (scores 0-10 + boxes of the worst spots)
The model never shares the card with FLUX or SHARP: load(), use, release().

    python src/core/m2_vlm.py <photo-prefix>       (smoke test: prints the analysis and its time)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SELF = Path(__file__).resolve().parent
ROOT = SELF.parents[1]
CK = ROOT / "checkpoints" / "qwen3.5-4b"

ANALYZE = """You are helping a program turn this single photo into a 3D scene that can be rotated a little to the left and right.
When the camera rotates, an image generator must draw parts the photo does not show: the sides of objects, what is behind them, and what lies just outside the frame.
Study the photo and answer with JSON only, in this exact shape:
{
 "background": "the surfaces and layout behind everything (ground, walls, fences, plants, sky), as it would continue to the left and right",
 "lighting": "light direction, time of day, colour cast",
 "style": "photo or illustration, lens look (depth of field, grain)",
 "main_subjects": [{"name": "...", "box": [x0, y0, x1, y1], "appearance": "..."}],
 "others": [{"name": "...", "kind": "person|face|character|animal|text|vehicle|object", "box": [x0, y0, x1, y1],
             "appearance": "colours, clothing, pose, what hides part of it", "behind": "name of what is in front of it or null"}]
}
Boxes use 0-1000 coordinates of the image (x right, y down). List people in "others", including small or half hidden ones near
the main subjects (not in "main_subjects" unless the photo is about them); at most 8 entries, largest and nearest first; a distant
crowd is part of the background, not separate entries. Describe appearance precisely enough that a painter could continue
the same individual, in at most 20 words each; "background", "lighting" and "style" at most 30 words each.
Do not invent anything you cannot see. Do not list reflections as separate things."""

PROMPT_V = __import__("hashlib").sha1(ANALYZE.encode()).hexdigest()[:10]

CHECK = """Image 1 is an original photo. Image 2 shows the same scene from a camera rotated by a few degrees; some areas of image 2 were redrawn by an image generator, the rest is the photo itself.
Things in the photo that must stay the same individuals: {things}.
Compare carefully and answer with JSON only:
{{
 "same_individuals": 0-10 (10 = every listed person/thing in image 2 is clearly the same individual as in image 1: same clothes, colours, count),
 "changed": ["short description of each individual that became someone/something else"],
 "added": ["short description of each new person/object in image 2 that is not in image 1"],
 "seams": 0-10 (10 = no visible boundary between redrawn and kept areas),
 "bad_boxes": [[x0, y0, x1, y1], ...] (0-1000 coordinates in image 2 of the worst problems, at most 4)
}}"""


def _fit(img: np.ndarray, long: int) -> Image.Image:
    im = Image.fromarray(img)
    s = long / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im


def parse_json(txt: str) -> dict | None:
    txt = txt.split("</think>")[-1]
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    s = m.group(0)
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return _salvage(txt)


def _salvage(txt: str) -> dict | None:
    """N1 : a reply cut off by the token limit (a crowded photo: many "others") is kept up to the last
    complete list item / field, then closed; 7C207129 (tower + crowd) had lost its whole analysis."""
    i = txt.find("{")
    if i < 0:
        return None
    s, stack, cut, instr, esc = txt[i:], [], None, False, False
    for j, c in enumerate(s):
        if instr:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                instr = False
            continue
        if c == '"':
            instr = True
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]":
            if not stack:
                break
            stack.pop()
            if stack:
                cut = (j + 1, list(stack))
    if cut is None:
        return None
    body = re.sub(r",\s*$", "", s[:cut[0]])
    try:
        out = json.loads(body + "".join(reversed(cut[1])))
        return out if isinstance(out, dict) else None
    except json.JSONDecodeError:
        return None


def clean(an: dict | None) -> dict | None:
    """N1: drop repeated entries (a looping reply lists the same person/box many times)."""
    if not an:
        return an
    for key in ("main_subjects", "others"):
        seen, keep = set(), []
        for i, o in enumerate(an.get(key) or []):
            if not isinstance(o, dict):
                continue
            b = o.get("box")
            if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
                continue
            if tuple(b) in seen:
                continue
            seen.add(tuple(b))
            o.setdefault("name", f"{'main' if key == 'main_subjects' else 'thing'}{i + 1}")
            if key == "others" and not o.get("kind"):  # missing field (seen): people words -> person
                nm = str(o["name"]).lower()
                o["kind"] = "person" if any(w in nm for w in ("person", "people", "man", "woman", "child", "girl", "boy")) else "object"
            keep.append(o)
        if key in an:
            an[key] = keep
    return an


class VLM:
    def __init__(self):
        import gc
        from transformers import AutoModelForImageTextToText, AutoProcessor
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        t0 = time.time()
        self.proc = AutoProcessor.from_pretrained(CK)
        self.model = AutoModelForImageTextToText.from_pretrained(CK, dtype=torch.bfloat16, device_map="cuda").eval()
        self.load_s = round(time.time() - t0, 1)

    @torch.no_grad()
    def ask(self, images: list[np.ndarray], text: str, think: bool = False, max_new: int = 900, long: int = 896) -> tuple[str, dict]:
        content = [{"type": "image", "image": _fit(im, long)} for im in images] + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        inp = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors="pt", enable_thinking=think).to("cuda")
        t0 = time.time()
        torch.manual_seed(0)
        from transformers import StoppingCriteria, StoppingCriteriaList
        proc, n0 = self.proc, inp["input_ids"].shape[1]

        class _Loop(StoppingCriteria):  # N1: stop a reply that has started repeating itself (same list item again and again)
            def __call__(self, ids, scores, **kw):
                k = ids.shape[1] - n0
                if k < 100 or k % 8:
                    return False
                t = proc.decode(ids[0, n0:], skip_special_tokens=True)
                boxes = [re.sub(r"\s+", "", b) for b in re.findall(r'"box"\s*:\s*(\[[^\]]*\])', t)]
                if len(boxes) >= 2 and boxes[-1] in boxes[:-1]:  # a box listed twice: the reply is looping
                    return True
                tail = re.sub(r"\s+", " ", t[-160:])
                return k >= 200 and re.sub(r"\s+", " ", t[:-160]).count(tail) >= 1

        out = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05,
                                  stopping_criteria=StoppingCriteriaList([_Loop()]))
        new = out[0, inp["input_ids"].shape[1]:]
        txt = self.proc.decode(new, skip_special_tokens=True)
        return txt, {"s": round(time.time() - t0, 2), "in_tok": int(inp["input_ids"].shape[1]), "out_tok": int(new.numel())}

    def analyze(self, photo: np.ndarray, think: bool = False) -> tuple[dict | None, dict]:
        txt, st = self.ask([photo], ANALYZE, think=think, max_new=1600)
        st["raw"] = txt
        return clean(parse_json(txt)), st

    def check(self, photo: np.ndarray, view: np.ndarray, things: str) -> tuple[dict | None, dict]:
        txt, st = self.ask([photo, view], CHECK.format(things=things), think=False, max_new=300, long=768)
        st["raw"] = txt
        return parse_json(txt), st

    def release(self):
        import gc
        del self.model, self.proc
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def box_px(b, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [float(v) for v in b]
    return (max(0, int(x0 / 1000 * w)), max(0, int(y0 / 1000 * h)), min(w, int(np.ceil(x1 / 1000 * w))), min(h, int(np.ceil(y1 / 1000 * h))))


def main():
    sys.path.insert(0, str(ROOT / "tools"))
    import e41_fast as ef
    stems = ef.FC.resolve_stems(sys.argv[1:])
    v = VLM()
    print("load", v.load_s, flush=True)
    for stem in stems:
        img = ef.FC.load_photo_and_camera(stem)["img"]
        for think in (False, True):
            js, st = v.analyze(img, think=think)
            print(stem, "think" if think else "fast", {k: st[k] for k in ("s", "in_tok", "out_tok")}, flush=True)
            print(json.dumps(js, ensure_ascii=False, indent=1) if js else st["raw"][-3000:], flush=True)


if __name__ == "__main__":
    main()
