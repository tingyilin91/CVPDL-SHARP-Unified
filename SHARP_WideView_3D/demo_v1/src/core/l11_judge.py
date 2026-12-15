"""L11 S6': judging generated fills.  No single fill setting is right for every side of every photo (test:
strength 1.0 continued a sink naturally on one side and drew a brown strip / speckles on another; mirror init drew
a finger).  So: several candidates per region, hard checks against the photo next to the seam, then the VLM scores
the survivors and the best is kept.  LaMa (always plain, never inventive) is the fallback candidate.

Checks on matched strips across the seam (photo inside vs fill outside, per segment along the seam):
  dE      colour/lightness jump (CIELAB, median over segments)
  detail  log ratio of fine-detail energy (|Laplacian|), fill vs photo  (speckle > 0, fog < 0)
  step    seam step: mean |difference across the seam| / mean |difference between neighbouring columns| inside
Before checking, each candidate's detail is matched to the photo edge (blurred until it is not sharper than it).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

import l8_layers as L

STRIP = 24
DE_MAX = 14.0
DETAIL_MAX = 0.9        # |log ratio|
STEP_MAX = 99.0       # column-step ratio is unstable next to defocused edges: reported only


def _lab(img):
    return L._srgb_to_lab8(img).astype(np.float32)


def _strips(img, side, px, py, H, W, w=STRIP):
    """(inside strip, outside strip, seam-adjacent columns) oriented so axis 1 runs away from the seam."""
    if side == "left":
        ins = img[py:py + H, px:px + w][:, ::1]
        out = img[py:py + H, max(0, px - w):px][:, ::-1]
    elif side == "right":
        ins = img[py:py + H, px + W - w:px + W][:, ::-1]
        out = img[py:py + H, px + W:px + W + w]
    elif side == "top":
        ins = np.swapaxes(img[py:py + w, px:px + W], 0, 1)
        out = np.swapaxes(img[max(0, py - w):py, px:px + W][::-1], 0, 1)
    else:
        ins = np.swapaxes(img[py + H - w:py + H, px:px + W][::-1], 0, 1)
        out = np.swapaxes(img[py + H:py + H + w, px:px + W], 0, 1)
    return ins, out


def _detail(x):
    g = x.mean(-1) if x.ndim == 3 else x
    return float(np.mean(np.abs(ndimage.laplace(g.astype(np.float32)))))


def match_detail(comp, rm, side, px, py, H, W):
    """Blur the fill (pixels rm) until its fine detail next to the seam is not above the photo's (speckle and
    over-sharp invented texture next to a defocused edge were the most visible seams)."""
    ins, out = _strips(comp, side, px, py, H, W)
    d_in = _detail(ins) + 1e-3
    best = comp
    for s in (0.0, 0.7, 1.2, 2.0, 3.0, 4.5):
        if s > 0:
            bl = np.stack([ndimage.gaussian_filter(comp[..., c].astype(np.float32), s) for c in range(3)], -1)
            cand = np.where(rm[..., None], np.clip(bl, 0, 255).astype(np.uint8), comp)
        else:
            cand = comp
        _, o = _strips(cand, side, px, py, H, W)
        best = cand
        if _detail(o) <= 1.25 * d_in:
            break
    return best


def seam_checks(comp, side, px, py, H, W):
    ins, out = _strips(comp, side, px, py, H, W)
    n = min(ins.shape[1], out.shape[1])
    if n < 4:
        return {"dE": 0.0, "detail": 0.0, "step": 1.0, "ok": True}
    ins, out = ins[:, :n], out[:, :n]
    li, lo = _lab(ins), _lab(out)
    seg = max(8, ins.shape[0] // 24)
    dEs = []
    for a in range(0, ins.shape[0] - seg + 1, seg):
        dEs.append(float(np.linalg.norm(li[a:a + seg].reshape(-1, 3).mean(0) - lo[a:a + seg].reshape(-1, 3).mean(0))))
    dE = float(np.median(dEs)) if dEs else 0.0
    det = float(np.log((_detail(out) + 1e-3) / (_detail(ins) + 1e-3)))
    gi = li[..., 0]
    go = lo[..., 0]
    across = float(np.mean(np.abs(gi[:, 0] - go[:, 0])))
    inner = float(np.mean(np.abs(np.diff(gi[:, :8], axis=1)))) + 0.5
    step = across / inner
    ok = dE <= DE_MAX and abs(det) <= DETAIL_MAX and step <= STEP_MAX
    return {"dE": round(dE, 2), "detail": round(det, 2), "step": round(step, 2), "ok": bool(ok)}


def judge_crop(comp, side, px, py, H, W):
    """The side region plus an equal-or-larger part of the photo next to it; returns (crop, phrase where the photo is)."""
    Hc, Wc = comp.shape[:2]
    if side in ("left", "right"):
        k = max(px, int(0.45 * W))
        if side == "left":
            c = comp[:, 0:px + k]
            where = f"the right {round(100 * k / (px + k))}% is the original photo, the left part was added"
        else:
            c = comp[:, px + W - k:]
            where = f"the left {round(100 * k / (px + k))}% is the original photo, the right part was added"
    else:
        k = max(py, int(0.45 * H))
        if side == "top":
            c = comp[0:py + k]
            where = f"the bottom {round(100 * k / (py + k))}% is the original photo, the top part was added"
        else:
            c = comp[py + H - k:]
            where = f"the top {round(100 * k / (py + k))}% is the original photo, the bottom part was added"
    return np.ascontiguousarray(c), where


JUDGE_ASK = """This picture is a photo that was extended by a program: {where}.
Judge only the added part. Score from 0 to 10 how believable it is as the real continuation of this photo:
- 10: you cannot tell where the photo ends; objects, lines, edges, texture, blur and lighting continue naturally.
- 5: plausible but the join is visible or the texture/blur/colour differs.
- 0: wrong: a visible seam or band, smeared or speckled texture, repeated pattern, or something new that does not belong (new object, person, hand, text, frame).
Reply with only JSON: {{"score": <0-10>, "problem": "<few words or none>"}}"""


def vlm_score(v, crop, where):
    txt, _ = v.ask([crop], JUDGE_ASK.format(where=where), think=False, max_new=60)
    js = L._json_any(txt)
    try:
        return float(js.get("score")), str(js.get("problem", ""))[:60]
    except Exception:
        import re
        m = re.search(r"(\d+(?:\.\d+)?)", txt or "")
        return (float(m.group(1)) if m else 0.0), (txt or "")[:60]


def region_crop(comp, rm, pad=0.6):
    """In-frame region crop: its box enlarged by `pad` of its size on each side (context around it)."""
    ys, xs = np.nonzero(rm)
    Hc, Wc = rm.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    dy, dx = max(24, int(pad * (y1 - y0))), max(24, int(pad * (x1 - x0)))
    y0, y1, x0, x1 = max(0, y0 - dy), min(Hc, y1 + dy), max(0, x0 - dx), min(Wc, x1 + dx)
    return np.ascontiguousarray(comp[y0:y1, x0:x1]), (y0, y1, x0, x1)


JUDGE_IN_ASK = """In this photo crop, the area outlined in magenta was hidden behind a foreground object and has been
filled in by a program (the object was removed there). Judge only the filled area: score from 0 to 10 how believable
it is as the background that really continues behind the object:
- 10: background texture, lines and edges continue naturally, same blur and lighting.
- 5: plausible but blurry, smeared or slightly off in colour.
- 0: wrong: a smear or dark/bright blob, a ghost of the removed object, or something new (new object, person, text).
Reply with only JSON: {{"score": <0-10>, "problem": "<few words or none>"}}"""


def vlm_score_in(v, comp, rm):
    crop, (y0, y1, x0, x1) = region_crop(comp, rm)
    sub = rm[y0:y1, x0:x1]
    edge = sub ^ ndimage.binary_erosion(sub, iterations=2)
    im = crop.copy()
    im[edge] = (255, 0, 255)
    txt, _ = v.ask([im], JUDGE_IN_ASK, think=False, max_new=60)
    js = L._json_any(txt)
    try:
        return float(js.get("score")), str(js.get("problem", ""))[:60]
    except Exception:
        return 0.0, (txt or "")[:60]


def harmonize_seam(comp, rm, side, px, py, H, W, decay=48.0, inner=8):
    """Remove the low-frequency colour/brightness step across the seam: per position along the seam, the mean of
    `inner` px of photo minus the mean of `inner` px of fill (smoothed along the seam), added to the fill with a
    weight falling off with the distance from the seam.  The photo is never changed."""
    f = comp.astype(np.float32)
    ins, out = _strips(f, side, px, py, H, W, w=inner)
    n = min(ins.shape[1], out.shape[1])
    if n < 2:
        return comp
    diff = ins[:, :n].mean(1) - out[:, :n].mean(1)                     # (along, 3)
    diff = ndimage.gaussian_filter1d(diff, 16, axis=0)
    Hc, Wc = rm.shape
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    if side == "left":
        d = (px - 1 - xx).astype(np.float32); t = np.clip(yy - py, 0, H - 1)
    elif side == "right":
        d = (xx - (px + W)).astype(np.float32); t = np.clip(yy - py, 0, H - 1)
    elif side == "top":
        d = (py - 1 - yy).astype(np.float32); t = np.clip(xx - px, 0, W - 1)
    else:
        d = (yy - (py + H)).astype(np.float32); t = np.clip(xx - px, 0, W - 1)
    w = np.exp(-np.maximum(d, 0) / decay) * rm
    f = f + w[..., None] * diff[t]
    return np.where(rm[..., None], np.clip(f, 0, 255), comp).astype(np.uint8)


PAIR_ASK = """Image 1 and image 2 are two versions of the same photo, extended by a program: {where}.
The added parts differ. Which version's added part looks more like the real continuation of the photo:
objects, lines and texture continue, same blur, colour and lighting, no visible seam or band, nothing new
(no new object, person, hand, text)? Answer with only 1 or 2."""

PAIR_IN_ASK = """Image 1 and image 2 are the same photo crop; a foreground object was removed in one area and the
background behind it was filled in by a program in two different ways (the two images differ only there).
Which fill looks more like the real background continuing behind the object (texture and lines continue,
same blur and lighting, no smear, no blob, no ghost of the object, nothing new)? Answer with only 1 or 2."""


def _pick(txt):
    import re
    m = re.search(r"[12]", txt or "")
    return int(m.group(0)) if m else 0


def pair_pref(v, a, b, ask):
    """+1: a preferred in both orders, -1: b in both, 0: inconsistent (position bias)."""
    t1, _ = v.ask([a, b], ask, think=False, max_new=4)
    t2, _ = v.ask([b, a], ask, think=False, max_new=4)
    p1, p2 = _pick(t1), _pick(t2)
    if p1 == 1 and p2 == 2:
        return 1
    if p1 == 2 and p2 == 1:
        return -1
    return 0
