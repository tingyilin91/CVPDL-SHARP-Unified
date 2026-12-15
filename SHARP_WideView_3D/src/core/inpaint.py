"""Cost-effective generative fill for SHARP (LaMa, 200 MB TorchScript, runs inside the sharp env).

Two uses:
  * outpaint(): extend the input photo beyond its borders before SHARP, so orbiting the camera
    reveals plausible content instead of smeared edge Gaussians (out-of-view regions).
  * layer-2 recolouring: SHARP predicts 2 Gaussian layers per pixel; layer 2 sits on a
    "behind" depth and is what shows up in disoccluded regions. Near depth edges we recolour it
    with a LaMa background fill (see methods.py, E04).

Checkpoint: checkpoints/big-lama.pt (IOPaint release, md5 e3aa4aaa15225a33ec84f9f4bc47e500).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
LAMA_CKPT = ROOT / "checkpoints" / "big-lama.pt"
_LAMA = None


def lama():
    global _LAMA
    if _LAMA is None:
        _LAMA = torch.jit.load(str(LAMA_CKPT), map_location="cuda").eval()
    return _LAMA


@torch.no_grad()
def lama_inpaint(img: np.ndarray, mask: np.ndarray, max_side: int = 1536, ret_small: bool = False):
    """Inpaint HxWx3 uint8 where mask (HxW bool) is True. Runs LaMa at <= max_side and pastes
    the upsampled fill back into the untouched original pixels."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    hh, ww = max(8, round(h * s / 8) * 8), max(8, round(w * s / 8) * 8)
    x = torch.from_numpy(np.ascontiguousarray(img)).cuda().permute(2, 0, 1)[None].float() / 255.0
    m = torch.from_numpy(np.ascontiguousarray(mask)).cuda()[None, None].float()
    xs = F.interpolate(x, size=(hh, ww), mode="area")
    ms = (F.interpolate(m, size=(hh, ww), mode="area") > 0).float()
    # TorchScript re-optimizes for every new input size (0.9-1.6 s each time, i.e. on every new photo); without
    # that pass a new size costs nothing extra and the steady speed is the same (~0.07 s at 1024, E41 12/07)
    with torch.jit.optimized_execution(False):
        out = lama()(xs * (1 - ms), ms).clamp(0, 1)
    full = torch.where(m > 0, F.interpolate(out, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1), x)
    res = (full[0].permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
    if ret_small:  # also LaMa's own output and hole at its working size (for cheap checks on the fill)
        return res, (out[0].permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy(), ms[0, 0].bool().cpu().numpy()
    return res


def pad_with_mask(img: np.ndarray, margins: tuple[int, int, int, int], mode: str = "reflect"):
    """Pad (top, bottom, left, right). Returns (padded image, mask of the new pixels)."""
    t, b, l, r = margins
    pad = ((t, b), (l, r), (0, 0))
    out = np.pad(img, pad, mode="reflect" if mode == "lama" else mode)
    mask = np.ones(out.shape[:2], bool)
    mask[t:t + img.shape[0], l:l + img.shape[1]] = False
    if mode == "lama":
        out = lama_inpaint(out, mask)
    return out, mask
