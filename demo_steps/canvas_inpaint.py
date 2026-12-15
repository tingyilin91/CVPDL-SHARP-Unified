"""Step 7: whole-canvas background generation.

FLUX.1 Fill dev completes the whole canvas at once in two versions:
  A  outpaint: the photo extended beyond its frame (margins from step 6)
  B  object removed: the background behind the objects
Holes are pre-filled (LaMa when available, else Telea) so the diffusion VAE never sees a
black void, the prompt comes from the VLM's background description, several seeds are run
and the one whose seam colour/detail best matches the photo is kept.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .geometry import dilate

Backend = Callable[[np.ndarray, np.ndarray, str, int], np.ndarray]  # (rgb, mask, prompt, seed) -> rgb
Prefill = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (rgb, mask) -> rgb


def make_outpaint_canvas(rgb: np.ndarray, margins: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pad the photo by the step-6 margins. Returns (canvas, mask of pixels to generate)."""
    L, R, T, B = (int(margins.get(k, 0)) for k in ("left", "right", "top", "bottom"))
    h, w = rgb.shape[:2]
    canvas = np.zeros((h + T + B, w + L + R, 3), dtype=rgb.dtype)
    canvas[T : T + h, L : L + w] = rgb
    mask = np.ones(canvas.shape[:2], dtype=bool)
    mask[T : T + h, L : L + w] = False
    return canvas, mask


def _bands(mask: np.ndarray, band: int) -> tuple[np.ndarray, np.ndarray]:
    inner = mask & dilate(~mask, band)
    outer = ~mask & dilate(mask, band)
    return inner, outer


def _grad_energy(img: np.ndarray, sel: np.ndarray) -> float:
    g = img.astype(np.float64).mean(-1)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:] = np.abs(np.diff(g, axis=1))
    gy[1:] = np.abs(np.diff(g, axis=0))
    e = (gx + gy)[sel]
    return float(e.mean()) if e.size else 0.0


def seam_score(candidate: np.ndarray, reference: np.ndarray, mask: np.ndarray, band: int = 6) -> float:
    """Lower is better: colour mean/std gap and detail gap between the generated rim and the photo rim."""
    inner, outer = _bands(mask.astype(bool), band)
    if not inner.any() or not outer.any():
        return 0.0
    ci = candidate[inner].astype(np.float64)
    ro = reference[outer].astype(np.float64)
    col = np.abs(ci.mean(0) - ro.mean(0)).sum() + 0.5 * np.abs(ci.std(0) - ro.std(0)).sum()
    det = abs(_grad_energy(candidate, inner) - _grad_energy(reference, outer))
    return float(col + det)


def match_color_stats(candidate: np.ndarray, reference: np.ndarray, mask: np.ndarray, band: int = 8) -> np.ndarray:
    """Colour fix: shift the generated region's per-channel mean to the photo rim around it.

    Only the mean moves (a thin rim's spread would flatten real texture).
    """
    m = mask.astype(bool)
    _, outer = _bands(m, band)
    if not m.any() or not outer.any():
        return candidate.copy()
    out = candidate.astype(np.float64)
    delta = reference[outer].astype(np.float64).mean(0) - out[m].mean(0)
    out[m] += delta
    return np.clip(np.round(out), 0, 255).astype(candidate.dtype)


class CanvasCompleter:
    def __init__(
        self,
        backend: Backend,
        seeds: tuple[int, ...] = (0, 1),
        prefill: Prefill | None = None,
        color_fix: bool = False,
        band: int = 6,
    ):
        self.backend = backend
        self.seeds = tuple(seeds)
        self.prefill = prefill
        self.color_fix = color_fix
        self.band = band

    def prepare(self, prompts: list[str]) -> None:
        """Tell the backend every prompt up front (FLUX encodes them once with T5 on the CPU)."""
        if hasattr(self.backend, "prepare"):
            self.backend.prepare(prompts)

    def complete(self, rgb: np.ndarray, mask: np.ndarray, prompt: str) -> tuple[np.ndarray, dict]:
        m = mask.astype(bool)
        base = self.prefill(rgb, m) if self.prefill is not None else rgb
        best, best_score, scores = None, np.inf, {}
        for seed in self.seeds:
            out = np.asarray(self.backend(base, m, prompt, seed)).copy()
            out[~m] = rgb[~m]  # known pixels stay exactly the photo
            if self.color_fix:
                out = match_color_stats(out, rgb, m, band=self.band)
                out[~m] = rgb[~m]
            sc = seam_score(out, rgb, m, band=self.band)
            scores[int(seed)] = sc
            if sc < best_score:
                best, best_score, chosen = out, sc, int(seed)
        return best, dict(chosen_seed=chosen, seam_scores=scores, prompt=prompt)
