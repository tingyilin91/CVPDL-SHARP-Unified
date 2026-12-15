"""Fitting the demo into a small GPU (8 GB): FLUX weight choice, one model on the GPU at a time,
peak-memory log per step, prompt-embedding cache. Pure Python so it is unit-tested without torch.

FLUX.1 Fill dev GGUF sizes are from YarvixPA/FLUX.1-Fill-dev-gguf (direct conversion of the BFL weights).
Activation sizes are estimates; the per-step peak log in layered_report.json is the real number.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import Any, Callable

FLUX_GGUF_REPO = "YarvixPA/FLUX.1-Fill-dev-gguf"
FLUX_WEIGHTS_GB = {"bf16": 23.8, "Q8_0": 12.7, "Q6_K": 9.86, "Q5_K_S": 8.29, "Q4_K_S": 6.81, "Q3_K_S": 5.24}
FLUX_AUTO_ORDER = ("bf16", "Q8_0", "Q5_K_S", "Q4_K_S", "Q3_K_S")
FLUX_QUANT_CHOICES = ("auto",) + tuple(FLUX_WEIGHTS_GB)


def gguf_filename(quant: str) -> str:
    return f"flux1-fill-dev-{quant}.gguf"


def flux_activation_gb(max_side: int) -> float:
    """Rough peak activations + VAE for one FLUX Fill step at max_side x max_side (estimate)."""
    return 0.4 + 1.0 * (max_side / 1024.0) ** 2


def choose_flux_quant(free_gb: float, max_side: int, forced: str | None = None, margin_gb: float = 0.3) -> tuple[str, str]:
    """Return (weights, offload). offload 'none' = whole transformer on the GPU,
    'sequential' = stream layers from CPU RAM (slow, fits anything)."""
    need = flux_activation_gb(max_side) + margin_gb
    if forced and forced != "auto":
        return forced, "none" if FLUX_WEIGHTS_GB[forced] + need <= free_gb else "sequential"
    for q in FLUX_AUTO_ORDER:
        if FLUX_WEIGHTS_GB[q] + need <= free_gb:
            return q, "none"
    return "Q4_K_S", "sequential"


class GpuSlot:
    """At most one heavy model on the GPU; acquiring another unloads the previous one."""

    def __init__(self):
        self.current = None
        self.name = None
        self.events: list[tuple[str, str]] = []

    def acquire(self, name: str, model):
        if self.current is model:
            return model
        self.release()
        self.current, self.name = model, name
        self.events.append(("load", name))
        return model

    def release(self):
        if self.current is not None:
            self.current.unload()
            self.events.append(("unload", self.name))
        self.current = self.name = None


class TorchMemory:
    def __init__(self, torch):
        self.torch = torch

    def reset_peak(self):
        self.torch.cuda.empty_cache()
        self.torch.cuda.reset_peak_memory_stats()

    def peak_gb(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 2**30

    def free_gb(self) -> float:
        return self.torch.cuda.mem_get_info()[0] / 2**30


def torch_memory():
    """TorchMemory if CUDA is available, else None (logging becomes a no-op)."""
    try:
        import torch
    except ImportError:
        return None
    return TorchMemory(torch) if torch.cuda.is_available() else None


class MemoryLog:
    """Peak GPU memory per named step (GB). A step that raises is kept and named in `failed`."""

    def __init__(self, mem=None):
        self.mem = mem
        self.peaks: dict[str, float] = {}
        self.failed: str | None = None

    @contextmanager
    def step(self, name: str):
        if self.mem is None:
            yield
            return
        self.mem.reset_peak()
        try:
            yield
        except BaseException:
            self.failed = name
            raise
        finally:
            p = round(float(self.mem.peak_gb()), 2)
            self.peaks[name] = max(p, self.peaks.get(name, 0.0))

    def free_gb(self) -> float | None:
        return None if self.mem is None else float(self.mem.free_gb())

    def as_dict(self) -> dict[str, float]:
        return dict(self.peaks)


def prompt_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


class PromptEmbedCache:
    """Encode each prompt once (T5 on the CPU), optionally persisted via save_fn/load_fn keyed by prompt_key."""

    def __init__(self, encode_fn: Callable[[str], Any], save_fn=None, load_fn=None):
        self.encode_fn, self.save_fn, self.load_fn = encode_fn, save_fn, load_fn
        self.mem: dict[str, Any] = {}

    def get(self, prompt: str):
        k = prompt_key(prompt)
        if k in self.mem:
            return self.mem[k]
        v = self.load_fn(k) if self.load_fn is not None else None
        if v is None:
            v = self.encode_fn(prompt)
            if self.save_fn is not None:
                self.save_fn(k, v)
        self.mem[k] = v
        return v
