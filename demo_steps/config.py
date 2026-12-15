"""Model settings for the demo steps (torch-free so the CLI and its tests import without a GPU stack)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .vram import FLUX_GGUF_REPO


@dataclass
class DemoModelConfig:
    parse: str = "vlm"  # vlm | rembg
    vlm_model: str = "Qwen/Qwen3.5-4B"
    vlm_quant: str = "none"  # none | 4bit (bitsandbytes NF4)
    vlm_thinking: bool = False  # Qwen3.5 reasoning before the answer (slow, not needed for the layout JSON)
    sam_model: str = "facebook/sam2.1-hiera-large"
    flux_model: str = "black-forest-labs/FLUX.1-Fill-dev"  # config, VAE, text encoders
    flux_quant: str = "auto"  # auto | bf16 | Q8_0 | Q6_K | Q5_K_S | Q4_K_S | Q3_K_S
    flux_gguf_repo: str = FLUX_GGUF_REPO
    flux_max_side: int = 1024
    flux_steps: int = 28
    flux_guidance: float = 30.0
    prefill: str = "lama"  # lama | telea
    gravity: str = "geocalib"  # geocalib | camera
    depth_prior: bool = True
    depth_prior_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    offload_sharp: bool = True  # move SHARP to CPU before the layered steps
    extra: dict = field(default_factory=dict)
