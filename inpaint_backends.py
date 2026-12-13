"""Pluggable 2D inpainting backends for the CVPDL multi-view pipeline.

Supports:
  - lama   : Local fast LaMa inpainting (simple-lama-inpainting)
  - sdxl   : Local SDXL Inpainting (diffusers)
  - flux   : Local FLUX.1-Fill-dev (diffusers, optional)
  - gemini : Automatic Gemini Image Editing API (google-genai + GEMINI_API_KEY)
  - manual : Read pre-generated inpaint images from a directory (e.g. manual Gemini web UI)
"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from cvpdl_utils import composite_inpaint, overlay_mask_red

LOGGER = logging.getLogger(__name__)


class BaseInpainter:
    """Common interface for 2D inpainting backends."""

    name: str = "base"

    def inpaint(self, rgb_u8: np.ndarray, mask_u8: np.ndarray, view_tag: str) -> np.ndarray:
        raise NotImplementedError

    def unload(self) -> None:
        """Release GPU memory before running SHARP."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class LamaInpainter(BaseInpainter):
    name = "lama"

    def __init__(self):
        from simple_lama_inpainting import SimpleLama

        self.model = SimpleLama()

    def inpaint(self, rgb_u8: np.ndarray, mask_u8: np.ndarray, view_tag: str) -> np.ndarray:
        orig_pil = Image.fromarray(rgb_u8)
        mask_pil = Image.fromarray(mask_u8)
        res_pil = self.model(orig_pil, mask_pil)
        res_rgb = np.array(res_pil)[: rgb_u8.shape[0], : rgb_u8.shape[1]]
        return composite_inpaint(rgb_u8, res_rgb, mask_u8, feather_ksize=7)

    def unload(self) -> None:
        del self.model
        super().unload()


def _prefill_black_holes_for_diffusion(
    rgb_u8: np.ndarray,
    mask_u8: np.ndarray,
    dilate_ksize: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-fill pitch-black disocclusion holes via Telea before SDXL/FLUX so the VAE
    does not encode a solid (0,0,0) void and hallucinate a black background."""
    m = (mask_u8 > 127).astype(np.uint8) * 255
    if dilate_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
        m = cv2.dilate(m, k, iterations=1)
    prefilled = cv2.inpaint(rgb_u8, m, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    return prefilled, m


class SDXLInpainter(BaseInpainter):
    name = "sdxl"

    def __init__(
        self,
        prompt: str = "high quality, sharp texture, natural lighting, photorealistic, seamless background",
        neg_prompt: str = "blurry, smeared, foggy, artifacts, distorted, low quality",
        steps: int = 30,
        guidance: float = 7.5,
        strength: float = 0.99,
        seed: int = 42,
        target_long_side: int = 1024,
    ):
        from diffusers import AutoPipelineForInpainting

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.prompt = prompt
        self.neg_prompt = neg_prompt
        self.steps = steps
        self.guidance = guidance
        self.strength = strength
        self.seed = seed
        self.target_long_side = target_long_side

        self.pipe = AutoPipelineForInpainting.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            torch_dtype=torch.float16,
            variant="fp16",
        ).to(self.device)
        self.pipe.vae.enable_slicing()

    @staticmethod
    def _resize_mult8(img: Image.Image, target_long_side: int) -> Image.Image:
        w, h = img.size
        scale = target_long_side / max(w, h)
        nw = max(8, int(round(w * scale / 8)) * 8)
        nh = max(8, int(round(h * scale / 8)) * 8)
        return img.resize((nw, nh), Image.LANCZOS)

    def inpaint(self, rgb_u8: np.ndarray, mask_u8: np.ndarray, view_tag: str) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        # Pre-fill pitch-black holes so SDXL does not extend black background across the mask
        prefill_rgb, expanded_mask = _prefill_black_holes_for_diffusion(rgb_u8, mask_u8, dilate_ksize=9)
        orig_pil = Image.fromarray(prefill_rgb)
        mask_pil = Image.fromarray(expanded_mask)

        in_img = self._resize_mult8(orig_pil, self.target_long_side)
        in_mask = mask_pil.resize(in_img.size, Image.NEAREST)
        gen = torch.Generator(device=self.device).manual_seed(self.seed)

        out_pil = self.pipe(
            prompt=self.prompt,
            negative_prompt=self.neg_prompt,
            image=in_img,
            mask_image=in_mask,
            num_inference_steps=self.steps,
            guidance_scale=self.guidance,
            strength=self.strength,
            generator=gen,
        ).images[0]
        out_rgb = np.array(out_pil.resize((w, h), Image.LANCZOS))
        return composite_inpaint(rgb_u8, out_rgb, expanded_mask, feather_ksize=9)

    def unload(self) -> None:
        if hasattr(self, "pipe"):
            del self.pipe
        super().unload()


class FluxFillInpainter(BaseInpainter):
    name = "flux"

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-Fill-dev",
        prompt: str = "photorealistic continuation of the scene, matching lighting, perspective, and textures seamlessly",
        steps: int = 28,
        guidance: float = 30.0,
        seed: int = 42,
    ):
        from diffusers import FluxFillPipeline

        self.prompt = prompt
        self.steps = steps
        self.guidance = guidance
        self.seed = seed

        self.pipe = FluxFillPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        self.pipe.enable_model_cpu_offload()

    def inpaint(self, rgb_u8: np.ndarray, mask_u8: np.ndarray, view_tag: str) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        prefill_rgb, expanded_mask = _prefill_black_holes_for_diffusion(rgb_u8, mask_u8, dilate_ksize=9)
        scale = min(1.0, 1024.0 / max(w, h))
        nw = max(16, int(round(w * scale / 16)) * 16)
        nh = max(16, int(round(h * scale / 16)) * 16)

        in_img = Image.fromarray(prefill_rgb).resize((nw, nh), Image.LANCZOS)
        in_mask = Image.fromarray(expanded_mask).resize((nw, nh), Image.NEAREST)
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        out_pil = self.pipe(
            prompt=self.prompt,
            image=in_img,
            mask_image=in_mask,
            height=nh,
            width=nw,
            guidance_scale=self.guidance,
            num_inference_steps=self.steps,
            generator=gen,
        ).images[0]
        out_rgb = np.array(out_pil.resize((w, h), Image.LANCZOS))
        return composite_inpaint(rgb_u8, out_rgb, expanded_mask, feather_ksize=9)

    def unload(self) -> None:
        if hasattr(self, "pipe"):
            del self.pipe
        super().unload()


class GeminiInpainter(BaseInpainter):
    """Automatic 2D inpainting via Google GenAI Gemini image-generation API."""

    name = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-flash-image",
        api_key: str | None = None,
        prompt: str | None = None,
    ):
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("使用 gemini backend 需設定環境變數 GEMINI_API_KEY（或透過 --gemini-api-key 傳入）。")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.prompt = prompt or (
            "You are given two images of the exact same camera viewpoint: "
            "(1) the original rendered 3D scene image containing black holes / stretched disocclusion artifacts, and "
            "(2) a binary white-on-black mask indicating ONLY the regions that need inpainting. "
            "Fill ONLY the white masked regions with realistic, geometrically consistent scene content "
            "(continuing surfaces, floors, backgrounds, and partially occluded objects naturally). "
            "Keep all black (unmasked) regions completely identical in geometry, lighting, color, and framing. "
            "Output a single clean photorealistic image with the exact same aspect ratio."
        )

    def inpaint(self, rgb_u8: np.ndarray, mask_u8: np.ndarray, view_tag: str) -> np.ndarray:
        from google.genai import types

        h, w = rgb_u8.shape[:2]
        orig_pil = Image.fromarray(rgb_u8)
        mask_pil = Image.fromarray(mask_u8)

        LOGGER.info("[Gemini] 呼叫模型 %s 修補視角 %s ...", self.model, view_tag)
        response = self.client.models.generate_content(
            model=self.model,
            contents=[self.prompt, orig_pil, mask_pil],
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )

        out_pil = None
        for part in response.candidates[0].content.parts:
            if getattr(part, "inline_data", None) is not None and part.inline_data.data:
                out_pil = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                break
        if out_pil is None:
            raise RuntimeError(f"Gemini API 未回傳影像 (view={view_tag})。")

        out_rgb = np.array(out_pil.resize((w, h), Image.LANCZOS))
        return composite_inpaint(rgb_u8, out_rgb, mask_u8, feather_ksize=9)


class ManualDirInpainter(BaseInpainter):
    """Load pre-generated 2D inpaint images from a directory (e.g., manual Gemini outputs)."""

    name = "manual"

    def __init__(self, inpaint_dir: Path, export_missing_dir: Path | None = None):
        self.inpaint_dir = Path(inpaint_dir)
        self.export_missing_dir = Path(export_missing_dir) if export_missing_dir else None

    def inpaint(self, rgb_u8: np.ndarray, mask_u8: np.ndarray, view_tag: str) -> np.ndarray:
        candidates = [
            f"inpaint_{view_tag}",
            f"gemini_inpaint_{view_tag}",
            f"{view_tag}",
        ]
        # Also allow numeric suffix matching like 044 if view_tag is anchor_044
        digits = "".join(ch for ch in view_tag if ch.isdigit())
        if digits:
            candidates.extend([f"inpaint_{digits}", f"gemini_inpaint_{digits}"])

        found = None
        for stem in candidates:
            for ext in (".png", ".jpg", ".jpeg"):
                cand = self.inpaint_dir / f"{stem}{ext}"
                if cand.exists():
                    found = cand
                    break
            if found is not None:
                break

        if found is None:
            if self.export_missing_dir is not None:
                self.export_missing_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.export_missing_dir / f"rgb_{view_tag}.png"), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(self.export_missing_dir / f"mask_{view_tag}.png"), mask_u8)
                vis = overlay_mask_red(rgb_u8, mask_u8)
                cv2.imwrite(str(self.export_missing_dir / f"overlay_{view_tag}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            raise FileNotFoundError(
                f"在 {self.inpaint_dir} 找不到視角 {view_tag} 的手動修補圖（嘗試檔名: {candidates}）。"
                f"已將待修補的 rgb/mask 匯出至 {self.export_missing_dir}，補完後重新執行即可。"
            )

        LOGGER.info("[Manual] 讀取外部修補圖: %s", found)
        inp_rgb = cv2.cvtColor(cv2.imread(str(found)), cv2.COLOR_BGR2RGB)
        return composite_inpaint(rgb_u8, inp_rgb, mask_u8, feather_ksize=9)


def create_inpainter(
    backend: str,
    manual_dir: Path | None = None,
    export_missing_dir: Path | None = None,
    prompt: str | None = None,
    neg_prompt: str | None = None,
    inpaint_steps: int | None = None,
    guidance: float | None = None,
    gemini_model: str = "gemini-2.5-flash-image",
    gemini_api_key: str | None = None,
) -> BaseInpainter:
    b = backend.lower()
    if b == "lama":
        return LamaInpainter()
    if b == "sdxl":
        kw = {}
        if prompt:
            kw["prompt"] = prompt
        if neg_prompt:
            kw["neg_prompt"] = neg_prompt
        if inpaint_steps is not None:
            kw["steps"] = int(inpaint_steps)
        if guidance is not None:
            kw["guidance"] = float(guidance)
        return SDXLInpainter(**kw)
    if b == "flux":
        kw = {}
        if prompt:
            kw["prompt"] = prompt
        if inpaint_steps is not None:
            kw["steps"] = int(inpaint_steps)
        if guidance is not None:
            kw["guidance"] = float(guidance)
        return FluxFillInpainter(**kw)
    if b == "gemini":
        return GeminiInpainter(model=gemini_model, api_key=gemini_api_key, prompt=prompt)
    if b == "manual":
        if manual_dir is None:
            raise ValueError("backend='manual' 必須提供 --manual-inpaint-dir")
        return ManualDirInpainter(inpaint_dir=manual_dir, export_missing_dir=export_missing_dir)
    raise ValueError(f"不支援的 inpainting backend: {backend}")
