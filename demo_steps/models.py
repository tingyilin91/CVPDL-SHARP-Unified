"""Adapters for the heavy models used by the SHARP_DEMO steps.

Each adapter loads lazily and can be unloaded; layered_pipeline keeps one of them on the GPU at a time
(vram.GpuSlot), so the demo fits an 8 GB card with --preset demo-8gb.
None of these run in CI: unit tests use fakes with the same call signatures.
  QwenLayoutParser   step 2  Qwen3.5-4B (any transformers image-text-to-text chat model)
  Sam2Segmenter      step 2  SAM 2.1 box prompts (package `sam2`)
  FluxCanvasBackend  step 7  FLUX.1 Fill dev: transformer bf16 or GGUF (Q8_0..Q3_K_S) picked by free VRAM,
                             T5/CLIP prompt encoding once on the CPU, then freed
  make_prefill       step 7  LaMa (simple-lama-inpainting) prefill, Telea fallback
  GeoCalibEstimator  extras  gravity + focal (package `geocalib`)
  DepthAnythingPrior extras  Depth Anything v2 relative inverse depth for the outpaint region
"""

from __future__ import annotations

import gc
import logging

import numpy as np

from .scene_parse import PROMPT, SceneItem, SceneLayout, parse_layout_json
from .vram import FLUX_GGUF_REPO, PromptEmbedCache, choose_flux_quant, gguf_filename

LOGGER = logging.getLogger(__name__)


def _free_cuda():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class QwenLayoutParser:
    def __init__(self, model_id: str = "Qwen/Qwen3.5-4B", max_new_tokens: int = 1024, quant: str = "none", thinking: bool = False):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.quant = quant
        self.thinking = thinking
        self.model = self.processor = None

    def _load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        kw = dict(torch_dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else None)
        if self.quant == "4bit":
            from transformers import BitsAndBytesConfig

            # NF4 for the language model; the vision tower stays bf16 (small, and quality-sensitive).
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["visual", "vision_tower", "vision_model", "lm_head"],
            )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kw).eval()

    def _inputs(self, msgs):
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        try:  # Qwen3.x chat templates take enable_thinking; others ignore or reject it
            return self.processor.apply_chat_template(msgs, enable_thinking=self.thinking, **kw)
        except TypeError:
            return self.processor.apply_chat_template(msgs, **kw)

    def describe(self, rgb_u8: np.ndarray) -> str:
        import torch
        from PIL import Image

        if self.model is None:
            self._load()
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(rgb_u8)}, {"type": "text", "text": PROMPT}]}]
        inputs = self._inputs(msgs).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]

    def parse(self, rgb_u8: np.ndarray) -> tuple[SceneLayout, str]:
        text = self.describe(rgb_u8)
        h, w = rgb_u8.shape[:2]
        return parse_layout_json(text, w, h), text

    def unload(self):
        self.model = self.processor = None
        _free_cuda()


class Sam2Segmenter:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-large"):
        self.model_id = model_id
        self.predictor = None

    def segment(self, rgb_u8: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if self.predictor is None:
            self.predictor = SAM2ImagePredictor.from_pretrained(self.model_id)
        out = []
        with torch.inference_mode():
            self.predictor.set_image(rgb_u8)
            for b in boxes:
                masks, scores, _ = self.predictor.predict(box=np.asarray(b, dtype=np.float32), multimask_output=False)
                out.append(np.asarray(masks[0]) > 0.5)
        return out

    def unload(self):
        self.predictor = None
        _free_cuda()


def rembg_layout(rgb_u8: np.ndarray, object_mask: np.ndarray | None = None) -> tuple[SceneLayout, list[np.ndarray]]:
    """Fallback (`--parse rembg`): one foreground object from rembg or a given mask, rest is background surface."""
    if object_mask is None:
        from fg_side_completion import extract_rembg_mask

        object_mask = extract_rembg_mask(rgb_u8)
    m = np.asarray(object_mask, dtype=bool)
    if m.shape != rgb_u8.shape[:2]:
        import cv2

        m = cv2.resize(m.astype(np.uint8), (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    vs, us = np.nonzero(m)
    box = (float(us.min()), float(vs.min()), float(us.max() + 1), float(vs.max() + 1)) if len(us) else (0, 0, 1, 1)
    layout = SceneLayout(items=[SceneItem("object", "object", "organic", True, box)], edges={}, background="")
    return layout, [m]


def _prompt_cache_dir():
    import os
    from pathlib import Path

    d = Path(os.environ.get("CVPDL_CACHE", Path.home() / ".cache" / "cvpdl")) / "flux_prompt_embeds"
    d.mkdir(parents=True, exist_ok=True)
    return d


class FluxCanvasBackend:
    """(rgb, mask, prompt, seed) -> rgb with FLUX.1 Fill dev on the whole canvas.

    Memory plan (fits 8 GB): prompts are encoded once with T5 + CLIP on the CPU (cached on disk) and the
    text encoders are freed; then only the transformer (bf16, or a GGUF quant chosen from free VRAM) and the
    VAE (tiled) go to the GPU. `choice` records what was used.
    """

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-Fill-dev",
        steps: int = 28,
        guidance: float = 30.0,
        max_side: int = 1024,
        quant: str = "auto",
        gguf_repo: str = FLUX_GGUF_REPO,
    ):
        self.model_id, self.steps, self.guidance, self.max_side = model_id, steps, guidance, max_side
        self.quant, self.gguf_repo = quant, gguf_repo
        self.pipe = None
        self.choice: dict = {}
        self.prompts = PromptEmbedCache(self._encode, save_fn=self._save_emb, load_fn=self._load_emb)

    # --- text encoders (CPU only) ---
    def _encode(self, prompt: str):
        import torch
        from diffusers import FluxFillPipeline

        enc = FluxFillPipeline.from_pretrained(self.model_id, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        with torch.no_grad():
            pe, pooled, _ = enc.encode_prompt(prompt=prompt, prompt_2=None, device=torch.device("cpu"), num_images_per_prompt=1, max_sequence_length=512)
        out = (pe.detach().cpu(), pooled.detach().cpu())
        del enc
        gc.collect()
        return out

    def _save_emb(self, key, val):
        import torch

        torch.save({"pe": val[0], "pooled": val[1]}, _prompt_cache_dir() / f"{key}.pt")

    def _load_emb(self, key):
        import torch

        p = _prompt_cache_dir() / f"{key}.pt"
        if not p.exists():
            return None
        d = torch.load(p, map_location="cpu", weights_only=True)
        return d["pe"], d["pooled"]

    def prepare(self, prompts):
        """Encode every prompt before the transformer is loaded (T5 never shares RAM/VRAM with it)."""
        for p in prompts:
            self.prompts.get(p)

    # --- transformer + VAE ---
    def _load(self):
        import torch
        from diffusers import FluxFillPipeline, FluxTransformer2DModel

        free_gb = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0.0
        q, offload = choose_flux_quant(free_gb, self.max_side, forced=self.quant)
        LOGGER.info("[FLUX] 剩餘顯存 %.1f GB，畫布長邊 %d -> transformer %s，offload=%s", free_gb, self.max_side, q, offload)
        if q == "bf16":
            tr = FluxTransformer2DModel.from_pretrained(self.model_id, subfolder="transformer", torch_dtype=torch.bfloat16)
        else:
            from diffusers import GGUFQuantizationConfig
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(self.gguf_repo, gguf_filename(q))
            tr = FluxTransformer2DModel.from_single_file(
                path,
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                config=self.model_id,
                subfolder="transformer",
                torch_dtype=torch.bfloat16,
            )
        pipe = FluxFillPipeline.from_pretrained(
            self.model_id, transformer=tr, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16
        )
        pipe.vae.enable_tiling()
        if offload == "none":
            pipe.to("cuda")
        else:
            pipe.enable_sequential_cpu_offload()  # slow but fits; streams layers from CPU RAM
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.choice = dict(weights=q, offload=offload, free_gb_at_load=round(free_gb, 2), max_side=self.max_side)

    def __call__(self, rgb_u8: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        import torch
        from PIL import Image

        pe, pooled = self.prompts.get(prompt)  # before the transformer is on the GPU
        if self.pipe is None:
            self._load()
        h, w = rgb_u8.shape[:2]
        s = min(1.0, self.max_side / max(w, h))
        nw, nh = max(16, int(round(w * s / 16)) * 16), max(16, int(round(h * s / 16)) * 16)
        img = Image.fromarray(rgb_u8).resize((nw, nh), Image.LANCZOS)
        m = Image.fromarray((mask.astype(np.uint8) * 255)).resize((nw, nh), Image.NEAREST)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.inference_mode():
            out = self.pipe(
                prompt_embeds=pe.to(dev, torch.bfloat16),
                pooled_prompt_embeds=pooled.to(dev, torch.bfloat16),
                image=img,
                mask_image=m,
                height=nh,
                width=nw,
                guidance_scale=self.guidance,
                num_inference_steps=self.steps,
                generator=torch.Generator(device="cpu").manual_seed(int(seed)),
            ).images[0]
        return np.array(out.resize((w, h), Image.LANCZOS))

    def unload(self):
        self.pipe = None
        _free_cuda()


def make_prefill(kind: str = "lama"):
    """Return (rgb, mask) -> rgb. 'lama' uses simple-lama-inpainting if installed, else Telea.

    LaMa is loaded for each call and freed right after, so it never sits on the GPU next to FLUX.
    """
    import cv2

    use_lama = False
    if kind == "lama":
        try:
            import simple_lama_inpainting  # noqa: F401

            use_lama = True
        except Exception as e:  # noqa: BLE001
            LOGGER.warning("LaMa 不可用（%s），改用 Telea 打底。", e)

    def prefill(rgb_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.uint8) * 255
        if use_lama:
            from PIL import Image
            from simple_lama_inpainting import SimpleLama

            lama = SimpleLama()
            out = np.array(lama(Image.fromarray(rgb_u8), Image.fromarray(m)))[: rgb_u8.shape[0], : rgb_u8.shape[1]]
            del lama
            _free_cuda()
            return np.where(mask[..., None], out, rgb_u8).astype(np.uint8)
        return cv2.inpaint(rgb_u8, m, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    return prefill


class GeoCalibEstimator:
    """Gravity ('down' in OpenCV camera coords) and focal length from GeoCalib.

    GeoCalib's API may differ between versions; on any failure this returns (None, None) and the
    pipeline falls back to the camera's own y axis and the EXIF focal length.
    """

    def __init__(self, weights: str = "pinhole"):
        self.weights = weights
        self.model = None

    def estimate(self, rgb_u8: np.ndarray) -> tuple[np.ndarray | None, float | None]:
        try:
            import torch
            from geocalib import GeoCalib

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            if self.model is None:
                self.model = GeoCalib(weights=self.weights).to(dev)
            img = torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div(255.0).to(dev)
            res = self.model.calibrate(img)
            grav = res["gravity"]
            vec = getattr(grav, "vec3d", None)
            g = None if vec is None else np.asarray(vec.detach().cpu()).reshape(-1)[:3]
            cam = res.get("camera")
            f = getattr(cam, "f", None)
            f = None if f is None else float(np.asarray(f.detach().cpu()).reshape(-1)[0])
            return g, f
        except Exception as e:  # noqa: BLE001
            LOGGER.warning("GeoCalib 失敗（%s），改用相機 y 軸與 EXIF 焦距。", e)
            return None, None

    def unload(self):
        self.model = None
        _free_cuda()


class DepthAnythingPrior:
    """Relative inverse depth (disparity-like) from Depth Anything v2, same HxW as the input."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
        self.model_id = model_id
        self.pipe = None

    def __call__(self, rgb_u8: np.ndarray) -> np.ndarray:
        import torch
        from PIL import Image
        from transformers import pipeline

        if self.pipe is None:
            self.pipe = pipeline("depth-estimation", model=self.model_id, device=0 if torch.cuda.is_available() else -1)
        out = self.pipe(Image.fromarray(rgb_u8))["predicted_depth"]
        pred = torch.nn.functional.interpolate(out.reshape(1, 1, *out.shape[-2:]).float(), size=rgb_u8.shape[:2], mode="bilinear", align_corners=False)
        return pred[0, 0].cpu().numpy().astype(np.float64)

    def unload(self):
        self.pipe = None
        _free_cuda()
