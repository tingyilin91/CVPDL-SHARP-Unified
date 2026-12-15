"""Adapters for the heavy models used by the SHARP_DEMO steps.

Each adapter loads lazily and can be unloaded so a 16 GB GPU only holds one model at a time.
None of these run in CI: unit tests use fakes with the same call signatures.
  QwenLayoutParser   step 2  Qwen3.5-4B (any transformers image-text-to-text chat model)
  Sam2Segmenter      step 2  SAM 2.1 box prompts (package `sam2`)
  FluxCanvasBackend  step 7  FLUX.1 Fill dev (diffusers FluxFillPipeline, CPU offload)
  make_prefill       step 7  LaMa (simple-lama-inpainting) prefill, Telea fallback
  GeoCalibEstimator  extras  gravity + focal (package `geocalib`)
  DepthAnythingPrior extras  Depth Anything v2 relative inverse depth for the outpaint region
"""

from __future__ import annotations

import gc
import logging

import numpy as np

from .scene_parse import PROMPT, SceneItem, SceneLayout, parse_layout_json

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
    def __init__(self, model_id: str = "Qwen/Qwen3.5-4B", max_new_tokens: int = 1024):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.model = self.processor = None

    def _load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else None
        ).eval()

    def describe(self, rgb_u8: np.ndarray) -> str:
        import torch
        from PIL import Image

        if self.model is None:
            self._load()
        msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(rgb_u8)}, {"type": "text", "text": PROMPT}]}]
        inputs = self.processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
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


class FluxCanvasBackend:
    """(rgb, mask, prompt, seed) -> rgb with FLUX.1 Fill dev on the whole canvas."""

    def __init__(self, model_id: str = "black-forest-labs/FLUX.1-Fill-dev", steps: int = 28, guidance: float = 30.0, max_side: int = 1024):
        self.model_id, self.steps, self.guidance, self.max_side = model_id, steps, guidance, max_side
        self.pipe = None

    def __call__(self, rgb_u8: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        import torch
        from diffusers import FluxFillPipeline
        from PIL import Image

        if self.pipe is None:
            self.pipe = FluxFillPipeline.from_pretrained(self.model_id, torch_dtype=torch.bfloat16)
            if torch.cuda.is_available():
                total = torch.cuda.get_device_properties(0).total_memory / 2**30
                used = torch.cuda.memory_allocated() / 2**30
                # The 12B transformer is ~24 GB in bf16, so model offload alone cannot fit it on a 16 GB card:
                # store weights in fp8 (~12 GB) and upcast each layer to bf16 for compute.
                fp8 = total < 28
                if fp8:
                    self.pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
                LOGGER.info("[FLUX] GPU %.1f GiB, 已佔用 %.1f GiB；transformer 權重 %s", total, used, "fp8 存放" if fp8 else "bf16")
            self.pipe.enable_model_cpu_offload()
        h, w = rgb_u8.shape[:2]
        s = min(1.0, self.max_side / max(w, h))
        nw, nh = max(16, int(round(w * s / 16)) * 16), max(16, int(round(h * s / 16)) * 16)
        img = Image.fromarray(rgb_u8).resize((nw, nh), Image.LANCZOS)
        m = Image.fromarray((mask.astype(np.uint8) * 255)).resize((nw, nh), Image.NEAREST)
        out = self.pipe(
            prompt=prompt,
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
    """Return (rgb, mask) -> rgb. 'lama' uses simple-lama-inpainting if installed, else Telea."""
    import cv2

    lama = None
    if kind == "lama":
        try:
            from simple_lama_inpainting import SimpleLama

            lama = SimpleLama()
        except Exception as e:  # noqa: BLE001
            LOGGER.warning("LaMa 不可用（%s），改用 Telea 打底。", e)

    def prefill(rgb_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.uint8) * 255
        if lama is not None:
            from PIL import Image

            out = np.array(lama(Image.fromarray(rgb_u8), Image.fromarray(m)))[: rgb_u8.shape[0], : rgb_u8.shape[1]]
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
