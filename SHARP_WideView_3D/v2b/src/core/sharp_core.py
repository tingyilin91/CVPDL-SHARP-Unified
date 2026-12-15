"""Shared SHARP helpers: model loading, prediction with explicit intrinsics, rendering.

Pixel convention: intrinsics passed here use the "pixel corner" convention that SHARP's
NDC matrix and gsplat both use (pixel i spans [i, i+1), its center is i + 0.5). Datasets that
give principal points in the pixel-center convention (pixel i center = i) need cx + 0.5.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_decompose  # noqa: E402

from sharp.models import PredictorParams, create_predictor  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, unproject_gaussians  # noqa: E402
from sharp.utils.gsplat import GSplatRenderer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "checkpoints" / "sharp_2572gikvuh.pt"
INTERNAL = 1536


def load_model(ckpt: Path = DEFAULT_CKPT, device: str = "cuda", post: str = "jacobi64"):
    """Load SHARP. `post` selects the covariance decomposition (see fast_decompose.install)."""
    fast_decompose.install(post)
    model = create_predictor(PredictorParams())
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    return model.eval().to(device)


def set_precision(precision: str):
    """Return the autocast dtype for 'fp32' | 'tf32' | 'fp16' | 'bf16' and set TF32 flags."""
    tf32 = precision != "fp32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)


def image_to_tensor(image: np.ndarray, device="cuda") -> torch.Tensor:
    """HxWx3 uint8 -> 1x3xHxW float in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1)[None].float() / 255.0


@torch.no_grad()
def predict_ndc(model, image: torch.Tensor, f_px: float, amp_dtype=None, depth: torch.Tensor | None = None) -> Gaussians3D:
    """Run the network. image: 1x3xHxW in [0, 1]. Returns Gaussians in SHARP's NDC space.

    depth (optional): 1x1xHxW metric depth (meters, all pixels valid) that SHARP's learned
    DepthAlignment module aligns its monodepth to (a local scale map) before predicting Gaussians.
    """
    w = image.shape[-1]
    disparity_factor = torch.tensor([f_px / w], device=image.device).float()
    x = F.interpolate(image, size=(INTERNAL, INTERNAL), mode="bilinear", align_corners=True)
    if depth is not None:
        depth = F.interpolate(depth.float(), size=(INTERNAL, INTERNAL), mode="bilinear", align_corners=True)
    ctx = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
    with ctx:
        g = model(x, disparity_factor, depth)
    return Gaussians3D(*[v.float() for v in g])


def capture_monodepth(model) -> dict:
    """Hook SHARP's DepthAlignment output. After each forward, store["depth"] holds the (aligned)
    first-layer metric depth at the internal resolution, 1x1xINTERNALxINTERNAL."""
    store: dict = {}
    if getattr(model, "_depth_hook", None) is None:
        def hook(_m, _inp, out):
            model._depth_store["depth"] = out[0][:, 0:1].detach().float()
        model._depth_store = store
        model._depth_hook = model.depth_alignment.register_forward_hook(hook)
    return model._depth_store


def scale_gaussians(g: Gaussians3D, s: float) -> Gaussians3D:
    """Scale the scene about the camera center (the input view is unchanged, parallax scales by 1/s)."""
    return Gaussians3D(mean_vectors=g.mean_vectors * s, singular_values=g.singular_values * s,
                       quaternions=g.quaternions, colors=g.colors, opacities=g.opacities)


@torch.no_grad()
def ndc_to_metric(g_ndc: Gaussians3D, K: torch.Tensor, width: int, height: int) -> Gaussians3D:
    """Unproject NDC Gaussians to metric camera space with 3x3 intrinsics K (corner convention)."""
    K4 = torch.eye(4, device=K.device)
    K4[:3, :3] = K
    K4[0] *= INTERNAL / width
    K4[1] *= INTERNAL / height
    return unproject_gaussians(g_ndc, torch.eye(4, device=K.device), K4, (INTERNAL, INTERNAL))


def intrinsics(f_px: float, cx: float, cy: float, device="cuda") -> torch.Tensor:
    return torch.tensor([[f_px, 0, cx], [0, f_px, cy], [0, 0, 1]], device=device, dtype=torch.float32)


@torch.no_grad()
def predict(model, image: np.ndarray, f_px: float, cx: float | None = None, cy: float | None = None,
            amp_dtype=None, depth: np.ndarray | torch.Tensor | None = None) -> Gaussians3D:
    """Full SHARP prediction for a uint8 image. Principal point defaults to the image center.
    depth: optional HxW metric depth target for SHARP's DepthAlignment (see predict_ndc)."""
    h, w = image.shape[:2]
    x = image_to_tensor(image)
    if depth is not None:
        depth = torch.as_tensor(depth, device=x.device).float().reshape(1, 1, *depth.shape[-2:])
    g_ndc = predict_ndc(model, x, f_px, amp_dtype, depth)
    K = intrinsics(f_px, w / 2 if cx is None else cx, h / 2 if cy is None else cy)
    return ndc_to_metric(g_ndc, K, w, h)


@torch.no_grad()
def render(g: Gaussians3D, K: torch.Tensor, world_to_cam: torch.Tensor, width: int, height: int):
    """Render Gaussians (linear RGB) to an sRGB image. Returns (color 3xHxW in [0,1], alpha 1xHxW)."""
    out = GSplatRenderer(color_space="linearRGB")(
        g, extrinsics=world_to_cam[None], intrinsics=K[None], image_width=width, image_height=height)
    return out.color[0].clamp(0, 1), out.alpha[0]
