"""E36-S2: surface normals of the photo's objects, for the shape of their sides (SHARP stays the 3D source).

Two sources, compared as versions:
  general    Marigold-Normals v1.1 (checkpoints/marigold-normals, diffusers) on the whole photo, every object
  character  Sapiens-Normal 0.3B (checkpoints/sapiens-normal-0.3b, torchscript, trained on people) on each person
             object's box; other objects fall back to Marigold
Output convention: OpenCV camera frame (x right, y down, z into the scene), unit length, facing the camera (z < 0).
The models' own axis conventions are not trusted: per map, x / y are flipped so that normals on each object's outline
point outwards (true for any closed object seen from the front).

height_from_normals: the visible surface's height above its outline (metric, toward the camera), integrated from the
normals on SHARP's Gaussian grid (Poisson, outline = 0).
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def marigold(img: np.ndarray, steps: int = 4, ensemble: int = 1) -> np.ndarray:
    from diffusers import MarigoldNormalsPipeline
    from PIL import Image
    pipe = MarigoldNormalsPipeline.from_pretrained(str(ROOT / "checkpoints" / "marigold-normals"), variant="fp16",
                                                   torch_dtype=torch.float16).to("cuda")
    out = pipe(Image.fromarray(img), num_inference_steps=steps, ensemble_size=ensemble, processing_resolution=768,
               match_input_resolution=True, generator=torch.Generator("cuda").manual_seed(0))
    n = np.asarray(out.prediction)[0].astype(np.float32)  # H W 3
    del pipe
    _free()
    return n


def sapiens(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Normals inside box (x0, y0, x1, y1), padded to the model's 3:4 (w:h) input; zeros elsewhere."""
    p = next((ROOT / "checkpoints" / "sapiens-normal-0.3b").glob("*.pt2"))
    m = torch.jit.load(str(p), map_location="cuda").eval()
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.1, (y1 - y0) * 1.1
    if bw / bh > 0.75:
        bh = bw / 0.75
    else:
        bw = bh * 0.75
    X0, Y0 = int(round(cx - bw / 2)), int(round(cy - bh / 2))
    X1, Y1 = X0 + int(round(bw)), Y0 + int(round(bh))
    pad = np.zeros((Y1 - Y0, X1 - X0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
    pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    t = torch.from_numpy(pad).cuda().permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=(1024, 768), mode="bilinear", align_corners=False)
    mean = torch.tensor([123.675, 116.28, 103.53], device="cuda")[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device="cuda")[None, :, None, None]
    with torch.no_grad():
        o = m((t - mean) / std)
    o = F.interpolate(o.float(), size=pad.shape[:2], mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    o = (o / o.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu().numpy()
    out = np.zeros((H, W, 3), np.float32)
    out[sy0:sy1, sx0:sx1] = o[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0]
    del m
    _free()
    return out


def orient(n: np.ndarray, masks: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Flip x / y so outline normals point outwards; z toward the camera (OpenCV: negative)."""
    from scipy import ndimage
    sx = sy = 0.0
    for m in masks:
        if m.sum() < 100:
            continue
        d = ndimage.distance_transform_edt(m)
        ring = m & (d <= 3) & (np.abs(n).sum(-1) > 0)
        gy, gx = np.gradient(ndimage.gaussian_filter(d, 2))  # inward direction
        sx += float((-gx[ring] * n[ring, 0]).sum())
        sy += float((-gy[ring] * n[ring, 1]).sum())
    o = n.copy()
    if sx < 0:
        o[..., 0] *= -1
    if sy < 0:
        o[..., 1] *= -1
    o[..., 2] = -np.abs(o[..., 2])
    return o, {"flip_x": sx < 0, "flip_y": sy < 0}


def for_objects(img: np.ndarray, masks: dict[str, np.ndarray], src: str, persons: set[str], cache: Path
                ) -> tuple[dict[str, np.ndarray], dict]:
    """-> ({name: H x W x 3 OpenCV normals}, stats).  src: general | character.  Cached per source."""
    st = {}
    f = cache / f"normals_{src}.npz"
    if f.exists():
        z = np.load(f)
        if set(z.files) >= set(masks):
            return {k: z[k] for k in masks}, {"cached": True}
    mg, st["marigold"] = orient(marigold(img), list(masks.values()))
    out = {k: mg for k in masks}
    if src == "character":
        for k, m in masks.items():
            if k not in persons or m.sum() < 100:
                continue
            ys, xs = np.nonzero(m)
            sp, st[f"sapiens_{k}"] = orient(sapiens(img, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)), [m])
            out[k] = np.where(m[..., None], sp, mg)
    np.savez_compressed(f, **{k: v.astype(np.float16) for k, v in out.items()})
    return out, st


def to_grid(n: np.ndarray, g: int) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(n, dtype=np.float32)).cuda().permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(g, g), mode="area")[0].permute(1, 2, 0)
    return t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def height_from_normals(mg: torch.Tensor, N: torch.Tensor, zloc: float, f_px: float, w: int, h: int,
                        nz_min: float = 0.2, iters: int = 6000) -> torch.Tensor:
    """Height (metric, toward the camera) of the visible surface above the object's outline, on the n x n grid."""
    n = mg.shape[0]
    nz = N[..., 2].clamp(max=-nz_min)
    p = -N[..., 0] / nz * (zloc / f_px) * (w / n)  # dz per grid cell along x
    q = -N[..., 1] / nz * (zloc / f_px) * (h / n)
    m = mg.float()
    p, q = p * m, q * m
    div = (p - torch.roll(p, 1, 1)) + (q - torch.roll(q, 1, 0))
    # coarse-to-fine Jacobi (z = 0 outside the mask)
    z = torch.zeros_like(p)
    for s in (8, 4, 2, 1):
        if s > 1:
            ms = F.avg_pool2d(m[None, None], s)[0, 0] > 0.5
            ds = F.avg_pool2d(div[None, None], s)[0, 0] * s * s  # discrete Laplacian on an s-times coarser grid
            zs = F.avg_pool2d(z[None, None], s)[0, 0] if s < 8 else torch.zeros_like(ds)
        else:
            ms, ds, zs = mg, div, z
        k = ms.float()
        for _ in range(iters // 4 if s > 1 else iters):
            nb = (F.pad(zs, (1, 1, 1, 1))[None, None])
            nb = nb[0, 0, :-2, 1:-1] + nb[0, 0, 2:, 1:-1] + nb[0, 0, 1:-1, :-2] + nb[0, 0, 1:-1, 2:]
            zs = k * (nb - ds) / 4
        z = F.interpolate(zs[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0] if s > 1 else zs
    return (-z).clamp(min=0) * m
