"""R16 S1 : FLUX.1 Fill on Blackwell FP4 tensor cores (Nunchaku SVDQuant W4A4), same call shape as flux1_fill.Fill.
The prompt embeddings (T5/CLIP) and the VAE are the existing ones; only the transformer is the FP4 one.
  import l20_fp4 as F4; g = F4.Fill4(); out = g.fill(img, mask, emb, long=1280, steps=20)
Bench: python l20_fp4.py bench <slug> ...  -> results/fast_ext/l20/r16_speed/fp4_<slug>.jpg (FP8 | FP4 | FP4+cache)
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flux1_fill as F1  # noqa: E402

FP4_REPO, FP4_FILE = "nunchaku-tech/nunchaku-flux.1-fill-dev", "svdq-{prec}_r32-flux.1-fill-dev.safetensors"
CACHE_TH = float(os.environ.get("L20_FBCACHE", "0.12"))   # first-block cache threshold (0 = off); R16 bench: no visible loss


def nunchaku_file(repo: str, name: str) -> str:
    """4-bit SVDQuant weights: FP4 on RTX 50-series (Blackwell), INT4 on older cards; read from checkpoints/nunchaku/
    (scripts/download_models.sh), falling back to the Hugging Face cache."""
    from nunchaku.utils import get_precision
    name = name.format(prec=get_precision())
    local = F1.ROOT / "checkpoints" / "nunchaku" / repo.split("/")[-1] / name
    if local.exists():
        return str(local)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name)


def fp4_path() -> str:
    return nunchaku_file(FP4_REPO, FP4_FILE)


class Fill4(F1.Fill):
    def __init__(self, cache_th: float = CACHE_TH):
        from diffusers import FluxFillPipeline
        from nunchaku import NunchakuFluxTransformer2dModel
        t0 = time.time()
        tr = NunchakuFluxTransformer2dModel.from_pretrained(fp4_path(), torch_dtype=torch.bfloat16)
        self.pipe = FluxFillPipeline.from_pretrained(F1.CK, transformer=tr, text_encoder=None, text_encoder_2=None,
                                                     tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
        self.pipe.to("cuda")
        self.pipe.vae.enable_tiling()
        self.pipe.vae.tile_sample_min_size = 512
        self.pipe.vae.tile_latent_min_size = 64
        self.pipe.set_progress_bar_config(disable=True)
        if cache_th > 0:
            from nunchaku.caching.diffusers_adapters import apply_cache_on_pipe
            apply_cache_on_pipe(self.pipe, residual_diff_threshold=cache_th)
        self.load_s = round(time.time() - t0, 1)
        print(f"  fill4 loaded {self.load_s}s cache={cache_th}", flush=True)


    def release(self):
        self.pipe.transformer = None
        del self.pipe
        gc.collect()
        torch.cuda.empty_cache()
        free, tot = torch.cuda.mem_get_info()
        print(f"  fill4 released: GPU free {free / 2**30:.1f} / {tot / 2**30:.1f} GB", flush=True)


def get(kind: str = os.environ.get("L20_FLUX", "fp4")):
    """the pipeline's FLUX Fill: 'fp4' (R16 default) or 'fp8' (flux1_fill as before)."""
    return Fill4() if kind == "fp4" else F1.Fill()


def bench(slugs):
    import cv2
    from PIL import Image, ImageDraw
    import l20_base as Bz
    import l20_gen as G
    od = Bz.OUT / "r16_speed"
    od.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for s in slugs:
        d = Bz.load_scene(s)
        c = dict(d=d)
        G.canvas_prep(c)
        jobs[s] = c["can"]
        d["g"] = None
    torch.cuda.empty_cache()
    embs = F1.embed({s: cv["prompt"] for s, cv in jobs.items()})
    res = {s: {} for s in slugs}
    for name, mk in (("FP8", lambda: F1.Fill()), ("FP4", lambda: Fill4(0.0)), ("FP4+cache", lambda: Fill4(0.12))):
        g = mk()
        for s, cv in jobs.items():
            for ring in (1, 2):
                if ring == 1:
                    img, m, lg = cv["img"], cv["mask"], 1280
                else:
                    g1 = res[s]["FP8", 1][0] if ("FP8", 1) in res[s] else cv["img"]
                    H, W = g1.shape[:2]
                    dx, dy = round((G.MX2 - G.MX) * W / (1 + 2 * G.MX)), round((G.MY2 - G.MY) * H / (1 + 2 * G.MY))
                    img = cv2.copyMakeBorder(g1, dy, dy, dx, dx, cv2.BORDER_REFLECT_101)
                    m = np.ones(img.shape[:2], bool)
                    m[dy + 4:dy + H - 4, dx + 4:dx + W - 4] = False
                    lg = 1536
                torch.cuda.synchronize()
                t = time.time()
                out = g.fill(np.ascontiguousarray(img), m, embs[s], long=lg, steps=20, guidance=30.0, seed=ring - 1)
                torch.cuda.synchronize()
                res[s][name, ring] = (out, time.time() - t)
        print(name, "load", g.load_s, {s: [round(res[s][name, r][1], 1) for r in (1, 2)] for s in slugs}, flush=True)
        g.release()
        del g
        gc.collect()
        torch.cuda.empty_cache()
    for s in slugs:
        for ring in (1, 2):
            tiles = []
            for name in ("FP8", "FP4", "FP4+cache"):
                im, t = res[s][name, ring]
                pil = Image.fromarray(im)
                pil = pil.resize((900, round(900 * pil.height / pil.width)), Image.LANCZOS)
                ImageDraw.Draw(pil).text((6, 6), f"{s} ring{ring} {name} {t:.1f}s", fill=(255, 255, 0))
                tiles.append(np.asarray(pil))
            Image.fromarray(np.concatenate(tiles, 1)).save(od / f"fp4_{s}_ring{ring}.jpg", quality=88)
            # full-res crop of the left border (detail check)
            crops = []
            for name in ("FP8", "FP4", "FP4+cache"):
                im = res[s][name, ring][0]
                h, w = im.shape[:2]
                crops.append(im[h // 3:h // 3 + 512, :512])
            Image.fromarray(np.concatenate(crops, 1)).save(od / f"fp4_{s}_ring{ring}_crop.jpg", quality=90)


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(sys.argv[2:])
