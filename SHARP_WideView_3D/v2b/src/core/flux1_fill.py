"""v13: the previous fill model only copied the context and could not fill, replaced by FLUX.1 Fill [dev] (12B, the
dedicated inpaint / outpaint model of the FLUX family) on a 16 GB card with 15 GB RAM.

* The transformer (23.8 GB bf16) is converted once, shard by shard, to float8_e4m3fn (Linear weights only) ->
  checkpoints/flux1-fill-dev/transformer_fp8.safetensors (~12 GB); loaded straight onto the card and run with
  diffusers' layerwise casting (fp8 storage, bf16 compute).
* T5-XXL + CLIP encode every prompt once (cached to disk), then leave; Fill holds only transformer + VAE.

    python src/core/flux1_fill.py convert            # once, after the download
    import flux1_fill as F1; E = F1.embed({"k": "prompt"}); g = F1.Fill(); out = g.fill(img, mask, E["k"])
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "checkpoints" / "flux1-fill-dev"
FP8 = CK / "transformer_fp8"  # one fp8 file per bf16 shard (keeps RAM low while converting)
EMB = ROOT / "work" / "fast_ext" / "flux1_emb"
SKIP = ("pos_embed", "x_embedder", "context_embedder", "time_text_embed", "proj_out")  # kept bf16


def available() -> bool:
    return (CK / "model_index.json").exists() and (CK / "transformer" / "config.json").exists()


def convert() -> None:
    """bf16 shards -> one fp8 file (2-D weights of Linear layers in fp8, everything else bf16)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    FP8.mkdir(parents=True, exist_ok=True)
    for sh in sorted((CK / "transformer").glob("*.safetensors")):
        out = {}
        with safe_open(str(sh), "pt", device="cpu") as fh:
            for k in fh.keys():
                t = fh.get_tensor(k)
                if t.ndim == 2 and k.endswith(".weight") and not any(q in k for q in SKIP):
                    out[k] = t.to(torch.float8_e4m3fn)
                else:
                    out[k] = t.to(torch.bfloat16)
                del t
        save_file(out, str(FP8 / sh.name))
        del out
        print("converted", sh.name, flush=True)


def _key(p: str) -> str:
    return hashlib.sha1(("f1fill:" + p).encode()).hexdigest()[:16]


@torch.no_grad()
def embed(prompts: dict) -> dict:
    """{name: prompt} -> {name: (prompt_embeds, pooled) on cpu}; T5 / CLIP loaded only for uncached prompts."""
    EMB.mkdir(parents=True, exist_ok=True)
    out, todo = {}, {}
    for k, p in prompts.items():
        f = EMB / f"{_key(p)}.pt"
        if f.exists():
            out[k] = torch.load(f)
        else:
            todo[k] = p
    if todo:
        from diffusers import FluxFillPipeline
        from transformers import CLIPTextModel, T5EncoderModel
        t0 = time.time()
        # straight onto the card (T5 is 9.5 GB: a CPU copy first would not fit next to the rest in 15 GB RAM)
        te = CLIPTextModel.from_pretrained(CK / "text_encoder", torch_dtype=torch.bfloat16, device_map="cuda")
        te2 = T5EncoderModel.from_pretrained(CK / "text_encoder_2", torch_dtype=torch.bfloat16, device_map="cuda")
        pipe = FluxFillPipeline.from_pretrained(CK, transformer=None, vae=None, text_encoder=te, text_encoder_2=te2,
                                                torch_dtype=torch.bfloat16)
        for k, p in todo.items():
            pe, pooled, _ = pipe.encode_prompt(prompt=p, prompt_2=p, device="cuda", max_sequence_length=512)
            out[k] = (pe.cpu(), pooled.cpu())
            torch.save(out[k], EMB / f"{_key(p)}.pt")
        del pipe, te, te2
        torch.cuda.empty_cache()
        print(f"  flux1 text encoders: {len(todo)} prompts, {time.time() - t0:.1f}s", flush=True)
    return out


AREA_MAX = 1536 * 1024  # v15 (12/09): a near-square padded canvas at 1536 x 1504 took 100 s (vs 33 s)


def _size(h, w, long):
    s = min(long / max(h, w), (AREA_MAX / (h * w)) ** 0.5)
    return max(16, int(round(h * s / 16)) * 16), max(16, int(round(w * s / 16)) * 16)


class Fill:
    def __init__(self):
        from accelerate import init_empty_weights
        from diffusers import FluxFillPipeline, FluxTransformer2DModel
        from safetensors.torch import load_file
        t0 = time.time()
        cfg = FluxTransformer2DModel.load_config(CK / "transformer")
        with init_empty_weights():
            tr = FluxTransformer2DModel.from_config(cfg)
        if not FP8.exists():
            convert()
        sd = {}
        for f_ in sorted(FP8.glob("*.safetensors")):
            sd.update(load_file(str(f_), device="cuda"))
        tr.load_state_dict(sd, assign=True, strict=True)
        del sd
        from diffusers.hooks import apply_layerwise_casting
        apply_layerwise_casting(tr, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16,
                                skip_modules_pattern=SKIP)
        tr.eval()
        self.pipe = FluxFillPipeline.from_pretrained(CK, transformer=tr, text_encoder=None, text_encoder_2=None,
                                                     tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
        self.pipe.vae.to("cuda")
        self.pipe.vae.enable_tiling()
        # a test run hit "CUDA driver error: device not ready" in the VAE decode (peak 15.8 GB of 16):
        # smaller decode tiles, and the denoiser's leftovers freed before decoding (see fill)
        self.pipe.vae.tile_sample_min_size = 512
        self.pipe.vae.tile_latent_min_size = 64
        self.pipe.set_progress_bar_config(disable=True)
        self.load_s = round(time.time() - t0, 1)

    @torch.no_grad()
    def fill(self, img: np.ndarray, mask: np.ndarray, emb, long: int = 1536, steps: int = 24, guidance: float = 30.0,
             seed: int = 0, strength: float = 1.0) -> np.ndarray:
        """img (H, W, 3) uint8, mask (H, W) bool (True = generate) -> (H, W, 3) uint8; the input is kept outside the
        mask (feathered seam)."""
        H, W = mask.shape
        h2, w2 = _size(H, W, min(long, max(H, W)))
        im = Image.fromarray(img).resize((w2, h2), Image.LANCZOS)
        mk = Image.fromarray((ndimage.binary_dilation(mask, iterations=2) * 255).astype(np.uint8)).resize((w2, h2), Image.BILINEAR)
        pe, pooled = emb
        t0 = time.time()
        g = torch.Generator(device="cuda").manual_seed(seed)
        out = self.pipe(prompt_embeds=pe.to("cuda", torch.bfloat16), pooled_prompt_embeds=pooled.to("cuda", torch.bfloat16),
                        image=im, mask_image=mk, height=h2, width=w2, num_inference_steps=steps, strength=strength,
                        guidance_scale=guidance, generator=g, max_sequence_length=512, output_type="latent").images
        torch.cuda.empty_cache()
        p = self.pipe
        lat = p._unpack_latents(out, h2, w2, p.vae_scale_factor)
        lat = (lat / p.vae.config.scaling_factor) + p.vae.config.shift_factor
        out = p.image_processor.postprocess(p.vae.decode(lat.to(p.vae.dtype), return_dict=False)[0], output_type="pil")[0]
        del lat
        torch.cuda.empty_cache()
        t1 = time.time()
        out = np.asarray(out.resize((W, H), Image.LANCZOS))
        r = max(2, round(0.004 * max(H, W)))
        a = ndimage.distance_transform_edt(~mask)
        wgt = np.clip(1 - a / r, 0, 1)[..., None]
        res = (wgt * out + (1 - wgt) * img).round().astype(np.uint8)
        print(f"  f1fill {w2}x{h2} gen {t1 - t0:.1f}s blend {time.time() - t1:.1f}s (canvas {W}x{H}) "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        return res

    def release(self):
        del self.pipe
        torch.cuda.empty_cache()


class GenCompat:
    """the flux_fill.Gen call shape on top of Fill (ref is ignored: FLUX.1 Fill continues the picture it is given,
    it has no reference input -- the klein reference was what got copied)."""
    def __init__(self):
        self.f = Fill()
        self.pipe = self.f.pipe

    def fill(self, img, mask, emb, strength=1.0, ref=None, seed=0, long=1536, **kw):
        if not mask.any():
            return img
        return self.f.fill(img, mask, emb, long=min(long, LONG_MAX), seed=seed, strength=strength)

    def release(self):
        self.f.release()


LONG_MAX = 1536  # 2048 spills past 16 GB: 233 s vs 39 s


if __name__ == "__main__":
    if sys.argv[1:] == ["convert"]:
        convert()
    else:
        print(json.dumps({"available": available(), "fp8": FP8.exists()}))
