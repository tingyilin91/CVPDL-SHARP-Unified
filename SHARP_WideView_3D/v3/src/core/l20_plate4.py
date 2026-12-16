"""R16 S2 : object-removal plate with Qwen-Image-Edit-2509 Lightning 8-step on Blackwell FP4 (Nunchaku SVDQuant),
same call shape as l20_plate.qie_remove. Text encoder / VAE / processor are the local 2511 ones (same Qwen2.5-VL and VAE).
Lightning is distilled for true_cfg_scale 1 -> no negative prompt pass.
Bench: python l20_plate4.py bench <slug> ...  -> results/fast_ext/l20/r16_speed/plate_<slug>.jpg (photo | 2511 NF4 | 2509 FP4)
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l20_base as Bz  # noqa: E402
from l14_genab import L  # noqa: E402

REPO = "nunchaku-tech/nunchaku-qwen-image-edit-2509"
FILE = "lightning-251115/svdq-{prec}_r32-qwen-image-edit-2509-lightning-8steps-251115.safetensors"
STEPS = int(os.environ.get("L20_QIE4_STEPS", "8"))
SCHED = dict(base_image_seq_len=256, base_shift=math.log(3), invert_sigmas=False, max_image_seq_len=8192,
             max_shift=math.log(3), num_train_timesteps=1000, shift=1.0, shift_terminal=None, stochastic_sampling=False,
             time_shift_type="exponential", use_beta_sigmas=False, use_dynamic_shifting=True,
             use_exponential_sigmas=False, use_karras_sigmas=False)


def prompt_of(names):
    return (f"Remove the {', '.join(names)} completely from the photo. Show only the natural background that was "
            f"behind them, continuing the surrounding background exactly. Keep every other part of the photo unchanged.")


def adapt(tr):
    """nunchaku 1.1 calls pos_embed(img_shapes, txt_seq_lens, device=) and expects txt_seq_lens from the pipeline;
    diffusers 0.43 dropped txt_seq_lens (pos_embed(video_fhw, device, max_txt_seq_len)). Bridge both, no package edits."""
    rope = tr.pos_embed.forward

    def pos(video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None):
        if max_txt_seq_len is None and txt_seq_lens is not None:
            max_txt_seq_len = int(max(txt_seq_lens))
        return rope(video_fhw, device=device, max_txt_seq_len=max_txt_seq_len)
    tr.pos_embed.forward = pos
    fwd = tr.forward

    def forward(*a, **k):
        if k.get("txt_seq_lens") is None and k.get("encoder_hidden_states") is not None:
            e = k["encoder_hidden_states"]
            k["txt_seq_lens"] = [e.shape[1]] * e.shape[0]
        return fwd(*a, **k)
    tr.forward = forward


def qie_remove_fp4(items):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions
    from huggingface_hub import hf_hub_download
    from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformer2DModel
    CK = L.ROOT / "checkpoints" / "qwen-image-edit-2511-4bit"
    t0 = time.time()
    pipe = QwenImageEditPlusPipeline.from_pretrained(CK, transformer=None, torch_dtype=torch.bfloat16,
                                                     scheduler=FlowMatchEulerDiscreteScheduler.from_config(SCHED))
    if not getattr(pipe.text_encoder, "is_loaded_in_4bit", False):
        pipe.text_encoder.to("cuda")
    enc = {}
    for slug, img, names in items:
        pil = Image.fromarray(img)
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
        cond = pipe.image_processor.resize(pil, ch, cw)
        with torch.no_grad():
            pe, pm = pipe.encode_prompt(prompt=prompt_of(names), image=[cond], device="cuda")
        enc[slug] = (pil, pe.cpu(), pm.cpu() if pm is not None else None)
    pipe.text_encoder = None
    gc.collect(); torch.cuda.empty_cache()
    t_enc = time.time() - t0
    from l20_fp4 import nunchaku_file
    tr = NunchakuQwenImageTransformer2DModel.from_pretrained(nunchaku_file(REPO, FILE), torch_dtype=torch.bfloat16)
    adapt(tr)
    pipe.transformer = tr.to("cuda")
    pipe.vae.to("cuda"); pipe.vae.enable_tiling(); pipe.set_progress_bar_config(disable=True)
    print(f"  qie4 encode {t_enc:.1f}s, load {time.time() - t0 - t_enc:.1f}s", flush=True)
    outs = {}
    for slug, img, names in items:
        pil, pe, pm = enc[slug]
        vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, pil.width / pil.height)
        t1 = time.time()
        res = pipe(image=[pil], prompt_embeds=pe.cuda(), prompt_embeds_mask=pm.cuda() if pm is not None else None,
                   height=vh, width=vw, num_inference_steps=STEPS, true_cfg_scale=1.0,
                   generator=torch.Generator(device="cuda").manual_seed(0)).images[0]
        outs[slug] = (np.asarray(res.convert("RGB").resize((img.shape[1], img.shape[0]), Image.LANCZOS)), time.time() - t1)
        print(f"  qie4 {slug} {vw}x{vh} {STEPS} steps {time.time() - t1:.1f}s", flush=True)
    pipe.transformer = None
    del pipe, tr
    gc.collect(); torch.cuda.empty_cache()
    free, tot = torch.cuda.mem_get_info()
    print(f"  qie4 released: GPU free {free / 2**30:.1f} / {tot / 2**30:.1f} GB", flush=True)
    return outs


def bench(slugs):
    from PIL import ImageDraw
    import l20_obj as O
    od = Bz.OUT / "r16_speed"
    items, olds = [], {}
    for s in slugs:
        c = O.prepare(s, None)
        names = [o["name"] for o in c["sel"]]
        if not names:
            print("no objects", s); continue
        items.append((s, c["d"]["img_s"], names))
        k = Bz.OUT / "plate_cache" / f"{s}__{'_'.join(n.replace(' ', '-') for n in names)}.png"
        olds[s] = np.asarray(Image.open(k).convert("RGB")) if k.exists() else None
        c["d"]["g"] = None
    torch.cuda.empty_cache()
    t = time.time()
    new = qie_remove_fp4(items)
    print("total qie4", round(time.time() - t, 1), flush=True)
    for s, img, names in items:
        cols = [("photo", img), ("2511 NF4 16 steps", olds[s]), (f"2509 FP4 lightning {STEPS} ({new[s][1]:.1f}s)", new[s][0])]
        tiles = []
        for nm, im in cols:
            if im is None:
                continue
            p = Image.fromarray(im).resize((640, round(640 * im.shape[0] / im.shape[1])), Image.LANCZOS)
            ImageDraw.Draw(p).text((6, 6), f"{s} {nm}", fill=(255, 255, 0))
            tiles.append(np.asarray(p))
        Image.fromarray(np.concatenate(tiles, 1)).save(od / f"plate_{s}.jpg", quality=88)


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(sys.argv[2:])
