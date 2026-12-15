"""Shared click options for the demo steps (used by run_unified_pipeline.py and eval_wildrgbd_unified.py)."""

from __future__ import annotations

import functools

import click

from .core import LayeredConfig
from .config import DemoModelConfig
from .vram import FLUX_QUANT_CHOICES

_OPTS = [
    click.option("--bg-mode", type=click.Choice(["recursive", "layered"]), default="recursive", show_default=True,
                 help="recursive: 現有 Stage 2（補圖後重跑 SHARP）；layered: demo 第 2-8 步（補出像素取後方深度）"),
    click.option("--preset", type=click.Choice(["none", "demo", "demo-8gb", "demo-8gb-min"]), default="none", show_default=True,
                 help="demo = --no-fg --bg-mode layered --orbit-deg 12 --demo-yaw-range 12；"
                      "demo-8gb 另加 --vlm-quant 4bit --flux-max-side 768 --remove-with lama（8 GB 顯卡）；"
                      "demo-8gb-min 不動 SHARP 的點，只補畫框外與深度斷層的窄縫。明確給的參數優先"),
    click.option("--parse", "parse_mode", type=click.Choice(["vlm", "rembg"]), default="vlm", show_default=True, help="第 2 步：Qwen+SAM 或 rembg 單一前景"),
    click.option("--vlm-model", type=str, default="Qwen/Qwen3.5-4B", show_default=True),
    click.option("--vlm-quant", type=click.Choice(["none", "4bit"]), default="none", show_default=True, help="Qwen 權重 4-bit（bitsandbytes NF4，約 3.5 GB）"),
    click.option("--vlm-thinking/--no-vlm-thinking", default=False, show_default=True, help="讓 Qwen3.5 先推理再回答（慢）"),
    click.option("--sam-model", type=str, default="facebook/sam2.1-hiera-large", show_default=True),
    click.option("--reparse", is_flag=True, help="忽略 scene_layout.json 快取重新讀圖"),
    click.option("--shape-depth/--no-shape-depth", default=True, show_default=True, help="第 3 步：依形狀修深度"),
    click.option("--far-field/--no-far-field", default=True, show_default=True, help="第 3 步：天空/遠山推到遠處"),
    click.option("--far-factor", type=float, default=8.0, show_default=True),
    click.option("--orbit-axis", type=click.Choice(["gravity", "camera"]), default="gravity", show_default=True, help="第 4 步：繞 GeoCalib 重力軸或相機 y 軸"),
    click.option("--orbit-deg", type=float, default=12.0, show_default=True, help="第 4 步：固定轉角 ±deg"),
    click.option("--cut-rubber-sheet/--no-cut-rubber-sheet", default=True, show_default=True, help="第 5 步"),
    click.option("--back-layer/--no-back-layer", default=True, show_default=True, help="第 6-8 步：物體背後（B 版）"),
    click.option("--outpaint/--no-outpaint", default=True, show_default=True, help="第 6-8 步：畫框外（A 版）"),
    click.option("--remove-with", type=click.Choice(["flux", "lama"]), default="flux", show_default=True,
                 help="第 7 步 B 版（移除物件後的背景）用 FLUX 或 LaMa；畫框外 A 版一律 FLUX"),
    click.option("--lift-whole-mask/--lift-revealed-only", default=True, show_default=True,
                 help="第 8 步：物件背後整片都放點（demo 做法），或只放在預測會露出的像素"),
    click.option("--seam-fill/--no-seam-fill", default=False, show_default=True,
                 help="最小改動：深度斷層近側補一條 10-20 px 窄帶（LaMa 上色、背景深度）"),
    click.option("--gen-scale-mult", type=float, default=0.6, show_default=True, help="生成點大小 = 倍數 x 像素範圍"),
    click.option("--outpaint-smooth-px", type=int, default=0, show_default=True, help="畫框外深度平滑半徑（px）"),
    click.option("--seam-jump-ratio", type=float, default=1.1, show_default=True, help="細帶：3x3 視窗內深度比超過此值才算斷層（斜面不算）"),
    click.option("--seam-min-alpha", type=float, default=0.998, show_default=True, help="細帶：只在 SHARP 0° 累積不透明度 ≥ 此值處補點（0° 不透出）"),
    click.option("--seam-max-frac", type=float, default=0.30, show_default=True, help="細帶占畫面比例超過此值時在 report 警告"),
    click.option("--seam-color", type=click.Choice(["background", "generated", "remover"]), default="background", show_default=True,
                 help="細帶顏色：background＝從背景側擴散（不用模型）；generated＝遮掉物件後 LaMa 生成的背景；remover＝LaMa/FLUX 補細帶"),
    click.option("--seam-scale-mult", type=float, default=None, help="細帶點大小（px，1 sigma）；預設同 --gen-scale-mult"),
    click.option("--seam-scale-match/--no-seam-scale-match", default=False, show_default=True,
                 help="細帶點不大於旁邊 SHARP 背景點"),
    click.option("--streak-remove/--no-streak-remove", default=False, show_default=True,
                 help="刪掉移動後會變點狀拉絲的 SHARP 點（深度斷層間隙裡、或整顆在畫框外），0° 看得到的不刪"),
    click.option("--seam-target/--no-seam-target", default=False, show_default=True,
                 help="v7：細帶點只留在「沒有細帶時軌道上會破洞」的地方（不畫在已有內容上）"),
    click.option("--compare-variants/--no-compare-variants", default=False, show_default=True,
                 help="同一次跑出：只補畫框外 / +細帶 / +刪拉絲，三個版本並排比較"),
    click.option("--outpaint-edge-guard/--no-outpaint-edge-guard", default=False, show_default=True,
                 help="畫框外的點在 SHARP 邊緣半透明處縮小或略過，0° 不透出"),
    click.option("--outpaint-depth-bias", type=float, default=0.0, show_default=True, help="畫框外生成點往後推的比例"),
    click.option("--edge-band/--no-edge-band", default=True, show_default=True, help="第 6 步：非物件的深度斷層後方也補（不只物件遮罩）"),
    click.option("--dedup-generated/--no-dedup-generated", default=False, show_default=True,
                 help="第 8 步：生成點和 SHARP 點做 3%% 去重（消融用；開了會在邊緣破洞）"),
    click.option("--flux-seeds", type=str, default="0,1", show_default=True, help="第 7 步：亂數種子，依接縫挑最好的"),
    click.option("--flux-model", type=str, default="black-forest-labs/FLUX.1-Fill-dev", show_default=True),
    click.option("--flux-quant", type=click.Choice(list(FLUX_QUANT_CHOICES)), default="auto", show_default=True,
                 help="FLUX transformer 權重：auto 依剩餘顯存挑 bf16/Q8_0/Q5_K_S/Q4_K_S/Q3_K_S（GGUF）"),
    click.option("--flux-max-side", type=int, default=1024, show_default=True, help="FLUX 畫布長邊（顯存與時間約隨面積）"),
    click.option("--offload-sharp/--keep-sharp", default=True, show_default=True, help="layered 前把 SHARP 移回 CPU"),
    click.option("--flux-steps", type=int, default=28, show_default=True),
    click.option("--flux-guidance", type=float, default=30.0, show_default=True),
    click.option("--prefill", type=click.Choice(["lama", "telea"]), default="lama", show_default=True),
    click.option("--gen-color-fix/--no-gen-color-fix", default=True, show_default=True, help="生成區顏色對齊周圍照片"),
    click.option("--depth-prior/--no-depth-prior", default=True, show_default=True, help="Depth Anything v2 決定畫框外深度形狀"),
]

DEMO_KEYS = [
    "bg_mode", "preset", "parse_mode", "vlm_model", "vlm_quant", "vlm_thinking", "sam_model", "reparse", "shape_depth", "far_field", "far_factor",
    "orbit_axis", "orbit_deg", "cut_rubber_sheet", "back_layer", "outpaint", "edge_band", "dedup_generated", "remove_with", "lift_whole_mask", "seam_fill", "seam_jump_ratio", "seam_min_alpha", "seam_max_frac", "seam_color", "seam_scale_mult", "seam_scale_match", "streak_remove", "seam_target", "compare_variants", "outpaint_edge_guard", "gen_scale_mult", "outpaint_smooth_px", "outpaint_depth_bias", "flux_seeds", "flux_model", "flux_quant", "flux_max_side", "offload_sharp", "flux_steps",
    "flux_guidance", "prefill", "gen_color_fix", "depth_prior",
]


def demo_options(fn):
    for opt in reversed(_OPTS):
        fn = opt(fn)
    return fn


def pop_demo_kwargs(kwargs: dict) -> dict:
    return {k: kwargs.pop(k) for k in DEMO_KEYS if k in kwargs}


def build_configs(d: dict) -> tuple[LayeredConfig, DemoModelConfig]:
    cfg = LayeredConfig(
        shape_depth=d["shape_depth"],
        far_field=d["far_field"],
        far_factor=d["far_factor"],
        orbit_deg=d["orbit_deg"],
        cut_rubber_sheet=d["cut_rubber_sheet"],
        back_layer=d["back_layer"],
        outpaint=d["outpaint"],
        edge_band=d.get("edge_band", True),
        dedup_generated=d.get("dedup_generated", False),
        remove_with=d.get("remove_with", "flux"),
        lift_whole_mask=d.get("lift_whole_mask", True),
        seam_fill=d.get("seam_fill", False),
        seam_jump_ratio=d.get("seam_jump_ratio", 1.1),
        seam_min_alpha=d.get("seam_min_alpha", 0.998),
        seam_max_frac=d.get("seam_max_frac", 0.30),
        seam_color=d.get("seam_color", "background"),
        seam_scale_mult=d.get("seam_scale_mult"),
        seam_scale_match=d.get("seam_scale_match", False),
        streak_remove=d.get("streak_remove", False),
        seam_target=d.get("seam_target", False),
        compare_variants=d.get("compare_variants", False),
        outpaint_edge_guard=d.get("outpaint_edge_guard", False),
        gen_scale_mult=d.get("gen_scale_mult", 0.6),
        outpaint_smooth_px=d.get("outpaint_smooth_px", 0),
        outpaint_depth_bias=d.get("outpaint_depth_bias", 0.0),
        seeds=tuple(int(s) for s in str(d["flux_seeds"]).split(",") if s.strip()),
        gen_color_fix=d["gen_color_fix"],
    )
    mcfg = DemoModelConfig(
        parse=d["parse_mode"],
        vlm_model=d["vlm_model"],
        vlm_quant=d["vlm_quant"],
        vlm_thinking=d["vlm_thinking"],
        sam_model=d["sam_model"],
        flux_model=d["flux_model"],
        flux_quant=d["flux_quant"],
        flux_max_side=d["flux_max_side"],
        offload_sharp=d["offload_sharp"],
        flux_steps=d["flux_steps"],
        flux_guidance=d["flux_guidance"],
        prefill=d["prefill"],
        gravity="geocalib" if d["orbit_axis"] == "gravity" else "camera",
        depth_prior=d["depth_prior"],
    )
    return cfg, mcfg


PRESETS = {
    "demo": dict(enable_fg=False, bg_mode="layered", orbit_deg=12.0, demo_yaw_range=12.0),
    "demo-8gb": dict(enable_fg=False, bg_mode="layered", orbit_deg=12.0, demo_yaw_range=12.0,
                     vlm_quant="4bit", vlm_thinking=False, flux_quant="auto", flux_max_side=768, offload_sharp=True,
                     remove_with="lama"),
    # "SHARP untouched, fill only what it lacks": no shape fix, far-field push, cut or object removal;
    # FLUX outpaints the frame edge, LaMa colours a thin seam band behind depth edges
    "demo-8gb-min": dict(enable_fg=False, bg_mode="layered", orbit_deg=12.0, demo_yaw_range=12.0,
                         vlm_quant="4bit", vlm_thinking=False, flux_quant="auto", flux_max_side=768, offload_sharp=True,
                         remove_with="lama", shape_depth=False, far_field=False, cut_rubber_sheet=False, back_layer=False,
                         edge_band=False, seam_fill=True, gen_scale_mult=1.5, outpaint_smooth_px=7, outpaint_depth_bias=0.02,
                         outpaint_edge_guard=True, seam_color="generated", seam_scale_mult=1.0, seam_scale_match=True,
                         streak_remove=True, seam_target=True, compare_variants=True),
}


def apply_preset(ctx: click.Context, kwargs: dict) -> dict:
    """--preset fills values the user did not set explicitly on the command line."""
    preset = PRESETS.get(kwargs.get("preset"))
    if not preset:
        return kwargs
    src = click.core.ParameterSource
    for k, v in preset.items():
        if k in kwargs and ctx.get_parameter_source(k) in (src.DEFAULT, None):
            kwargs[k] = v
    return kwargs
