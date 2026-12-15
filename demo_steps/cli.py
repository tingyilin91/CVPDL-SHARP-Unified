"""Shared click options for the demo steps (used by run_unified_pipeline.py and eval_wildrgbd_unified.py)."""

from __future__ import annotations

import functools

import click

from .core import LayeredConfig
from .layered_pipeline import DemoModelConfig

_OPTS = [
    click.option("--bg-mode", type=click.Choice(["recursive", "layered"]), default="recursive", show_default=True,
                 help="recursive: 現有 Stage 2（補圖後重跑 SHARP）；layered: demo 第 2-8 步（補出像素取後方深度）"),
    click.option("--preset", type=click.Choice(["none", "demo"]), default="none", show_default=True,
                 help="demo = --no-fg --bg-mode layered --orbit-deg 12 --demo-yaw-range 12（明確給的參數優先）"),
    click.option("--parse", "parse_mode", type=click.Choice(["vlm", "rembg"]), default="vlm", show_default=True, help="第 2 步：Qwen+SAM 或 rembg 單一前景"),
    click.option("--vlm-model", type=str, default="Qwen/Qwen3.5-4B", show_default=True),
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
    click.option("--flux-seeds", type=str, default="0,1", show_default=True, help="第 7 步：亂數種子，依接縫挑最好的"),
    click.option("--flux-model", type=str, default="black-forest-labs/FLUX.1-Fill-dev", show_default=True),
    click.option("--flux-steps", type=int, default=28, show_default=True),
    click.option("--flux-guidance", type=float, default=30.0, show_default=True),
    click.option("--prefill", type=click.Choice(["lama", "telea"]), default="lama", show_default=True),
    click.option("--gen-color-fix/--no-gen-color-fix", default=True, show_default=True, help="生成區顏色對齊周圍照片"),
    click.option("--depth-prior/--no-depth-prior", default=True, show_default=True, help="Depth Anything v2 決定畫框外深度形狀"),
]

DEMO_KEYS = [
    "bg_mode", "preset", "parse_mode", "vlm_model", "sam_model", "reparse", "shape_depth", "far_field", "far_factor",
    "orbit_axis", "orbit_deg", "cut_rubber_sheet", "back_layer", "outpaint", "flux_seeds", "flux_model", "flux_steps",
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
        seeds=tuple(int(s) for s in str(d["flux_seeds"]).split(",") if s.strip()),
        gen_color_fix=d["gen_color_fix"],
    )
    mcfg = DemoModelConfig(
        parse=d["parse_mode"],
        vlm_model=d["vlm_model"],
        sam_model=d["sam_model"],
        flux_model=d["flux_model"],
        flux_steps=d["flux_steps"],
        flux_guidance=d["flux_guidance"],
        prefill=d["prefill"],
        gravity="geocalib" if d["orbit_axis"] == "gravity" else "camera",
        depth_prior=d["depth_prior"],
    )
    return cfg, mcfg


def apply_preset(ctx: click.Context, kwargs: dict) -> dict:
    """--preset demo fills defaults the user did not set explicitly."""
    if kwargs.get("preset") != "demo":
        return kwargs
    src = click.core.ParameterSource
    defaults = dict(enable_fg=False, bg_mode="layered", orbit_deg=12.0, demo_yaw_range=12.0)
    for k, v in defaults.items():
        if k in kwargs and ctx.get_parameter_source(k) in (src.DEFAULT, None):
            kwargs[k] = v
    return kwargs
