import click
from click.testing import CliRunner

from demo_steps.cli import apply_preset, build_configs, demo_options, pop_demo_kwargs


def _run(args):
    seen = {}

    @click.command()
    @click.option("--no-fg", "enable_fg", flag_value=False, default=True)
    @click.option("--demo-yaw-range", type=float, default=30.0)
    @demo_options
    @click.pass_context
    def cmd(ctx, enable_fg, demo_yaw_range, **kw):
        pre = apply_preset(ctx, dict(kw, enable_fg=enable_fg, demo_yaw_range=demo_yaw_range))
        seen["pre"] = dict(pre)
        cfg, mcfg = build_configs(pop_demo_kwargs(pre))
        seen["cfg"], seen["mcfg"] = cfg, mcfg

    res = CliRunner().invoke(cmd, args, catch_exceptions=False)
    assert res.exit_code == 0, res.output
    return seen


def test_preset_8gb_sets_low_memory_options():
    s = _run(["--preset", "demo-8gb"])
    m = s["mcfg"]
    assert s["pre"]["bg_mode"] == "layered" and s["pre"]["enable_fg"] is False
    assert s["pre"]["demo_yaw_range"] == 12.0
    assert m.vlm_quant == "4bit" and m.vlm_thinking is False
    assert m.flux_quant == "auto" and m.flux_max_side == 768
    assert m.offload_sharp is True


def test_explicit_option_beats_preset():
    s = _run(["--preset", "demo-8gb", "--flux-quant", "Q4_K_S", "--flux-max-side", "896"])
    assert s["mcfg"].flux_quant == "Q4_K_S" and s["mcfg"].flux_max_side == 896


def test_demo_preset_keeps_full_size():
    s = _run(["--preset", "demo"])
    assert s["mcfg"].vlm_quant == "none" and s["mcfg"].flux_max_side == 1024


def test_no_preset_defaults():
    s = _run([])
    assert s["pre"]["bg_mode"] == "recursive"
    assert s["mcfg"].flux_quant == "auto"


def test_hole_fix_defaults_and_ablation_switches():
    s = _run(["--preset", "demo-8gb"])
    assert s["cfg"].dedup_generated is False and s["cfg"].edge_band is True
    s = _run(["--preset", "demo-8gb", "--dedup-generated", "--no-edge-band"])
    assert s["cfg"].dedup_generated is True and s["cfg"].edge_band is False


def test_8gb_removes_objects_with_lama():
    assert _run(["--preset", "demo-8gb"])["cfg"].remove_with == "lama"
    assert _run(["--preset", "demo"])["cfg"].remove_with == "flux"
    assert _run(["--preset", "demo-8gb", "--remove-with", "flux"])["cfg"].remove_with == "flux"


def test_min_preset_leaves_sharp_alone():
    c = _run(["--preset", "demo-8gb-min"])["cfg"]
    assert not (c.shape_depth or c.far_field or c.cut_rubber_sheet or c.back_layer or c.edge_band)
    assert c.seam_fill and c.gen_scale_mult == 1.5 and c.outpaint_smooth_px > 0 and c.remove_with == "lama"
    assert c.outpaint_edge_guard and c.seam_color == "generated"  # v6: LaMa background with objects masked (v4: "background")
