"""WildRGB-D small-angle eval: SHARP vs the final minimal mode (--preset demo-8gb-min) at ~5/12/30 deg.

Reuses eval_wildrgbd_cvpdl's scene loading (nearest GT frame to each target angle, actual angle
reported), GT metric-scale alignment, gsplat rendering and LPIPS/DISTS/PSNR scoring (full frame,
plus the object-mask scope in results.json). Scenes run one at a time; each scene's SHARP and final
.ply are cached, results.json is saved after every scene, so a crash resumes where it stopped.

Outputs in -o: results.json, errors.json, eval_summary.txt (also printed), <scene>_pm12.jpg
(SHARP / final at -12 and +12 deg), <scene>_gt_compare.jpg (GT / SHARP / final per target).
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path

import click
import imageio.v2 as iio
import numpy as np
import torch

from sharp.cli.predict import predict_image
from sharp.utils import gsplat
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import apply_transform, load_ply, save_ply

from cvpdl_utils import squeeze_gs
from demo_steps.camera_path import video_w2c
from demo_steps.cli import apply_preset, build_configs, demo_options, pop_demo_kwargs
from eval_wild_utils import compose_still, evaluate_targets, parse_scenes, resolve_scenes, run_scenes, scene_list_report, summary_table
from eval_wildrgbd_cvpdl import PARTS, load_wildrgbd_scene, object_front_mask, render_target_view, score_full_frame, score_object_mask
from remote_zip import RemoteSplitZip
from run_multiview_pipeline import _estimate_scene_pivot, _load_sharp_predictor
from run_unified_pipeline import run_unified_pipeline

LOGGER = logging.getLogger(__name__)
METHODS = ["sharp", "demo"]
LABELS = {"sharp": "SHARP", "demo": "final"}


@click.command()
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("data/wildrgbd"), show_default=True,
              help="WildRGB-D cache (frames are fetched from Hugging Face by range request when missing)")
@click.option("--scene-list", type=str, default="16-25", show_default=True, help="e.g. 16-25, scene_019,scene_025, or first:10 (the first 10 val scenes, like --scenes 10)")
@click.option("--target-angles", type=str, default="5,12,30", show_default=True)
@click.option("--still-yaw", type=float, default=12.0, show_default=True)
@click.option("--summary-only", is_flag=True, help="only rebuild eval_summary.txt from results.json")
@click.option("--demo-yaw-range", type=float, default=12.0, show_default=True)
@demo_options
@click.pass_context
def main(ctx, sharp_ckpt, output_dir, data_dir, scene_list, target_angles, still_yaw, summary_only, demo_yaw_range, **demo_kw):
    logging_utils.configure(logging.INFO)
    output_dir.mkdir(parents=True, exist_ok=True)
    angles = [float(a) for a in target_angles.split(",") if a.strip()]
    scenes = parse_scenes(scene_list)
    results_path = output_dir / "results.json"
    if summary_only:
        _write_summary(json.loads(results_path.read_text(encoding="utf-8")), angles, output_dir)
        return
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    device = torch.device("cuda")
    pre = apply_preset(ctx, dict(demo_kw, demo_yaw_range=demo_yaw_range))
    pre.pop("demo_yaw_range", None)
    pre.pop("enable_fg", None)
    pre.pop("bg_mode", None)
    demo_kw = pop_demo_kwargs(pre)
    layered_cfg, model_cfg = build_configs(demo_kw)

    z = RemoteSplitZip(PARTS, data_dir)
    sel = resolve_scenes(z, scenes)  # zip names carry a prefix (scenes/scene_016); unified-eval matching
    (output_dir / "scene_list.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    LOGGER.info(scene_list_report(sel))
    print(scene_list_report(sel))
    if not sel["resolved"]:
        _write_summary({}, angles, output_dir)
        raise SystemExit("none of the requested scenes is in the WildRGB-D cup val list")
    sharp_net, sharp_predictor = _load_sharp_predictor(sharp_ckpt, device, use_fp16=True)

    def process(scene: str) -> dict:
        t0 = time.time()
        sd = load_wildrgbd_scene(z, scene, data_dir / "cup", target_angles=angles)
        if not sd["targets"]:
            return dict(targets=[], seconds=round(time.time() - t0, 1), note="no target frames")
        safe = scene.replace("/", "_")
        out = output_dir / safe
        out.mkdir(parents=True, exist_ok=True)
        k = sd["k"]
        h, w = sd["depth0"].shape
        f0 = float(k[0, 0])

        base_ply = out / f"{safe}_sharp.ply"
        if base_ply.exists():
            g0_cpu, meta = load_ply(base_ply)
            g0 = g0_cpu.to(device)
        else:
            sharp_net.to(device)
            g0 = predict_image(sharp_predictor, sd["rgb0"], f0, device)
            save_ply(g0.to("cpu"), f0, (h, w), base_ply)
            _, meta = load_ply(base_ply)

        final_ply, info_json = out / f"{safe}_final.ply", out / f"{safe}_final.json"
        if final_ply.exists() and info_json.exists():
            g_cpu, _ = load_ply(final_ply)
            g_fin = g_cpu.to(device)
            info = json.loads(info_json.read_text(encoding="utf-8"))
        else:
            res = run_unified_pipeline(
                g0=g0, meta=meta, rgb0=sd["rgb0"], output_dir=out / "final", sharp_net=sharp_net, sharp_predictor=sharp_predictor,
                stem=safe, enable_fg=False, enable_bg=True, render_orbit_compare=False, bg_mode="layered",
                layered_cfg=layered_cfg, model_cfg=model_cfg, reparse=demo_kw.get("reparse", False),
            )
            g_fin = res.g_final
            lrep = out / "final" / "stage2_layered" / "layered_report.json"
            grav = json.loads(lrep.read_text(encoding="utf-8")).get("gravity") if lrep.exists() else None
            info = dict(pivot=res.pivot.detach().cpu().numpy().tolist(), gravity=grav)
            save_ply(g_fin.to("cpu"), f0, (h, w), final_ply)
            info_json.write_text(json.dumps(info), encoding="utf-8")
            del res

        # same GT metric scale for both methods (as eval_wildrgbd_unified)
        front0 = object_front_mask(g0, sd["mask0"], f0)
        z_sharp = float(squeeze_gs(g0)[0][front0, 2].median().item())
        gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / max(z_sharp, 1e-4)
        s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)
        raw = {"sharp": g0, "demo": g_fin}
        scaled = {m: apply_transform(raw[m], s_mat) for m in METHODS}
        rend = gsplat.GSplatRenderer(color_space=meta.color_space)
        renders: dict = {}

        def render(m, t):
            w2c = torch.from_numpy(t["rel"]).float().to(device)
            rgb, cov = render_target_view(scaled[m], w2c, k, w, h, "gsplat", meta.color_space, rend)
            renders[(m, t["fid"])] = rgb
            return rgb, cov

        recs = evaluate_targets(sd["targets"], METHODS, render, {"full_frame": score_full_frame, "object": score_object_mask})
        cols = [np.concatenate([t["rgb"]] + [renders[(m, t["fid"])] for m in METHODS], axis=0) for t in sd["targets"]]
        iio.imwrite(output_dir / f"{safe}_gt_compare.jpg", np.concatenate(cols, axis=1), quality=90)

        # +-12 deg still on the same orbit the pipeline planned (raw scale, pivot from the pipeline)
        piv = np.asarray(info["pivot"], np.float64) if info.get("pivot") is not None else \
            _estimate_scene_pivot(g0, f0, w, h, object_mask_np=sd["mask0"]).detach().cpu().numpy()
        grav = np.asarray(info.get("gravity") or [0.0, 1.0, 0.0], np.float64)
        yaws = [-still_yaw, still_yaw]
        imgs = {}
        for m in METHODS:
            for y in yaws:
                w2c = torch.as_tensor(video_w2c(piv, grav, y), dtype=torch.float32, device=device)
                imgs[(LABELS[m], y)], _ = render_target_view(raw[m], w2c, k, w, h, "gsplat", meta.color_space, rend)
        iio.imwrite(output_dir / f"{safe}_pm{still_yaw:g}.jpg", compose_still(imgs, [LABELS[m] for m in METHODS], yaws), quality=92)

        del g0, g_fin, raw, scaled, renders
        gc.collect()
        torch.cuda.empty_cache()
        return dict(scale=scale, targets=recs, seconds=round(time.time() - t0, 1))

    results = run_scenes(sel["resolved"], results_path, process, log=LOGGER.info)
    _write_summary(results, angles, output_dir)


def _write_summary(results: dict, angles: list[float], output_dir: Path) -> None:
    text = summary_table(results, METHODS, angles, labels=LABELS)
    sl = output_dir / "scene_list.json"
    if sl.exists():
        text = scene_list_report(json.loads(sl.read_text(encoding="utf-8"))) + "\n\n" + text
    err = output_dir / "errors.json"
    errors = json.loads(err.read_text(encoding="utf-8")) if err.exists() else {}
    if errors:
        text += "\nfailed (rerun the same command to retry): " + "; ".join(f"{s}: {e}" for s, e in errors.items())
    (output_dir / "eval_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
