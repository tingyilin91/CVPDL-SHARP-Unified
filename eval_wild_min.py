"""WildRGB-D small-angle eval: SHARP vs the final minimal mode (--preset demo-8gb-min) at ~5/12/30 deg.

Reuses eval_wildrgbd_cvpdl's scene loading (nearest GT frame to each target angle, actual angle
reported), GT metric-scale alignment, gsplat rendering and LPIPS/DISTS/PSNR scoring (full frame,
plus the object-mask scope in results.json). Scenes run one at a time; each scene's SHARP and final
.ply are cached, results.json is saved after every scene, so a crash resumes where it stopped.

Outputs in -o: results.json, errors.json, eval_summary.txt (also printed), <scene>_pm12.jpg
(SHARP / final at -12 and +12 deg), <scene>_gt_compare.jpg (GT / SHARP / final per target).

2026-12-16: a third row "final+dedup" (the same minimal mode with --dedup-generated, cached as
<scene>_dedup.ply) and a "common" scope (only pixels both SHARP and final cover) are added; scenes
from an older run are redone from the cached SHARP/final .ply, so only the new parts are computed.

--rescore (2026-12-16, proposal): no generation at all. The cached SHARP / final / final+dedup .ply of
every scene in results.json are rendered again and scored at the frames' native resolution (the
default scorer downsizes to 512 px on the long side), with SSIM, the common-coverage scope and a
"revealed" scope (pixels final covers and SHARP does not: the newly revealed background, vs GT).
Writes results_fullres.json, errors_fullres.json and eval_summary_fullres.txt; the 512 px results and
eval_summary.txt are left as they are. A naive baseline row "SHARP+inpaint" (SHARP's render with its holes
filled by OpenCV inpainting, Telea by default; coverage stays SHARP's) is scored in every table, with the
paired difference final-(SHARP+inpaint).
"""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import shutil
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
import eval_wildrgbd_cvpdl as ewc
from eval_wild_utils import (
    composite_outside, compose_still, dedup_counts, dedup_report, evaluate_targets, inpaint_holes, masked_psnr, parse_scenes,
    resolve_scenes, run_scenes, scene_done, scene_list_report, short_name, summary_table, with_inpaint,
)
from eval_wildrgbd_cvpdl import PARTS, load_wildrgbd_scene, object_front_mask, render_target_view, score_full_frame, score_object_mask
from remote_zip import RemoteSplitZip
from run_multiview_pipeline import _estimate_scene_pivot, _load_sharp_predictor
from run_unified_pipeline import run_unified_pipeline

LOGGER = logging.getLogger(__name__)
METHODS = ["sharp", "demo", "dedup"]
LABELS = {"sharp": "SHARP", "inpaint": "SHARP+inpaint", "demo": "final", "dedup": "final+dedup"}
DIFFS = [("demo", "sharp"), ("demo", "inpaint"), ("dedup", "demo")]


REGIONS = {"revealed": lambda cov: cov["demo"] & ~cov["sharp"]}  # newly revealed background (final has it, SHARP has a hole)


def score_common(pred: np.ndarray, mask: np.ndarray, gt: np.ndarray, full_frame=score_full_frame) -> dict:
    """LPIPS/DISTS/SSIM with GT pasted outside the mask (no error there), PSNR over the mask only."""
    d = full_frame(composite_outside(pred, gt, mask), mask, gt)
    d["psnr"] = masked_psnr(pred, gt, mask)
    return d


def score_full_res(pred: np.ndarray, covered: np.ndarray, gt: np.ndarray) -> dict:
    """score_full_frame without the 512 px downsizing: metrics at the GT frame's own resolution."""
    def t(x):
        return torch.from_numpy(np.ascontiguousarray(x)).float().div(255.0).permute(2, 0, 1)[None].to(ewc.METRIC_DEV)
    return ewc._score_tensors(t(pred), t(gt), float(np.asarray(covered, bool).mean()))


def score_common_full_res(pred: np.ndarray, mask: np.ndarray, gt: np.ndarray) -> dict:
    return score_common(pred, mask, gt, full_frame=score_full_res)


@click.command()
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("data/wildrgbd"), show_default=True,
              help="WildRGB-D cache (frames are fetched from Hugging Face by range request when missing)")
@click.option("--scene-list", type=str, default="16-25", show_default=True, help="e.g. 16-25, scene_019,scene_025, or first:10 (the first 10 val scenes, like --scenes 10)")
@click.option("--target-angles", type=str, default="5,12,30", show_default=True)
@click.option("--still-yaw", type=float, default=12.0, show_default=True)
@click.option("--summary-only", is_flag=True, help="only rebuild eval_summary.txt (with --rescore: eval_summary_fullres.txt)")
@click.option("--rescore", is_flag=True, help="no generation: score the cached .ply of the scenes in results.json at full resolution, "
              "with SSIM and the newly revealed region (results_fullres.json, eval_summary_fullres.txt)")
@click.option("--inpaint-baseline", type=click.Choice(["telea", "ns", "none"]), default="telea", show_default=True,
              help="with --rescore: the SHARP+inpaint row (OpenCV inpainting of SHARP's holes)")
@click.option("--dedup-ablation/--no-dedup-ablation", default=True, show_default=True,
              help="add the final+dedup row (minimal mode with --dedup-generated)")
@click.option("--demo-yaw-range", type=float, default=12.0, show_default=True)
@demo_options
@click.pass_context
def main(ctx, sharp_ckpt, output_dir, data_dir, scene_list, target_angles, still_yaw, summary_only, rescore, inpaint_baseline, dedup_ablation, demo_yaw_range, **demo_kw):
    logging_utils.configure(logging.INFO)
    output_dir.mkdir(parents=True, exist_ok=True)
    angles = [float(a) for a in target_angles.split(",") if a.strip()]
    scenes = parse_scenes(scene_list)
    methods = METHODS if dedup_ablation else METHODS[:2]
    results_path = output_dir / "results.json"
    if rescore:
        if inpaint_baseline != "none":
            methods = methods[:1] + ["inpaint"] + methods[1:]
        rescore_cached(output_dir, data_dir, angles, methods, summary_only=summary_only, inpaint=inpaint_baseline)
        return
    if summary_only:
        _write_summary(json.loads(results_path.read_text(encoding="utf-8")), angles, output_dir, methods)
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
    dedup_cfg = dataclasses.replace(layered_cfg, dedup_generated=True)

    z = RemoteSplitZip(PARTS, data_dir)
    sel = resolve_scenes(z, scenes)  # zip names carry a prefix (scenes/scene_016); unified-eval matching
    (output_dir / "scene_list.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    LOGGER.info(scene_list_report(sel))
    print(scene_list_report(sel))
    if not sel["resolved"]:
        _write_summary({}, angles, output_dir, methods)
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

        def cached_pipeline(tag: str, cfg) -> tuple:
            """Run the minimal-mode pipeline once per scene and config; later runs load the cached .ply."""
            ply, js = out / f"{safe}_{tag}.ply", out / f"{safe}_{tag}.json"
            if ply.exists() and js.exists():
                g_cpu, _ = load_ply(ply)
                return g_cpu, json.loads(js.read_text(encoding="utf-8"))
            if tag != "final":  # same scene parse as final, so the ablation changes only the dedup
                src, dst = out / "final" / "stage2_layered", out / tag / "stage2_layered"
                dst.mkdir(parents=True, exist_ok=True)
                for fn in ("scene_layout.json", "scene_masks.npz"):
                    if (src / fn).exists() and not (dst / fn).exists():
                        shutil.copy2(src / fn, dst / fn)
            res = run_unified_pipeline(
                g0=g0, meta=meta, rgb0=sd["rgb0"], output_dir=out / tag, sharp_net=sharp_net, sharp_predictor=sharp_predictor,
                stem=safe, enable_fg=False, enable_bg=True, render_orbit_compare=False, bg_mode="layered",
                layered_cfg=cfg, model_cfg=model_cfg, reparse=demo_kw.get("reparse", False),
            )
            lrep = out / tag / "stage2_layered" / "layered_report.json"
            lr = json.loads(lrep.read_text(encoding="utf-8")) if lrep.exists() else {}
            info = dict(pivot=res.pivot.detach().cpu().numpy().tolist(), gravity=lr.get("gravity"), dedup=dedup_counts(lr))
            g_cpu = res.g_final.to("cpu")
            save_ply(g_cpu, f0, (h, w), ply)
            js.write_text(json.dumps(info), encoding="utf-8")
            del res
            gc.collect()
            torch.cuda.empty_cache()
            return g_cpu, info

        g_fin_cpu, info = cached_pipeline("final", layered_cfg)
        raw = {"sharp": g0, "demo": g_fin_cpu.to(device)}
        dedup_info = None
        if "dedup" in methods:
            g_dd_cpu, dd = cached_pipeline("dedup", dedup_cfg)
            raw["dedup"] = g_dd_cpu.to(device)
            dedup_info = dd.get("dedup")

        # same GT metric scale for both methods (as eval_wildrgbd_unified)
        front0 = object_front_mask(g0, sd["mask0"], f0)
        z_sharp = float(squeeze_gs(g0)[0][front0, 2].median().item())
        gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / max(z_sharp, 1e-4)
        s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)
        scaled = {m: apply_transform(raw[m], s_mat) for m in methods}
        rend = gsplat.GSplatRenderer(color_space=meta.color_space)
        renders: dict = {}

        def render(m, t):
            w2c = torch.from_numpy(t["rel"]).float().to(device)
            rgb, cov = render_target_view(scaled[m], w2c, k, w, h, "gsplat", meta.color_space, rend)
            renders[(m, t["fid"])] = rgb
            return rgb, cov

        recs = evaluate_targets(sd["targets"], methods, render, {"full_frame": score_full_frame, "object": score_object_mask},
                                common=("sharp", "demo"), common_scorer=score_common)
        cols = [np.concatenate([t["rgb"]] + [renders[(m, t["fid"])] for m in methods], axis=0) for t in sd["targets"]]
        iio.imwrite(output_dir / f"{safe}_gt_compare.jpg", np.concatenate(cols, axis=1), quality=90)

        # +-12 deg still on the same orbit the pipeline planned (raw scale, pivot from the pipeline)
        piv = np.asarray(info["pivot"], np.float64) if info.get("pivot") is not None else \
            _estimate_scene_pivot(g0, f0, w, h, object_mask_np=sd["mask0"]).detach().cpu().numpy()
        grav = np.asarray(info.get("gravity") or [0.0, 1.0, 0.0], np.float64)
        yaws = [-still_yaw, still_yaw]
        imgs = {}
        for m in methods:
            for y in yaws:
                w2c = torch.as_tensor(video_w2c(piv, grav, y), dtype=torch.float32, device=device)
                imgs[(LABELS[m], y)], _ = render_target_view(raw[m], w2c, k, w, h, "gsplat", meta.color_space, rend)
        iio.imwrite(output_dir / f"{safe}_pm{still_yaw:g}.jpg", compose_still(imgs, [LABELS[m] for m in methods], yaws), quality=92)

        del g0, raw, scaled, renders
        gc.collect()
        torch.cuda.empty_cache()
        out_rec = dict(scale=scale, targets=recs, seconds=round(time.time() - t0, 1))
        if dedup_info is not None:
            out_rec["dedup"] = dedup_info
        return out_rec

    done = scene_done(methods, scopes=("full_frame", "common"))
    results = run_scenes(sel["resolved"], results_path, process, log=LOGGER.info, done=done)
    _write_summary(results, angles, output_dir, methods)


def rescore_cached(output_dir: Path, data_dir: Path, angles: list[float], methods: list[str], summary_only: bool = False,
                   inpaint: str = "telea") -> None:
    """Full-resolution rescoring of the cached .ply (see the module docstring)."""
    out_json = output_dir / "results_fullres.json"
    if summary_only:
        _write_fullres_summary(json.loads(out_json.read_text(encoding="utf-8")), angles, output_dir, methods)
        return
    old_path = output_dir / "results.json"
    if not old_path.exists():
        raise SystemExit(f"no results.json in {output_dir}: run eval_wild_min.py once without --rescore first")
    scenes = [s for s, r in json.loads(old_path.read_text(encoding="utf-8")).items() if r.get("targets")]
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (gsplat rendering)")
    device = torch.device("cuda")
    z = RemoteSplitZip(PARTS, data_dir)
    print(f"rescoring {len(scenes)} scenes from the cached .ply at full resolution: " + ", ".join(short_name(s) for s in scenes))

    def process(scene: str) -> dict:
        t0 = time.time()
        safe = scene.replace("/", "_")
        d = output_dir / safe
        plys = {"sharp": d / f"{safe}_sharp.ply", "demo": d / f"{safe}_final.ply", "dedup": d / f"{safe}_dedup.ply"}
        geo = [m for m in methods if m in plys]  # methods with their own .ply (SHARP+inpaint is derived from SHARP)
        missing = [LABELS[m] for m in geo if not plys[m].exists()]
        if missing:
            raise FileNotFoundError("no cached .ply for " + ", ".join(missing) + " (run without --rescore first)")
        sd = load_wildrgbd_scene(z, scene, data_dir / "cup", target_angles=angles)
        if not sd["targets"]:
            return dict(targets=[], seconds=round(time.time() - t0, 1), note="no target frames")
        k = sd["k"]
        h, w = sd["depth0"].shape
        f0 = float(k[0, 0])
        raw = {}
        for m in geo:
            g_cpu, mt = load_ply(plys[m])
            raw[m] = g_cpu.to(device)
            if m == "sharp":
                meta = mt
        g0 = raw["sharp"]
        front0 = object_front_mask(g0, sd["mask0"], f0)  # same GT metric scale as the 512 px run
        z_sharp = float(squeeze_gs(g0)[0][front0, 2].median().item())
        gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / max(z_sharp, 1e-4)
        s_mat = torch.cat([torch.eye(3, device=device) * scale, torch.zeros(3, 1, device=device)], dim=1)
        scaled = {m: apply_transform(raw[m], s_mat) for m in geo}
        rend = gsplat.GSplatRenderer(color_space=meta.color_space)

        def render_geo(m, t):
            w2c = torch.from_numpy(t["rel"]).float().to(device)
            return render_target_view(scaled[m], w2c, k, w, h, "gsplat", meta.color_space, rend)

        render = with_inpaint(render_geo, lambda rgb, holes: inpaint_holes(rgb, ~holes, inpaint))
        recs = evaluate_targets(sd["targets"], methods, render, {"full_frame": score_full_res},
                                common=("sharp", "demo"), common_scorer=score_common_full_res, regions=REGIONS)
        for r in recs:
            r["size"] = [w, h]
        rec = dict(scale=scale, targets=recs, seconds=round(time.time() - t0, 1))
        dj = d / f"{safe}_dedup.json"
        if "dedup" in methods and dj.exists():
            rec["dedup"] = json.loads(dj.read_text(encoding="utf-8")).get("dedup")
        del raw, scaled, g0
        gc.collect()
        torch.cuda.empty_cache()
        return rec

    results = run_scenes(scenes, out_json, process, log=LOGGER.info, done=scene_done(methods, scopes=("full_frame", "common")))
    _write_fullres_summary(results, angles, output_dir, methods)


def fullres_summary(results: dict, angles: list[float], methods: list[str] = METHODS, errors: dict | None = None) -> str:
    diffs = [d for d in DIFFS if d[0] in methods and d[1] in methods]
    sizes = sorted({tuple(t["size"]) for r in results.values() for t in r.get("targets", []) if t.get("size")})
    text = "Full resolution (" + (", ".join(f"{w}x{h}" for w, h in sizes) or "native") + "), no 512 px downsizing.\n"
    text += summary_table(results, methods, angles, labels=LABELS, diffs=diffs)
    for scope in ("common", "revealed"):
        text += "\n\n" + summary_table(results, methods, angles, labels=LABELS, scope=scope, diffs=diffs, rows=False)
    text += ("\nrevealed: LPIPS/DISTS/SSIM are on the frame with GT outside the region, so their gaps grow with cov; "
             "PSNR is over the region only. SHARP has no points there, so its row is the cost of the hole.")
    if "inpaint" in methods:
        text += "\nSHARP+inpaint: SHARP's render with its holes filled by OpenCV inpainting (a naive 2D fill; cov stays SHARP's)."
    dr = dedup_report(results)
    if dr:
        text += "\n" + dr
    if errors:
        text += "\nfailed (rerun the same command to retry): " + "; ".join(f"{s}: {e}" for s, e in errors.items())
    return text


def _write_fullres_summary(results: dict, angles: list[float], output_dir: Path, methods: list[str] = METHODS) -> None:
    err = output_dir / "errors_fullres.json"
    errors = json.loads(err.read_text(encoding="utf-8")) if err.exists() else {}
    text = fullres_summary(results, angles, methods, errors)
    (output_dir / "eval_summary_fullres.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def _write_summary(results: dict, angles: list[float], output_dir: Path, methods: list[str] = METHODS) -> None:
    diffs = [d for d in DIFFS if d[0] in methods and d[1] in methods]
    text = summary_table(results, methods, angles, labels=LABELS, diffs=diffs)
    text += "\n\n" + summary_table(results, methods, angles, labels=LABELS, scope="common", diffs=diffs, rows=False)
    dr = dedup_report(results)
    if dr:
        text += "\n" + dr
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
