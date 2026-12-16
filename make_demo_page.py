"""SHARP_DEMO-style comparison page: SHARP vs the minimal mode (--preset demo-8gb-min) on photos.

Inputs: the nine photos embedded in SHARP_DEMO/SHARP_DEMO.html (660 px wide, as the page has them),
plus any photo in --photos (full-resolution originals give better results). For the nine demo photos
the page's own result sprite is shown as a third column ("SHARP_DEMO"); that version also used the
shape depth fix, the rubber-sheet cut and the far-field layer, which the minimal mode leaves off.

Per photo (cached, so a rerun skips finished photos and reuses the .ply):
  <slug>_0.jpg / _1.jpg  5 x 5 sprites, 25 frames from -12 to +12 deg (SHARP / ours), as in SHARP_DEMO
  <slug>_ref.jpg         the SHARP_DEMO result sprite (demo photos only)
  <slug>_compare.mp4     side by side, -12 -> +12 -> -12 deg
  <slug>_pm12.jpg        still at -12 and +12 deg, one row per method
  <slug>_o.jpg, _t.jpg   input and thumbnail
and index.html (open it in a browser; all files stay next to it), summary.json, demo_summary.txt.
The summary gives the share of pixels left uncovered (holes) over the 25 frames per method.

2026-12-16: the orbit turns about the main subject (--pivot subject, default), as SHARP_DEMO does, instead
of the pipeline's pivot, which is the scene median depth when the scene parse has no usable object and then
sits on the far background, so at +-12 deg the subject swings out of the frame. The subject is the scene
parse's central "object" masks, or, without one, the nearer depth layer at the frame centre (see
demo_page_utils.subject_pivot). --pivot pipeline keeps the old path. --rerender redraws every finished photo
from the cached .ply (no SHARP / FLUX rerun). The minimal mode's outpainting was planned on the pipeline's
path, so frame edges the new path reveals can stay empty; the hole shares in the summary show it.

2026-12-17: photos where that rule picks the wrong thing (no central object and the frame centre is not the
subject) get a pivot picked on the image: demo_page_utils.PIVOT_AT, or --pivot-at slug=u,v (fractions of the
width / height; repeatable). The pivot is the surface seen at that point, at the SHARP depth there, so it stays
on that pixel at every yaw. The summary also gives the subject's drift: how far it slides across the frame at
+-12 deg from where it is at 0 deg. --only limits which photos are redrawn; the page keeps every finished photo.
"""

from __future__ import annotations

import gc
import json
import logging
import shutil
import time
import traceback
from pathlib import Path

import click
import cv2
import imageio.v2 as iio
import numpy as np
import torch

from sharp.cli.predict import predict_image
from sharp.utils import gsplat, io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import load_ply, save_ply

from cvpdl_utils import squeeze_gs
from demo_page_utils import (
    DEMO_PHOTOS, DEMO_YAWS, build_html, extract_demo_images, list_photos, load_parse_items, make_sprite, orbit_drift, parse_pivot_at,
    pick_subject_mask, pingpong, pivot_at_pixel, pivot_pick_for, project_offset, select_photos, side_by_side, split_sprite,
    subject_pivot, tile_size,
)
from demo_steps.camera_path import video_w2c
from demo_steps.cli import apply_preset, build_configs, demo_options, pop_demo_kwargs
from eval_wild_utils import compose_still, error_text
from eval_wildrgbd_cvpdl import render_target_view
from run_multiview_pipeline import _estimate_scene_pivot, _load_sharp_predictor
from run_unified_pipeline import run_unified_pipeline

LOGGER = logging.getLogger(__name__)
PAGE_W = 660  # input and video panel width, as SHARP_DEMO's photos


def _resize_w(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA if w > width else cv2.INTER_LINEAR)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    img = np.ascontiguousarray(img).copy()
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _jpg(path: Path, img: np.ndarray, q: int = 88) -> None:
    iio.imwrite(path, np.ascontiguousarray(img), quality=q)


@click.command()
@click.option("--sharp-ckpt", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("outputs/demo_page"), show_default=True)
@click.option("--demo-html", type=click.Path(path_type=Path), default=Path("SHARP_DEMO/SHARP_DEMO.html"), show_default=True,
              help="the reference page: its nine photos are the inputs and its result sprites the third column")
@click.option("--photos", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
              help="extra photos (jpg/png); a file named <slug>_o.jpg replaces that demo photo, e.g. a full-resolution original")
@click.option("--only", type=str, default="", help="comma-separated slugs, e.g. 7C208750,w2_horses (default: all)")
@click.option("--no-demo-photos", is_flag=True, help="only the photos in --photos")
@click.option("--page-only", is_flag=True, help="only rebuild index.html and demo_summary.txt")
@click.option("--rerender", is_flag=True, help="redraw finished photos from the cached .ply (new pivot); never reruns SHARP or FLUX")
@click.option("--pivot", type=click.Choice(["subject", "pipeline"]), default="subject", show_default=True,
              help="orbit about the main subject, or about the pipeline's pivot (the old page)")
@click.option("--pivot-at", "pivot_at", multiple=True, metavar="SLUG=U,V",
              help="orbit about the surface at image point (u, v) of that photo (fractions of width / height); "
                   "repeatable; adds to / replaces demo_page_utils.PIVOT_AT; only with --pivot subject")
@click.option("--demo-yaw-range", type=float, default=12.0, show_default=True)
@demo_options
@click.pass_context
def main(ctx, sharp_ckpt, output_dir, demo_html, photos, only, no_demo_photos, page_only, rerender, pivot, pivot_at, demo_yaw_range,
         **demo_kw):
    logging_utils.configure(logging.INFO)
    try:
        picks = parse_pivot_at(pivot_at)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--pivot-at") from None
    out = output_dir
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    have_html = Path(demo_html).exists()
    if have_html and not no_demo_photos:
        imgs = extract_demo_images(Path(demo_html).read_text(encoding="utf-8"))
        for slug, _, _ in DEMO_PHOTOS:
            if f"{slug}_o.jpg" in imgs and not (inputs / f"{slug}_o.jpg").exists():
                (inputs / f"{slug}_o.jpg").write_bytes(imgs[f"{slug}_o.jpg"])
            if f"{slug}_1.jpg" in imgs:
                (out / f"{slug}_ref.jpg").write_bytes(imgs[f"{slug}_1.jpg"])
    elif not no_demo_photos:
        print(f"note: {demo_html} not found, so no demo photos and no SHARP_DEMO column")
    if photos is not None:
        for p in Path(photos).iterdir():
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                shutil.copy2(p, inputs / p.name)
    all_photos = list_photos(inputs)
    plist = select_photos(all_photos, only)  # --only limits the work; the page keeps every finished photo
    if not plist:
        raise SystemExit("no photos (check --demo-html, --photos and --only)")

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if page_only:
        _write_page(out, all_photos, summary)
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
    sharp_net, sharp_predictor = (None, None) if rerender else _load_sharp_predictor(sharp_ckpt, device, use_fp16=True)
    print(f"{len(plist)} photos: " + ", ".join(p["slug"] for p in plist))

    for i, p in enumerate(plist, 1):
        slug = p["slug"]
        cached = (out / "cache" / slug / f"{slug}_final.ply").exists()
        if summary.get(slug, {}).get("done") and (out / f"{slug}_1.jpg").exists() and not (rerender and cached):
            print(f"[{i}/{len(plist)}] {slug}: done before, skipped")
            continue
        if rerender and not cached:
            print(f"[{i}/{len(plist)}] {slug}: no cached .ply, skipped (--rerender never generates)")
            continue
        t0 = time.time()
        try:
            rec = _process(p, out, device, sharp_net, sharp_predictor, layered_cfg, model_cfg, demo_kw, pivot_mode=pivot,
                           pivot_pick=pivot_pick_for(slug, picks))
            rec.update(done=True, seconds=round(time.time() - t0, 1))
        except Exception as e:  # noqa: BLE001 - one bad photo must not stop the others
            LOGGER.error("photo %s failed:\n%s", slug, traceback.format_exc())
            rec = dict(done=False, error=error_text(e), seconds=round(time.time() - t0, 1))
        summary[slug] = rec
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{i}/{len(plist)}] " + _line(slug, rec))
        gc.collect()
        torch.cuda.empty_cache()
    _write_page(out, all_photos, summary)


def _process(p: dict, out: Path, device, sharp_net, sharp_predictor, layered_cfg, model_cfg, demo_kw, pivot_mode: str = "subject",
             pivot_pick: tuple[float, float] | None = None) -> dict:
    slug = p["slug"]
    cache = out / "cache" / slug
    cache.mkdir(parents=True, exist_ok=True)
    rgb0, _, f_exif = io.load_rgb(p["path"])
    rgb0 = rgb0[..., :3]
    h, w = rgb0.shape[:2]
    f0 = float(f_exif)

    sharp_ply = cache / f"{slug}_sharp.ply"
    if sharp_ply.exists():
        g0_cpu, meta = load_ply(sharp_ply)
        g0 = g0_cpu.to(device)
    else:
        sharp_net.to(device)
        g0 = predict_image(sharp_predictor, rgb0, f0, device)
        save_ply(g0.to("cpu"), f0, (h, w), sharp_ply)
        _, meta = load_ply(sharp_ply)

    final_ply, info_js = cache / f"{slug}_final.ply", cache / f"{slug}_final.json"
    if final_ply.exists() and info_js.exists():
        g_fin_cpu, _ = load_ply(final_ply)
        info = json.loads(info_js.read_text(encoding="utf-8"))
    else:
        res = run_unified_pipeline(
            g0=g0, meta=meta, rgb0=rgb0, output_dir=cache / "final", sharp_net=sharp_net, sharp_predictor=sharp_predictor,
            stem=slug, enable_fg=False, enable_bg=True, render_orbit_compare=False, bg_mode="layered",
            layered_cfg=layered_cfg, model_cfg=model_cfg, reparse=demo_kw.get("reparse", False),
        )
        lrep = cache / "final" / "stage2_layered" / "layered_report.json"
        lr = json.loads(lrep.read_text(encoding="utf-8")) if lrep.exists() else {}
        info = dict(pivot=res.pivot.detach().cpu().numpy().tolist(), gravity=lr.get("gravity"))
        g_fin_cpu = res.g_final.to("cpu")
        save_ply(g_fin_cpu, f0, (h, w), final_ply)
        info_js.write_text(json.dumps(info), encoding="utf-8")
        del res
        gc.collect()
        torch.cuda.empty_cache()

    gs = {"sharp": g0, "ours": g_fin_cpu.to(device)}
    piv_old = np.asarray(info["pivot"], np.float64) if info.get("pivot") is not None else \
        _estimate_scene_pivot(g0, f0, w, h).detach().cpu().numpy()
    grav = np.asarray(info.get("gravity") or [0.0, 1.0, 0.0], np.float64)
    means, _, _, _, opac = (t.detach().float().cpu().numpy() for t in squeeze_gs(g0))
    mask, why = pick_subject_mask(load_parse_items(cache / "final" / "stage2_layered"), (h, w))
    piv_new, src, sel = subject_pivot(means, opac, f0, w, h, mask=mask)
    src = src if src != "centre" else f"centre ({why})"
    if pivot_pick is not None:
        got = pivot_at_pixel(means, opac, f0, w, h, *pivot_pick)
        if got is not None:
            piv_new, sel = got
            src = f"pick ({pivot_pick[0]:.2f},{pivot_pick[1]:.2f})"
        else:
            src += f"; pick ({pivot_pick[0]:.2f},{pivot_pick[1]:.2f}) found too few points"
    centroid = means[sel].mean(0) if sel.any() else piv_new

    def off(pv):  # how far the subject's centre moves from the frame centre at -12 / +12 deg (fraction of the width)
        return round(max(abs(project_offset(centroid, video_w2c(pv, grav, y), f0, w, h)[0]) for y in (-12.0, 12.0)), 3)

    piv = piv_new if pivot_mode == "subject" else piv_old
    pivot_rec = dict(mode=pivot_mode, source=src, xyz=np.round(piv, 3).tolist(),
                     pipeline_z=round(float(piv_old[2]), 3), subject_z=round(float(piv_new[2]), 3),
                     subject_offset_pm12=dict(subject=off(piv_new), pipeline=off(piv_old)),
                     subject_drift_pm12=dict(subject=round(orbit_drift(centroid, piv_new, grav, f0, w, h), 3),
                                             pipeline=round(orbit_drift(centroid, piv_old, grav, f0, w, h), 3)))
    k = np.array([[f0, 0, w / 2.0], [0, f0, h / 2.0], [0, 0, 1]], np.float64)
    rend = gsplat.GSplatRenderer(color_space=meta.color_space)
    frames, holes = {}, {}
    for m, g in gs.items():
        frames[m], hole = [], []
        for y in DEMO_YAWS:
            w2c = torch.as_tensor(video_w2c(piv, grav, float(y)), dtype=torch.float32, device=device)
            rgb, cov = render_target_view(g, w2c, k, w, h, "gsplat", meta.color_space, rend)
            frames[m].append(rgb)
            hole.append(1.0 - float(cov.mean()))
        holes[m] = dict(mean=round(float(np.mean(hole)), 4), at_pm12=round(float(max(hole[0], hole[-1])), 4))

    tw, th = tile_size(w, h)
    _jpg(out / f"{slug}_0.jpg", make_sprite([cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) for f in frames["sharp"]]))
    _jpg(out / f"{slug}_1.jpg", make_sprite([cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) for f in frames["ours"]]))
    _jpg(out / f"{slug}_o.jpg", _resize_w(rgb0, min(w, PAGE_W)), 90)
    _jpg(out / f"{slug}_t.jpg", _resize_w(rgb0, 236), 85)

    # video and still: panel width up to 660 px; the SHARP_DEMO frames (330 px tiles) are scaled to match
    pw = min(w, PAGE_W)
    panels = {"SHARP": [_resize_w(f, pw) for f in frames["sharp"]], "ours (min mode)": [_resize_w(f, pw) for f in frames["ours"]]}
    ref_path = out / f"{slug}_ref.jpg"
    if ref_path.exists():
        ref = iio.imread(ref_path)[..., :3]
        ph = panels["SHARP"][0].shape[0]
        panels = {"SHARP": panels["SHARP"],
                  "SHARP_DEMO": [cv2.resize(t, (pw, ph), interpolation=cv2.INTER_LINEAR) for t in split_sprite(ref)],
                  "ours (min mode)": panels["ours (min mode)"]}
    names = list(panels)
    writer = iio.get_writer(str(out / f"{slug}_compare.mp4"), fps=12, codec="libx264", pixelformat="yuv420p", macro_block_size=1, quality=8)
    try:
        for idx in pingpong(len(DEMO_YAWS)):
            writer.append_data(side_by_side([_label(panels[n][idx], f"{n} {DEMO_YAWS[idx]:+d} deg") for n in names]))
    finally:
        writer.close()
    ends = (0, len(DEMO_YAWS) - 1)
    still = {(n, float(DEMO_YAWS[j])): panels[n][j] for n in names for j in ends}
    _jpg(out / f"{slug}_pm12.jpg", compose_still(still, names, [float(DEMO_YAWS[j]) for j in ends]), 92)

    del gs, frames, panels
    return dict(name=p["name"], size=[w, h], ar=round(w / h, 4), holes=holes, ref=ref_path.exists(), pivot=pivot_rec)


def _line(slug: str, rec: dict) -> str:
    if not rec.get("done"):
        return f"{slug}: FAILED {rec.get('error')}"
    hs, ho = rec["holes"]["sharp"], rec["holes"]["ours"]
    line = (f"{slug}: holes over the 25 frames SHARP {100 * hs['mean']:.1f}% / ours {100 * ho['mean']:.1f}%, "
            f"at the worse of -12/+12 deg {100 * hs['at_pm12']:.1f}% / {100 * ho['at_pm12']:.1f}%, {rec['seconds'] / 60:.1f} min")
    pv = rec.get("pivot")
    if pv:
        o = pv["subject_offset_pm12"]
        line += (f"; pivot {pv['mode']} from {pv['source']}, depth {pv['subject_z']:.2f} (pipeline {pv['pipeline_z']:.2f}), "
                 f"subject off centre at +-12 deg {o['subject']:.2f} W (pipeline pivot {o['pipeline']:.2f} W)")
        d = pv.get("subject_drift_pm12")
        if d:
            line += f", drift from its 0 deg spot {d['subject']:.2f} W (pipeline pivot {d['pipeline']:.2f} W)"
    return line


def _write_page(out: Path, plist: list[dict], summary: dict) -> None:
    entries = []
    for p in plist:
        r = summary.get(p["slug"], {})
        if r.get("done") and (out / f"{p['slug']}_1.jpg").exists():
            entries.append(dict(slug=p["slug"], name=p["name"], ar=r["ar"], ref=(out / f"{p['slug']}_ref.jpg").exists(), page=p.get("page")))
    (out / "index.html").write_text(build_html(entries), encoding="utf-8")
    lines = [_line(p["slug"], summary[p["slug"]]) for p in plist if p["slug"] in summary]
    lines.append(f"page: {len(entries)} of {len(plist)} photos in index.html")
    (out / "demo_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
