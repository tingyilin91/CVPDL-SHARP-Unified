"""Numpy-only helpers for eval_wild_min.py (WildRGB-D small-angle eval, SHARP vs final minimal mode).

Kept apart from the GPU script so the scene list, resume, scoring loop, table and still are tested on CPU.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

METRICS = (("lpips", "LPIPS", 3), ("dists", "DISTS", 3), ("psnr", "PSNR", 2), ("ssim", "SSIM", 3), ("coverage", "cov", 2))
LOWER_BETTER = {"lpips", "dists"}


def parse_scenes(spec: str) -> list[str]:
    """'16-25' -> scene_016..scene_025; names and numbers can be mixed, duplicates dropped."""
    out: list[str] = []
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if part.startswith("scene_") or part.startswith("first:") or "/" in part:
            names = [part]
        elif "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"empty scene range {part}")
            names = [f"scene_{i:03d}" for i in range(a, b + 1)]
        else:
            names = [f"scene_{int(part):03d}"]
        out += [n for n in names if n not in out]
    return out


def short_name(scene: str) -> str:
    return scene.rsplit("/", 1)[-1]


def resolve_scenes(z, requested: list[str], category: str = "cup") -> dict:
    """Map requested names to the zip's full scene names the way eval_wildrgbd_unified.py does:
    the cup val list, hand scenes removed, matched by equality or endswith ('scene_016' ->
    'scenes/scene_016'). 'first:N' takes the head of that list (what --scenes N picks).
    A requested scene that is not there is reported as missing, not raised."""
    nvs = json.loads(z.read(f"{category}/nvs_list.json"))
    types = json.loads(z.read(f"{category}/types.json"))
    hand = set(types.get("hand", []))
    val = list(nvs["val"])
    all_val = [s for s in val if s not in hand]
    resolved: list[str] = []
    missing: dict[str, str] = {}
    for w in requested:
        if w.startswith("first:"):
            hits = all_val[: int(w.split(":", 1)[1])]
        else:
            hits = [s for s in all_val if s == w or s.endswith(w)]
            if not hits:
                in_hand = any(s == w or s.endswith(w) for s in hand)
                missing[w] = "hand scene (excluded like the unified eval)" if in_hand else f"not in the {category} val list"
        resolved += [s for s in hits if s not in resolved]
    return dict(requested=list(requested), resolved=resolved, missing=missing,
                val_index={s: all_val.index(s) for s in resolved}, first_n=all_val[:10], n_val=len(all_val))


def scene_list_report(res: dict) -> str:
    lines = [f"scenes resolved ({len(res['resolved'])} of {res['n_val']} val scenes): "
             + ", ".join(f"{s} (val #{res['val_index'][s]})" for s in res["resolved"])]
    same = sorted(res["resolved"]) == sorted(res["first_n"])
    lines.append(f"same as --scenes 10 (first 10 val scenes): {'yes' if same else 'no'}"
                 + ("" if same else "; first 10 val: " + ", ".join(short_name(s) for s in res["first_n"])))
    if res["missing"]:
        lines.append("missing: " + "; ".join(f"{k}: {v}" for k, v in res["missing"].items()))
    return "\n".join(lines)


def composite_outside(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """pred inside mask, GT elsewhere: perceptual metrics then see no error outside the mask."""
    return np.where(np.asarray(mask, bool)[..., None], pred, gt).astype(np.uint8)


def masked_psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float | None:
    m = np.asarray(mask, bool)
    if not m.any():
        return None
    mse = float(((pred.astype(np.float64) - gt.astype(np.float64))[m] ** 2).mean())
    return 10.0 * float(np.log10(255.0 ** 2 / max(mse, 1e-10)))


def inpaint_holes(rgb: np.ndarray, covered: np.ndarray, method: str = "telea", radius: int = 3) -> np.ndarray:
    """Naive fill baseline: OpenCV inpainting (Telea or Navier-Stokes) of the pixels a render leaves uncovered."""
    import cv2

    holes = (~np.asarray(covered, bool)).astype(np.uint8) * 255
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if not holes.any():
        return rgb.copy()
    return cv2.inpaint(rgb, holes, radius, cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA)


def with_inpaint(render: Callable, fill: Callable | None = None, base: str = "sharp", name: str = "inpaint") -> Callable:
    """Wrap render(method, target) so that method `name` is `base`'s render with its holes filled by
    fill(rgb, holes); the base is rendered once per target and the coverage stays the base's own."""
    fill = fill or (lambda rgb, holes: inpaint_holes(rgb, ~holes))
    cache: dict = {}

    def r(m, t):
        if m not in (base, name):
            return render(m, t)
        key = id(t)
        if key not in cache:
            cache.clear()
            cache[key] = render(base, t)
        rgb, cov = cache[key]
        if m == base:
            return rgb, cov
        cov = np.asarray(cov, bool)
        return fill(np.array(rgb, copy=True), ~cov), cov

    return r


def evaluate_targets(targets: list[dict], methods: list[str], render: Callable, scorers: dict[str, Callable],
                     common: tuple[str, ...] | None = None, common_scorer: Callable | None = None,
                     regions: dict[str, Callable] | None = None) -> list[dict]:
    """render(method, target) -> (rgb_u8, covered); scorers[scope](pred, covered, gt) -> metric dict.

    common: methods whose covered pixels are intersected; every method is then also scored on that
    mask with common_scorer(pred, mask, gt) under the "common" scope (holes of either side excluded).
    regions: name -> fn(covered by method) -> mask, scored the same way (e.g. revealed = final & ~SHARP);
    an empty mask is left out (rec[name] = {}), its share of the frame is rec[name + "_frac"]."""
    regions = dict(regions or {})
    if common:
        regions = {"common": lambda cov: np.logical_and.reduce([cov[m] for m in common]), **regions}
    recs = []
    for t in targets:
        rec = dict(target_angle=t["target_angle"], angle=round(float(t["angle"]), 2), fid=int(t["fid"]))
        for scope in scorers:
            rec[scope] = {}
        out = {m: render(m, t) for m in methods}
        for m in methods:
            pred, covered = out[m]
            for scope, fn in scorers.items():
                gt_args = (t["rgb"], t["mask"]) if scope == "object" else (t["rgb"],)
                rec[scope][m] = fn(pred, covered, *gt_args)
        if regions and common_scorer is not None:
            cov = {m: np.asarray(out[m][1], bool) for m in methods}
            for name, fn in regions.items():
                mask = np.asarray(fn(cov), bool)
                rec[name] = {m: common_scorer(out[m][0], mask, t["rgb"]) for m in methods} if mask.any() else {}
                rec[name + "_frac"] = round(float(mask.mean()), 4)
        recs.append(rec)
    return recs


def scene_done(methods: list[str], scopes: tuple[str, ...] = ("full_frame",)) -> Callable[[dict], bool]:
    """A scene result counts as done only if every target has every scope for every method
    (results from an older run without the new scope or method are redone, from the cached .ply)."""
    def done(r: dict) -> bool:
        return all(all(m in t.get(sc, {}) for sc in scopes for m in methods) for t in r.get("targets", []))
    return done


def dedup_counts(report: dict) -> dict:
    """Generated points the 3% dedup dropped, per group, from layered_report.json."""
    out, total, gen = {}, 0, 0
    for key in ("layer_B", "seam", "layer_A"):
        r = report.get(key)
        if not isinstance(r, dict) or "n_lifted" not in r:
            continue
        d = int(r.get("n_dedup_dropped", 0))
        out[key] = d
        total += d
        gen += int(r["n_lifted"]) + d
    return dict(total=total, generated=gen, frac=total / gen if gen else 0.0, **out)


def dedup_report(results: dict) -> str:
    rows = [(short_name(s), r["dedup"]) for s, r in results.items() if r.get("dedup")]
    if not rows:
        return ""
    tot = np.array([d["total"] for _, d in rows], float)
    frac = np.array([d.get("frac", 0.0) for _, d in rows], float)
    return (f"final+dedup: generated points dropped by the 3% dedup, mean {tot.mean():.0f} ({100 * frac.mean():.0f}% of generated); "
            + ", ".join(f"{s} {d['total']}" for s, d in rows))


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)  # a crash mid-write never leaves a broken results.json


def error_text(e: BaseException, frames: int = 3) -> str:
    """'KeyError: None (at core.py:123 in f <- x.py:9 in g)': innermost frames first, so a bare
    message still says where it came from."""
    tb = traceback.extract_tb(e.__traceback__)[-frames:][::-1]
    where = " <- ".join(f"{Path(f.filename).name}:{f.lineno} in {f.name}" for f in tb)
    return f"{type(e).__name__}: {e}" + (f" (at {where})" if where else "")


def errors_path(results_path: Path) -> Path:
    """results.json -> errors.json, results_fullres.json -> errors_fullres.json (one per kind of run)."""
    results_path = Path(results_path)
    name = results_path.name
    return results_path.with_name(name.replace("results", "errors", 1) if "results" in name else "errors.json")


def run_scenes(scenes: list[str], results_path: Path, process: Callable[[str], dict], log=print,
               done: Callable[[dict], bool] | None = None) -> dict:
    """Run process(scene) for every scene not in results.json yet, saving after each one.

    A scene that raises is recorded in errors.json (next to results.json) and retried on the next run;
    a hard crash (SystemExit, KeyboardInterrupt, a killed process) loses only the scene in progress.
    """
    results_path = Path(results_path)
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    err_path = errors_path(results_path)
    errors = json.loads(err_path.read_text(encoding="utf-8")) if err_path.exists() else {}
    errors = {k: v for k, v in errors.items() if k in scenes}  # e.g. old bare-name failures from before the name fix
    _write(err_path, errors)
    for scene in scenes:
        if scene in results and (done is None or done(results[scene])):
            log(f"skip {scene} (done)")
            continue
        try:
            results[scene] = process(scene)
        except Exception as e:  # noqa: BLE001 - one bad scene must not stop the other nine
            errors[scene] = error_text(e)
            _write(err_path, errors)
            log(f"FAILED {scene}: {errors[scene]}\n{traceback.format_exc()}")
            continue
        errors.pop(scene, None)
        _write(results_path, results)
        _write(err_path, errors)
    return results


def _fmt(v, nd):
    return "-" if v is None else f"{v:.{nd}f}"


def summary_table(results: dict, methods: list[str], angles: list[float], labels: dict | None = None, scope: str = "full_frame",
                  diffs: list[tuple[str, str]] | None = None, rows: bool = True) -> str:
    """Per scene x target angle x method (with the actual angle, if rows), then mean ± std per angle and
    the paired difference for each (ours, base) in diffs (default: last method against the first)."""
    labels = labels or {}
    lab = {m: labels.get(m, m) for m in methods}
    diffs = diffs if diffs is not None else ([(methods[-1], methods[0])] if len(methods) >= 2 else [])
    w = max([len(v) for v in lab.values()] + [len(lab[o] + "-" + lab[b]) - 5 for o, b in diffs])
    head = "  ".join(f"{name:>6}" for _, name, _ in METRICS)
    title = {"full_frame": "full frame", "common": "common coverage (only pixels both SHARP and final cover; cov = that share of the frame)",
             "revealed": "newly revealed (pixels final covers and SHARP does not; cov = that share of the frame, empty targets left out)"}
    lines = [f"WildRGB-D cup, {title.get(scope, scope.replace('_', ' '))} (LPIPS, DISTS lower is better and primary; PSNR higher is better)"]
    if rows:
        lines.append(f"{'scene':<10} {'tgt':>3} {'actual':>6}  {'method':<{w}}  {head}")
    missing = []
    per = {a: {m: [] for m in methods} for a in angles}
    for scene, s in results.items():
        by = {r["target_angle"]: r for r in s.get("targets", [])}
        for a in angles:
            r = next((by[k] for k in by if float(k) == float(a)), None)
            if r is None:
                missing.append(f"{short_name(scene)} {a:g}")
                continue
            for m in methods:
                sc = r.get(scope, {}).get(m)
                if sc is None:
                    continue
                per[a][m].append(sc)
                if rows:
                    vals = "  ".join(f"{_fmt(sc.get(k), nd):>6}" for k, _, nd in METRICS)
                    lines.append(f"{short_name(scene):<10} {a:>3g} {r['angle']:>6.1f}  {lab[m]:<{w}}  {vals}")
    lines.append("")
    lines.append(f"{'':<10} {'tgt':>3}  {'method':<{w}}  {'n':>4}  " + "  ".join(f"{name + ' mean±std':>15}" for _, name, _ in METRICS))
    for a in angles:
        for m in methods:
            v = per[a][m]
            if not v:
                continue
            cells = []
            for k, _, nd in METRICS:
                x = np.array([np.nan if d.get(k) is None else d[k] for d in v], float)
                if not np.isfinite(x).any():
                    cells.append("-".rjust(15))
                    continue
                sd = float(np.nanstd(x, ddof=1)) if np.isfinite(x).sum() > 1 else 0.0
                cells.append(f"{np.nanmean(x):.{nd}f}±{sd:.{nd}f}".rjust(15))
            lines.append(f"{'mean':<10} {a:>3g}  {lab[m]:<{w}}  n={len(v):<2}  " + "  ".join(cells))
        for ours, base in diffs:
            pairs = []
            for s in results.values():
                for r in s.get("targets", []):
                    sc = r.get(scope, {})
                    if float(r["target_angle"]) == float(a) and base in sc and ours in sc:
                        pairs.append((sc[base], sc[ours]))
            if not pairs:
                continue
            cells, better = [], 0
            for k, _, nd in METRICS:
                d = np.array([np.nan if o.get(k) is None or b.get(k) is None else o[k] - b[k] for b, o in pairs], float)
                if not np.isfinite(d).any():
                    cells.append("-".rjust(15))
                    continue
                sd = float(np.nanstd(d, ddof=1)) if np.isfinite(d).sum() > 1 else 0.0
                cells.append(f"{np.nanmean(d):+.{nd}f}±{sd:.{nd}f}".rjust(15))
                if k == "lpips":
                    better = int((d < 0).sum())
            lines.append(f"{'diff':<10} {a:>3g}  {(lab[ours] + '-' + lab[base]):<{w}} n={len(pairs)}  " + "  ".join(cells)
                         + f"  LPIPS better {better}/{len(pairs)}")
    if missing and rows:
        lines.append("missing (no GT frame near the target angle): " + ", ".join(missing))
    secs = [s.get("seconds") for s in results.values() if s.get("seconds")]
    if secs and rows:
        lines.append(f"scenes={len(results)}, seconds per scene: mean {np.mean(secs):.0f}, max {np.max(secs):.0f}")
    return "\n".join(lines)


def compose_still(images: dict, rows: list[str], yaws: list[float], labels: bool = True) -> np.ndarray:
    """Grid: one row per method, one column per yaw. images[(row, yaw)] -> HxWx3 uint8."""
    grid = []
    for r in rows:
        tiles = []
        for y in yaws:
            im = np.ascontiguousarray(images[(r, y)]).copy()
            if labels:
                try:
                    import cv2

                    cv2.putText(im, f"{r} {y:+.0f} deg", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(im, f"{r} {y:+.0f} deg", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
                except ImportError:
                    pass
            tiles.append(im)
        grid.append(np.concatenate(tiles, axis=1))
    return np.concatenate(grid, axis=0)
