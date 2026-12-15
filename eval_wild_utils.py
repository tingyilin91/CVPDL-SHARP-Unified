"""Numpy-only helpers for eval_wild_min.py (WildRGB-D small-angle eval, SHARP vs final minimal mode).

Kept apart from the GPU script so the scene list, resume, scoring loop, table and still are tested on CPU.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

METRICS = (("lpips", "LPIPS", 3), ("dists", "DISTS", 3), ("psnr", "PSNR", 2), ("coverage", "cov", 2))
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


def evaluate_targets(targets: list[dict], methods: list[str], render: Callable, scorers: dict[str, Callable]) -> list[dict]:
    """render(method, target) -> (rgb_u8, covered); scorers[scope](pred, covered, gt) -> metric dict."""
    recs = []
    for t in targets:
        rec = dict(target_angle=t["target_angle"], angle=round(float(t["angle"]), 2), fid=int(t["fid"]))
        for scope in scorers:
            rec[scope] = {}
        for m in methods:
            pred, covered = render(m, t)
            for scope, fn in scorers.items():
                gt_args = (t["rgb"], t["mask"]) if scope == "object" else (t["rgb"],)
                rec[scope][m] = fn(pred, covered, *gt_args)
        recs.append(rec)
    return recs


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)  # a crash mid-write never leaves a broken results.json


def run_scenes(scenes: list[str], results_path: Path, process: Callable[[str], dict], log=print) -> dict:
    """Run process(scene) for every scene not in results.json yet, saving after each one.

    A scene that raises is recorded in errors.json (next to results.json) and retried on the next run;
    a hard crash (SystemExit, KeyboardInterrupt, a killed process) loses only the scene in progress.
    """
    results_path = Path(results_path)
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    err_path = results_path.parent / "errors.json"
    errors = json.loads(err_path.read_text(encoding="utf-8")) if err_path.exists() else {}
    errors = {k: v for k, v in errors.items() if k in scenes}  # e.g. old bare-name failures from before the name fix
    _write(err_path, errors)
    for scene in scenes:
        if scene in results:
            log(f"skip {scene} (done)")
            continue
        try:
            results[scene] = process(scene)
        except Exception as e:  # noqa: BLE001 - one bad scene must not stop the other nine
            errors[scene] = f"{type(e).__name__}: {e}"
            _write(err_path, errors)
            log(f"FAILED {scene}: {errors[scene]}\n{traceback.format_exc(limit=3)}")
            continue
        errors.pop(scene, None)
        _write(results_path, results)
        _write(err_path, errors)
    return results


def _fmt(v, nd):
    return "-" if v is None else f"{v:.{nd}f}"


def summary_table(results: dict, methods: list[str], angles: list[float], labels: dict | None = None, scope: str = "full_frame") -> str:
    """Per scene x target angle x method (with the actual angle), then mean ± std per angle and the
    paired difference of the last method against the first."""
    labels = labels or {}
    lab = {m: labels.get(m, m) for m in methods}
    w = max(len(v) for v in lab.values())
    head = "  ".join(f"{name:>6}" for _, name, _ in METRICS)
    lines = [f"WildRGB-D cup, {scope.replace('_', ' ')} (LPIPS, DISTS lower is better and primary; PSNR higher is better)",
             f"{'scene':<10} {'tgt':>3} {'actual':>6}  {'method':<{w}}  {head}"]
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
                x = np.array([d.get(k, np.nan) for d in v], float)
                sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
                cells.append(f"{np.mean(x):.{nd}f}±{sd:.{nd}f}".rjust(15))
            lines.append(f"{'mean':<10} {a:>3g}  {lab[m]:<{w}}  n={len(v):<2}  " + "  ".join(cells))
        if len(methods) >= 2 and per[a][methods[0]] and per[a][methods[-1]]:
            base, ours = methods[0], methods[-1]
            pairs = []
            for s in results.values():
                for r in s.get("targets", []):
                    sc = r.get(scope, {})
                    if float(r["target_angle"]) == float(a) and base in sc and ours in sc:
                        pairs.append((sc[base], sc[ours]))
            cells, better = [], 0
            for k, _, nd in METRICS:
                d = np.array([o.get(k, np.nan) - b.get(k, np.nan) for b, o in pairs], float)
                sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
                cells.append(f"{np.mean(d):+.{nd}f}±{sd:.{nd}f}".rjust(15))
                if k == "lpips":
                    better = int((d < 0).sum())
            lines.append(f"{'diff':<10} {a:>3g}  {lab[ours] + '-' + lab[base]} n={len(pairs)}  " + "  ".join(cells)
                         + f"  LPIPS better {better}/{len(pairs)}")
    if missing:
        lines.append("missing (no GT frame near the target angle): " + ", ".join(missing))
    secs = [s.get("seconds") for s in results.values() if s.get("seconds")]
    if secs:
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
