"""Short summary of a demo-8gb-min run, printed and saved as summary.txt (to paste back instead of logs)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _last_line(p: Path) -> str:
    try:
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return "(no pytest log)"
    return lines[-1] if lines else "(empty pytest log)"


def _tail(p: Path, n: int) -> list[str]:
    try:
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return ["(no run log)"]


def build_summary(out: Path, pytest_rc: int, run_rc: int | None, pytest_log: Path, run_log: Path) -> str:
    st = out / "stage2_layered"
    cov = _load(st / "coverage_gsplat.json")
    rep = _load(st / "layered_report.json")
    vram = _load(st / "vram_report.json")
    lines = [f"exit: pytest={pytest_rc} run={'skipped' if run_rc is None else run_rc}", f"pytest: {_last_line(pytest_log)}"]
    if run_rc is None:
        return "\n".join(lines)
    for name in ("SHARP", "ours"):
        if name in cov:
            lines.append(f"low_alpha_px {name}: " + ", ".join(f"{k}={v.get('low_alpha_px')}" for k, v in cov[name].items()))
    zv = cov.get("zero_view_diff")
    if zv:
        keys = ("mean_abs", "max_abs", "changed_px", "changed_px_border", "changed_px_seam", "changed_px_other")
        lines.append("zero_view_diff: " + ", ".join(f"{k}={zv[k]:.2f}" if isinstance(zv.get(k), float) else f"{k}={zv.get(k)}" for k in keys))
    seam = rep.get("seam")
    if seam:
        keys = ("width_px", "band_px", "band_frac", "kept_px", "n_lifted", "zero_view_est")
        lines.append("seam: " + ", ".join(f"{k}={seam.get(k)}" for k in keys))
    if seam and seam.get("color_check"):
        cc = seam["color_check"]
        lines.append(f"seam colour: from={seam.get('coloured_from')}, mean_rgb={cc.get('seam_mean_rgb')}, "
                     f"d_to_bg={cc.get('d_to_bg')}, d_to_fg={cc.get('d_to_fg')} (small d_to_bg, large d_to_fg = no ghost)")
        lines.append(f"seam colour ref: ref_px={seam.get('ref_px')}, colour_ref_px={seam.get('colour_ref_px')}, "
                     f"n_unreached={seam.get('n_unreached')} (unreached band pixels are dropped)")
    stk = rep.get("streaks")
    if stk:
        lines.append(f"streaks: edge_candidates={stk.get('n_edge_candidates')}, edge_removed={stk.get('n_edge_removed')}, "
                     f"blocked_0deg={stk.get('n_edge_blocked_0deg')}, offframe_removed={stk.get('n_offframe_removed')}")
    for name, v in (cov.get("variants") or {}).items():
        la_ = v.get("low_alpha", {})
        zv_ = v.get("zero_view") or {}
        e, b = v.get("edge", {}), v.get("border", {})

        def _f(d, k):
            return "/".join(str(d.get(y, {}).get(k)) for y in ("-12", "+12"))

        lines.append(f"variant {name}: low_alpha -12/+12={la_.get('-12')}/{la_.get('+12')}, "
                     f"0deg changed/max={zv_.get('changed_px')}/{zv_.get('max_abs')}, "
                     f"edge hf={_f(e, 'hf')} holes={_f(e, 'low_alpha')}, border hf={_f(b, 'hf')} holes={_f(b, 'low_alpha')}")
    st = rep.get("seam_target")
    if st:
        lines.append(f"seam target: kept {st.get('n_kept')}/{st.get('n_seam')} seam points (only where the scene without them has holes), "
                     f"hole_px={st.get('hole_px')}")
    hl = cov.get("hole_location") or {}
    if hl:
        def _h(k):
            r = hl.get(k) or {}
            sd = r.get("closed_by_seam_side") or {}
            return (f"{k}: seam closes {r.get('closed_by_seam')} (" + " ".join(f"{s}={n}" for s, n in sd.items() if n) +
                    f"), streak removal opens {r.get('opened_by_streak_removal')}, final misses {r.get('final_vs_A_B')}")
        lines.append("holes vs A_B: " + "; ".join(_h(k) for k in ("-12", "+12")))
    la = rep.get("layer_A")
    if la:
        lines.append(f"layer_A: n_lifted={la.get('n_lifted')}, border_soft_px={la.get('border_soft_px')}, "
                     f"zero_view_est={la.get('zero_view_est')}, margins={rep.get('margins')}")
    lines.append(f"warnings: {rep.get('warnings') or 'none'}")
    if vram:
        lines.append(f"vram: failed_step={vram.get('failed_step')}, flux={vram.get('flux')}, peak_gb={vram.get('peak_gb')}")
    if run_rc != 0:
        lines.append("--- last 20 lines of run.log ---")
        lines += _tail(run_log, 20)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pytest-rc", type=int, required=True)
    ap.add_argument("--run-rc", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    text = build_summary(out, args.pytest_rc, args.run_rc, out / "pytest.txt", out / "run.log")
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
