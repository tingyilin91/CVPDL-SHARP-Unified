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
