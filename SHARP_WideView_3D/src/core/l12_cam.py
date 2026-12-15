"""L12 shared 2D omnidirectional camera rig (yaw + pitch + dolly) and multi-view renderer.

Coordinate convention matches Apple SHARP / OpenCV / e36_side_orbit:
  +x right, +y down, +z forward; camera starts at origin looking along +z.
  P = [Qx, Qy, Qz, scale, gx, gy, gz] (world pivot Q, gravity-down unit axis g).
  yaw_deg > 0   : exact same sign as e36_side_orbit.cam(P, yaw_deg).
  pitch_deg > 0 : camera moves UP (-y) and pitches down to look at top of Q.
  dolly_frac > 0: camera moves closer to Q along the rotated ray.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("L8_AUTOCAM", "1")
import numpy as np
import torch
from PIL import Image

SELF = Path(__file__).resolve().parent
sys.path[:0] = [str(SELF), str(SELF.parent)]
import l8_layers as L  # noqa: E402

ROOT = L.ROOT
L12_OUT = ROOT / "work" / "fast_ext" / "l12"
S1_DIR = ROOT / "work" / "fast_ext" / "l11" / "s1"


def rodrigues(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(deg) < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / n
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def cam_2d(P: np.ndarray | list[float], yaw_deg: float, pitch_deg: float = 0.0, dolly_frac: float = 0.0) -> torch.Tensor:
    """World->cam 4x4 float32 CUDA matrix orbiting pivot Q with yaw, pitch, and optional dolly."""
    P_arr = np.asarray(P, dtype=np.float64)
    Q = P_arr[:3].copy()
    scale = float(P_arr[3]) if len(P_arr) > 3 else 1.0
    g = np.asarray(P_arr[4:7], dtype=np.float64) if len(P_arr) >= 7 else np.array([0.0, 1.0, 0.0])
    gn = np.linalg.norm(g)
    g = g / gn if gn > 1e-9 else np.array([0.0, 1.0, 0.0])
    if g[1] < 0:
        g = -g

    yaw = float(yaw_deg) * scale
    pitch = float(pitch_deg) * scale

    R_yaw = rodrigues(g, yaw)
    # Horizontal right axis orthogonal to gravity g and optical axis +z
    r_axis = np.cross(g, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rn = np.linalg.norm(r_axis)
    r_axis = r_axis / rn if rn > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if r_axis[0] < 0:
        r_axis = -r_axis
    r_after = R_yaw @ r_axis
    # pitch > 0 => camera moves UP (-y), looking downward at top of Q
    R_pitch = rodrigues(r_after, -pitch)
    R = R_pitch @ R_yaw

    c = Q + (1.0 - float(dolly_frac)) * (R @ (-Q))
    E = np.eye(4, dtype=np.float64)
    E[:3, :3] = R.T
    E[:3, 3] = -R.T @ c
    return torch.tensor(E, dtype=torch.float32, device="cuda")


def eval_key_views() -> list[tuple[str, float, float, float]]:
    """Canonical key views covering +-12, +-16, +-20 yaw, +-10 pitch, and diagonal corners."""
    return [
        ("c_00", 0.0, 0.0, 0.0),
        ("y_m12", -12.0, 0.0, 0.0),
        ("y_p12", 12.0, 0.0, 0.0),
        ("y_m16", -16.0, 0.0, 0.0),
        ("y_p16", 16.0, 0.0, 0.0),
        ("y_m20", -20.0, 0.0, 0.0),
        ("y_p20", 20.0, 0.0, 0.0),
        ("p_p10", 0.0, 10.0, 0.0),
        ("p_m10", 0.0, -10.0, 0.0),
        ("d_ul", -12.0, 7.0, 0.0),
        ("d_ur", 14.0, 8.0, 0.0),
        ("d_dl", -12.0, -7.0, 0.0),
        ("d_dr", 12.0, -7.0, 0.0),
    ]


def interactive_views() -> dict[str, list[tuple[str, float, float, float]]]:
    """Full trajectory set for Exp 4 interactive 2D omnidirectional viewer."""
    horiz16 = [(f"h16_{i:02d}", float(a), 0.0, 0.0) for i, a in enumerate(np.linspace(-16.0, 16.0, 17))]
    horiz20 = [(f"h20_{i:02d}", float(a), 0.0, 0.0) for i, a in enumerate(np.linspace(-20.0, 20.0, 17))]
    vert10 = [(f"v10_{i:02d}", 0.0, float(p), 0.0) for i, p in enumerate(np.linspace(-10.0, 10.0, 11))]
    ring16 = []
    for i in range(16):
        phi = 2.0 * math.pi * i / 16.0
        ring16.append((f"r16_{i:02d}", 16.0 * math.cos(phi), 10.0 * math.sin(phi), 0.0))
    grid5x5 = []
    yaws = [-16.0, -8.0, 0.0, 8.0, 16.0]
    pitches = [10.0, 5.0, 0.0, -5.0, -10.0]  # row 0 = top (+10 pitch), row 4 = bottom (-10 pitch)
    for r, p in enumerate(pitches):
        for c, y in enumerate(yaws):
            grid5x5.append((f"g_{r}_{c}", y, p, 0.0))
    return {"horiz16": horiz16, "horiz20": horiz20, "vert10": vert10, "ring16": ring16, "grid5x5": grid5x5}


def render_views(
    g,
    info: dict,
    P: np.ndarray | list[float],
    f: float,
    views: list[tuple[str, float, float, float]],
    out_dir: Path,
    crop: float = L.CROP,
    long_side: int = 1024,
    quality: int = 95,
) -> list[Path]:
    """Render named (name, yaw, pitch, dolly) views using exact L.render_crop framing."""
    w, h = info["w"], info["h"]
    cy0, cx0 = round(h * (1.0 - crop) / 2.0), round(w * (1.0 - crop) / 2.0)
    wc, hc = w - 2 * cx0, h - 2 * cy0
    sc = long_side / max(wc, hc)
    W2, H2 = round(wc * sc), round(hc * sc)
    lbc = info["letterbox"].astype(bool)[cy0:cy0 + hc, cx0:cx0 + wc]
    lb2 = np.asarray(Image.fromarray(lbc.astype(np.uint8) * 255).resize((W2, H2), Image.NEAREST)) > 127
    out_dir.mkdir(parents=True, exist_ok=True)
    K2 = L.core.intrinsics(f * sc, W2 / 2.0, H2 / 2.0)
    saved = []
    for name, yaw, pitch, dolly in views:
        E = cam_2d(P, yaw, pitch, dolly)
        col, al, dep = L.lf.render_full(g, K2, E, W2, H2)
        if L.X.BACKDROP:
            col = L.X.backdrop(col, al, dep)
        rgb = L.X.P1.rf.to_u8(col)
        if lb2.any():
            rgb[lb2] = 0
        p_out = out_dir / f"{name}.jpg"
        Image.fromarray(rgb).save(p_out, quality=quality)
        saved.append(p_out)
    return saved


def load_plan_P(slug: str) -> tuple[np.ndarray, dict] | tuple[None, None]:
    sp = S1_DIR / slug / "stats.json"
    if not sp.exists():
        return None, None
    st = json.loads(sp.read_text())
    pw = st["plan_world"]
    return np.asarray(pw["P"], dtype=np.float64), pw


def self_test() -> None:
    P = [0.1, -0.05, 3.0, 1.0, 0.0, 1.0, 0.0]
    E0 = cam_2d(P, 0.0, 0.0, 0.0).cpu().numpy()
    err0 = float(np.max(np.abs(E0 - np.eye(4))))
    assert err0 < 1e-5, f"Identity failed: {err0}"
    E_old = L.X.P1.so.cam(np.asarray(P, float), 12.0).cpu().numpy()
    E_new = cam_2d(P, 12.0, 0.0, 0.0).cpu().numpy()
    err_y = float(np.max(np.abs(E_old - E_new)))
    assert err_y < 1e-5, f"Yaw parity failed: {err_y}"
    E_up = cam_2d(P, 0.0, 10.0, 0.0).cpu().numpy()
    cam_pos_up = -E_up[:3, :3].T @ E_up[:3, 3]
    assert cam_pos_up[1] < -0.1, f"Pitch +10 should move camera UP (-y), got {cam_pos_up}"
    print(f"l12_cam self_test OK: err0={err0:.2e}, err_yaw={err_y:.2e}, cam_up_y={cam_pos_up[1]:.3f}", flush=True)


if __name__ == "__main__":
    self_test()
