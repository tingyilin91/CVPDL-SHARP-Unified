"""Numpy-only helpers for make_demo_page.py: a SHARP_DEMO.html-style page (one photo at a time,
25 frames from -12 to +12 deg in a 5 x 5 sprite per method, slider and play button).

Columns: SHARP (Apple's output), SHARP_DEMO (the reference page's own result, when its sprite is
bundled in demo_photos/sharp_demo) and ours (the minimal mode, --preset demo-8gb-min).
"""

from __future__ import annotations

import base64
import html as _html
import json
import re
from pathlib import Path

import numpy as np

from demo_steps.camera_path import video_w2c

DEMO_YAWS = list(range(-12, 13))  # 25 frames, 1 deg apart, as in SHARP_DEMO.html
TILE_W = 330  # SHARP_DEMO sprites are 5 x 330 px wide

# Order, names and sources as in SHARP_DEMO.html (the first six are the demo author's own photos)
DEMO_PHOTOS = [
    ("7C208750", "千本鳥居", None),
    ("7C203873", "繡球花", None),
    ("7C204163", "樓門", None),
    ("7C201400", "蝦", None),
    ("7C204265", "扭蛋機", None),
    ("7C200563", "轉輪", None),
    ("w2_kidwall", "牆上的小孩", "https://commons.wikimedia.org/wiki/File:Kid_At_The_Skate_Park_(Unsplash).jpg"),
    ("w2_horses", "草原上的馬", "https://commons.wikimedia.org/wiki/File:Horse_Whispers_(Unsplash).jpg"),
    ("web_statue", "雕像", "https://commons.wikimedia.org/wiki/File:Pope_Statue_in_Izamal_(Unsplash).jpg"),
]
IMAGE_EXT = (".jpg", ".jpeg", ".png")


def tile_size(width: int, height: int, tile_w: int = TILE_W) -> tuple[int, int]:
    return tile_w, int(round(tile_w * height / width))


def make_sprite(frames: list[np.ndarray], cols: int = 5) -> np.ndarray:
    """Row-major grid: frame i at column i % cols, row i // cols (the page's pos(i))."""
    rows = [np.concatenate(frames[r * cols:(r + 1) * cols], axis=1) for r in range((len(frames) + cols - 1) // cols)]
    return np.concatenate(rows, axis=0)


def split_sprite(sprite: np.ndarray, n: int = 25, cols: int = 5) -> list[np.ndarray]:
    rows = (n + cols - 1) // cols
    th, tw = sprite.shape[0] // rows, sprite.shape[1] // cols
    return [sprite[(i // cols) * th:(i // cols + 1) * th, (i % cols) * tw:(i % cols + 1) * tw] for i in range(n)]


def pingpong(n: int) -> list[int]:
    return list(range(n)) + list(range(n - 2, 0, -1))


def side_by_side(panels: list[np.ndarray], gap: int = 8, fill: int = 255) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    out = []
    for i, p in enumerate(panels):
        if p.shape[0] < h:
            p = np.concatenate([p, np.full((h - p.shape[0],) + p.shape[1:], fill, p.dtype)], axis=0)
        out.append(p)
        if i < len(panels) - 1 and gap:
            out.append(np.full((h, gap, p.shape[2]), fill, p.dtype))
    return np.concatenate(out, axis=1)


# ---------- orbit pivot on the main subject ----------

def _project(pts: np.ndarray, f: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    z = np.maximum(pts[:, 2], 1e-4)
    return pts[:, 0] * f / z + (w - 1) / 2.0, pts[:, 1] * f / z + (h - 1) / 2.0


def project_offset(p: np.ndarray, w2c: np.ndarray, f: float, w: int, h: int) -> tuple[float, float]:
    """Screen position of a 3D point under w2c, as an offset from the frame centre in frame widths / heights."""
    q = np.asarray(w2c, np.float64)[:3, :3] @ np.asarray(p, np.float64) + np.asarray(w2c, np.float64)[:3, 3]
    u = q[0] * f / max(q[2], 1e-6) + (w - 1) / 2.0
    v = q[1] * f / max(q[2], 1e-6) + (h - 1) / 2.0
    return (u - (w - 1) / 2.0) / w, (v - (h - 1) / 2.0) / h


def _resize_mask(m: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    m = np.asarray(m, bool)
    if m.shape == tuple(shape):
        return m
    rows = (np.arange(shape[0]) * m.shape[0] / shape[0]).astype(int)
    cols = (np.arange(shape[1]) * m.shape[1] / shape[1]).astype(int)
    return m[rows][:, cols]


def pick_subject_mask(items: list[tuple[str, np.ndarray]], shape: tuple[int, int], central: float = 0.6,
                      min_frac: float = 0.005) -> tuple[np.ndarray | None, str]:
    """Subject = the scene parse's "object" masks whose centroid lies in the central `central` part of the
    frame (an object in a corner is not what the photo is about). None (and why) when there is none."""
    objs = [_resize_mask(m, shape) for k, m in items if k == "object" and np.asarray(m).any()]
    if not objs:
        return None, "no object in the scene parse"
    keep = []
    for m in objs:
        ys, xs = np.nonzero(m)
        if abs(xs.mean() / shape[1] - 0.5) <= central / 2 and abs(ys.mean() / shape[0] - 0.5) <= central / 2:
            keep.append(m)
    if not keep:
        return None, "no object near the centre"
    u = np.logical_or.reduce(keep)
    if u.mean() < min_frac:
        return None, "objects too small"
    return u, "objects"


def load_parse_items(stage_dir: Path) -> list[tuple[str, np.ndarray]]:
    """(kind, mask) per item of the cached scene parse (scene_layout.json + scene_masks.npz), [] if missing."""
    lay, npz = Path(stage_dir) / "scene_layout.json", Path(stage_dir) / "scene_masks.npz"
    if not (lay.exists() and npz.exists()):
        return []
    items = json.loads(lay.read_text(encoding="utf-8")).get("items", [])
    masks = np.load(npz)
    return [(str(it.get("kind", "object")), masks[f"m{i}"]) for i, it in enumerate(items) if f"m{i}" in masks]


def _centre_of(pts: np.ndarray) -> np.ndarray:
    """Same rule as the pipeline's object pivot: x median, y mid-height, z pushed behind the front by 0.8 x half width."""
    lo, med, hi = np.quantile(pts, [0.05, 0.5, 0.95], axis=0)
    return np.array([med[0], 0.5 * (lo[1] + hi[1]), med[2] + 0.8 * 0.5 * (hi[0] - lo[0])])


def _weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def subject_pivot(means: np.ndarray, opacities: np.ndarray, f: float, w: int, h: int, mask: np.ndarray | None = None,
                  q: float = 0.15, band: float = 0.2) -> tuple[np.ndarray, str, np.ndarray]:
    """Orbit pivot on the main subject: (pivot xyz, source, selected points).

    source "mask": points that project into `mask` (the central objects of the scene parse).
    source "centre": no usable mask, so the nearer depth layer at the frame centre: in the central ellipse
    (half width / height = 1/4 of the frame) the centre-weighted `q` quantile of log depth, then every point
    within +-`band` in log depth inside twice that ellipse. A wide scene's median depth lands on the far
    background, and turning about it swings the subject out of the frame.
    source "median": too few points either way, so the scene median (the old fallback)."""
    pts = np.asarray(means, np.float64)
    valid = (pts[:, 2] > 0.1) & (np.asarray(opacities) > 0.15)
    u, v = _project(pts, f, w, h)
    inb = valid & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    if mask is not None:
        m = _resize_mask(mask, (h, w))
        sel = np.zeros(len(pts), bool)
        idx = np.nonzero(inb)[0]
        sel[idx] = m[np.round(v[idx]).astype(int), np.round(u[idx]).astype(int)]
        if sel.sum() > 100:
            return _centre_of(pts[sel]), "mask", sel
    r2 = ((u - (w - 1) / 2.0) / (0.25 * w)) ** 2 + ((v - (h - 1) / 2.0) / (0.25 * h)) ** 2
    core = inb & (r2 <= 1.0)
    if core.sum() < 100:
        return np.median(pts[valid], axis=0) if valid.any() else np.array([0.0, 0.0, 2.0]), "median", valid
    lz = np.log(np.maximum(pts[:, 2], 1e-4))
    zc = _weighted_quantile(lz[core], np.exp(-0.5 * r2[core]), q)
    sel = inb & (r2 <= 4.0) & (np.abs(lz - zc) < band)
    return _centre_of(pts[sel]), "centre", sel


# Orbit pivot picked on the image for photos the automatic rule gets wrong (2026-12-17): the scene parse finds
# no central object and the frame centre is not the subject. (u, v) in [0, 1] of the photo's width / height.
PIVOT_AT = {
    "7C204163": (0.50, 0.72),  # tower gate filling the frame: the doors between the middle pillars
    "w2_kidwall": (0.50, 0.82),  # kid on the graffiti wall: the middle of the wall's face, the kid stands on it
    "7C208750": (0.48, 0.55),  # row of torii: the nearest pillar in the middle of the frame
}


def parse_pivot_at(values) -> dict:
    """["slug=u,v", ...] -> {slug: (u, v)}; ValueError on a malformed entry or u, v outside [0, 1]."""
    out = {}
    for item in values or []:
        slug, sep, rest = str(item).partition("=")
        slug = slug.strip()
        parts = [x.strip() for x in rest.split(",")]
        if not sep or not slug or len(parts) != 2:
            raise ValueError(f"--pivot-at {item!r}: expected slug=u,v")
        try:
            u, v = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"--pivot-at {item!r}: u and v must be numbers") from None
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError(f"--pivot-at {item!r}: u and v are fractions of the width / height, 0 to 1")
        out[slug] = (u, v)
    return out


def pivot_pick_for(slug: str, overrides: dict) -> tuple[float, float] | None:
    """The picked (u, v) for a photo: the command line first, then PIVOT_AT, else None (automatic rule)."""
    return overrides.get(slug, PIVOT_AT.get(slug))


def pivot_at_pixel(means: np.ndarray, opacities: np.ndarray, f: float, w: int, h: int, u: float, v: float,
                   radius: float = 0.05, q: float = 0.15, band: float = 0.2) -> tuple[np.ndarray, np.ndarray] | None:
    """Orbit pivot on the surface seen at image point (u, v): (pivot xyz, selected points), None if too few points.

    Depth: in a window of `radius` frame widths around the point, the distance-weighted `q` quantile of log depth,
    so the nearer layer wins where the window straddles an object's rim. The pivot is the point on the pixel's ray
    at that depth, so it stays on that pixel at every yaw. Selected: points within twice the window and +-`band`
    in log depth (the picked surface, for the drift check)."""
    pts = np.asarray(means, np.float64)
    valid = (pts[:, 2] > 0.1) & (np.asarray(opacities) > 0.15)
    pu, pv = _project(pts, f, w, h)
    x0, y0 = u * (w - 1), v * (h - 1)
    r2 = ((pu - x0) ** 2 + (pv - y0) ** 2) / (radius * w) ** 2
    core = valid & (r2 <= 1.0)
    if core.sum() < 30:
        return None
    lz = np.log(np.maximum(pts[:, 2], 1e-4))
    zc = _weighted_quantile(lz[core], np.exp(-0.5 * r2[core]), q)
    z = float(np.exp(zc))
    piv = np.array([(x0 - (w - 1) / 2.0) * z / f, (y0 - (h - 1) / 2.0) * z / f, z])
    sel = valid & (r2 <= 4.0) & (np.abs(lz - zc) < band)
    return piv, sel


def orbit_drift(p: np.ndarray, pivot: np.ndarray, gravity, f: float, w: int, h: int, yaws=(-12.0, 12.0)) -> float:
    """How far a 3D point slides across the frame (frame widths) at the given yaws from where it is at 0 deg.
    0 for the pivot itself; an orbit about the subject keeps the subject's drift small wherever it sits."""
    u0 = project_offset(p, video_w2c(pivot, gravity, 0.0), f, w, h)[0]
    return max(abs(project_offset(p, video_w2c(pivot, gravity, float(y)), f, w, h)[0] - u0) for y in yaws)


def select_photos(plist: list[dict], only: str) -> list[dict]:
    """The photos named in --only (comma-separated slugs), in page order; all of them when empty."""
    want = {s.strip() for s in (only or "").split(",") if s.strip()}
    return [p for p in plist if p["slug"] in want] if want else list(plist)


_IMG_RE = re.compile(r'"(?:[\w-]+/)?([\w-]+\.jpg)"\s*:\s*"data:image/jpeg;base64,([A-Za-z0-9+/=]+)"')


def extract_demo_images(html_text: str) -> dict[str, bytes]:
    """The JPEGs embedded in SHARP_DEMO.html's IMG table, by file name: <slug>_o.jpg (input photo,
    660 px wide), <slug>_t.jpg (thumbnail), <slug>_0.jpg (SHARP sprite), <slug>_1.jpg (the demo's result sprite)."""
    return {name: base64.b64decode(b64) for name, b64 in _IMG_RE.findall(html_text)}


def list_photos(folder: Path) -> list[dict]:
    """The bundled demo photos in SHARP_DEMO order (<slug>_o.jpg), then any other image, by name."""
    folder = Path(folder)
    files = {p.name: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT}
    out, used = [], set()
    for slug, name, page in DEMO_PHOTOS:
        f = files.get(f"{slug}_o.jpg")
        if f is not None:
            out.append(dict(slug=slug, name=name, page=page, path=f))
            used.add(f.name)
    for fname in sorted(files):
        if fname in used:
            continue
        stem = Path(fname).stem
        slug = stem[:-2] if stem.endswith("_o") else stem
        out.append(dict(slug=slug, name=slug, page=None, path=files[fname]))
    return out


_CSS = """
body{font-family:system-ui,"Noto Sans TC",sans-serif;margin:0;padding:16px 20px;background:#fafafa;color:#222}
h1{font-size:22px;margin:0 0 4px}p.sub{margin:0 0 14px;color:#555}
#picker{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
#picker button{border:2px solid transparent;background:#fff;border-radius:8px;padding:4px;cursor:pointer;display:flex;flex-direction:column;align-items:center;font-size:13px}
#picker button[aria-pressed=true]{border-color:#c2410c}#picker img{height:64px;border-radius:4px}
#ctrl{display:flex;gap:12px;align-items:center;margin:8px 0 14px}#ang{width:320px}
#views{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;align-items:start}
.view h3{font-size:15px;margin:0 0 6px}.view h3 span{display:block;font-weight:400;color:#666;font-size:12px}
.view.ours h3 b{color:#c2410c}.fr{width:100%;background-size:500% 500%;border-radius:6px;cursor:ew-resize}
.og{width:100%;border-radius:6px}footer{margin-top:18px;font-size:12px;color:#666}
"""

_JS = """
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let cur = null, idx = 12, playing = true, dir = 1, drag = null;
function cols(d) {
  const c = [["SHARP 原版", "Apple 原始輸出", "_0"]];
  if (d.ref) c.push(["SHARP_DEMO", "參考頁的結果", "_ref"]);
  c.push(["我們的版本", "最小模式：外擴 + 去拉絲 + 只在破洞補縫", "_1"]);
  return c;
}
function pos(i) { return `${(i % 5) * 25}% ${Math.floor(i / 5) * 25}%`; }
function setIdx(i) {
  idx = Math.max(0, Math.min(24, i));
  document.querySelectorAll(".fr").forEach(f => f.style.backgroundPosition = pos(idx));
  $("ang").value = idx;
  const d = idx - 12;
  $("deg").textContent = (d > 0 ? "+" : d < 0 ? "−" : "") + Math.abs(d) + "°";
}
function pick(slug) {
  cur = DATA.find(d => d.slug === slug);
  document.querySelectorAll("#picker button").forEach(b => b.setAttribute("aria-pressed", b.dataset.s === slug));
  const st = `aspect-ratio:${cur.ar}`;
  $("views").innerHTML = `<div class="view"><h3><b>原圖</b><span>輸入照片（不會動）</span></h3><img class="og" src="${esc(cur.slug)}_o.jpg" alt="" style="${st}"></div>` +
    cols(cur).map(c => `<div class="view${c[2] === "_1" ? " ours" : ""}"><h3><b>${esc(c[0])}</b><span>${esc(c[1])}</span></h3><div class="fr" style="${st};background-image:url('${esc(cur.slug)}${c[2]}.jpg')"></div></div>`).join("");
  setIdx(idx);
}
$("picker").innerHTML = DATA.map(d => `<button type="button" data-s="${esc(d.slug)}" aria-pressed="false"><img src="${esc(d.slug)}_t.jpg" alt=""><span>${esc(d.name)}</span></button>`).join("");
$("picker").addEventListener("click", e => { const b = e.target.closest("button"); if (b) pick(b.dataset.s); });
function stop() { playing = false; $("play").textContent = "播放"; }
$("play").addEventListener("click", () => { playing = !playing; $("play").textContent = playing ? "暫停" : "播放"; });
$("ang").addEventListener("input", e => { stop(); setIdx(+e.target.value); });
setInterval(() => { if (!playing) return; if (idx + dir > 24 || idx + dir < 0) dir = -dir; setIdx(idx + dir); }, 110);
document.addEventListener("pointerdown", e => { const f = e.target.closest(".fr"); if (f) drag = { x: e.clientX, i: idx, w: f.clientWidth }; });
document.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x; if (Math.abs(dx) > 4) { stop(); setIdx(drag.i + Math.round(dx / drag.w * 30)); } });
document.addEventListener("pointerup", () => { drag = null; });
document.addEventListener("keydown", e => { if (e.key === "ArrowLeft") { stop(); setIdx(idx - 1); } if (e.key === "ArrowRight") { stop(); setIdx(idx + 1); } });
pick(DATA[0].slug);
"""


def build_html(entries: list[dict], title: str = "一張照片，轉得動的 3D：SHARP 與我們的版本") -> str:
    """entries: slug, name, ar (width / height), ref (SHARP_DEMO sprite present), page (photo source, optional).
    Files next to index.html: <slug>_o.jpg, _t.jpg, _0.jpg (SHARP), _1.jpg (ours), _ref.jpg (SHARP_DEMO)."""
    data = [dict(slug=e["slug"], name=e["name"], ar=round(float(e["ar"]), 4), ref=bool(e.get("ref"))) for e in entries]
    web = [e for e in entries if e.get("page")]
    credits = ""
    if web:
        links = "、".join(f'<a href="{_html.escape(e["page"])}">{_html.escape(e["name"])}</a>' for e in web)
        credits = f"<footer>網路照片來自 Wikimedia Commons（Unsplash，CC0）：{links}。其餘照片來自 SHARP_DEMO 參考頁。</footer>"
    return f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_html.escape(title)}</title><style>{_CSS}</style></head>
<body><h1>{_html.escape(title)}</h1>
<p class="sub">每欄是同一條 ±12° 環繞路徑的 25 格（1° 一格）。拖曳畫面、拉滑桿或按左右鍵可以轉動。</p>
<div id="picker"></div>
<div id="ctrl"><button id="play" type="button">暫停</button><input id="ang" type="range" min="0" max="24" value="12"><span id="deg">0°</span></div>
<div id="views"></div>{credits}
<script>const DATA = {json.dumps(data, ensure_ascii=False)};
{_JS}</script></body></html>
"""
