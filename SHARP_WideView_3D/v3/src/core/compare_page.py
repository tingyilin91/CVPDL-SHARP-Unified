"""Same-view comparison page: the photo, every depth model's depth map, and every method rendered from
the SAME relative camera (a yaw x pitch grid), with one slider / mouse drag moving all of them at once.

    python src/core/compare_page.py                        # every photo in data/photos_sharp
    python src/core/compare_page.py --photos 7C203576      # selected photos (file stems)

Photos come from data/photos_sharp/<stem>.png + intrinsics.json (exactly what SHARP sees: EXIF-rotated,
SHARP's focal). External depths are read from data/depth_cache/<model>/<stem>.npy (tools/depth_zoo.py).

Camera: the orbit of the HTML viewer (focus depth, max angle) taken from SHARP's own scene; for a method
whose scene has another overall scale (an external depth model rescales everything), the camera path is
scaled by the ratio of median depths, so every tile shows the same view relative to its scene and the
differences are shape, not scale.

Output: output/compare/index.html, output/compare/<id>/*.jpg, output/compare/manifest.json
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lift_fill as lf  # noqa: E402
import render_fill as rf  # noqa: E402
import sharp_core as core  # noqa: E402
from demo_methods import look_at  # noqa: E402
from methods import METHODS, predict_with_depth  # noqa: E402

ROOT = core.ROOT
PHOTOS = ROOT / "data" / "photos_sharp"
CACHE = ROOT / "data" / "depth_cache"
OUT = ROOT / "output" / "compare"

SHOW = [
    ("baseline", "SHARP 原版", "單張照片直接跑 SHARP，沒有任何修改。"),
    ("lift", "3D 生圖補洞",
     "左右各轉到最大角度，把 SHARP 沒看過的空洞用 LaMa→SD 1.5 補上，補好的畫面再交給 SHARP 深度化、對齊後合併回場景（E11）。"),
    ("opmerge_lama8", "LaMa 邊緣外擴", "先用 LaMa 把原圖往外擴 8%，只把外擴部分的 Gaussian 加進場景（E04），轉動時畫面邊緣比較不會露出拖影。"),
    ("ext_moge2_align", "MoGe-2 深度",
     "深度改用 MoGe-2 的估計，直接當 SHARP 的深度對齊目標：前後層次完全聽 MoGe-2 的。"),
    ("ext_da3metric_align", "Depth Anything 3 深度", "同上，深度換成 Depth Anything 3（metric 版）。"),
    ("ext_depthpro_gratio_sky", "Depth Pro 局部尺度",
     "Depth Pro 只用來修正每個表面的尺度（邊緣感知比例圖），邊緣形狀和天空保留 SHARP 自己的（E09）。SHARP 深度是平的地方，它也不會加出層次。"),
]
DEPTHS = [("sharp", "SHARP"), ("depthpro", "Depth Pro"), ("moge2", "MoGe-2"), ("da3metric", "Depth Anything 3")]
# E26: 1.6x the viewer's max angle ; at 2x the outpainted canvas runs out (black wedges)
YAW_RANGE = 1.6
YAWS = [round(float(v), 3) for v in np.linspace(-YAW_RANGE, YAW_RANGE, 9)]
PITCHES = [-0.5, 0.0, 0.5]


def slug(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")


def cam(focus: float, ang: float, fy: float, fp: float, k: float = 1.0) -> torch.Tensor:
    """Viewer orbit around the focus point: yaw fy and pitch fp in units of the max angle; k scales it."""
    a, b = ang * fy, ang * fp
    c = np.array([focus * np.sin(a) * np.cos(b), -focus * np.sin(b), focus - focus * np.cos(a) * np.cos(b)])
    return look_at(c * k, np.array([0.0, 0.0, focus]) * k)


def med_depth(g) -> float:
    hw = g.mean_vectors.shape[1] // 2
    z = g.mean_vectors[0, :hw, 2]
    return float(z[torch.randperm(hw, device=z.device)[:200000]].median())


def depth_jpg(d: np.ndarray, size: tuple[int, int], path: Path):
    """Inverse depth, 2-98 percentile stretch, magma (bright = near)."""
    import matplotlib
    t = torch.from_numpy(np.where(np.isfinite(d) & (d > 0), d, np.nan).astype(np.float32))[None, None]
    t = F.interpolate(t, size=(size[1], size[0]), mode="nearest")[0, 0].numpy()
    inv = 1.0 / t
    lo, hi = np.nanpercentile(inv, 2), np.nanpercentile(inv, 98)
    x = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = (matplotlib.colormaps["magma"](np.nan_to_num(x, nan=0.0))[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(inv)] = 40
    Image.fromarray(rgb).save(path, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", nargs="*", default=None, help="file stems (default: all in data/photos_sharp)")
    ap.add_argument("--size", type=int, default=640, help="long side of every tile")
    ap.add_argument("--methods", nargs="*", default=[m for m, _, _ in SHOW])
    ap.add_argument("--html-only", action="store_true", help="rewrite index.html from manifest.json, no rendering")
    args = ap.parse_args()
    if args.html_only:
        write_page(json.loads((OUT / "manifest.json").read_text()))
        return 0

    meta_all = json.loads((PHOTOS / "intrinsics.json").read_text())
    stems = args.photos or list(meta_all)
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"photos": {}}
    manifest.update({"yaws": YAWS, "pitches": PITCHES,
                     "depths": [{"key": k, "label": lab} for k, lab in DEPTHS]})

    model = core.load_model()
    cfg = types.SimpleNamespace(amp=None, precision="fp32", extra={})
    for stem in stems:
        m = meta_all[stem]
        img = np.array(Image.open(PHOTOS / f"{stem}.png").convert("RGB"))
        h, w, f_px = m["h"], m["w"], m["f_px"]
        s = types.SimpleNamespace(name=stem, left=img, f_px=float(f_px), cx0=w / 2, cy0=h / 2)
        pid = slug(stem)
        od = OUT / pid
        od.mkdir(parents=True, exist_ok=True)
        sc = args.size / max(w, h)
        W, H = round(w * sc), round(h * sc)
        K = core.intrinsics(f_px * sc, W / 2, H / 2)
        Image.fromarray(img).resize((W, H), Image.LANCZOS).save(od / "orig.jpg", quality=90)

        g0, d_sharp = predict_with_depth(model, s, cfg)
        focus, ang = lf.orbit_params(g0, w, h, f_px)
        z0 = med_depth(g0)
        depth_jpg(F.interpolate(d_sharp, size=(h, w), mode="bilinear")[0, 0].cpu().numpy(), (W, H), od / "depth_sharp.jpg")
        depths = ["sharp"]
        for k, _ in DEPTHS[1:]:
            pth = CACHE / k / f"{stem}.npy"
            if pth.exists():
                d = np.load(pth)
                if d.shape == (h, w):
                    depth_jpg(d, (W, H), od / f"depth_{k}.jpg")
                    depths.append(k)
                else:
                    print(f"  skip depth {k}: shape {d.shape} != {(h, w)}", flush=True)
        entry = {"title": stem, "w": W, "h": H, "depths": depths, "methods": []}
        print(f"[{stem}] focus {focus:.2f} m, max angle {np.degrees(ang):.1f} deg", flush=True)

        for key in args.methods:
            lab, desc = next((l_, d_) for k_, l_, d_ in SHOW if k_ == key)
            try:
                if key == "baseline":
                    g = g0
                elif key == "lift":
                    g, _, st, _ = lf.build_lift(model, cfg, g0, w, h, f_px, focus, ang, tag=stem)
                    lf.sd_to("cpu")
                else:
                    g = METHODS[key](model, s, cfg)
            except Exception as e:  # a method failing must not kill the page
                print(f"  {key} FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            k_scale = med_depth(g) / z0 if key.startswith("ext_") else 1.0  # only external depth rescales
            for yi, fy in enumerate(YAWS):
                for pi, fp in enumerate(PITCHES):
                    col, _ = core.render(g, K, cam(focus, ang, fy, fp, k_scale), W, H)
                    Image.fromarray(rf.to_u8(col)).save(od / f"{key}_y{yi}_p{pi}.jpg", quality=86)
            entry["methods"].append({"key": key, "label": lab, "desc": desc, "scale": round(k_scale, 3)})
            print(f"  {key:<24} scale x{k_scale:.3f}", flush=True)
            if g is not g0:
                del g
            gc.collect()
            torch.cuda.empty_cache()
        manifest["photos"][pid] = entry
        man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        del g0
        torch.cuda.empty_cache()

    write_page(manifest)
    return 0


def write_page(manifest: dict):
    manifest["order"] = sorted(manifest["photos"], key=lambda k: manifest["photos"][k]["title"])
    (OUT / "index.html").write_text(PAGE.replace("__MANIFEST__", json.dumps(manifest, ensure_ascii=False)),
                                    encoding="utf-8")
    print(OUT / "index.html")


PAGE = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SHARP 同畫面比較</title>
<style>
  :root { --bg:#141414; --panel:#1d1d1d; --line:#2e2e2e; --text:#ececec; --muted:#9a9a9a; --accent:#6ea8ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.55 system-ui, "Microsoft JhengHei", sans-serif; }
  header { position:sticky; top:0; z-index:5; background:rgba(20,20,20,.96); border-bottom:1px solid var(--line);
           padding:10px 20px 12px; }
  h1 { font-size:18px; margin:0 0 8px; font-weight:600; }
  .tabs { display:flex; flex-wrap:wrap; gap:6px; }
  .tabs button { background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:6px;
                 padding:4px 10px; cursor:pointer; font:inherit; font-size:13px; max-width:260px;
                 overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .tabs button.on { border-color:var(--accent); color:#fff; background:#22324a; }
  .ctl { display:flex; flex-wrap:wrap; align-items:center; gap:18px; margin-top:10px; font-size:13px; color:var(--muted); }
  .ctl label { display:flex; align-items:center; gap:8px; }
  .ctl input[type=range] { width:220px; accent-color:var(--accent); }
  .ctl .val { color:var(--text); min-width:3.5em; font-variant-numeric:tabular-nums; }
  .ctl button { background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:6px;
                padding:3px 10px; cursor:pointer; font:inherit; }
  main { padding:16px 20px 40px; }
  h2 { font-size:15px; font-weight:600; margin:18px 0 8px; color:#d8d8d8; }
  .note { color:var(--muted); font-size:13px; margin:4px 0 0; max-width:70em; }
  .row { display:grid; gap:10px; }
  figure { margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
  figure img { display:block; width:100%; height:auto; user-select:none; -webkit-user-drag:none; }
  figcaption { padding:6px 10px 8px; font-size:13px; }
  figcaption b { font-weight:600; }
  figcaption span { display:block; color:var(--muted); font-size:12px; margin-top:2px; }
  #depths figure img { max-height:30vh; object-fit:contain; background:#000; }
  .grid figure img { cursor:grab; }
  .grid figure.big { grid-column:1 / -1; }
  .grid figure img { max-height:62vh; object-fit:contain; background:#000; }
  .grid figure.big img { max-height:none; }
  .legend { display:inline-block; width:120px; height:10px; vertical-align:middle; border-radius:2px;
            background:linear-gradient(90deg,#000004,#51127c,#b73779,#fc8961,#fcfdbf); margin:0 6px; }
</style>
</head>
<body>
<header>
  <h1>SHARP 同畫面比較：原圖、深度圖、各做法</h1>
  <div class="tabs" id="tabs"></div>
  <div class="ctl">
    <label>左右 <input id="yaw" type="range" min="0" step="1"><span class="val" id="yawv"></span></label>
    <label>上下 <input id="pitch" type="range" min="0" step="1"><span class="val" id="pitchv"></span></label>
    <button id="play">自動左右擺動</button>
    <span>在任何一張圖上按住拖曳＝一起轉；點圖＝放大／縮回；鍵盤 ← → ↑ ↓ 也可以</span>
  </div>
</header>
<main>
  <h2>原圖與深度圖</h2>
  <p class="note">深度圖：亮＝近、暗＝遠<span class="legend"></span>（每張各自拉伸對比，只看前後層次，不比絕對距離）。如果人和背景在某張深度圖裡顏色一樣，表示那個模型把它們放在同一個深度。</p>
  <div class="row" id="depths"></div>
  <h2>各做法在同一個畫面</h2>
  <p class="note">所有圖用同一條相機路徑（範圍＝互動檢視器的最大轉角）。外部深度模型會改變整個場景的大小，所以相機移動量依各自的場景深度等比例縮放，畫面差異只來自形狀。正中間（左右 0、上下 0）就是原照片的視角。</p>
  <div class="row grid" id="grid"></div>
</main>
<script>
const M = __MANIFEST__;
const ids = M.order || Object.keys(M.photos);  // explicit order: numeric-looking keys would jump first
let pid = ids[0], yi = Math.floor(M.yaws.length / 2), pi = Math.floor(M.pitches.length / 2), timer = null;
const $ = (id) => document.getElementById(id);
const yaw = $("yaw"), pitch = $("pitch");
yaw.max = M.yaws.length - 1; pitch.max = M.pitches.length - 1;
const fmt = (v) => (v > 0 ? "+" : "") + v.toFixed(2);
const depthLabel = Object.fromEntries(M.depths.map((d) => [d.key, d.label]));

function cols(n, w, h) {  // portrait photos get more columns
  const per = h > w ? 4 : 3;
  return Math.min(per, n);
}
function buildTabs() {
  $("tabs").innerHTML = "";
  for (const id of ids) {
    const b = document.createElement("button");
    b.textContent = M.photos[id].title; b.title = M.photos[id].title;
    b.className = id === pid ? "on" : "";
    b.onclick = () => { pid = id; build(); };
    $("tabs").appendChild(b);
  }
}
function fig(src, title, sub, cls) {
  const f = document.createElement("figure");
  if (cls) f.className = cls;
  f.innerHTML = `<img src="${src}" alt="${title}" draggable="false"><figcaption><b>${title}</b>${sub ? `<span>${sub}</span>` : ""}</figcaption>`;
  return f;
}
function build() {
  buildTabs();
  const P = M.photos[pid];
  const d = $("depths"); d.innerHTML = "";
  const nd = 1 + P.depths.length + (P.seg ? 2 : 0);
  d.style.gridTemplateColumns = `repeat(${nd <= 5 ? nd : Math.ceil(nd / 2)}, 1fr)`;
  d.appendChild(fig(`${pid}/orig.jpg`, "原圖", "SHARP 看到的輸入"));
  for (const k of P.depths) d.appendChild(fig(`${pid}/depth_${k}.jpg`, `${depthLabel[k]} 深度`, ""));
  if (P.seg) {
    d.appendChild(fig(`${pid}/${P.seg.masks}`, P.seg.title || "手動分割", "SAM 2.1 依點選切出的物件（圓點＝點選位置，黑點＝排除）"));
    d.appendChild(fig(`${pid}/${P.seg.depth}`, P.seg.depth_title || "分割後的深度", P.seg.rules || ""));
  }
  const g = $("grid"); g.innerHTML = "";
  g.style.gridTemplateColumns = `repeat(${cols(P.methods.length, P.w, P.h)}, 1fr)`;
  for (const m of P.methods) {
    const sub = m.desc + (Math.abs(m.scale - 1) > 0.05 ? `（場景尺度為 SHARP 的 ${m.scale.toFixed(2)} 倍）` : "");
    const f = fig("", m.label, sub);
    f.dataset.key = m.key;
    f.querySelector("img").addEventListener("click", (e) => { if (!dragMoved) f.classList.toggle("big"); });
    g.appendChild(f);
  }
  preload(P);
  update();
}
function preload(P) {
  for (const m of P.methods) for (let a = 0; a < M.yaws.length; a++) for (let b = 0; b < M.pitches.length; b++) {
    const im = new Image(); im.src = `${pid}/${m.key}_y${a}_p${b}.jpg`;
  }
}
function update() {
  yaw.value = yi; pitch.value = pi;
  $("yawv").textContent = fmt(M.yaws[yi]); $("pitchv").textContent = fmt(M.pitches[pi]);
  for (const f of $("grid").children) f.querySelector("img").src = `${pid}/${f.dataset.key}_y${yi}_p${pi}.jpg`;
}
yaw.oninput = () => { yi = +yaw.value; update(); };
pitch.oninput = () => { pi = +pitch.value; update(); };
$("play").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $("play").textContent = "自動左右擺動"; return; }
  let dir = 1;
  $("play").textContent = "停止";
  timer = setInterval(() => {
    if (yi + dir < 0 || yi + dir >= M.yaws.length) dir = -dir;
    yi += dir; update();
  }, 220);
};
let drag = null, dragMoved = false;
document.addEventListener("pointerdown", (e) => {
  if (e.target.tagName !== "IMG" || !e.target.closest("#grid")) return;
  drag = { x: e.clientX, y: e.clientY, yi, pi }; dragMoved = false;
});
document.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 6) dragMoved = true;
  const ny = Math.max(0, Math.min(M.yaws.length - 1, drag.yi - Math.round(dx / 40)));
  const np = Math.max(0, Math.min(M.pitches.length - 1, drag.pi + Math.round(dy / 60)));
  if (ny !== yi || np !== pi) { yi = ny; pi = np; update(); }
});
document.addEventListener("pointerup", () => { drag = null; setTimeout(() => (dragMoved = false), 0); });
document.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") yi = Math.max(0, yi - 1);
  else if (e.key === "ArrowRight") yi = Math.min(M.yaws.length - 1, yi + 1);
  else if (e.key === "ArrowUp") pi = Math.max(0, pi - 1);
  else if (e.key === "ArrowDown") pi = Math.min(M.pitches.length - 1, pi + 1);
  else return;
  e.preventDefault(); update();
});
build();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    sys.exit(main())
