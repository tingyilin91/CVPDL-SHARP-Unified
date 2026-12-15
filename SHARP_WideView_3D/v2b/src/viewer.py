"""Self-contained HTML viewer for one finished scene: drag to turn the camera (left/right and up/down).

The fused 3DGS scene is rendered on a yaw x pitch grid with the same renderer as the output images, and the frames are
embedded in one HTML file (no server, no internet, opens in any browser). The scene itself stays in scene.ply for
real 3DGS viewers (for example SuperSplat).
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

YAWS = list(range(-16, 17, 2))      # left / right, degrees
PITCHES = [-6, -3, 0, 3, 6]         # down / up, degrees
MAX_SIDE = 1024                     # frame size in the page (keeps the file around 10 MB)


def _b64_jpg(im: np.ndarray, quality: int = 85) -> str:
    pil = Image.fromarray(im)
    if max(pil.size) > MAX_SIDE:
        s = MAX_SIDE / max(pil.size)
        pil = pil.resize((round(pil.width * s), round(pil.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_viewer(render, cam, out_html: Path, title: str) -> None:
    """render(E) -> (H, W, 3) uint8 image; cam(yaw_deg, pitch_deg) -> camera matrix E."""
    frames = [[_b64_jpg(render(cam(float(y), float(p)))) for y in YAWS] for p in PITCHES]
    out_html.write_text(_PAGE.replace("__TITLE__", title)
                        .replace("__YAWS__", json.dumps(YAWS))
                        .replace("__PITCHES__", json.dumps(PITCHES))
                        .replace("__FRAMES__", json.dumps(frames)), encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  html,body{margin:0;height:100%;background:#111;color:#ddd;font:14px system-ui,sans-serif}
  #wrap{display:flex;flex-direction:column;height:100%}
  #bar{padding:8px 12px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;background:#1b1b1b}
  #bar b{color:#fff}
  #stage{flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;cursor:grab;touch-action:none}
  #stage.drag{cursor:grabbing}
  #img{max-width:100%;max-height:100%;user-select:none;-webkit-user-drag:none}
  button{background:#333;color:#eee;border:1px solid #555;border-radius:4px;padding:4px 10px;cursor:pointer}
  .hint{color:#888}
</style></head>
<body><div id="wrap">
  <div id="bar">
    <b>__TITLE__</b>
    <span>左右 <b id="yl">0°</b></span><span>上下 <b id="pl">0°</b></span>
    <button id="play">自動轉動</button><button id="reset">回到正面</button>
    <span class="hint">滑鼠或手指拖曳轉動視角；方向鍵也可以</span>
  </div>
  <div id="stage"><img id="img" alt=""></div>
</div>
<script>
const YAWS=__YAWS__, PITCHES=__PITCHES__, F=__FRAMES__;
const img=document.getElementById("img"), st=document.getElementById("stage");
let yi=YAWS.indexOf(0), pi=PITCHES.indexOf(0), timer=null, dir=1;
function show(){
  yi=Math.max(0,Math.min(YAWS.length-1,yi)); pi=Math.max(0,Math.min(PITCHES.length-1,pi));
  img.src="data:image/jpeg;base64,"+F[pi][yi];
  document.getElementById("yl").textContent=YAWS[yi]+"°";
  document.getElementById("pl").textContent=PITCHES[pi]+"°";
}
let sx=0, sy=0, y0=0, p0=0, down=false;
st.addEventListener("pointerdown",e=>{down=true;sx=e.clientX;sy=e.clientY;y0=yi;p0=pi;st.classList.add("drag");st.setPointerCapture(e.pointerId);stop();});
st.addEventListener("pointermove",e=>{if(!down)return;
  const k=Math.max(6,st.clientWidth/(YAWS.length*1.5));
  yi=y0+Math.round((e.clientX-sx)/k); pi=p0-Math.round((e.clientY-sy)/(k*2)); show();});
st.addEventListener("pointerup",()=>{down=false;st.classList.remove("drag");});
document.addEventListener("keydown",e=>{
  if(e.key==="ArrowLeft")yi--; else if(e.key==="ArrowRight")yi++;
  else if(e.key==="ArrowUp")pi++; else if(e.key==="ArrowDown")pi--; else return;
  stop(); show(); e.preventDefault();});
function stop(){if(timer){clearInterval(timer);timer=null;document.getElementById("play").textContent="自動轉動";}}
document.getElementById("play").onclick=()=>{
  if(timer){stop();return;}
  document.getElementById("play").textContent="停止";
  timer=setInterval(()=>{if(yi>=YAWS.length-1)dir=-1;if(yi<=0)dir=1;yi+=dir;show();},90);};
document.getElementById("reset").onclick=()=>{stop();yi=YAWS.indexOf(0);pi=PITCHES.indexOf(0);show();};
show();
</script></body></html>
"""
