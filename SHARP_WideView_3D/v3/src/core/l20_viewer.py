"""L20 drag viewer : pre-rendered yaw x pitch frames for every version, same cameras, served locally.
Drag on any image to turn all of them; two large panels side by side (each switchable) or all versions.
Usage: python l20_viewer.py <tag> <slug> [...]  -> results/fast_ext/l20/<tag>/viewer/index.html
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SELF = Path(__file__).resolve().parent
sys.path.insert(0, str(SELF))
import l20_base as Bz  # noqa: E402
from l14_genab import Gaussians3D  # noqa: E402
from sharp.utils.gaussians import load_ply  # noqa: E402

ROOT = SELF.parent.parent
BASE = {}   # optional reference versions: {"key": [path pattern with {s}]}
YAWS = list(range(-28, 29, 4))
PITCHES = list(range(-12, 13, 4))


def find(pats, s):
    for p in pats:
        p = Path(str(p).format(s=s))
        if p.exists():
            return p
    return None


def main():
    tag, slugs = sys.argv[1], sys.argv[2:]
    out = Bz.OUT / tag / "viewer"
    meta = []
    for s in slugs:
        if not (Bz.OUT / tag / s / "g_final.pt").exists():
            print("skip (no result)", s, flush=True)
            continue
        d = Bz.load_scene(s)
        ld = lambda f: Gaussians3D(*[x.cuda() for x in torch.load(Bz.OUT / tag / s / f)])
        vers = [("sharp", "SHARP 原版", lambda: d["g"])]
        for k, pats in BASE.items():
            p = find(pats, s)
            if p is not None:
                vers.append((k, k, (lambda p=p: load_ply(p)[0].to("cuda"))))
        if (Bz.OUT / tag / s / "g_nogen.pt").exists():
            vers.append(("nogen", "L20 無生成", lambda: ld("g_nogen.pt")))
        vers.append(("full", "v3 完整", lambda: ld("g_final.pt")))
        sd = out / "sprites" / s
        sd.mkdir(parents=True, exist_ok=True)
        st = json.loads((Bz.OUT / tag / s / "stats.json").read_text())
        for key, _, get in vers:
            g = get()
            for p in PITCHES:
                row = [Bz.render(g, d, y, p)[0] for y in YAWS]
                Image.fromarray(np.concatenate(row, 1)).save(sd / f"{key}_p{p:+d}.jpg", quality=84)
            del g
            torch.cuda.empty_cache()
        meta.append(dict(slug=s, W=int(d["W"]), H=int(d["H"]), vers=[dict(key=k, label=l) for k, l, _ in vers],
                         objs=[o[0] for o in st.get("selected", [])], t=st.get("total_s")))
        print("viewer", s, [v[0] for v in vers], flush=True)
    html = TEMPLATE.replace("__META__", json.dumps(meta, ensure_ascii=False)).replace(
        "__YAWS__", json.dumps(YAWS)).replace("__PITCHES__", json.dumps(PITCHES))
    (out / "index.html").write_text(html)
    print("wrote", out / "index.html")


TEMPLATE = r"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>L20 拖動比較</title>
<style>
body{font-family:system-ui,-apple-system,"Noto Sans TC",sans-serif;margin:0;background:#111;color:#eee}
header{padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:#1b1b1b;position:sticky;top:0;z-index:5}
button{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:6px;padding:6px 10px;cursor:pointer;font-size:14px}
button.on{background:#3b6fd8;border-color:#3b6fd8}
select{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:6px;padding:5px;font-size:14px}
#ang{font-variant-numeric:tabular-nums;margin-left:auto;font-size:15px}
#info{padding:6px 16px;font-size:13px;color:#aaa}
#grid{display:grid;gap:8px;padding:8px 12px}
.panel{position:relative}
.panel canvas{width:100%;display:block;border-radius:4px;background:#000;cursor:grab;touch-action:none}
.panel canvas:active{cursor:grabbing}
.lab{position:absolute;left:8px;top:8px;background:rgba(0,0,0,.6);padding:3px 8px;border-radius:4px;font-size:14px}
.lab select{font-size:13px}
#load{position:fixed;right:14px;bottom:10px;font-size:13px;color:#aaa}
</style></head><body>
<header><span id="tabs"></span><span style="width:16px"></span>
<button id="m2" class="on">並排兩張</button><button id="mall">全部版本</button>
<button id="reset">回到 0°</button><span id="ang"></span></header>
<div id="info"></div><div id="grid"></div><div id="load"></div>
<script>
const META=__META__, YAWS=__YAWS__, PITCHES=__PITCHES__;
let cur=0, yi=(YAWS.length-1)/2, pi=(PITCHES.length-1)/2, mode='two', pick=null;
const cache={};
function sprite(slug,key,p){const id=slug+'/'+key+'/'+p;if(!cache[id]){const im=new Image();im.onload=()=>{im.ok=true;draw();prog()};
  im.src=`sprites/${slug}/${key}_p${p>=0?'+':''}${p}.jpg`;cache[id]=im;}return cache[id];}
function prog(){const m=META[cur];let n=0,t=0;m.vers.forEach(v=>PITCHES.forEach(p=>{t++;const s=cache[m.slug+'/'+v.key+'/'+p];if(s&&s.ok)n++;}));
  document.getElementById('load').textContent=n<t?`載入 ${n}/${t}`:'';}
function preload(){const m=META[cur];const order=[...PITCHES].sort((a,b)=>Math.abs(a)-Math.abs(b));
  order.forEach(p=>m.vers.forEach(v=>sprite(m.slug,v.key,p)));prog();}
let canv=[];
function layout(){const m=META[cur];const g=document.getElementById('grid');g.innerHTML='';canv=[];
  let keys;if(mode==='two'){if(!pick||pick.slug!==m.slug){const ks=m.vers.map(v=>v.key);pick={slug:m.slug,a:'sharp',b:ks[ks.length-1]};}keys=[pick.a,pick.b];}
  else keys=m.vers.map(v=>v.key);
  g.style.gridTemplateColumns=(mode==='two'||keys.length>1)?'1fr 1fr':'1fr';
  keys.forEach((k,i)=>{const d=document.createElement('div');d.className='panel';const c=document.createElement('canvas');c.width=m.W;c.height=m.H;
    const lab=document.createElement('div');lab.className='lab';
    if(mode==='two'){const s=document.createElement('select');m.vers.forEach(v=>{const o=document.createElement('option');o.value=v.key;o.textContent=v.label;if(v.key===k)o.selected=true;s.appendChild(o);});
      s.onchange=()=>{if(i===0)pick.a=s.value;else pick.b=s.value;layout();};lab.appendChild(s);}
    else lab.textContent=m.vers.find(v=>v.key===k).label;
    d.appendChild(c);d.appendChild(lab);g.appendChild(d);canv.push({c,k});bindDrag(c);});
  document.getElementById('info').textContent=`${m.slug}　分離的物件：${m.objs.join('、')||'（無）'}　在任一張圖上按住拖動：左右＝yaw，上下＝pitch（方向鍵也可以）`;
  draw();}
function draw(){const m=META[cur];const y=Math.round(yi),p=Math.round(pi);
  document.getElementById('ang').textContent=`yaw ${YAWS[y]>0?'+':''}${YAWS[y]}°　pitch ${PITCHES[p]>0?'+':''}${PITCHES[p]}°`;
  canv.forEach(({c,k})=>{const ctx=c.getContext('2d');let s=sprite(m.slug,k,PITCHES[p]);
    if(!s.ok){s=sprite(m.slug,k,0);}if(!s.ok){ctx.fillStyle='#000';ctx.fillRect(0,0,c.width,c.height);return;}
    ctx.drawImage(s,y*m.W,0,m.W,m.H,0,0,c.width,c.height);});}
function bindDrag(c){let sx=0,sy=0,y0=0,p0=0,down=false;
  c.addEventListener('pointerdown',e=>{down=true;sx=e.clientX;sy=e.clientY;y0=yi;p0=pi;c.setPointerCapture(e.pointerId);});
  c.addEventListener('pointermove',e=>{if(!down)return;const w=c.getBoundingClientRect().width;
    yi=Math.max(0,Math.min(YAWS.length-1,y0+(e.clientX-sx)/w*(YAWS.length-1)*1.2));
    pi=Math.max(0,Math.min(PITCHES.length-1,p0+(e.clientY-sy)/w*(PITCHES.length-1)*2.0));draw();});
  ['pointerup','pointercancel'].forEach(t=>c.addEventListener(t,()=>{down=false;}));}
document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')yi=Math.max(0,Math.round(yi)-1);else if(e.key==='ArrowRight')yi=Math.min(YAWS.length-1,Math.round(yi)+1);
  else if(e.key==='ArrowUp')pi=Math.max(0,Math.round(pi)-1);else if(e.key==='ArrowDown')pi=Math.min(PITCHES.length-1,Math.round(pi)+1);else return;e.preventDefault();draw();});
const tabs=document.getElementById('tabs');
META.forEach((m,i)=>{const b=document.createElement('button');b.textContent=m.slug;b.onclick=()=>{cur=i;[...tabs.children].forEach((x,j)=>x.classList.toggle('on',j===i));preload();layout();};tabs.appendChild(b);});
document.getElementById('m2').onclick=()=>{mode='two';m2.classList.add('on');mall.classList.remove('on');layout();};
document.getElementById('mall').onclick=()=>{mode='all';mall.classList.add('on');m2.classList.remove('on');layout();};
document.getElementById('reset').onclick=()=>{yi=(YAWS.length-1)/2;pi=(PITCHES.length-1)/2;draw();};
if(META.length){tabs.children[0].classList.add('on');preload();layout();}
</script></body></html>"""

if __name__ == "__main__":
    main()
