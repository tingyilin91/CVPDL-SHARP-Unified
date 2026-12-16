"""Build docs/report/index.html from REPORT_DRAFT.md + figures (needs the `markdown` package).
Usage: python docs/build_report_html.py   -> docs/report/index.html + docs/report/figures/
"""
import re
import sys
import shutil
from html import escape
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "report"


ITEM = re.compile(r"^(\s*)([-*]|\d+\.) ")


def fix_lists(md):
    """GitHub-style lists -> Python-Markdown: blank line before a list, 4-space nesting."""
    out = []
    for ln in md.split("\n"):
        m = ITEM.match(ln)
        if m:
            n = len(m.group(1))
            ln = " " * (0 if n == 0 else 4 * ((n + 2) // 3)) + ln[n:]
            prev = out[-1] if out else ""
            if prev.strip() and not ITEM.match(prev) and not prev.lstrip().startswith("|"):
                out.append("")
        out.append(ln)
    return "\n".join(out)


def main():
    md = (DOCS / "REPORT_DRAFT.md").read_text()
    md = md.split("\n---\n", 1)[1]                      # title block is rebuilt by the template
    md = fix_lists(md)
    body = markdown.markdown(md, extensions=["tables", "toc", "sane_lists", "fenced_code"])
    svg = (DOCS / "figures" / "fig_pipeline.svg").read_text()
    svg = svg.replace(' color="#191919"', ' class="pipe"')
    # figures: <p><img></p><p><em>caption</em></p> -> <figure>
    def fig(m):
        alt, src, cap = m.group(1), m.group(2), m.group(3)
        if src.endswith("fig_pipeline.png"):
            inner = svg
        else:
            inner = f'<img src="{src}" alt="{escape(alt)}" loading="lazy">'
        return f'<figure class="plate">{inner}<figcaption>{cap}</figcaption></figure>'
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" /></p>\s*<p><em>(.*?)</em></p>', fig, body, flags=re.S)
    body = body.replace("〔待決定〕", '<mark class="todo">待決定</mark>').replace("〔待補", '<mark class="todo">待補').replace(
        "〔待確認〕", '<mark class="todo">待確認</mark>')
    body = re.sub(r'<mark class="todo">待補(：[^〕]*)?〕', lambda m: f'<mark class="todo">待補{m.group(1) or ""}</mark>', body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    secs = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body)
    nav = "".join(f'<a href="#{i}">{re.sub(r"<[^>]+>", "", t)}</a>' for i, t in secs)
    html = TEMPLATE.replace("__NAV__", nav).replace("__BODY__", body).replace("__PIPE__", svg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(html)
    if (OUT / "figures").exists():
        shutil.rmtree(OUT / "figures")
    shutil.copytree(DOCS / "figures", OUT / "figures", ignore=shutil.ignore_patterns("*.svg"))
    print(OUT / "index.html", len(html))


TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SHARP 分層補全報告草稿</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600;7..72,700&family=Noto+Sans+TC:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0f1217);--ink:light-dark(#10131a,#e8eaee);--sub:light-dark(#4a505c,#a9b0bc);--rule:light-dark(#dfe2e7,#262b33);--red:light-dark(#c1121f,#ff6b72);--blue:light-dark(#0b4f8a,#7cb7ef);--plate:#ffffff;--soft:light-dark(#f5f6f8,#161a21)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.75 "Noto Sans TC","Literata",system-ui,sans-serif;overflow-x:clip}
pre,.scroll{overflow-x:auto}.scroll a{flex:none}code{overflow-wrap:anywhere;font-size:.88em;background:var(--soft);padding:.1em .35em;border-radius:4px}
html{scroll-padding-top:72px}
header{padding:56px 20px 28px;border-bottom:1px solid var(--rule)}
.wrap{max-width:1240px;margin:0 auto}
.text{max-width:860px;margin:0 auto;padding:0 20px}
h1{font:700 clamp(30px,4.4vw,50px)/1.1 "Literata","Noto Sans TC",serif;margin:0 0 14px;letter-spacing:-.01em}
.lede{font-size:18px;color:var(--sub);max-width:820px;margin:0 0 26px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:18px;margin:6px 0 30px}
.kpi{border-top:3px solid var(--blue);padding-top:10px}
.kpi b{display:block;font:700 30px/1.15 "Literata",serif;color:var(--blue)}
.kpi b em{font-style:normal;color:var(--red)}
.kpi span{font-size:14.5px;color:var(--sub)}
.hero{background:var(--soft);border-radius:14px;padding:18px}
.hero svg{display:block;width:100%;height:auto;color:var(--ink)}
.status{font-size:14px;color:var(--sub);margin:14px 0 0}
nav{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--rule)}
nav .row{display:flex;gap:4px;overflow-x:auto;padding:8px 16px;max-width:1240px;margin:0 auto;scrollbar-width:thin}
nav a{flex:none;color:var(--sub);text-decoration:none;font-size:14px;padding:8px 10px;border-radius:8px;min-height:40px;display:flex;align-items:center}
nav a:hover,nav a:focus-visible{color:var(--ink);background:var(--soft);outline:none}
main{padding:10px 0 80px}
h2{font:700 30px/1.2 "Literata","Noto Sans TC",serif;margin:64px 0 16px;padding-top:12px;border-top:2px solid var(--ink)}
h3{font:700 20px/1.35 "Literata","Noto Sans TC",serif;margin:36px 0 10px;color:var(--blue)}
p,li{max-width:68ch}
ul,ol{padding-left:1.3em}li{margin:4px 0}
strong{font-weight:700}
a{color:var(--blue)}
table{border-collapse:collapse;width:100%;font-size:14.5px;line-height:1.55;margin:16px 0 22px}
th{text-align:left;font-weight:700;border-bottom:2px solid var(--ink);padding:8px 10px;white-space:nowrap}
td{border-bottom:1px solid var(--rule);padding:8px 10px;vertical-align:top}
tbody tr:hover{background:var(--soft)}
figure.plate{margin:28px calc(50% - min(620px,50vw - 10px));padding:0}
figure.plate img,figure.plate svg{display:block;width:100%;height:auto;background:var(--plate);border-radius:10px;border:1px solid var(--rule)}
figure.plate svg{background:var(--soft);color:var(--ink);padding:12px}
figcaption{max-width:860px;margin:10px auto 0;padding:0 20px;font-size:14.5px;color:var(--sub)}
mark.todo{background:none;color:var(--red);font-weight:700;font-size:.86em;border:1.5px solid var(--red);border-radius:6px;padding:0 .4em;margin-right:.3em;white-space:nowrap}
hr{border:0;border-top:1px solid var(--rule);margin:40px 0}
footer{border-top:1px solid var(--rule);padding:24px 20px 50px;color:var(--sub);font-size:14px}
@media(max-width:600px){body{font-size:16px}h2{font-size:25px}table{font-size:13px}th{white-space:normal}.kpi b{font-size:25px}header{padding-top:36px}}
</style></head><body>
<header><div class="wrap">
<h1>單張照片到可自由轉動視角的 3D 場景：以分層與生成式補全擴展 SHARP</h1>
<p class="lede">SHARP 一秒內把照片轉成清晰的 3D 高斯場景，但轉動視角就露出空缺。v3 只執行一次 SHARP，把場景拆成物件層與背景層，再用背景板、兩圈外擴與幾何規則補全；生成模型只補 SHARP 沒有的部分。</p>
<div class="kpis">
<div class="kpi"><b><em>11–32%</em> → 0–4%</b><span>yaw ±28° 時未覆蓋的像素（9 張照片，SHARP → v3）</span></div>
<div class="kpi"><b>≤ 1.2 / 255</b><span>0° 視角與 SHARP 的平均差異（9 張中 8 張）</span></div>
<div class="kpi"><b>約 4 min</b><span>新照片冷啟動，16 GB GPU；模型載入約佔一半</span></div>
<div class="kpi"><b>0 次訓練</b><span>全部使用預訓練模型，加上本工作撰寫的幾何規則</span></div>
</div>
<div class="hero">__PIPE__</div>
<p class="status">報告草稿第一版：盡量列出全部內容，之後再篩選成 IEEE 英文版。紅框標記是待決定或待補的項目。</p>
</div></header>
<nav aria-label="章節"><div class="row">__NAV__</div></nav>
<main><div class="text">__BODY__</div></main>
<footer><div class="text">v3（開發代號 L20）。圖中的數據取自 docs/metrics.json；照片在相同相機下渲染，SHARP 使用相同的轉動中心。</div></footer>
</body></html>
"""

if __name__ == "__main__":
    main()
