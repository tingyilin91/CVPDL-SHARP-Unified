# Beyond Single-View SHARP：前景－背景解耦的生成式 3DGS 全景補全框架

整合 **[CVPDL](https://github.com/tingyilin91/CVPDL)**（場景層級背景解遮擋與拉絲修補）與 **[sharp-side-completion](https://github.com/jameshsu1973/sharp-side-completion)**（物體層級 360° 側面補全），基於 Apple 單圖前向 3D Gaussian Splatting 模型 **[ml-sharp](https://apple.github.io/ml-sharp/)** 建立三階段統一補全系統：

```mermaid
flowchart LR
    A["單張輸入圖"] --> B["Stage 0: SHARP G0<br/>(fp16 省 VRAM)"]
    B --> C["Stage 1: 前景物體 360° 補全<br/>(rembg + Zero123++ + 6視角 SHARP<br/>+ 環形閉合 + 受限聯合 ICP + 3%去重)<br/>標記 tag=1"]
    C --> D["Stage 2: 背景解遮擋修補<br/>(CVPDL 迭代式剩餘遮罩偵測<br/>+ LaMa / SDXL / FLUX / Gemini<br/>+ 精確焦距 Recursive SHARP)<br/>標記 tag=2"]
    D --> E["Stage 3: 標籤保護聯合 gsplat 微調<br/>(僅剪枝 tag=0 拉絲、鎖定正面與 tag=1 前景<br/>+ 第 0 幀錨點保護)"]
    E --> F["完整 3DGS (.ply)<br/>+ 並排環繞影片 (.mp4)<br/>+ WildRGB-D 四方消融雙指標"]
```

### 為什麼「先補前景（Stage 1）→ 再補背景（Stage 2）→ 統一 `gsplat` 微調（Stage 3）」效果最好？
1. **各解各的物理缺失**：Zero123++ 專精物體 60°–120° 自遮擋側面幾何；CVPDL 專精大視差／環繞運鏡下的背景破洞與拉絲（Full-Frame 覆蓋率與 PSNR 大幅拉開）。
2. **大幅降低 Stage 2 2D 修補難度**：Stage 1 已把前景物體側面補實，Stage 2 渲染出的剩餘破洞幾乎純粹是背景（桌面、牆面、地板），連輕量全自動的 **LaMa** 也能補得相當乾淨。
3. **點雲來源標籤隔離（`tag`: `0=G0`, `1=FG`, `2=BG`）**：Stage 2 的視錐拉絲剪枝與局部 Opacity 解凍只作用在 `tag==0` 原始點，且鎖定第 0 幀正面表面與 `tag==1` 前景物體，確保 0°–15° 保真度不掉分。

---

## 專案檔案總覽

| 檔案 | 功能 |
| :--- | :--- |
| `fg_side_completion.py` | **Stage 1**：模組化 `sharp-side-completion`（Zero123++ v1.2 + 6 視角 SHARP + 環形閉合 + 聯合 ICP + 顏色校正 + 3% 去重） |
| `run_unified_pipeline.py` | **★ 統一整合主程式**：一鍵執行 Stage 0 → Stage 1 → Stage 2 → Stage 3，支援 `--enable-fg / --enable-bg` 獨立開關 |
| `eval_wildrgbd_unified.py` | **★ WildRGB-D 四方消融評測**：同場統一 `gsplat`（或 `preview`）評比 `sharp` / `fg_only` / `bg_only` / `unified`（輸出 Object-Mask + Full-Frame 雙表與並排環繞影片） |
| `run_multiview_pipeline.py` | 獨立 CVPDL 多視角迭代修補管線（支援 `anchors` / `orbit` / `poses`） |
| `run_manual_gemini_demo.py` | 免綁 API 帳單的 Gemini 網頁版手動修補 Upper-Bound Demo（支援 `batch` 與 `iterative`） |
| `compare_plys_wildrgbd.py` | 任意多份 `.ply` 在 WildRGB-D 下的統一尺度與渲染器對比工具 |
| `fuse_sharp_ply.py` | 核心 Recursive SHARP 融合與 `gsplat` 錨點微調（含視錐剪枝、焦距校正、正面保護、點雲標籤保護） |
| `cvpdl_utils.py` | 共用工具（fp16 SHARP、視錐投影、正面表面保護、3D 去重、環繞相機） |
| `inpaint_backends.py` | 可抽換 2D 修補後端（`lama` / `sdxl` / `flux` / `gemini` / `manual`） |
| `render.py` | 影片渲染器（支援 `--mode trajectory` 與 `--mode orbit --compare-ply` 並排環繞 Demo） |
| `render_mask.py` / `remote_zip.py` | 遮罩視覺化工具 / WildRGB-D 遠端串流讀取器（免下載 139 GB） |

---

## SHARP_DEMO 分層補全（`--bg-mode layered`）

`demo_steps/` 實作 demo 的 8 步：SHARP → Qwen3.5 + SAM 2.1 讀圖 → 依形狀修深度與遠景層 → 繞重力軸 ±12° → 切斷橡皮膜 → 預測露出區域 → FLUX.1 Fill 整張畫布（A 外擴、B 移除物件）→ 補出像素取後方深度直接合併。詳見 [RUN_DEMO.md](RUN_DEMO.md)。

```bash
python run_unified_pipeline.py --image photo.jpg --preset demo -o outputs/photo_demo
python run_unified_pipeline.py --image photo.jpg --preset demo-8gb -o outputs/photo_8gb   # 8 GB 顯卡
python -m pytest tests -q   # CPU 單元測試
```

## Demo

單張照片 → 繞主體 ±12° 環繞重新渲染；每張圖三欄依序為 SHARP／原 SHARP_DEMO 結果／我們的 min 模式。

![7C208750](docs/demo/7C208750_pm12.jpg)
![7C203873](docs/demo/7C203873_pm12.jpg)
![7C204163](docs/demo/7C204163_pm12.jpg)
![7C201400](docs/demo/7C201400_pm12.jpg)
![7C204265](docs/demo/7C204265_pm12.jpg)
![7C200563](docs/demo/7C200563_pm12.jpg)
![w2_kidwall](docs/demo/w2_kidwall_pm12.jpg)
![w2_horses](docs/demo/w2_horses_pm12.jpg)
![web_statue](docs/demo/web_statue_pm12.jpg)

WildRGB-D（10 個場景，全解析度），我們減 SHARP：

| 指標 | 5° | 12° | 30° |
|---|---|---|---|
| LPIPS ↓ | -0.003 | -0.011 | -0.015 |
| DISTS ↓ | -0.007 | -0.014 | -0.025 |
| 新露出區域 PSNR ↑ | — | 7.8→12.2 | 5.8→11.4 |
| LPIPS vs SHARP+2D inpaint ↓ | -0.003 | -0.010 | -0.024 |

前 6 張照片與 SHARP_DEMO 一欄取自 SHARP_DEMO 頁面，版權屬其作者。

## 快速開始

### 1. 環境安裝
先安裝官方 **[apple/ml-sharp](https://github.com/apple/ml-sharp)**（含 CUDA 版 PyTorch 與 `gsplat`），再安裝本專案套件：
```bash
pip install -r requirements.txt
pip install simple-lama-inpainting   # 推薦：全自動 Stage 2 背景修補
```

### 2. WildRGB-D 四方消融評測（`SHARP` vs `FG-Only` vs `BG-Only` vs `Unified`）
先在 `scene_025`（或 `scene_019,scene_025`）全自動跑一次完整四方消融（Zero123++ + LaMa + 統一 `gsplat`）：
```bash
python eval_wildrgbd_unified.py \
  --scene-names scene_025 \
  --inpaint-backend lama \
  --view-mode orbit \
  --orbit-yaws -30,30,-60,60 \
  --renderer gsplat \
  --orbit-video \
  --demo-yaw-range 60 \
  -o outputs/eval_unified_scene025
```
跑完會在 `outputs/eval_unified_scene025/` 產出：
- `summary.md`（Object-Mask + Full-Frame 四方完整定量表）
- `scenes_scene_025_ablation_compare.jpg`（GT / SHARP / FG-Only / BG-Only / Unified 多角度對照圖）
- `scenes_scene_025_ablation_orbit.mp4`（四格並排環繞 Demo 影片）

*(確認效果後，將 `--scene-names scene_025` 換成 `--scenes 10` 即可產出期末報告用的 10 場景完整平均表！)*

### 3. 任意單張圖片一鍵執行統一整合管線
```bash
# 有明確前景主體的場景（前景 360° + 背景破洞雙開）
python run_unified_pipeline.py \
  --image path/to/my_object.jpg \
  --inpaint-backend lama \
  --view-mode orbit \
  --orbit-yaws -30,30,-60,60 \
  --demo-yaw-range 60 \
  -o outputs/my_object_unified

# 純風景或複雜多物體場景（例如 deer.jpg，關閉 Stage 1 僅跑背景解遮擋）
python run_unified_pipeline.py \
  --image deer/deer.jpg \
  --no-fg \
  --inpaint-backend lama \
  --view-mode anchors \
  --max-disparity 0.25 \
  -o outputs/deer_bg_only
```

### 4. Gemini 網頁版手動 Upper-Bound Demo（免 API 帳單）
詳見 `run_manual_gemini_demo.py`（支援 `--stage export` / `--stage fuse` 與 `--iterative` 逐視角續跑），跑完後可用 `compare_plys_wildrgbd.py` 與統一管線的 `.ply` 直接並排比較。
