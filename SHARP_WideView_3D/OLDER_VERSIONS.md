# demo v1 與 v2b 說明（舊版）

本文件保留 `demo_v1/` 與 `v2b/` 兩個舊版的完整說明：環境、權重、執行方式、方法、設定、常見問題與限制。最新版 v3 的說明請見 [`README.md`](README.md) 與 [`v3/README.md`](v3/README.md)。

| 資料夾 | 版本 | 角度 | 補出的內容怎麼變成 3D | 單張時間 |
| :--- | :--- | :--- | :--- | :---: |
| [`demo_v1/`](demo_v1/) | demo v1 | 左右 ±12° | 每個補出像素直接放一顆 Gaussian，和 SHARP 的點合併 | 約 3～5 分鐘 |
| [`v2b/`](v2b/) | v2b | 左右 ±16°（viewer 另有上下 ±6°） | 深度焊接後注入 SHARP，再做 3D 融合 | 約 4 分鐘 |

- 兩版都只輸入一張照片，全程自動，所有照片使用同一組參數。SHARP 使用官方權重，照片看得到的部分以 SHARP 的結果為主。
- 兩版在不同照片上的表現各有不同，可以在 [`SHARP_versions_comparison.html`](#比較頁) 上逐張比較。
- 兩版是開發中的階段版本，仍有已知限制（見[第九節](#九已知限制)）。

---

## 目錄

1. [專案結構](#一專案結構)
2. [環境建置](#二環境建置)
3. [模型權重](#三模型權重)
4. [執行方式](#四執行方式)
5. [方法與流程](#五方法與流程)
6. [兩個版本的差異](#六兩個版本的差異)
7. [修改與擴充](#七修改與擴充)
8. [常見問題](#八常見問題)
9. [已知限制](#九已知限制)
10. [難題分析](#十難題分析)

---

## 一、專案結構

```text
SHARP_WideView_3D/
├── README.md                        # 專案首頁（以 v3 為主）
├── OLDER_VERSIONS.md                # 本文件：demo v1 與 v2b 的完整說明
├── EXPERIMENT_HISTORY.md            # 版本演進大綱（文字紀錄，不含歷史程式）
├── SHARP_versions_comparison.html   # 版本比較頁（SHARP、demo v1、v2b、v3）
├── demo_v1/
│   ├── run_demo.sh                  # 一鍵執行：Stage 1 → Stage 2
│   ├── requirements.txt
│   ├── scripts/download_models.sh   # 下載模型權重與 GeoCalib 原始碼
│   ├── src/
│   │   ├── pipeline.py              # Stage 2：SHARP、補圖、合併、渲染，並匯出到 outputs/
│   │   ├── viewer.py                # 產生可拖曳轉動的 viewer.html
│   │   └── core/                    # 底層模組（Stage 1 入口 l11_step1.py 也在這裡）
│   ├── input_photos/                # 放輸入照片（可選）
│   └── outputs/                     # 輸出結果
├── v3/                              # 最新版（見 v3/README.md）
│   ├── run_demo.sh                  # 一鍵執行：解析與相機 → 主流程 → 匯出與比較頁
│   ├── scripts/setup_env.sh, download_models.sh
│   ├── src/run_v3.py, export.py, core/
│   └── docs/                        # 報告草稿、圖表、數據
└── v2b/
    ├── run_demo.sh                  # 一鍵執行：Stage 0 → 主流程
    ├── requirements.txt
    ├── scripts/download_models.sh
    ├── examples/generators/lama_example.py   # 生成模型外掛範例（可直接執行）
    ├── src/
    │   ├── stage0_prepare.py        # Stage 0：場景解析、物件遮罩、重力方向、相機路徑
    │   ├── l19_gen_ab.py            # 主流程（FLUX.1 Fill 與外掛模型）＋ 對比網頁
    │   ├── l19_final.py             # 主流程（Qwen-Image-Edit-2511）＋ 共用的幾何與融合函式
    │   ├── viewer.py
    │   └── core/                    # 底層模組（見 v2b/src/core/README.md）
    ├── input_photos/
    └── outputs/
```

以下資料夾不在版本控制內，在各版本的資料夾裡由腳本或執行過程產生：

| 資料夾 | 產生方式 | 內容 |
| :--- | :--- | :--- |
| `checkpoints/` | `scripts/download_models.sh` | 模型權重 |
| `third_party/GeoCalib/` | `scripts/download_models.sh` | GeoCalib 原始碼 |
| `data/` | 執行時自動產生 | 照片登錄與相機內參 |
| `work/` | 執行時自動產生 | 中間快取（VLM 解析、遮罩、補圖、prompt 編碼等） |

`data/` 與 `work/` 可以隨時刪除，下次執行會重新產生。

所有路徑皆以各版本資料夾（`demo_v1/`、`v2b/` 或 `v3/`）為基準，專案可放在任意位置。`src/core/` 收錄的是在新照片上完整跑一次流程時，實際被載入的模組；檔名沿用開發時的模組名稱，檔案中可能有該流程不會呼叫的函式，保留原狀即可。

---

## 二、環境建置

兩個版本使用同一套環境。

### 1. 開發環境

| 項目 | 版本 |
| :--- | :--- |
| 作業系統 | Windows 11 + WSL2 Ubuntu 24.04 |
| GPU | NVIDIA RTX 5070 Ti，16 GB VRAM |
| 系統記憶體 | 15 GB |
| 硬碟空間 | 權重約 60 GB（含 FLUX FP8 轉換檔；兩版共用時另加 Depth Anything V2 1.3 GB，v2b 的 Qwen 選用模型另加 16 GB） |
| Python | 3.13 |
| PyTorch | 2.8.0（CUDA 12.8） |
| 主要套件 | `gsplat 1.5.3`、`diffusers 0.43.0`、`transformers 5.25.1`、`bitsandbytes 0.51.0`、`accelerate 1.16.0` |

其他版本未經測試。GPU 記憶體少於 16 GB 時，可能需要調低生成解析度（見[第七節](#七修改與擴充)）。

### 2. 安裝步驟

```bash
# 1) 建立環境（以 conda 為例）
conda create -n sharp3d python=3.13 -y
conda activate sharp3d

# 2) PyTorch（依自己的 CUDA 版本選擇對應的 index-url）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3) SHARP（Apple 官方，以可編輯模式安裝）
git clone https://github.com/apple/ml-sharp.git
pip install -e ./ml-sharp

# 4) 其他套件（兩版的 requirements.txt 相同）
pip install -r v2b/requirements.txt
```

`gsplat` 第一次執行時會編譯 CUDA 擴充，需要系統裝有對應版本的 CUDA toolkit（`nvcc`）；編譯一次後會快取。

GeoCalib 不需要 pip 安裝。下載腳本會把原始碼 clone 到各版本的 `third_party/GeoCalib/`，程式執行時會自動加入 import 路徑。

---

## 三、模型權重

### 為什麼不直接放進專案

權重合計約 60 GB，而且多數模型有各自的授權條款（例如 FLUX.1 [dev] 需要先在 Hugging Face 同意授權才能下載），不適合放進 Git。專案只提供下載腳本，各模型都從官方來源下載。

### 下載

```bash
# FLUX.1 Fill [dev] 需要先登入 Hugging Face，並在模型頁面按同意授權
hf auth login

# v2b：預設流程需要的全部權重（也會 clone GeoCalib，並把 FLUX 轉成 FP8）
cd v2b
bash scripts/download_models.sh
bash scripts/download_models.sh --qwen     # 選用：--model qwen2511 才需要

# demo v1：兩版共用權重時，把 checkpoints/ 與 third_party/ 連到 v2b，再補下載 v1 才需要的 Depth Anything V2
cd ../demo_v1
ln -s ../v2b/checkpoints checkpoints
ln -s ../v2b/third_party third_party
bash scripts/download_models.sh            # 已存在的檔案會略過，只會下載 Depth Anything V2
```

只用其中一版時，在該版本的資料夾執行 `bash scripts/download_models.sh` 即可。腳本可以重複執行，已經存在的檔案會略過。

### 權重清單

| 用途 | 模型 | 來源 | 放置位置（各版本資料夾內） | 大小 | demo v1 | v2b |
| :--- | :--- | :--- | :--- | ---: | :---: | :---: |
| 3D 重建與深度 | SHARP | Apple CDN（`ml-sharp` 官方） | `checkpoints/sharp_2572gikvuh.pt` | 2.7 GB | ✓ | ✓ |
| 物件遮罩 | SAM 2.1 Hiera-Large | `facebook/sam2.1-hiera-large` | `checkpoints/sam2.1-hiera-large/` | 1.7 GB | ✓ | ✓ |
| 場景解析（VLM） | Qwen3.5-4B | `Qwen/Qwen3.5-4B` | `checkpoints/qwen3.5-4b/` | 8.8 GB | ✓ | ✓ |
| 重力方向 | GeoCalib | GitHub Release `cvg/GeoCalib` | `checkpoints/geocalib/geocalib-pinhole.tar` | 0.1 GB | ✓ | ✓ |
| 預填與擦除 | LaMa（TorchScript） | GitHub Release `Sanster/models` | `checkpoints/big-lama.pt` | 0.2 GB | ✓ | ✓ |
| 2D 補圖 | FLUX.1 Fill [dev] | `black-forest-labs/FLUX.1-Fill-dev` | `checkpoints/flux1-fill-dev/` | 33 GB＋FP8 12 GB | ✓ | ✓（預設） |
| 畫框外的深度 | Depth Anything V2 Large | `depth-anything/Depth-Anything-V2-Large-hf` | `checkpoints/depth-anything-v2-large/` | 1.3 GB | ✓ | |
| 2D 補圖（選用） | Qwen-Image-Edit-2511 4-bit | `ovedrive/Qwen-Image-Edit-2511-4bit` | `checkpoints/qwen-image-edit-2511-4bit/` | 16 GB | | 選用 |

FLUX 的 FP8 轉換（`python src/core/flux1_fill.py convert`，下載腳本會自動執行）會把 transformer 的線性層權重轉成 FP8，存到 `checkpoints/flux1-fill-dev/transformer_fp8/`。這是為了讓 12B 的 transformer 能放進 16 GB 的 GPU。轉換只需做一次。轉換完成後，執行時只會讀取 `transformer/config.json`；若硬碟空間不足，可以刪除 `transformer/` 裡的 `.safetensors` 權重分片（約 23 GB），但要保留 `config.json`。

各模型有各自的授權條款（例如 FLUX.1 [dev] 與 Qwen-Image-Edit-2511 4-bit 版限非商業用途，SHARP 權重另有 Apple 的模型授權），使用前請先到各模型頁面確認。

兩版的 `run_demo.sh` 預設設定 `HF_HUB_OFFLINE=1`，所有權重都只從 `checkpoints/` 讀取，執行時不會連線下載。

---

## 四、執行方式

先進入要使用的版本資料夾，把照片放進該資料夾的 `input_photos/`，然後執行 `bash run_demo.sh`。會依序處理資料夾裡所有的 `.jpg` / `.png`。

### demo v1

```bash
conda activate sharp3d
cd demo_v1
bash run_demo.sh                              # 處理 input_photos/ 裡的所有照片
bash run_demo.sh path/to/a.jpg path/to/b.jpg  # 只處理指定的照片（照片可以在任何位置）

# 不透過腳本執行（在 demo_v1/ 裡）
python src/core/l11_step1.py input_photos/photo.jpg   # Stage 1
python src/pipeline.py input_photos/photo.jpg         # Stage 2
```

完成後，打開 `demo_v1/outputs/<照片名稱>/viewer.html` 就能拖曳轉動視角。

### v2b

```bash
conda activate sharp3d
cd v2b
bash run_demo.sh                              # 處理 input_photos/ 裡的所有照片
bash run_demo.sh path/to/a.jpg path/to/b.jpg  # 只處理指定的照片
bash run_demo.sh --model qwen2511             # 換成 Qwen-Image-Edit-2511
bash run_demo.sh --model examples/generators/lama_example.py   # 換成自己接入的模型（見第七節）
bash run_demo.sh --model html                 # 用不同模型跑過同一批照片後，產生並排對比網頁

# 不透過腳本執行（在 v2b/ 裡）
python src/stage0_prepare.py input_photos/photo.jpg
python src/l19_gen_ab.py --gen flux_hq input_photos/photo.jpg   # 或 python src/l19_final.py ...
```

完成後，打開 `v2b/outputs/flux_hq/<照片名稱>/viewer.html` 就能拖曳轉動視角。

- 多張照片一起處理時，生成模型只載入一次，比逐張執行快。
- 照片檔名可含空白；輸出資料夾名稱會把空白與特殊字元換成 `_`。
- 指定 Python：`PYTHON=/path/to/python bash run_demo.sh ...`
- v2b 已執行過的照片，第二次會沿用 Stage 0 與 2D 補圖的快取，只重做 3D 部分（約 30 秒）。demo v1 的 Stage 2 每次都會重做。

### 輸出

**demo v1**：`demo_v1/outputs/<照片名稱>/`

| 檔案 | 內容 |
| :--- | :--- |
| `viewer.html` | 可以自己控制視角的 3D 檢視頁。用瀏覽器開啟，拖曳即可左右轉動（±12°），也可以用方向鍵或「自動轉動」。單一檔案，不需要網路或伺服器 |
| `scene.ply` | 合併後的 3D Gaussian Splatting 場景，可用 [SuperSplat](https://playcanvas.com/supersplat/editor) 等 3DGS 檢視器開啟 |
| `frames/yaw_-12.0.jpg` … `frames/yaw_+12.0.jpg` | 沿相機弧線 −12° 到 +12° 的 29 張渲染圖（裁掉畫面最外圈約 2.5%） |
| `fill_canvas.jpg` | 2D 補圖結果：中間是原照片，外圍與破洞是生成的內容 |
| `stats.json` | 耗時與各步驟的統計（露出比例、補圖區域數、加入的點數等） |

**v2b**：`v2b/outputs/<模型>/<照片名稱>/`

| 檔案 | 內容 |
| :--- | :--- |
| `viewer.html` | 3D 檢視頁，左右 ±16°、上下 ±6° |
| `scene.ply` | 融合後的 3DGS 場景（約 200～300 萬個點） |
| `y_m16.jpg` … `c_00.jpg` … `y_p16.jpg` | −16° 到 +16°、每 4° 一張的渲染圖，共 9 張 |
| `rep_L.jpg`、`rep_R.jpg` | 左、右兩個視角的 2D 補圖結果（快取；刪除即可重新生成） |
| `stats.json` | 耗時、點數、0° 重建 PSNR |

v2b 的對比網頁：
- `v2b/outputs/comparison/model_comparison.html`（`--model html` 產生）：可拖滑桿切換視角，勾選要並排的模型。`outputs/` 底下所有跑過的模型（包含外掛）都會自動列入，並附上 SHARP 原版作為對照。
- `v2b/outputs/qwen2511/l19_review.html`（`--model qwen2511` 產生）。

### 比較頁

`SHARP_versions_comparison.html`：11 張照片，五欄同步轉動（原圖、SHARP 原版、demo v1、v2b、v3），四個 3D 欄位沿同一條相機弧線渲染，拖曳或滑桿可在 ±12° 之間轉動。每張照片都是各版本用預設設定跑一次的結果，沒有挑選或後製。單一 HTML 檔，下載後用瀏覽器開啟即可（GitHub 網頁上無法直接預覽）。

### 各階段耗時（開發環境，單張）

| demo v1 | 時間 |
| :--- | :---: |
| Stage 1 場景解析與相機規劃 | 約 30 秒 |
| Stage 2 幾何處理（SHARP、修深度、切斷橡皮膜、預測露出區） | 約 5 秒 |
| Stage 2 2D 補圖與畫框外深度 | 約 2～5 分鐘（依露出區域大小） |
| Stage 2 合併、渲染、匯出 | 約 15 秒 |

| v2b | FLUX.1 Fill | Qwen-Image-Edit-2511 |
| :--- | :---: | :---: |
| Stage 0 場景解析 | ~30 s（只做一次） | ~30 s |
| Stage 1 SHARP 底座與遮罩 | ~8 s | ~8 s |
| Stage 2 2D 補圖（左右兩視角） | ~180 s | ~175 s |
| Stage 3–4 分層、深度焊接、深度注入 | ~10 s | ~10 s |
| Stage 5 融合、渲染、匯出 | ~18 s | ~18 s |
| 合計 | 約 4 分鐘 | 約 4 分鐘 |

---

## 五、方法與流程

### 核心想法

SHARP 能從一張照片產生清楚、完整的 0° 3D 場景，但它只看得到照片拍到的部分。轉到大角度時缺少的資訊必須由生成模型「想像」出來。2D 生成模型很擅長補出一張好看的圖，但它不知道補出來的東西在 3D 裡該放多遠。因此兩版的流程都分成兩半：

1. **2D 這一半**：決定「補什麼」，並盡量只補出和原場景相符的內容。
2. **3D 這一半**：決定「補出來的東西放在哪個深度」，讓它和原本的場景接得起來。

兩版的前段相同（場景解析、相機規劃），差別在 2D 補圖的方式，以及補出的內容如何變成 3D。

### 共同的前段：場景解析與相機規劃

demo v1 的 Stage 1（`demo_v1/src/core/l11_step1.py`）與 v2b 的 Stage 0（`v2b/src/stage0_prepare.py`）做的是同一件事，每張照片的結果快取在 `work/`：

1. **VLM 解析**：Qwen3.5-4B 看一次整張圖，輸出每個物件或表面的方框、類別（物件／支撐面／背景表面）、形狀（圓盤、方盒、柱體、動植物等）、是否直立，以及每個邊框外應該接什麼。
2. **遮罩**：SAM 2.1 把方框轉成像素遮罩。VLM 給的標籤會再用幾何檢查驗證，例如佔畫面一半以上的「物件」改當背景表面；不通過的標籤不使用。
3. **焦距與重力方向**：有 EXIF 就用 EXIF 焦距，沒有就用 GeoCalib 估計。重力方向依序嘗試「支撐面擬合」、GeoCalib、相機 y 軸，用第一個可信的結果。
4. **相機路徑**：以主體為樞紐，繞重力方向的垂直軸規劃左右旋轉。相機在一條弧線上移動，讓物體看起來是在轉動，而不是被拉伸。

### demo v1 的流程（`demo_v1/src/pipeline.py` → `src/core/l11_step4.py`）

1. **SHARP 單張成 3D**：SHARP 一次前饋，從照片回歸出 3D Gaussian。
2. **依形狀修深度**：圓的物件用橢圓擬合，以透視解出圓盤的姿態；平面、盒子、建築用 RANSAC 平面；長直線沿線拉直。點以「整個表面」為單位一起移動、等比縮放，原視角的畫面不變，轉動時圓的還是圓、直的還是直。
3. **切斷橡皮膜**：在深度斷層處，SHARP 會產生被拉長、把前景和背景連在一起的點。這些點貼回前景那一側並限制大小，真正的洞才會露出來，交給後面補。
4. **預測會露出的區域**：沿相機弧線實際渲染，找出轉到 ±12° 時會露出的地方：破洞，以及畫框外要補多寬（依視差計算）。畫框邊緣深度陡升的地方視為斷層，交給「移除物件後的背景」那一層。
5. **生成背景**：FLUX.1 Fill [dev] 對整張畫布一次補兩個版本：A 是照片往外延伸（畫框外），B 是移除物件後的背景（物件背後）。兩個版本都先用 LaMa 打底，prompt 取自 VLM 對背景的描述。A 用兩個亂數種子各補一次，以接縫兩側的顏色差與細節差挑出較接近照片的一張；補完後再做局部調色、細節匹配與接縫羽化。
6. **補出區域的深度**：畫框外的生成區用 Depth Anything V2 估計相對形狀，再對齊到 SHARP 在畫框邊緣的深度，在畫框處和 SHARP 接上、往外逐漸變成對齊後的形狀。物件背後的區域沿用後方那層表面的深度，生成內容永遠不比它後面那層更靠近鏡頭。
7. **合併成 3D**：每個補出像素放一顆 Gaussian，和 SHARP 的點直接合併；SHARP 在物體背後猜測、會被補圖取代的點會移除。最後沿相機弧線渲染 −12° 到 +12° 的畫面並匯出。

設計上的取捨：
- **固定 ±12°**：依深度自動算角度時，很多照片只轉 2°–4°，和 SHARP 看不出差別；固定角度讓每張照片都在同一個條件下比較。
- **整張畫布一次補**：一條一條補邊時，生成模型只看得到約 80 px 的照片，容易補出霧狀或無關的內容；整張一起補，畫面才接得起來。
- **直接放點**：把補圖再丟回 SHARP 抬成 3D，需要對齊兩次的尺度與焦距，點會交錯成紋理，也更慢。

### v2b 的流程（`v2b/src/l19_gen_ab.py`）

```mermaid
flowchart LR
    A["單張照片"] --> S0["Stage 0 場景解析<br/>VLM 物件與表面、SAM 遮罩<br/>重力方向、相機路徑"]
    S0 --> S1["Stage 1 SHARP 底座<br/>骨架保持、邊緣整理<br/>找出 ±16° 的缺漏區"]
    S1 --> S2["Stage 2 2D 補圖<br/>物件感知的分段補圖<br/>調色與羽化"]
    S2 --> S3["Stage 3 深度焊接<br/>物件側面／背景分層<br/>泊松對數深度"]
    S3 --> S4["Stage 4 深度注入<br/>補出的區域交給 SHARP<br/>產生高斯點"]
    S4 --> S5["Stage 5 融合<br/>160 步 3DGS 最佳化<br/>輸出 scene.ply"]
```

**Stage 1：SHARP 底座與缺漏區**

1. SHARP 對原圖跑一次，得到 0° 的高斯點與深度。
2. **骨架保持**：直線物體（柱子、窗框、屋簷）的深度沿直線擬合，細長的附著部件錨定在接觸點的深度，避免轉動時直線彎曲、圓形變形。
3. **邊緣整理**：SHARP 在畫面最外圈與深度斷崖處，常有被拉長的點和往鏡頭彎曲的深度「簾幕」。這一步把它們拉平到內部深度。
4. **找出缺漏區**：把 0° 場景渲染到 ±16°，用「前後向重投影一致性」（新視角的點投回 0° 是否落在同一個表面）找出真正缺資訊的區域，作為 2D 補圖的遮罩。

**Stage 2：2D 補圖（物件感知的分段補圖）**

直接把整個遮罩交給生成模型時，常見的問題是憑空多生物件：當遮罩蓋住某個主體的一部分，旁邊又是一大片待補區域，模型會順著「半個主體」再畫出一個新的主體。因此補圖拆成三步：

1. **找出物件**：取 Stage 0 中類別為「物件」的 SAM 遮罩（不含地面、牆、天空等表面），依 0° 深度投影到新視角，得到物件在新視角的位置。
2. **背景補圖**：先用 LaMa 把物件從畫面中擦掉，再請 FLUX 只延伸背景。prompt 只寫「延續邊緣已有的材質與紋理、不新增任何東西」，不列任何場景名詞（列出天空、草地等字詞，模型會照字面把它們畫出來）。
3. **物件補完**：只允許兩種區域補出物件：物件本體被遮住的部分，以及物件在原照片邊緣被裁切時、畫框外側緊鄰它的區域。這兩種區域都由幾何計算決定，不是由模型決定。

補完後，再用泊松方程把生成區的亮度與色溫對齊到交界處，並以 20 px 漸變羽化邊界。

**Stage 3：深度焊接**

補出來的 2D 圖需要深度。直接對補圖重新估計深度時，尺度會和原場景對不上，在交界處形成斷層。做法如下：

1. 用 SAM 把每個視角的補圖區分成**物件側面**與**背景延伸**兩類。
2. 令 $u = \log Z$，以補圖的深度梯度為引導，在補圖區內求解泊松方程：

   $$\min_{u} \iint_{M} \|\nabla u - \nabla \log Z_{\text{gen}}\|^2 \, dx\,dy$$

   形狀（相對深度）來自補圖，絕對位置由邊界條件決定：
   - **物件側面**：邊界固定在原物件的 0° 深度，側面會接在物件上。
   - **背景延伸**：邊界固定在相鄰背景的深度，背景會連續延伸。
   - **前景斷崖處**：不固定邊界，避免遠處的背景被拉到前景旁邊。
3. **可見性上界**：0° 看不到的東西一定在 0° 可見表面之後，所以補出的深度不能比 0° 表面更靠近鏡頭。
4. **不重複抬升**：新視角中落在既有物件身上的像素，不會再被抬升成新的點，避免在中間角度出現錯位的重影。

**Stage 4：深度注入**

焊接好的深度不是直接拿來擺點，而是注入 SHARP 的初始化網路，讓 SHARP 用自己的方式在這個深度產生高斯點（大小、方向、透明度都由 SHARP 決定），補出的區域因此和原場景的點有一致的外觀。SHARP 預測的兩層高斯都保留：前層是可見表面，後層提供轉動時需要的切面覆蓋。

**Stage 5：融合**

把原場景的點與左右兩側補出的點合在一起，用可微分渲染（gsplat）做 160 步最佳化：

- 0° 必須和原照片一致（權重最高）。
- ±16° 要和 2D 補圖一致（只在補圖區生效，邊界平滑過渡）。
- ±3°、±6° 的中間角度要彼此一致，避免只在受監督角度好看、中間角度出現碎點。

補出的點在最佳化中鎖定位置，只調整顏色與透明度。最後渲染 9 個角度並匯出 `scene.ply`。

---

## 六、兩個版本的差異

| 項目 | demo v1 | v2b |
| :--- | :--- | :--- |
| 角度 | 左右 ±12° | 左右 ±16°（viewer 另有上下 ±6°，上下不補圖） |
| 哪裡要補 | 切斷橡皮膜後沿相機弧線渲染，預測會露出的破洞與畫框外寬度 | 前後向重投影一致性，找出轉動後不可信的區域 |
| 2D 補圖 | 整張畫布補「往外延伸」與「物件背後」兩個版本，兩個種子依接縫挑選 | 左右兩個最大角度各補一次；先擦掉物件補背景，再補物件本體 |
| 補圖區的深度 | 畫框外用 Depth Anything V2 對齊 SHARP；物件背後沿用後方那層 | 邊界條件決定絕對深度（泊松深度焊接），只取補圖的相對形狀 |
| 變成 3D 點 | 每個補出像素直接放一顆 Gaussian | 焊接好的深度注入 SHARP，由 SHARP 產生補出區域的 Gaussian |
| 融合 | 不做，點直接合併 | 160 步最佳化，讓 0°、補圖角度與中間角度彼此一致 |
| 生成模型 | FLUX.1 Fill [dev] | FLUX.1 Fill [dev]（預設）、Qwen-Image-Edit-2511、外掛模型 |

### v2b 重構的原因

demo v1 之後，流程先在同一條架構上累積修正規則，之後才重構成 v2b。重構前歸納出的四個結構性問題，以及 v2b 對應的改法：

1. **補圖延續了 SHARP 的模糊**：補圖模型非常依賴遮罩外圍的像素，看到模糊、破碎的邊界就會延續出一整片模糊。→ 把不可靠的邊緣劃進補圖區，不讓它當作參考。
2. **單目深度的歧義**：同一張補圖，放在 2 公尺的曲面或 3.5 公尺的平面，從那個角度看起來完全一樣，單張深度估計無法分辨。→ 深度改由幾何條件（接在誰旁邊、不能比可見表面更近）決定。
3. **各角度單看都好，合起來崩壞**：多份獨立估計的點雲深度有些微差異，在沒有監督的中間角度互相穿插，形成重影與碎點。→ 只保留一組補出的點，並約束中間角度。
4. **物體側面突然出現**：側面深度放得太遠時，轉動中露出的速度會不對，看起來像突然跳出來。→ 物件側面的深度焊接在物件本身上。

各版本的演進、測試結果與放棄的方向，見 [`EXPERIMENT_HISTORY.md`](EXPERIMENT_HISTORY.md)。demo v1 對應其中第 2 段的流程，v2b 對應第 6 段。

---

## 七、修改與擴充

### demo v1 的設定

`demo_v1/src/pipeline.py` 開頭設定這個版本的參數，也可以在執行前用環境變數覆寫：

| 環境變數 | 預設 | 作用 |
| :--- | :--- | :--- |
| `L11_THETA` | `12` | 相機弧線的最大角度（度）。角度越大，要補的區域越大 |
| `L11_ZONE` | `0` | `1`：物件後方整條可能露出的帶狀區域都換成生成背景（不只預測的破洞） |
| `L11_GSTEP` | `0` | `1`：移除深度斷層附近 SHARP 猜測的點，交給補圖 |
| `L11_FLUX` | `1` | `0`：不用 FLUX，只用 LaMa 補圖（快，但只會延伸紋理） |

例如：`L11_THETA=16 bash run_demo.sh input_photos/a.jpg`。

### v2b 的常改參數

| 想調整的 | 位置 |
| :--- | :--- |
| 補圖解析度、步數、guidance | `src/l19_gen_ab.py` → `main()` 中的 `gen_flux_hq_batch(..., steps=44, long_side=1408, guidance=30.0)` |
| 補圖 prompt | `src/l19_gen_ab.py` → `PROMPT_FLUX_BG`（背景）、`PROMPT_FLUX_OBJ`（物件） |
| 物件補完範圍（畫框外延伸寬度） | `src/l19_gen_ab.py` → `_novel_view_objects()` 中的 `0.08 * max(H, W)` |
| Qwen 的 prompt、負向 prompt、CFG | `src/l19_final.py` → `PROMPT_SHARP`、`NEG_PROMPT`；步數與 CFG 在 Stage 2 的呼叫參數 |
| 渲染角度 | `src/l19_final.py` → `YAWS_EVAL` |
| 啟用的幾何修正 | `src/l19_gen_ab.py`、`src/l19_final.py` 開頭的 `L15_FIX` 環境變數（各編號的作用寫在 `src/core/l15_fix.py` 的對應註解） |

### 除錯用的中間檔

| 版本 | 位置（各版本資料夾內） | 內容 |
| :--- | :--- | :--- |
| 兩版 | `work/fast_ext/l11/parse/<照片>/parse.json` | VLM 解析結果 |
| 兩版 | `work/fast_ext/l11/s1/<照片>/stats.json` | 重力方向與相機弧線 |
| demo v1 | `work/fast_ext/l11/s4/<照片>/completed_reveal.jpg` | 補圖畫布，洋紅色線是預測露出區域的邊界 |
| demo v1 | `work/fast_ext/l11/s4/<照片>/mask.png` | 實際交給生成模型的遮罩 |
| demo v1 | `work/fast_ext/l11/s4/<照片>/splats.pt` | 合併前的兩組點（SHARP 保留的點、補出的點） |
| v2b | `work/fast_ext/l11/s1/<照片>/masks.jpg` | SAM 物件遮罩 |
| v2b | `work/fast_ext/flux_hq_objects/<照片>_<L\|R>.jpg` | 新視角中的物件位置（綠）、允許往畫框外補完物件的範圍（藍）、其餘補圖區（紫） |
| v2b | `outputs/<模型>/<照片>/rep_L.jpg`、`rep_R.jpg` | 2D 補圖結果 |

判斷問題出在哪個階段的簡單方法：先看 2D 補圖結果（demo v1 的 `fill_canvas.jpg`、v2b 的 `rep_L/R.jpg`）。2D 補圖本身就有錯，問題在補圖；2D 補圖正確但轉動時出錯，問題在深度或 3D 合併。

### 在 v2b 接入其他 2D 生成模型（外掛）

v2b 的 Stage 2（2D 補圖）和其他階段是分開的。想試別的模型時，不需要改主流程，只要寫一個外掛檔案：

```python
# my_generator.py
import numpy as np

NAME = "my_model"                     # 結果會放在 outputs/my_model/

def load():
    ...                               # 載入模型，回傳給 fill() 使用；只在需要生成時呼叫一次
    return model

def fill(model, image, mask, prompt, strength):
    # image: (H, W, 3) uint8 要補的畫面；mask: (H, W) bool，True = 要生成的區域
    # prompt: 流程提供的描述；strength: 1.0 完全重畫、0.6 只重畫紋理（模型不支援可以忽略）
    ...
    return result                     # (H, W, 3) uint8；尺寸不同會自動縮放，遮罩外的像素會自動還原

def unload(model):                    # 選用：釋放 GPU 記憶體
    ...
```

然後在 `v2b/` 裡執行：

```bash
bash run_demo.sh --model path/to/my_generator.py
```

外掛只負責回答「這個區域要補成什麼」，其他部分都由主流程自動處理：物件感知的分段補圖、調色、羽化、深度焊接、3D 融合，以及產生 `viewer.html`、`scene.ply`、各角度渲染圖，並自動列入對比網頁。

`v2b/examples/generators/lama_example.py` 是可以直接執行的範例（用 LaMa 補圖，不需要另外下載模型），檔案開頭的說明也附了接入 Diffusers inpainting 模型的寫法。內建的 FLUX（`src/l19_gen_ab.py` 的 `_FluxFiller`）也是透過同一個介面接入，可以作為完整的參考。模型如果不是「圖＋遮罩」的補圖形式（例如需要多張參考圖的編輯模型），可以參考 `src/l19_final.py` 中 Qwen-Image-Edit-2511 的接法，直接替換 Stage 2 的函式。

---

## 八、常見問題

**找不到權重**
確認該版本資料夾裡 `checkpoints/` 的資料夾名稱與[權重清單](#權重清單)一致。用符號連結共用時，確認連結指向的位置存在。執行時預設不連網下載。

**GPU 記憶體不足（CUDA OOM）**
先確認沒有其他程式占用 GPU。兩版都已經分段載入與釋放模型（VLM、SHARP、生成模型不會同時常駐）。v2b 仍不足時，調低 `long_side`（例如 1024）。

**想重新生成某張照片**
- demo v1：直接再執行一次即可，Stage 2 每次都會重做。要連場景解析一起重做，刪除 `work/fast_ext/l11/parse/<照片>/`。
- v2b：只重做 2D 補圖，刪除 `outputs/<模型>/<照片>/rep_L.jpg`、`rep_R.jpg`；重做 Stage 0，刪除 `work/fast_ext/l11/parse/<照片>/` 與 `work/fast_ext/l11/s1/<照片>/`。
- 全部重做：刪除該版本的 `work/` 與 `data/`。

**每次生成的結果都一樣嗎**
所有生成都固定隨機種子。同一張照片、同一份程式與權重，2D 補圖結果相同；v2b 的 3D 融合在 GPU 上會有極小的數值差異（像素值平均差異小於 1），畫面上看不出來。改了 prompt、遮罩或參數，結果就會不同。

**一次處理很多張照片**
可以。生成模型只載入一次，比逐張執行快。張數多時，若記憶體吃緊，可以分批執行。

---

## 九、已知限制

**兩版共通**
- 生成模型偶爾會補出原照片沒有的物件。
- 淺景深（背景很模糊）的照片，補出的背景也會偏模糊，這是延續原圖的結果。
- 非常細的結構（毛髮、電線、樹枝末端）在轉動時容易出現斷裂或半透明。
- 動漫、插畫等非寫實圖片的深度估計較不可靠。

**demo v1**
- 只支援左右轉動，最大 ±12°。角度再大時，直接放置的點在中間角度容易出現碎點。
- 補出的點和 SHARP 的點外觀不完全一致，轉動時在兩者交界可能看到細縫或亮度差。
- 物件背後的補圖沿用後方那層的深度，被遮住的物件本體（例如動物的身體）不會被補成完整的立體形狀，大角度時可能呈半透明或斷開。
- 比較頁上 demo v1 的畫面是當時的輸出。當時部分照片沿用了更早期流程留下的場景描述（背景與邊框外的文字描述），用 `demo_v1/` 重新執行時改由 Stage 1 的解析產生，相機樞紐與補圖 prompt 可能不同，畫面不一定和比較頁完全一致。

**v2b**
- 目標視角為 ±16°。更大的角度需要補的區域變大，目前的深度焊接與單側補圖不一定足夠。
- 2D 補圖只在左右兩個極端角度（±16°）各做一次，中間角度靠 3D 融合內插。極端角度上補得不好的地方，在中間角度也會看得到。
- 補圖只針對左右轉動。`viewer.html` 的上下轉動（±6°）沒有另外補圖，畫面上緣或下緣可能出現缺口或拉絲。
- 物件擦除後的背景補圖，偶爾會在原物件位置留下一團較模糊、較霧的區域。

---

## 十、難題分析

本節整理開發過程中觀察到的主要難點，供後續修改參考。

### 1. 2D 補圖品質好，不代表 3D 結果好

2D 生成模型可以補出一張單看很合理的圖，但這張圖放回 3D 後，常出現斷層、重影或破碎。原因是 2D 圖只描述「從這個角度看起來的樣子」，並不包含深度。同一塊補出的區域，放在不同深度都能在該角度產生相同的畫面，但轉到其他角度時，結果完全不同。2D 補圖的品質只能保證在補圖的那個角度正確。

### 2. 單張深度估計的歧義

對補圖重新估計深度時，深度網路只能依據明暗、紋理與常見的形狀規律推測。補出的紋理明暗可能被當成凹凸，同一個物體的延伸可能被判斷成遠景。補圖的尺度也和原場景無關，直接使用會造成整片區域偏遠或偏近。demo v1 把單目深度對齊到畫框邊緣的 SHARP 深度；v2b 改用邊界條件決定絕對深度，只採用補圖的相對形狀；但相對形狀本身仍可能有誤。

### 3. 多視角合併的不一致

每個角度分別補圖、分別估深度時，同一個表面在不同角度得到的深度會有些微差異。這些差異在各自的角度看不出來，但在沒有監督的中間角度，多份結果會互相穿插，形成重影、碎點或閃爍。demo v1 只補一張畫布來避免這個問題；v2b 只用兩個角度補圖，並在融合時約束中間角度，代價是中間角度沒有直接的補圖監督。

### 4. 生成模型會補出不存在的東西

生成模型的目標是讓畫面看起來合理，不是忠於原場景。遮罩旁邊有半個主體時，模型傾向把它補成完整主體，或在空白處再畫一個；prompt 裡出現的名詞，也可能被直接畫出來。prompt 只能降低機率，無法保證。v2b 改用幾何計算限制「哪裡可以畫物件」，從遮罩層面降低發生的機率；但擦掉物件後留下的模糊區塊又可能被延伸成霧，兩者之間需要取捨。

### 5. 上下文品質決定補圖品質

補圖模型高度依賴遮罩邊緣的像素。邊緣模糊、破碎，補出來的內容也會模糊、破碎。遮罩太小會繼承壞的上下文，遮罩太大又會把原本清楚的內容交給模型重畫。遮罩邊界的取捨沒有單一正解。

### 6. 評估指標與視覺感受不一致

0° 重建 PSNR 只反映原角度的品質，看不出大角度的缺陷；大角度沒有真實照片可以比對，難以客觀量化。實際開發中，數值變好但肉眼看起來變差的情況並不少見，判斷仍需依賴多角度的人工檢視。

### 7. 通用性與單張效果的取捨

針對特定照片調整參數或 prompt，通常可以讓那張照片變好，但換一張照片就可能變差。本專案的修正都以「在多種照片上都不變差」為原則，因此單張照片的效果不一定是最佳。

### 8. 運算資源限制

在 16 GB GPU 上，生成模型、SHARP、SAM 與融合無法同時常駐，必須分段載入與釋放。生成模型需要量化（FP8、4-bit）才能放入，解析度與步數也受限。處理時間與品質之間需要取捨：步數更多、解析度更高、補更多角度都能改善結果，但單張時間會成倍增加。
