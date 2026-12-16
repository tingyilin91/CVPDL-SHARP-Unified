# v3：分層場景＋邊界生成（單張照片 → 可自由轉動視角的 3D 高斯場景）

v3（開發代號 L20）延續 `demo_v1/`、`v2b/`。目標相同：讓 SHARP（Apple，*Sharp Monocular View Synthesis in Less Than a Second*，ICLR 2026）由單張照片預測出的 3D 高斯場景，在大角度轉動視角（yaw ±28°、pitch ±12°）時仍然完整、合理。

與前兩版最大的不同：

- 前兩版是先渲染新視角，再逐張補圖。
- v3 先把場景拆成物件層與背景層：
  - **物件後面**的背景，由去除物件後的背景板補上；
  - **畫面外**的邊界，由兩圈外擴生成補上；
  - **物件形狀**由幾何規則維持，例如圓的保持圓、直立的保持直。
- SHARP 只跑一次；所有生成模型都使用 4-bit 量化版本，16 GB 顯示卡可以完整執行。

![pipeline](docs/figures/fig_pipeline.png)

## 結果摘要

![qualitative](docs/figures/fig_qualitative.jpg)

**未覆蓋像素比例**

渲染後累積不透明度 < 0.5 的像素算作未覆蓋（也就是黑洞）。測試照片共 9 張，相機設定與比較頁相同：

| | SHARP | v3 |
| :--- | :---: | :---: |
| yaw ±28°，pitch 0° | 10.6–31.9% | 0.0–4.0% |
| yaw ±16°，pitch 0° | 1.5–15.5% | 0.0–1.7% |
| 全部 15 × 3 個視角平均 | 2.9–18.1% | 0.0–0.8% |

- **0° 視角幾乎不變：** 與 SHARP 的平均 RGB 差異為 0.2–1.2 / 255。機車照片較高（3.3），原因尚未查明。
- **時間**（RTX 5070 Ti 16 GB）：
  - 一張新照片從冷啟動到輸出約 4 分鐘，其中模型載入約 2 分鐘。
  - 同一批次多張照片時，模型只載入一次。

完整的比較、理論、難點與限制請見 [`docs/REPORT_DRAFT.md`](docs/REPORT_DRAFT.md)。

## 快速開始

```bash
cd v3
bash scripts/setup_env.sh                 # 建立 conda 環境 sharp3d（只需一次）
conda activate sharp3d
hf auth login                             # FLUX.1 Fill [dev] 需要先在 Hugging Face 頁面同意授權
bash scripts/download_models.sh           # 下載全部權重到 checkpoints/（約 47 GB）
cp /path/to/photo.jpg input_photos/
bash run_demo.sh                          # 處理 input_photos/ 裡的所有照片
```

也可以直接指定照片：`bash run_demo.sh input_photos/a.jpg input_photos/b.jpg`。同一批照片只載入一次模型。

### 需求

| 項目 | 開發環境 | 說明 |
| :--- | :--- | :--- |
| GPU | RTX 5070 Ti 16 GB（Blackwell） | 生成階段峰值約 12 GB。RTX 50 系列用 FP4 權重，其他 GPU 由下載腳本自動改用 INT4 權重（未實測） |
| 系統 | Ubuntu 24.04（WSL2）、CUDA 12.8 | gsplat 第一次執行會編譯 CUDA 擴充，需要 nvcc |
| Python | 3.13、PyTorch 2.8.0 | nunchaku 的 wheel 必須和 torch／Python 版本相符 |
| 硬碟 | 權重約 47 GB | 中間檔每張約 0.4 GB（`work/`） |

### 權重清單（`scripts/download_models.sh`）

| 模型 | 用途 | 位置 |
| :--- | :--- | :--- |
| SHARP（Apple） | 單張照片 → 3D 高斯 | `checkpoints/sharp_2572gikvuh.pt` |
| Qwen3.5-4B | 場景解析（物件、形狀類別、支撐面） | `checkpoints/qwen3.5-4b/` |
| SAM 2.1 Hiera-L | 物件遮罩 | `checkpoints/sam2.1-hiera-large/` |
| GeoCalib | 重力方向 | `checkpoints/geocalib/`、`third_party/GeoCalib/` |
| LaMa（big-lama） | 遮罩預填 | `checkpoints/big-lama.pt` |
| FLUX.1 Fill [dev]：文字編碼器、VAE | 邊界與側面補圖 | `checkpoints/flux1-fill-dev/`（不含 transformer） |
| FLUX.1 Fill [dev] 4-bit transformer（nunchaku） | 同上 | `checkpoints/nunchaku/nunchaku-flux.1-fill-dev/` |
| Qwen-Image-Edit-2511 4-bit：文字編碼器、VAE | 物件移除背景板 | `checkpoints/qwen-image-edit-2511-4bit/`（不含 transformer） |
| Qwen-Image-Edit-2509 Lightning 4-bit transformer（nunchaku） | 同上 | `checkpoints/nunchaku/nunchaku-qwen-image-edit-2509/` |

`bash scripts/download_models.sh --check` 只列出缺少的項目，不下載。

## 輸出

```
outputs/
  <照片>/scene.ply        3DGS 場景（標準 PLY，可用 SuperSplat 等 3DGS 檢視器開啟）
  <照片>/stats.json       各階段時間與統計
  <照片>/plate.png        物件移除後的背景板
  viewer/index.html       SHARP 與 v3 並排的拖曳比較頁（15 個 yaw × 7 個 pitch）
```

比較頁要用本機伺服器開啟，例如在 `outputs/` 執行 `python -m http.server 8765`，再開 `http://localhost:8765/viewer/index.html`。

## 流程

| 階段 | 做法 | 主要檔案 |
| :--- | :--- | :--- |
| 1. 照片登錄 | 讀 EXIF 旋轉與焦距；沒有 EXIF 時用預設視角 | `l8_layers.intake` |
| 2. 場景解析 | Qwen3.5-4B 列出物件、形狀類別（圓、扁平、細長、直立）、支撐面；每個標籤都要通過幾何檢查才採用 | `l11_parse.py`、`l11_step1.py` |
| 3. 遮罩與相機 | SAM 2.1 取遮罩，GeoCalib 估重力；轉動中心限制在最近內容深度的 1.5 倍以內，相機繞重力軸移動 | `l11_step1.py`、`l11_camera.py` |
| 4. SHARP | 原照片只預測一次，之後所有步驟都在這份高斯上操作 | `l20_base.load_scene` |
| 5. 物件分層 | 轉 25° 時後方會露出的物件才拆層；物件後面被擋住的背景另外分出 | `l20_obj.py` |
| 6. 骨架規則 | 圓形物件的邊緣貼回同一平面；直立物件的軸對齊重力。點只沿自己的視線移動，0° 不變 | `l20_geom.py` |
| 7. 背景板 | Qwen-Image-Edit 移除物件，抬升到物件後方的深度，色調對齊原照片 | `l20_plate4.py`、`l20_obj.py` |
| 8. 背面層與側面 | 物件輪廓的背面補一層；±25° 視角下物件側面露出的區域用 FLUX 補圖 | `l20_gen.py`、`l20_run.py` |
| 9. 邊界擴展 | FLUX Fill 兩圈外擴（1280 px、1536 px），去暗角、協調色調 | `l20_gen.py`、`l20_fp4.py` |
| 10. 邊界抬升 | 外擴畫布交給 SHARP 預測深度，再用深度比例場接回原場景；生成內容的深度不得比真實內容最近處的 0.8 倍更近 | `l20_gen.border_lift` |
| 11. 組裝 | 照片邊緣的溢出點修剪、重新上色、合併各層 | `l20_full.assemble` |

### 常用設定（環境變數）

| 變數 | 預設 | 作用 |
| :--- | :---: | :--- |
| `L20_TAG` | `v3` | `work/fast_ext/l20/` 底下的結果資料夾名稱 |
| `L20_SKEL` | `1` | 骨架規則（圓盤、直立） |
| `L20_UPCUT` | `1` | 被畫框上緣切到、但下端在畫面內的剛體也套用直立規則 |
| `L20_SIDE_YAW` / `L20_SIDE_STRENGTH` | `25` / `0.65` | 側面補圖的視角與重畫強度 |
| `L20_MX`, `L20_MY` / `L20_MX2`, `L20_MY2` | `0.40`, `0.30` / `0.95`, `0.60` | 第一圈與第二圈外擴的寬、高比例 |
| `L20_BORDER_ZMIN` | `0.8` | 生成內容的深度下限（相對於照片內容最近處） |
| `L20_DEVIG` / `L20_VIG_FLOOR` | `1` / `0.3` | 去除外擴邊緣的暗角 |
| `L20_FBCACHE` | `0.12` | FLUX 的 first-block cache 門檻（0 為關閉） |
| `L20_RESID` | `0` | 選用的殘洞補圖：極端視角的剩餘黑洞再補一次，每張多 70–100 秒 |

## 已知限制

- **物件內部的深度撕裂：** 例如狗的下巴、馬的身體。這來自 SHARP 本身的深度，v3 沒有補出被拍攝範圍以外的動物身體。
- **沒有生成物件的背面或另一側：** 例如車子的另一側與車頂。
- **被遮住的部件沒有補完：** 例如水車的管子下段被外殼擋住，轉動後看起來和外殼分離。
- **多部件物件不套用直立規則：** 例如鳥居，柱子在大角度時略有彎曲、邊緣破碎。
- **背景板偶爾補出不存在的通道：** 例如貓雕像後方。
- **外擴邊界的清晰度受 SHARP 輸入解析度限制：** 外圈比原照片柔。

## 與 v2b 的差異

| | v2b | v3 |
| :--- | :--- | :--- |
| 補圖單位 | 每個新視角整張補 | 背景板（物件後方）＋外擴邊界＋側面，各補一次 |
| SHARP 呼叫 | 每個補圖視角各一次 | 原照片一次，外擴畫布各一次 |
| 物件形狀 | 直線拉直、附著部件錨定 | 分層後，圓盤與直立規則只動物件本身 |
| 生成模型 | FLUX.1 Fill bf16/FP8，44 步 | FLUX.1 Fill 4-bit＋cache，Qwen-Image-Edit Lightning 4-bit |
| ±28° 黑洞（有 v2b 結果的 6 張，各取最差視角） | 17.0–43.8% | 0.0–3.6% |
| 單張時間 | 約 4 分鐘＋模型載入 | 約 2 分鐘＋模型載入 |

## 目錄

```
v3/
  run_demo.sh              一鍵執行
  requirements.txt
  scripts/setup_env.sh     建立環境
  scripts/download_models.sh
  src/run_v3.py            主流程入口
  src/export.py            匯出到 outputs/ 並產生比較頁
  src/core/                流程實際使用的模組（見 src/core/README.md）
  docs/REPORT_DRAFT.md     完整報告草稿：方法、理論、比較、限制、未來方向
  docs/report/index.html   報告草稿的網頁版
  docs/figures/            報告用圖
  docs/metrics.json        未覆蓋比例與 0° 差異的原始數據
  input_photos/  outputs/
```

## 授權

本專案的程式碼只包含流程與規則。所有模型權重都從原始來源下載，並依各自的授權使用，請參考各模型頁面。其中 FLUX.1 [dev] 採用非商用授權。
