# SHARP 單張照片轉 3D：大角度自由視角（v3）

本專案以 Apple **SHARP**（*Sharp Monocular View Synthesis in Less Than a Second*，ICLR 2026；`ml-sharp`）為核心。SHARP 可以從單張照片預測出 3D Gaussian Splatting 場景，但相機轉動較大角度時，會露出原照片沒拍到的區域：物體背後、畫框外側、深度斷崖的邊緣，畫面因此出現黑洞與拉絲。

**v3** 先把場景拆成物件層與背景層，再用 2D 生成模型只補 SHARP 看不到的部分，最後把補出的內容放回同一個 3D 場景。輸出的場景可以左右轉 ±28°、上下轉 ±12°，照片本身看得到的部分仍以 SHARP 的結果為主。

![架構](v3/docs/figures/fig_architecture.png)

- 只輸入一張照片，全程自動，所有照片使用同一組參數。
- SHARP 使用官方權重與官方程式，原照片只預測一次。
- 所有生成模型都使用 4-bit 量化版本，16 GB 顯示卡可以完整執行。
- 輸出標準 3DGS 檔 `scene.ply`，以及可在瀏覽器拖曳轉動的比較頁。

---

## 結果

![結果](v3/docs/figures/fig_qualitative.jpg)

**未覆蓋像素比例**（渲染後累積不透明度 < 0.5 的像素，也就是黑洞；測試照片 9 張，SHARP 與 v3 使用相同的相機路徑）

| | SHARP | v3 |
| :--- | :---: | :---: |
| yaw ±28°，pitch 0° | 10.6–31.9% | 0.0–4.0% |
| yaw ±16°，pitch 0° | 1.5–15.5% | 0.0–1.7% |
| 全部 15 × 3 個視角平均 | 2.9–18.1% | 0.0–0.8% |

- **原視角（0°）幾乎不變：** 與 SHARP 的平均 RGB 差異為 0.2–1.2 / 255。
- **時間**（RTX 5070 Ti 16 GB）：一張新照片從冷啟動到輸出約 4 分鐘，其中模型載入約 2 分鐘；同一批次多張照片時，模型只載入一次。

完整的方法、比較、難點與限制請見 [`v3/docs/REPORT_DRAFT.md`](v3/docs/REPORT_DRAFT.md)。

---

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

- 也可以直接指定照片：`bash run_demo.sh input_photos/a.jpg input_photos/b.jpg`。
- 輸出在 `v3/outputs/<照片>/scene.ply`，比較頁在 `v3/outputs/viewer/index.html`（需用本機伺服器開啟，見 [`v3/README.md`](v3/README.md#輸出)）。
- 硬體需求、權重清單與常用設定請見 [`v3/README.md`](v3/README.md)。

---

## 方法概要

| 步驟 | 做法 |
| :--- | :--- |
| 1. 場景解析 | 視覺語言模型（Qwen3.5-4B）列出物件、形狀類別與支撐面；每個標籤都要通過幾何檢查才採用 |
| 2. 遮罩與相機 | SAM 2.1 取物件遮罩，GeoCalib 估重力方向；相機繞重力軸轉動，轉動中心不超過最近內容深度的 1.5 倍 |
| 3. SHARP | 原照片預測一次，之後所有步驟都在這份 3D 高斯上操作 |
| 4. 物件分層與形狀規則 | 大角度時會露出後方的物件才拆成獨立一層；圓形物件的邊緣貼回同一平面，直立物件的軸對齊重力 |
| 5. 背景板 | Qwen-Image-Edit 移除物件，補出物件後方的背景，抬升到物件後方的深度 |
| 6. 背面層與側面 | 物件輪廓的背面補一層；大角度時物件側面露出的區域用 FLUX.1 Fill 補圖 |
| 7. 邊界擴展 | FLUX.1 Fill 把照片往外擴兩圈，再交給 SHARP 預測深度，用深度比例場接回原場景 |
| 8. 組裝 | 修剪照片邊緣的溢出點、統一色調、合併各層 |

各步驟對應的程式檔案與設定請見 [`v3/README.md`](v3/README.md#流程)。

---

## 專案結構

```text
SHARP_WideView_3D/
├── README.md                        # 本文件（以 v3 為主）
├── v3/                              # 最新版
│   ├── README.md                    # 安裝、權重、流程、設定、限制
│   ├── run_demo.sh                  # 一鍵執行
│   ├── scripts/                     # 建立環境、下載權重
│   ├── src/                         # 主流程（run_v3.py）、匯出（export.py）、模組（core/）
│   └── docs/                        # 報告草稿（含網頁版）、圖表、數據
├── OLDER_VERSIONS.md                # 舊版 demo v1 與 v2b 的完整說明
├── EXPERIMENT_HISTORY.md            # 版本演進大綱（文字紀錄）
├── SHARP_versions_comparison.html   # 版本比較頁：SHARP、demo v1、v2b、v3 同步轉動
├── demo_v1/                         # 舊版 demo v1
└── v2b/                             # 舊版 v2b
```

模型權重、第三方原始碼與執行時產生的中間檔不在版本控制內，由各版本的腳本下載或在執行時產生。

---

## 版本

| 版本 | 角度 | 補出的內容怎麼變成 3D | 單張時間 |
| :--- | :--- | :--- | :---: |
| **[`v3/`](v3/)（最新版）** | 左右 ±28°、上下 ±12° | 一次 SHARP 拆成物件層與背景層；背景板、兩圈外擴與側面補圖，以深度比例場接回 | 約 2 分鐘＋模型載入 |
| [`v2b/`](v2b/) | 左右 ±16°（viewer 另有上下 ±6°） | 深度焊接後注入 SHARP，再做 3D 融合 | 約 4 分鐘 |
| [`demo_v1/`](demo_v1/) | 左右 ±12° | 每個補出像素直接放一顆 Gaussian，和 SHARP 的點合併 | 約 3～5 分鐘 |

三個版本與 SHARP 原版的逐張比較見 [`SHARP_versions_comparison.html`](SHARP_versions_comparison.html)：11 張照片，四個 3D 欄位沿同一條相機弧線同步轉動（±12°），每張都是各版本用預設設定跑一次的結果，沒有挑選或後製。下載後直接用瀏覽器開啟即可。

舊版的說明見 [`OLDER_VERSIONS.md`](OLDER_VERSIONS.md)，版本演進與放棄的方向見 [`EXPERIMENT_HISTORY.md`](EXPERIMENT_HISTORY.md)。

---

## 已知限制（v3）

- **物件內部的深度撕裂：** 例如狗的下巴、馬的身體。這來自 SHARP 本身的深度，v3 沒有補出拍攝範圍以外的動物身體。
- **沒有生成物件的背面或另一側：** 例如車子的另一側與車頂。
- **被遮住的部件沒有補完：** 例如水車的管子下段被外殼擋住，轉動後看起來和外殼分離。
- **多部件物件不套用直立規則：** 例如鳥居，柱子在大角度時略有彎曲、邊緣破碎。
- **背景板偶爾補出不存在的通道：** 例如貓雕像後方。
- **外擴邊界比原照片柔：** 清晰度受 SHARP 輸入解析度限制。

---

## 授權

本專案的程式碼只包含流程與規則。所有模型權重都從原始來源下載，並依各自的授權使用，請參考各模型頁面。其中 FLUX.1 [dev] 採用非商用授權。
