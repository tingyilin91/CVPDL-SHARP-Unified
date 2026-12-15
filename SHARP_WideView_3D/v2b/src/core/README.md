# src/core — v2b 的底層函式庫

這個資料夾放的是 v2b（開發代號 L19；`src/stage0_prepare.py`、`src/l19_gen_ab.py`、`src/l19_final.py`）在執行時實際載入的模組。內容包含：

- SHARP 包裝與渲染
- 深度幾何、相機與重力估計
- VLM 解析、SAM 遮罩、LaMa 預填與 FLUX 載入
- 3DGS 融合

收錄方式：在新照片上完整跑一次 Stage 0 + L19，記錄實際被 import 的模組後複製進來。

- **不要直接執行這些檔案。** 請從 `run_demo.sh` 或 `src/` 底下的三個入口腳本執行。唯一的例外是 FLUX 權重轉換：`python src/core/flux1_fill.py convert`。
- 檔名沿用開發時的模組名稱。程式註解中可能留有開發時的說明，不影響執行。
- 檔案中與 v2b 無關的函式（舊版流程的 `main()` 等）保留原狀，v2b 不會呼叫它們。
- 所有路徑都以專案根目錄為基準：
  - 權重：`checkpoints/`
  - 中間快取：`work/`
  - 照片登錄：`data/`
