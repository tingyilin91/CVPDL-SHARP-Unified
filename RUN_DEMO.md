# SHARP_DEMO 步驟（`--bg-mode layered`）執行說明

分支 `demo-steps` 把 demo 的 8 步加進統一 pipeline，現有 Stage 0–3 不變（預設仍是 `--bg-mode recursive`）。

## 1. 套用
```bash
# 在 CVPDL-SHARP-Unified 的 clone 裡
git fetch /path/to/demo-steps.bundle demo-steps:demo-steps && git checkout demo-steps
# 或：git am demo-steps.patch
```

## 2. 額外安裝（只裝你要用的）
```bash
pip install pytest
pip install "transformers>=4.57" accelerate            # Qwen3.5-4B（第 2 步）、Depth Anything v2
pip install "git+https://github.com/facebookresearch/sam2.git"   # SAM 2.1（第 2 步）
pip install "diffusers>=0.30" sentencepiece protobuf   # FLUX.1 Fill dev（第 7 步，需在 HF 同意授權並 huggingface-cli login）
pip install simple-lama-inpainting                     # LaMa 打底（沒有就自動用 Telea）
pip install "git+https://github.com/cvg/GeoCalib"      # 重力方向（沒有就退回相機 y 軸）
```

## 3. 先跑 CPU 測試（不需要 GPU、不需要模型）
```bash
python -m pytest tests -q
```

## 4. 單張圖片（demo 設定）
```bash
python run_unified_pipeline.py --image path/to/photo.jpg --preset demo -o outputs/photo_demo
```
`--preset demo` = `--no-fg --bg-mode layered --orbit-deg 12 --demo-yaw-range 12`（明確給的參數優先）。
輸出在 `outputs/photo_demo/stage2_layered/`：
- `scene_layout.json`、`scene_masks.npz`：第 2 步結果，可以手改後重跑（加 `--reparse` 才會重新讀圖）
- `vlm_reply.txt`：Qwen 原始回答
- `inpaint_A_outpaint.png`、`inpaint_B_object_removed.png`、`revealed_mask.png`、`object_mask.png`
- `layered_report.json`：每步的數字（移動點數、切斷點數、露出像素、外擴寬度、種子分數、新增點數、標籤統計）

## 5. 消融開關
| 開關 | 關掉時 |
|---|---|
| `--parse rembg` | 第 2 步改用 rembg 單一前景 |
| `--no-shape-depth` | 不修形狀深度 |
| `--no-far-field` | 天空/遠山不推遠 |
| `--orbit-axis camera` | 繞相機 y 軸（不用 GeoCalib） |
| `--no-cut-rubber-sheet` | 不切橡皮膜 |
| `--no-back-layer` / `--no-outpaint` | 不補物體背後 / 畫框外 |
| `--flux-seeds 0` | 只跑一個種子 |
| `--no-gen-color-fix`、`--no-depth-prior`、`--prefill telea` | 對應的小步驟 |
| `--bg-mode recursive` | 改回補圖後重跑 SHARP（「重跑 SHARP vs 後方深度」消融） |
| `--enable-fg` | 加上 Stage 1 物體背面補全（大角度選配） |

## 6. WildRGB-D 評測（加小角度與 demo 欄）
```bash
python eval_wildrgbd_unified.py --scenes 10 --methods sharp,demo,unified \
  --target-angles 5,10,12,15,30,45,60,90,120 --renderer gsplat -o outputs/eval_demo
```
- 小於 15° 的目標角度容許誤差是 30%（最少 1°），且不會選到輸入影格本身。
- `results.json` 已有的場景會被跳過，加新方法時請換新的輸出資料夾。
- 只比 demo 消融可用 `--methods sharp,demo` 搭配上面的開關，各開一個輸出資料夾。

## 7. 還沒驗證的地方（雲端沒有 GPU）
- CPU 測試涵蓋第 2–8 步的幾何與流程（假 SHARP / 假 VLM / 假 FLUX）；接 SHARP、gsplat 與真模型的程式只確認過能編譯。
- 預設模型 ID `Qwen/Qwen3.5-4B` 照 demo 說明填的；若 HF 上名稱不同，用 `--vlm-model` 改。
- GeoCalib 的回傳欄位依版本可能不同；讀不到時會記 warning 並退回相機 y 軸，不會中斷。
- layered 模式不跑 Stage 3 gsplat 微調（demo 是直接合併）。
- 長直線拉直（第 3 步的一部分）還沒做。
