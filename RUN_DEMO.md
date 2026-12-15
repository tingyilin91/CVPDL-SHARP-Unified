# SHARP_DEMO 步驟（`--bg-mode layered`）執行說明

分支 `demo-steps` 把 demo 的 8 步加進統一 pipeline，現有 Stage 0–3 不變（預設仍是 `--bg-mode recursive`）。
8 GB 顯卡（例如 RTX 3070 Laptop）用 `--preset demo-8gb`；16 GB 以上用 `--preset demo`。

## 0. 新電腦需求（估計）
| 項目 | 需求 |
|---|---|
| 顯卡 | NVIDIA，8 GB 以上，裝好最新驅動 |
| RAM | 16 GB 以上；32 GB 較穩（T5 在 CPU 上編碼 prompt 約用 10 GB） |
| 硬碟 | 約 45 GB：環境約 8 GB、SHARP 約 2.5 GB、Qwen3.5-4B 約 10 GB、SAM 2.1 約 1 GB、FLUX GGUF Q3/Q4 各 5–7 GB、FLUX 的 T5+CLIP+VAE 約 10 GB |
| Hugging Face | 在 black-forest-labs/FLUX.1-Fill-dev 頁面同意授權（你本人），新電腦上 `huggingface-cli login` |

FLUX 主體在 8 GB 版用 GGUF（YarvixPA/FLUX.1-Fill-dev-gguf），不會下載 24 GB 的 bf16 主體。

## 1. 取得程式（Windows PowerShell）
```powershell
cd C:\Users\james\Documents\Master
# 還沒 clone 才需要這行
git clone https://github.com/tingyilin91/CVPDL-SHARP-Unified
cd CVPDL-SHARP-Unified
git fetch C:\path\to\demo-steps.bundle demo-steps:demo-steps   # bundle 下載到哪就填哪
git checkout demo-steps
# 或在 main 上：git am C:\path\to\demo-steps.patch
```
已經有舊版 demo-steps 分支（第一次的 bundle）時，用 `git fetch ... demo-steps:demo-steps --force` 覆蓋。

## 2. 建環境
```powershell
conda create -n sharp python=3.13 -y
conda activate sharp
# 先裝 apple/ml-sharp（含 CUDA 版 PyTorch 與 gsplat），照它 README：
git clone https://github.com/apple/ml-sharp ..\ml-sharp
pip install -r ..\ml-sharp\requirements.txt
sharp --help                       # 確認 ml-sharp 裝好
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 本專案與 demo 步驟
pip install -r requirements.txt    # 含 diffusers>=0.32、gguf、bitsandbytes、sentencepiece
pip install "transformers>=4.57" accelerate pytest
pip install "git+https://github.com/facebookresearch/sam2.git"   # SAM 2.1
pip install simple-lama-inpainting                               # 選配：LaMa 打底（沒有就用 Telea）
pip install "git+https://github.com/cvg/GeoCalib"                # 選配：重力方向（沒有就用相機 y 軸）
huggingface-cli login
```
Qwen3.5 需要很新的 transformers；若載入失敗，改裝 `pip install git+https://github.com/huggingface/transformers`。

## 3. 先跑 CPU 測試（不需要 GPU、不需要模型）
```powershell
python -m pytest tests -q
```
應該是 52 passed。

## 4. 單張圖片
```powershell
# 8 GB 顯卡
python run_unified_pipeline.py --image path\to\photo.jpg --preset demo-8gb -o outputs\photo_8gb
# 16 GB 以上
python run_unified_pipeline.py --image path\to\photo.jpg --preset demo -o outputs\photo_demo
```
- `--preset demo` = `--no-fg --bg-mode layered --orbit-deg 12 --demo-yaw-range 12`
- `--preset demo-8gb` 另加 `--vlm-quant 4bit --flux-max-side 768`（明確給的參數優先）
- 兩者都會在第 2 步前把 SHARP 移回 CPU（`--keep-sharp` 可關），同一時間 GPU 上只有一個大模型。
- FLUX 主體 `--flux-quant auto` 依載入時的剩餘顯存挑：bf16 → Q8_0 → Q5_K_S → Q4_K_S → Q3_K_S；
  8 GB 筆電在 768 邊長下多半會挑 Q3_K_S。想試 Q4：`--flux-quant Q4_K_S`（放不下時會改成逐層 offload，很慢）。
- 第一次跑會下載所有權重；之後可設 `$env:HF_HUB_OFFLINE=1`。

輸出在 `outputs\...\stage2_layered\`：
- `vram_report.json`：**每步峰值顯存**、失敗在哪一步、FLUX 用了哪個量化、模型上下卡順序。出錯先看這個。
- `..\stage0_vram.json`：Stage 0 SHARP 峰值顯存
- `scene_layout.json`、`scene_masks.npz`：第 2 步結果，可手改後重跑（加 `--reparse` 才會重新讀圖）
- `vlm_reply.txt`：Qwen 原始回答（解析失敗也會留下）
- `inpaint_A_outpaint.png`、`inpaint_B_object_removed.png`、`revealed_mask.png`、`object_mask.png`
- `layered_report.json`：每步的數字與 `vram` 欄

Windows 注意：NVIDIA 驅動可能在顯存不夠時偷用系統記憶體（工作管理員的「共用 GPU 記憶體」上升），
這時不會 OOM 但會非常慢。若第 7 步異常慢，看 `vram_report.json` 的峰值是否接近 8 GB，改用 Q3_K_S 或降 `--flux-max-side 640`。

## 5. 消融開關
| 開關 | 關掉時 |
|---|---|
| `--parse rembg` | 第 2 步改用 rembg 單一前景 |
| `--no-shape-depth` | 不修形狀深度 |
| `--no-far-field` | 天空/遠山不推遠 |
| `--orbit-axis camera` | 繞相機 y 軸（不用 GeoCalib） |
| `--no-cut-rubber-sheet` | 不切橡皮膜 |
| `--no-back-layer` / `--no-outpaint` | 不補物體背後 / 畫框外 |
| `--flux-seeds 0` | 只跑一個種子（省一半第 7 步時間） |
| `--no-gen-color-fix`、`--no-depth-prior`、`--prefill telea` | 對應的小步驟 |
| `--bg-mode recursive` | 改回補圖後重跑 SHARP（「重跑 SHARP vs 後方深度」消融） |
| `--enable-fg` | 加上 Stage 1 物體背面補全（大角度選配；8 GB 未驗證） |

## 6. WildRGB-D 評測（加小角度與 demo 欄）
```powershell
python eval_wildrgbd_unified.py --scenes 10 --methods sharp,demo --preset demo-8gb `
  --target-angles 5,10,12,15,30,45,60,90,120 --renderer gsplat -o outputs\eval_demo_8gb
```
- 小於 15° 的目標角度容許誤差是 30%（最少 1°），且不會選到輸入影格本身。
- `results.json` 已有的場景會被跳過，加新方法時請換新的輸出資料夾。

## 7. 還沒驗證的地方（雲端沒有 GPU）
- CPU 測試涵蓋第 2–8 步的幾何與流程、顯存工具（量化選擇、模型輪替、峰值紀錄、prompt 快取）與 preset；
  接 SHARP、gsplat 與真模型的程式只確認過能編譯。
- 5070 Ti 實跑發現並已修正：Qwen3.5 思考輸出 + 重複 JSON 的解析、20 萬點平面擬合的 SVD 記憶體。
- 第 7 步的估計：FLUX activations 依畫布面積估算；實際以 `vram_report.json` 為準。
- `enable_sequential_cpu_offload` 搭配 GGUF 主體沒驗證過；只在剩餘顯存連 Q3 都放不下時才會用到。
- Qwen 4-bit 的標籤品質未和 bf16 比較過；有問題可先用 16 GB 電腦跑一次存 `scene_layout.json`，再帶到筆電用快取。
- GeoCalib 的回傳欄位依版本可能不同；讀不到時退回相機 y 軸，不會中斷。
- layered 模式不跑 Stage 3 gsplat 微調；長直線拉直還沒做。
