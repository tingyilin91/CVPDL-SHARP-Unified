# SHARP_DEMO 步驟（`--bg-mode layered`）執行說明

分支 `demo-steps` 把 demo 的 8 步加進統一 pipeline，現有 Stage 0–3 不變（預設仍是 `--bg-mode recursive`）。
8 GB 顯卡（例如 RTX 3070 Laptop）用 `--preset demo-8gb`；16 GB 以上用 `--preset demo`。
只補 SHARP 缺的地方、SHARP 的點完全不動：`--preset demo-8gb-min`（見第 4b 節）。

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

### 2b. Windows 筆電實跑時需要的設定（RTX 3070 Laptop，2026-12-15）
- **triton**：Windows 沒有 triton，新版 transformers 會去抓 hub kernel 而失敗。每次跑之前設
  `$env:USE_HUB_KERNELS="NO"`。
- **gsplat 要現場編譯 CUDA**：要在 VS 2022 的 x64 環境、CUDA 12.6 下執行，否則編譯失敗。
  在 PowerShell 用 cmd 包一層（VS 版本與路徑依你的安裝調整）：
  ```powershell
  cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6" && set USE_HUB_KERNELS=NO && python run_unified_pipeline.py ...'
  ```
- **gsplat 1.5.3 的 MSVC 旗標**：`<conda env>\Lib\site-packages\gsplat\cuda\_backend.py` 約第 177 行的
  `-Wno-attributes` 是 gcc 專用，MSVC 不認得。把它改成 `/O2` 再編譯（你的筆電環境已經改好，換新環境才需要再改一次）。
- **LaMa**：`pip install simple-lama-inpainting --no-deps`，避免它改動已裝好的 torch 等套件。

## 3. 先跑 CPU 測試（不需要 GPU、不需要模型）
```powershell
python -m pytest tests -q
```
應該是 93 passed。

## 4. 單張圖片
```powershell
# 8 GB 顯卡
python run_unified_pipeline.py --image path\to\photo.jpg --preset demo-8gb -o outputs\photo_8gb
# 16 GB 以上
python run_unified_pipeline.py --image path\to\photo.jpg --preset demo -o outputs\photo_demo
```
- `--preset demo` = `--no-fg --bg-mode layered --orbit-deg 12 --demo-yaw-range 12`
- `--preset demo-8gb` 另加 `--vlm-quant 4bit --flux-max-side 768 --remove-with lama`（明確給的參數優先）。
  移除物件（B 版）用 LaMa，FLUX 只補畫框外：筆電上 FLUX 在杯子的位置畫出新的花瓶。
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

破圖診斷（預設會輸出）：
- `holes_yaw-12.png`、`holes_yaw+12.png`：轉到兩端時沒有任何點蓋到的像素（白色）。數字在
  `layered_report.json` 的 `holes_px`。這是簡化的點渲染，gsplat 的點比較大，實際破洞會更少。
- `rubber_cut.png`：第 5 步切開的點在原圖的位置。
- `edge_band.png`：物件遮罩以外、深度斷層近側會被補背景的帶狀區域；`inpaint_B_mask.png` 是實際交給 FLUX 的遮罩。
- `layered_report.json`：`layer_B.n_lifted` 應等於 `revealed_px`、`n_dedup_dropped` 應為 0；`edge_band` 有帶寬與露出像素數。
- `coverage_SHARP_yaw±12.png`、`coverage_ours_yaw±12.png`、`coverage_gsplat.json`：用 gsplat 實際渲染兩端的
  alpha（黑 = 沒畫到），`low_alpha_px` 是 alpha<0.5 的像素數。比 `holes_yaw*.png` 可信。
- 影片多一欄 **filled only (tag 3)**：只畫生成的點，看補層到底補在哪裡。影片也改成沿第 6 步預測用的同一條重力軸路徑。

## 4b. 最小改動模式 `--preset demo-8gb-min`
```powershell
python run_unified_pipeline.py --image path\to\photo.jpg --preset demo-8gb-min -o outputs\photo_min
```
- SHARP 的高斯點一個都不刪、不切、不移；只「加」兩種點（tag 3）：
  1. 畫框外：FLUX 只補邊框外一圈，深度在 inverse depth 上平滑（`--outpaint-smooth-px 7`）並往後推 2%（`--outpaint-depth-bias 0.02`）。
  2. 深度斷層：只在斷層的近側畫 10–20 px 的細帶（寬度依 ±12° 的視差決定），顏色只從背景側往帶內擴散
     （`--seam-color background`，不用模型；`remover` 是舊的 LaMa 補帶，會補出前景色而在轉動時變成殘影），
     深度取附近背景平滑後再往後推 2%，所以 0° 時被 SHARP 的前景擋住。不移除整個物件。
- 斷層只認真正的跳變：先對深度做 5×5 中位數濾波（去掉從後面透出的單顆點），再要求 3×3 視窗內深度比 > 1.1
  （`--seam-jump-ratio`）、inverse depth 在那裡彎折，而且 9×9 內至少 15 個候選（斷層是線，雜訊是點）。
  平面和斜面（例如桌面）的 inverse depth 是線性的，不會被當成斷層。每條斷層的細帶寬度依它自己的視差，最多 20 px。
- 診斷圖：`seam_edges.png`（偵測到的斷層）、`seam_band_raw.png`（過濾前的細帶）、`seam_depth_mm.png`（16-bit 深度，mm）。
- 畫框外的點在 SHARP 邊緣半透明處縮小或略過（`--outpaint-edge-guard`），`layer_A.zero_view_est` 是估計的 0° 外溢像素。
- `seam.color_check`：細帶點平均顏色與附近背景（`d_to_bg`）、與它蓋住的物體（`d_to_fg`）的 RGB 距離；
  `d_to_bg` 小、`d_to_fg` 大就表示細帶是背景色，不會變成杯子殘影。
  取色離深度斷層至少 6 px（`seam_ref_backoff_px`），並避開物件遮罩外擴 6 px（`seam_ref_mask_px`，SHARP 的深度斷層和顏色輪廓可能差 3–5 px）。
  顏色從過濾前的原始細帶傳過去，所以 0° 過濾後留在物體內側的點也拿得到背景色；傳不到的點直接丟掉（`seam.n_unreached`），不再沿用原圖顏色。
  `summary.txt` 的 `seam colour ref` 一行印 `ref_px`、`colour_ref_px`、`n_unreached`。
- v6：
  - A：細帶顏色改用 LaMa 生成的背景（遮掉物件外擴 6 px 和細帶，`--seam-color generated`），細帶點大小不超過旁邊 SHARP 背景點（`--seam-scale-mult 1.0 --seam-scale-match`）。
  - B：刪掉兩種會變點狀拉絲的 SHARP 點（`--streak-remove`）：深度斷層間隙裡、或沿深度拉長跨過間隙的點，只刪 0° 被前面不透明點完全擋住的；以及整個足跡都在畫框外的點。`layered_report.json` 的 `streaks` 記數量，`streaks_removed.png` 是位置。
  - C：同一次跑出三個版本（`--compare-variants`）：`no_seam`（只補畫框外）、`A_only`、`A_B`。影片是 SHARP 加這三個並排；`coverage_gsplat.json` 的 `variants` 和 `summary.txt` 每個版本一行：±12° 低 alpha、0° 變動、深度斷層附近和畫框邊條的拉絲指標（`hf`＝灰階 Laplacian 平均，越低越平滑；`holes`＝alpha<0.5 的像素）。最終 .ply 是 `A_B`（v7 起改成 `final`）。
- v7（`demo-8gb-min` 預設）：細帶點只留在「沒有細帶點時軌道上（±4/8/12°）會破洞」的地方（`--seam-target`，`--no-seam-target` 回到 v6 全部細帶點）。
  v6 筆電結果：A 與 A+B 的 +12° 邊條破洞都是 186，所以刪畫框外的點沒有開洞；no seam 多出的 113 px 是細帶點補的，但細帶點也在木塞上畫出深灰色勾狀色塊（那裡本來沒破洞）。
  破洞用 numpy 算總不透明度（`demo_steps/alpha_render.py`，與 gsplat 一樣 EWA 投影加 0.3 px² 抗鋸齒，總 alpha 與混合順序無關），`layered_report.json` 的 `seam_target` 記留下幾個點。
  比較版本多了 `B_only`（刪拉絲、不補細帶）和 `final`（B_only 加只在破洞的細帶點）；影片只放 SHARP 和 final；`.ply` 是 `final`。
  `coverage_gsplat.json` 的 `hole_location` 與 `summary.txt` 的 `holes vs A_B` 一行：細帶補掉的破洞在畫框哪一邊、刪拉絲開了幾個洞、final 比 A_B 多幾個洞；`holes_closed_by_seam_yaw±12.png` 白＝細帶補的、紅＝final 沒補到的。
- 細帶占畫面超過 30%（`--seam-max-frac`，杯子照片斷層正確時是 21%）時，`layered_report.json` 的 `warnings` 會記一筆。
- 0° 不透出：細帶點只放在 SHARP 自己的點在前面累積不透明度 ≥ 0.998 的地方（`--seam-min-alpha`，含周圍 3 px），
  `seam.zero_view_est` 是估計的 0° 受影響像素；`layer_A.border_soft_px` 是畫框邊 2 px 內 SHARP 半透明的像素
  （畫框外的點可能從那裡透出）。實測的 `zero_view_diff` 另外分成 `changed_px_border`、`changed_px_seam`、`changed_px_other`。
- 生成點的大小 = 像素足跡 ×1.5（`--gen-scale-mult 1.5`），點和點之間不會裂開。
- 等於 `demo-8gb` 再加：`--no-shape-depth --no-far-field --no-cut-rubber-sheet --no-back-layer --no-edge-band --seam-fill`。
- 新輸出：`seam_band.png`（細帶位置）、`inpaint_seam.png`（LaMa 補完的圖）、`layered_report.json` 的 `seam`
  （`width_px`、`band_px`、`n_lifted`）、`coverage_gsplat.json` 的 `zero_view_diff`（0° 時和 SHARP 的差，應為 0）、`zero_view_diff.png`。
- 一鍵執行（筆電，Anaconda Prompt、`conda activate sharp`、cd 到 repo）：`scripts\run_min_cup.cmd`。
  先設好 VS 2022 x64（依序試 Program Files 與 Program Files (x86) 下的 Community/Professional/Enterprise/BuildTools，找不到 `cl.exe` 就停）與 CUDA 12.6（找不到 `nvcc.exe` 就停）、`USE_HUB_KERNELS=NO`，
  再跑 pytest、複製 `outputs\teaser_cup_8gb_lama` 的場景快取、跑杯子到 `outputs\teaser_cup_8gb_min7`，
  最後只印精簡結果並存成 `summary.txt`。
- 限制：SHARP 輪廓半透明的地方不補點，所以 ±12° 時輪廓旁可能留幾個像素的細縫。細帶最寬 20 px，前後深度差很大（±12° 視差超過 20 px）的地方仍可能有細縫。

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
| `--dedup-generated` | 生成點和 SHARP 點做 3% 去重（舊行為，會在物體邊緣破洞） |
| `--remove-with flux` | 移除物件也用 FLUX（16 GB `--preset demo` 的預設） |
| `--lift-revealed-only` | 只在預測會露出的像素放點（舊行為，會出現條紋） |
| `--no-edge-band` | 只補物件遮罩背後（舊行為） |
| `--seam-fill` | 只在深度斷層近側補 10–20 px 細帶（`demo-8gb-min` 預設開） |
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

### 6b. 小角度評測：SHARP vs 最小模式 final（筆電一鍵）
```bat
scripts\run_eval_wild.cmd
```
- 場景 `scene_016`–`scene_025`、目標角度 5/12/30°（檔頭 `SCENES`、`ANGLES` 可改）；每個目標角度選最接近的 GT 影格，表上印實際角度。
- 場景名會對照 cup 的 val 清單（排除 hand 場景，結尾比對，跟 `eval_wildrgbd_unified.py` 一樣）換成 zip 裡的全名（例如 `scenes/scene_016`），開頭會印出對應全名、在 val 清單的位置，以及是否等於 `--scenes 10` 取的前 10 個；不在清單裡的場景列為 missing，不算錯誤。`SCENES=first:10` 可直接取前 10 個 val 場景。
- 2026-12-16 起表上有三列：SHARP、final、final+dedup（同一最小模式加 `--dedup-generated`，沿用 final 的場景解析）。摘要先印全畫面表，再印「共同覆蓋區」表（只算 SHARP 和 final 都有畫面的像素；LPIPS/DISTS 在區外貼 GT，PSNR 只算區內），最後一行是去重丟掉的生成點數。已跑完的場景會用快取的 SHARP/final 重新評分，只多跑去重那一次。失敗訊息會附上出錯的檔案與行號。
- 資料：`DATA=data\wildrgbd`（同 `eval_wildrgbd_unified.py` 的預設）；缺的影格用 range request 從 Hugging Face 抓，不下載整包。
- 指標：全畫面 LPIPS、DISTS（主）、PSNR（次）與 coverage；`results.json` 另存物件遮罩範圍的分數。repo 沒有「GT 有效區域」遮罩，所以沒有那一欄。
- 一次跑一個場景；每個場景的 SHARP 與 final `.ply` 都存起來，`results.json` 每跑完一個場景就存。當掉後再跑同一個指令會跳過完成的場景；某場景出錯會記在 `errors.json`、繼續下一個，下次重跑。
- 輸出（`outputs\eval_wild_min`）：`eval_summary.txt`（每場景×角度×方法一行，再來每個角度的平均±標準差與 final−SHARP 配對差），`<scene>_pm12.jpg`（SHARP/final 在 ±12°），`<scene>_gt_compare.jpg`（GT/SHARP/final）。

### 6c. 提案補充（2026-12-16，筆電一鍵）
```bat
scripts\run_proposal_extras.cmd
```
需要先跑過 6b（讀它快取的 `.ply`）。兩件事：
- **重新評分（不重新生成）**：`eval_wild_min.py --rescore` 用快取的 SHARP / final / final+dedup，在 GT 影格原解析度算分（原本會縮到長邊 512），多 SSIM 欄，再多一張「新露出區」表（final 有畫面、SHARP 是破洞的像素，對 GT 比；PSNR 只算區內，LPIPS/DISTS/SSIM 在區外貼 GT，所以差距會隨區域大小變大）。輸出 `results_fullres.json`、`errors_fullres.json`、`eval_summary_fullres.txt`；原本的 `results.json` 與 `eval_summary.txt` 不動。
- **SHARP_DEMO 式對照頁**：`make_demo_page.py` 從 `SHARP_DEMO/SHARP_DEMO.html` 取出九張照片（頁面內嵌的 660 px 版），每張跑 SHARP 與最小模式，畫 −12°…+12° 共 25 格（每格 1°），輸出 `outputs\demo_page\index.html`（三欄：SHARP、SHARP_DEMO 原頁結果、我們的版本）、每張一支並排 mp4 和一張 ±12° 靜態圖，`demo_summary.txt` 列每張的破洞比例。SHARP_DEMO 那欄還用了形狀深度修正、橡皮布切割與遠景層，最小模式沒開，所以有些照片那欄可能比我們好。`--photos 資料夾` 可加自己的照片（檔名 `<slug>_o.jpg` 會取代同名的示範照片，例如原解析度原圖），`--only 7C208750,w2_horses` 只跑幾張；一張新照片約 6 分鐘，跑完的會跳過。

### 6d. 簡單基準與繞主體的 demo 頁（2026-12-16，筆電一鍵）
```bat
scripts\run_pivot_baseline.cmd
```
需要先跑過 6c，不會重跑 SHARP 或 FLUX。
- 重算分數多一列 **SHARP+inpaint**：SHARP 的渲染把破洞用 OpenCV 補（預設 Telea，`--inpaint-baseline ns` 換 Navier-Stokes，`none` 關掉），三張表都有，另多一行 final−(SHARP+inpaint) 配對差。cov 欄仍是 SHARP 自己的覆蓋率。
- demo 頁改成繞主體轉（`--pivot subject`，預設）：主體取場景解析中靠近畫面中央的 object 遮罩，沒有的話取畫面中央較近的那層深度。原本的樞紐點在場景解析沒有物體時是整個場景的中位深度，常落在遠方背景，±12° 時主體會移出畫面；`--pivot pipeline` 可回到舊的路徑。`--rerender` 用快取的 `.ply` 重畫所有已完成的照片。`demo_summary.txt` 每張多印樞紐點來源、深度，以及主體在 ±12° 偏離畫面中心多少（新、舊樞紐點各一個）。最小模式的外擴是照舊路徑規劃的，新路徑露出的畫面邊緣可能沒有補到，破洞比例會反映出來。

### 6e. 手動指定 demo 照片的旋轉中心（2026-12-17，筆電一鍵）

有些照片場景解析找不到置中的物體、畫面中心也不是主體（整面樓門、牆上的小孩、一排鳥居），自動規則會轉錯地方。
這幾張改用在圖上指定的點：`demo_page_utils.PIVOT_AT`，或 `--pivot-at slug=u,v`（u、v 是寬、高的比例，可重複）。
旋轉中心取那一點看到的表面（SHARP 在那裡的深度），所以每個角度那一點都留在原位。摘要多一欄「drift」：主體在 ±12° 時離 0° 位置滑了多少個畫面寬。
`--only` 只限制重畫哪幾張，index.html 仍保留所有已完成的照片。

```
scripts\run_pivot_at.cmd
```

## 7. 還沒驗證的地方（雲端沒有 GPU）
- CPU 測試涵蓋第 2–8 步的幾何與流程、顯存工具（量化選擇、模型輪替、峰值紀錄、prompt 快取）與 preset；
  接 SHARP、gsplat 與真模型的程式只確認過能編譯。
- 5070 Ti 實跑發現並已修正：Qwen3.5 思考輸出 + 重複 JSON 的解析、20 萬點平面擬合的 SVD 記憶體。
- 第 7 步的估計：FLUX activations 依畫布面積估算；實際以 `vram_report.json` 為準。
- `enable_sequential_cpu_offload` 搭配 GGUF 主體沒驗證過；只在剩餘顯存連 Q3 都放不下時才會用到。
- Qwen 4-bit 的標籤品質未和 bf16 比較過；有問題可先用 16 GB 電腦跑一次存 `scene_layout.json`，再帶到筆電用快取。
- GeoCalib 的回傳欄位依版本可能不同；讀不到時退回相機 y 軸，不會中斷。
- 破圖修正（2026-12-15）在合成場景上驗證：±12° 兩端物件邊緣的破洞從約 4800–8800 px 降到 0；
  真實照片的效果要看 `holes_yaw*.png` 與影片。斷層帶在深度雜訊多的照片上可能偏寬，FLUX 遮罩會跟著變大。
- layered 模式不跑 Stage 3 gsplat 微調；長直線拉直還沒做。
