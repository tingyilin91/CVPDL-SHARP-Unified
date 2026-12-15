#!/usr/bin/env bash
# 下載執行所需的模型權重與第三方程式碼到專案內的 checkpoints/ 與 third_party/。
#
# 用法（在專案根目錄執行）：
#   bash scripts/download_models.sh            # 預設流程需要的全部權重（FLUX.1 Fill HQ）
#   bash scripts/download_models.sh --qwen     # 另外下載 Qwen-Image-Edit-2511（--model qwen2511 才需要）
#   bash scripts/download_models.sh --no-fp8   # 只下載，不做 FLUX FP8 轉換
#
# 需要：huggingface_hub（提供 `hf` 指令）、curl、git。
# FLUX.1 Fill [dev] 是需同意授權的模型：請先在 Hugging Face 網頁上按同意，再執行 `hf auth login`。
# 已存在的檔案會略過，可以重複執行。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CK="$ROOT/checkpoints"
TP="$ROOT/third_party"
PY="${PYTHON:-python}"
WITH_QWEN=0
DO_FP8=1
for a in "$@"; do
  case "$a" in
    --qwen) WITH_QWEN=1 ;;
    --no-fp8) DO_FP8=0 ;;
    *) echo "未知參數: $a"; exit 1 ;;
  esac
done
mkdir -p "$CK" "$TP"

if command -v hf >/dev/null 2>&1; then HF=(hf download); else HF=(huggingface-cli download); fi

hf_get() {  # hf_get <repo> <目的資料夾> [檔案...]
  local repo="$1" dst="$2"; shift 2
  echo "==> $repo -> ${dst#$ROOT/}"
  "${HF[@]}" "$repo" "$@" --local-dir "$dst"
}

url_get() {  # url_get <url> <目的檔案>
  if [[ -s "$2" ]]; then echo "==> 已存在，略過 ${2#$ROOT/}"; return; fi
  echo "==> $1 -> ${2#$ROOT/}"
  mkdir -p "$(dirname "$2")"
  curl -L --fail -o "$2.part" "$1" && mv "$2.part" "$2"
}

# 1. SHARP（Apple ml-sharp 官方權重，約 2.7 GB）
url_get https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt "$CK/sharp_2572gikvuh.pt"

# 2. SAM 2.1（物件遮罩，約 1.7 GB）
hf_get facebook/sam2.1-hiera-large "$CK/sam2.1-hiera-large"

# 3. Qwen3.5-4B（VLM 場景解析，約 9 GB）
hf_get Qwen/Qwen3.5-4B "$CK/qwen3.5-4b"

# 4. GeoCalib（重力方向估計）：權重 + 原始碼
url_get https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar "$CK/geocalib/geocalib-pinhole.tar"
if [[ ! -d "$TP/GeoCalib/geocalib" ]]; then
  echo "==> git clone GeoCalib -> third_party/GeoCalib"
  git clone --depth 1 https://github.com/cvg/GeoCalib.git "$TP/GeoCalib"
fi

# 5. LaMa（TorchScript 版 big-lama，約 200 MB；預填與擦除物件用）
url_get https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt "$CK/big-lama.pt"

# 6. FLUX.1 Fill [dev]（預設 2D 補圖模型，約 33 GB，轉換 FP8 後另佔約 12 GB）
hf_get black-forest-labs/FLUX.1-Fill-dev "$CK/flux1-fill-dev" \
  --include "model_index.json" "scheduler/*" "text_encoder/*" "text_encoder_2/*" "tokenizer/*" "tokenizer_2/*" "transformer/*" "vae/*"
if [[ "$DO_FP8" == 1 && ! -d "$CK/flux1-fill-dev/transformer_fp8" ]]; then
  echo "==> 轉換 FLUX transformer 為 FP8（只需做一次）"
  (cd "$ROOT" && "$PY" src/core/flux1_fill.py convert)
fi

# 7.（選用）Qwen-Image-Edit-2511 4-bit（--model qwen2511 使用，約 16 GB）
if [[ "$WITH_QWEN" == 1 ]]; then
  hf_get ovedrive/Qwen-Image-Edit-2511-4bit "$CK/qwen-image-edit-2511-4bit"
fi

echo
echo "完成。checkpoints/ 內容："
du -sh "$CK"/* 2>/dev/null || true
