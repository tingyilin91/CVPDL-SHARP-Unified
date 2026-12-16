#!/usr/bin/env bash
# 下載 v3 執行所需的模型權重與第三方程式碼到專案內的 checkpoints/ 與 third_party/。
#
# 用法（在 v3/ 目錄執行）：
#   bash scripts/download_models.sh            # 全部權重（約 47 GB）
#   bash scripts/download_models.sh --check    # 只列出缺少的項目，不下載
#
# 需要：huggingface_hub（提供 `hf` 指令）、curl、git。
# FLUX.1 Fill [dev] 是需要同意授權的模型：請先在 Hugging Face 網頁上按同意，再執行 `hf auth login`。
# 4-bit 權重（nunchaku）會依 GPU 自動選擇：RTX 50 系列（Blackwell）用 FP4，其他 GPU 用 INT4。
# 已存在的檔案會略過，可以重複執行。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CK="$ROOT/checkpoints"
TP="$ROOT/third_party"
PY="${PYTHON:-python}"
CHECK=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    *) echo "未知參數: $a"; exit 1 ;;
  esac
done
mkdir -p "$CK" "$TP"

if command -v hf >/dev/null 2>&1; then HF=(hf download); else HF=(huggingface-cli download); fi

need() {  # need <路徑>：--check 模式下只回報缺少的項目
  if [[ -e "$1" ]]; then echo "  [有]   ${1#$ROOT/}"; return 1; fi
  echo "  [缺少] ${1#$ROOT/}"; [[ "$CHECK" == 1 ]] && return 1 || return 0
}

hf_get() {  # hf_get <repo> <目的資料夾> [hf download 的其他參數...]
  local repo="$1" dst="$2"; shift 2
  echo "==> $repo -> ${dst#$ROOT/}"
  "${HF[@]}" "$repo" "$@" --local-dir "$dst"
}

url_get() {  # url_get <url> <目的檔案>
  echo "==> $1 -> ${2#$ROOT/}"
  mkdir -p "$(dirname "$2")"
  curl -L --fail -o "$2.part" "$1" && mv "$2.part" "$2"
}

# GPU 精度：Blackwell（compute capability 12.x）用 fp4，其他用 int4
PREC="$("$PY" -c 'import torch; print("fp4" if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12 else "int4")' 2>/dev/null || echo int4)"
echo "4-bit 權重精度：$PREC"

# 1. SHARP（Apple ml-sharp 官方權重，約 2.7 GB）
need "$CK/sharp_2572gikvuh.pt" && url_get https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt "$CK/sharp_2572gikvuh.pt"

# 2. SAM 2.1 Hiera-L（物件遮罩，約 1.7 GB）
need "$CK/sam2.1-hiera-large/config.json" && hf_get facebook/sam2.1-hiera-large "$CK/sam2.1-hiera-large"

# 3. Qwen3.5-4B（VLM 場景解析，約 9 GB）
need "$CK/qwen3.5-4b/config.json" && hf_get Qwen/Qwen3.5-4B "$CK/qwen3.5-4b"

# 4. GeoCalib（重力方向估計）：權重 + 原始碼
need "$CK/geocalib/geocalib-pinhole.tar" && url_get https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar "$CK/geocalib/geocalib-pinhole.tar"
if need "$TP/GeoCalib/geocalib"; then
  echo "==> git clone GeoCalib -> third_party/GeoCalib"
  git clone --depth 1 https://github.com/cvg/GeoCalib.git "$TP/GeoCalib"
fi

# 5. LaMa（TorchScript 版 big-lama，約 200 MB；遮罩預填）
need "$CK/big-lama.pt" && url_get https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt "$CK/big-lama.pt"

# 6. FLUX.1 Fill [dev]：只需要文字編碼器、VAE 與設定檔（約 9.5 GB）；transformer 由第 8 項的 4-bit 權重取代
need "$CK/flux1-fill-dev/text_encoder_2" && hf_get black-forest-labs/FLUX.1-Fill-dev "$CK/flux1-fill-dev" \
  --include "model_index.json" "scheduler/*" "text_encoder/*" "text_encoder_2/*" "tokenizer/*" "tokenizer_2/*" "vae/*"

# 7. Qwen-Image-Edit-2511（4-bit 版）：只需要文字編碼器、VAE、處理器與設定檔（約 5 GB）；transformer 由第 9 項取代
need "$CK/qwen-image-edit-2511-4bit/text_encoder" && hf_get ovedrive/Qwen-Image-Edit-2511-4bit "$CK/qwen-image-edit-2511-4bit" \
  --include "model_index.json" "quantization_info.json" "processor/*" "scheduler/*" "text_encoder/*" "tokenizer/*" "vae/*"

# 8. FLUX.1 Fill [dev] 4-bit transformer（nunchaku SVDQuant，約 6.6 GB）
F8="svdq-${PREC}_r32-flux.1-fill-dev.safetensors"
need "$CK/nunchaku/nunchaku-flux.1-fill-dev/$F8" && hf_get nunchaku-tech/nunchaku-flux.1-fill-dev "$CK/nunchaku/nunchaku-flux.1-fill-dev" --include "$F8"

# 9. Qwen-Image-Edit-2509 Lightning 8-step 4-bit transformer（nunchaku SVDQuant，約 12 GB；物件移除）
F9="lightning-251115/svdq-${PREC}_r32-qwen-image-edit-2509-lightning-8steps-251115.safetensors"
need "$CK/nunchaku/nunchaku-qwen-image-edit-2509/$F9" && hf_get nunchaku-tech/nunchaku-qwen-image-edit-2509 "$CK/nunchaku/nunchaku-qwen-image-edit-2509" --include "$F9"

echo
if [[ "$CHECK" == 1 ]]; then echo "（--check：未下載）"; else echo "完成。checkpoints/ 內容："; du -sh "$CK"/* 2>/dev/null || true; fi
