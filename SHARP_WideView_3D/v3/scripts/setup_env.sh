#!/usr/bin/env bash
# 建立 v3 的執行環境（conda + pip），只需執行一次。
#
# 用法（在 v3/ 目錄執行）：
#   bash scripts/setup_env.sh               # 建立名為 sharp3d 的 conda 環境
#   ENV_NAME=myenv bash scripts/setup_env.sh
#
# 開發環境：Ubuntu 24.04（WSL2）、CUDA 12.8、Python 3.13、PyTorch 2.8.0。其他版本未經測試。
# gsplat 第一次執行時會編譯 CUDA 擴充，需要系統裝有對應版本的 CUDA toolkit（nvcc）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-sharp3d}"
NUNCHAKU_WHL="https://github.com/nunchaku-tech/nunchaku/releases/download/v1.1.0/nunchaku-1.1.0%2Btorch2.8-cp313-cp313-linux_x86_64.whl"

if ! command -v conda >/dev/null 2>&1; then
  echo "找不到 conda。請先安裝 Miniforge 或 Miniconda。" >&2; exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^${ENV_NAME} "; then
  echo "==> 建立 conda 環境 ${ENV_NAME}（Python 3.13）"
  conda create -n "$ENV_NAME" python=3.13 -y
fi
conda activate "$ENV_NAME"

echo "==> PyTorch 2.8.0（CUDA 12.8）"
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

echo "==> SHARP（Apple ml-sharp，以可編輯模式安裝到 third_party/）"
mkdir -p "$ROOT/third_party"
[[ -d "$ROOT/third_party/ml-sharp" ]] || git clone --depth 1 https://github.com/apple/ml-sharp.git "$ROOT/third_party/ml-sharp"
pip install -e "$ROOT/third_party/ml-sharp"

echo "==> 其他套件"
pip install -r "$ROOT/requirements.txt"

echo "==> nunchaku 1.1.0（4-bit 推論；torch 2.8 / Python 3.13 / Linux）"
pip install "$NUNCHAKU_WHL"

python - <<'EOF'
import torch
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
import gsplat, diffusers, transformers, nunchaku, sharp  # noqa: F401
print("imports ok")
EOF
echo
echo "完成。之後執行：conda activate ${ENV_NAME} && bash scripts/download_models.sh && bash run_demo.sh"
