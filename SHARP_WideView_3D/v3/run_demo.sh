#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# v3 一鍵執行：照片 → 可自由轉動視角的 3D 場景
# 流程：照片登錄 → VLM 解析與相機規劃 → L20 主流程（一次載入 SHARP）→ 匯出到 outputs/ 與比較頁
#
# 使用範例：
#   bash run_demo.sh                              # 處理 input_photos/ 裡的所有照片
#   bash run_demo.sh input_photos/my_photo.jpg    # 指定照片（可多張，一次載入模型）
#
# 可用環境變數：
#   PYTHON=/path/to/python   指定 Python 執行檔（預設為目前環境的 python）
#   L20_TAG=名稱             中間結果的子資料夾名稱（預設 v3）
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

if [[ $# -eq 0 ]]; then
  shopt -s nullglob nocaseglob
  set -- "${SCRIPT_DIR}"/input_photos/*.{jpg,jpeg,png}
  shopt -u nullglob nocaseglob
  if [[ $# -eq 0 ]]; then
    echo "input_photos/ 裡沒有照片。請放入 .jpg / .png，或在指令後面直接給照片路徑。" >&2
    exit 1
  fi
  echo "處理 input_photos/ 裡的 $# 張照片"
fi

PHOTOS=()
for a in "$@"; do
  if [[ -f "${a}" ]]; then PHOTOS+=("$(cd "$(dirname "${a}")" && pwd)/$(basename "${a}")"); else PHOTOS+=("${a}"); fi
done

[[ -f "${SCRIPT_DIR}/checkpoints/sharp_2572gikvuh.pt" ]] || { echo "缺少模型權重，請先執行：bash scripts/download_models.sh" >&2; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # 所有權重都從 checkpoints/ 讀取
export L20_TAG="${L20_TAG:-v3}"

cd "${SCRIPT_DIR}"
"${PY}" src/run_v3.py "${PHOTOS[@]}"
"${PY}" src/export.py "${PHOTOS[@]}"
echo
echo "完成。結果在 outputs/："
echo "  outputs/<照片>/scene.ply     3D 場景檔（可用 SuperSplat 等 3DGS 檢視器開啟）"
echo "  outputs/viewer/index.html    SHARP 原版與 v3 並排，拖曳轉動視角"
