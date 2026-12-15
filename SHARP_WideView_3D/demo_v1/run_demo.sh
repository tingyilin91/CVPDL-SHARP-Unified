#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SHARP 單張照片轉 3D（demo v1）一鍵執行腳本
# 流程：Stage 1 場景解析與相機規劃 → Stage 2 SHARP + 背景生成 + 合併 + 渲染（±12°）
#
# 使用範例：
#   bash run_demo.sh                                   # 處理 input_photos/ 裡的所有照片
#   bash run_demo.sh input_photos/my_photo.jpg
#
# 可用環境變數：
#   PYTHON=/path/to/python   指定 Python 執行檔（預設為目前環境的 python）
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

# 沒有指定照片時，處理 input_photos/ 裡的所有照片
if [[ $# -eq 0 ]]; then
  shopt -s nullglob nocaseglob
  set -- "${SCRIPT_DIR}"/input_photos/*.{jpg,jpeg,png}
  shopt -u nullglob nocaseglob
  if [[ $# -eq 0 ]]; then
    echo "input_photos/ 裡沒有照片。請放入 .jpg / .png，或在指令後面直接給照片路徑。" >&2
    echo "用法：bash run_demo.sh [照片路徑...]" >&2
    exit 1
  fi
  echo "處理 input_photos/ 裡的 $# 張照片"
fi

# 照片路徑先轉成絕對路徑（之後會切換到專案根目錄執行）
PHOTOS=()
for a in "$@"; do
  if [[ -f "${a}" ]]; then
    PHOTOS+=("$(cd "$(dirname "${a}")" && pwd)/$(basename "${a}")")
  else
    echo "找不到照片：${a}" >&2; exit 1
  fi
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # 所有權重都從 checkpoints/ 讀取

cd "${SCRIPT_DIR}"
"${PY}" src/core/l11_step1.py "${PHOTOS[@]}"
"${PY}" src/pipeline.py "${PHOTOS[@]}"
echo
echo "完成。結果在 outputs/ 底下各照片的資料夾："
echo "  viewer.html      用瀏覽器開啟，拖曳左右轉動視角"
echo "  scene.ply        3D 場景檔（可用 SuperSplat 等 3DGS 檢視器開啟）"
echo "  frames/          −12° 到 +12° 的渲染圖"
echo "  fill_canvas.jpg  2D 補圖結果"
