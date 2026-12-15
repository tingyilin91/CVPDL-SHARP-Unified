#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# SHARP 3D 視角補全系統（L19 Final）一鍵執行腳本
# 流程：Stage 0 前處理（VLM 解析 + 相機規劃，已處理過的照片會自動跳過）→ L19 主流程
# 生成模型：flux_hq（預設）| qwen2511 | 自訂外掛 .py 檔 | html（產生多模型對比頁）
#
# 使用範例：
#   bash run_demo.sh                                   # 處理 input_photos/ 裡的所有照片
#   bash run_demo.sh input_photos/my_photo.jpg
#   bash run_demo.sh --model qwen2511 input_photos/my_photo.jpg
#   bash run_demo.sh --model examples/generators/lama_example.py input_photos/my_photo.jpg
#   bash run_demo.sh --model html                      # 對比 input_photos/ 裡所有照片已跑過的模型
#
# 可用環境變數：
#   PYTHON=/path/to/python   指定 Python 執行檔（預設為目前環境的 python）
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

MODEL="flux_hq"
if [[ "${1:-}" == "--model" ]]; then
  MODEL="${2:?請指定模型名稱：flux_hq | qwen2511 | 外掛 .py 路徑 | html}"
  shift 2
fi
PLUGIN=""
case "${MODEL}" in
  flux_hq|qwen2511|html) ;;
  *.py)
    [[ -f "${MODEL}" ]] || { echo "找不到外掛檔案：${MODEL}" >&2; exit 1; }
    PLUGIN="$(cd "$(dirname "${MODEL}")" && pwd)/$(basename "${MODEL}")" ;;
  *) echo "未知的模型：${MODEL}（可用：flux_hq | qwen2511 | 外掛 .py 路徑 | html）" >&2; exit 1 ;;
esac

# 沒有指定照片時，處理 input_photos/ 裡的所有照片
if [[ $# -eq 0 ]]; then
  shopt -s nullglob nocaseglob
  set -- "${SCRIPT_DIR}"/input_photos/*.{jpg,jpeg,png}
  shopt -u nullglob nocaseglob
  if [[ $# -eq 0 ]]; then
    echo "input_photos/ 裡沒有照片。請放入 .jpg / .png，或在指令後面直接給照片路徑。" >&2
    echo "用法：bash run_demo.sh [--model flux_hq|qwen2511|外掛.py|html] [照片路徑...]" >&2
    exit 1
  fi
  echo "處理 input_photos/ 裡的 $# 張照片"
fi

# 照片路徑先轉成絕對路徑（之後會切換到專案根目錄執行）；不是檔案的參數視為已處理過的照片名稱，原樣傳入
PHOTOS=()
for a in "$@"; do
  if [[ -f "${a}" ]]; then
    PHOTOS+=("$(cd "$(dirname "${a}")" && pwd)/$(basename "${a}")")
  else
    PHOTOS+=("${a}")
  fi
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # 所有權重都從 checkpoints/ 讀取

cd "${SCRIPT_DIR}"
if [[ "${MODEL}" == "html" ]]; then
  exec "${PY}" src/l19_gen_ab.py --gen html "${PHOTOS[@]}"
fi
"${PY}" src/stage0_prepare.py "${PHOTOS[@]}"
if [[ "${MODEL}" == "qwen2511" ]]; then
  "${PY}" src/l19_final.py "${PHOTOS[@]}"
elif [[ -n "${PLUGIN}" ]]; then
  "${PY}" src/l19_gen_ab.py --gen plugin --plugin "${PLUGIN}" "${PHOTOS[@]}"
else
  "${PY}" src/l19_gen_ab.py --gen flux_hq "${PHOTOS[@]}"
fi
echo
echo "完成。結果在 outputs/ 底下各照片的資料夾："
echo "  viewer.html   用瀏覽器開啟，拖曳轉動視角"
echo "  scene.ply     3D 場景檔（可用 SuperSplat 等 3DGS 檢視器開啟）"
echo "  y_*.jpg / c_00.jpg   各角度渲染圖"
