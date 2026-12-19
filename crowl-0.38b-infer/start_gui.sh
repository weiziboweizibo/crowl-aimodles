#!/usr/bin/env bash
# CF (CrowL-Fusion) 0.38B 模型 · GUI 一键启动（Linux / macOS）
set -u
cd "$(dirname "$0")"

echo "=================================================="
echo "   CF (CrowL-Fusion) 0.38B Model  -  GUI Launcher"
echo "=================================================="
echo

# ---- 1. 定位一个真正能跑的 python ----
# 注意：命令存在不代表能用（例如 pyenv/conda 残留的 shim 指向已删除的解释器），
# 所以这里必须实际跑一次 --version 才算数，失败就继续试下一个。
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" --version >/dev/null 2>&1; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "[错误] 未找到可用的 Python，请先安装 Python 3.9+"
  exit 1
fi
echo "[1/3] 已找到 Python: $($PY --version 2>&1)"
echo

# ---- 2. 依赖 ----
echo "[2/3] 检查依赖 (torch / tokenizers) ..."
if ! $PY -c "import torch, tokenizers" >/dev/null 2>&1; then
  echo "      未安装，开始安装（首次可能需要几分钟）..."
  if ! $PY -m pip install -r requirements.txt; then
    echo "[错误] 依赖安装失败，请检查网络或手动执行："
    echo "       $PY -m pip install -r requirements.txt"
    exit 1
  fi
  echo "      安装完成。"
else
  echo "      OK."
fi
echo

# ---- 3. 启动 ----
echo "[3/3] 启动 GUI 服务 ..."
echo
export KMP_DUPLICATE_LIB_OK=TRUE
$PY gui_server.py "$@"
RC=$?
if [ $RC -ne 0 ]; then
  echo
  echo "[错误] 退出码 $RC，详见 logs/gui.log"
  exit $RC
fi
echo
echo "服务已停止。"
