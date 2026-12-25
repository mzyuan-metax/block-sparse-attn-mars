#!/usr/bin/env bash
# 依赖安装（离线感知）：真卡机走 --no-index --find-links <wheelhouse>。
# 用法：bash mars/scripts/install_deps.sh [wheelhouse_dir]
#   wheelhouse_dir 缺省：$HOME/wheels（如不存在则尝试在线 PyPI）。
set -eu

WHEELHOUSE="${1:-$HOME/wheels}"
PY="${PYTHON:-python3}"

if [ -d "$WHEELHOUSE" ] && [ -n "$(ls -A "$WHEELHOUSE" 2>/dev/null)" ]; then
    echo "[install_deps] offline mode: wheelhouse=$WHEELHOUSE"
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" \
        einops numpy pytest
else
    echo "[install_deps] wheelhouse not found; falling back to PyPI"
    "$PY" -m pip install einops "numpy<2.0" pytest
fi

echo "[install_deps] done. torch is provided by the platform stack (do not pip-install upstream torch)."
