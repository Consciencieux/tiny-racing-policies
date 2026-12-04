#!/bin/sh
# Linux 和 macOS 的训练入口。有 uv 时用锁文件环境，否则用已安装依赖的 Python。
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1

if command -v uv >/dev/null 2>&1; then
    if [ $# -eq 0 ]; then
        exec uv run python -m peak_racing start --choose
    fi
    exec uv run python -m peak_racing start "$@"
fi

if [ -x .venv/bin/python ]; then
    py=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
    py=python3
elif command -v python >/dev/null 2>&1; then
    py=python
else
    echo "找不到 uv，也找不到 Python 3.12。"
    echo "推荐安装 uv：https://docs.astral.sh/uv/getting-started/installation/"
    echo "或者："
    echo "  python3 -m venv .venv"
    echo "  .venv/bin/python -m pip install -r requirements.txt"
    exit 1
fi

if ! "$py" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"; then
    echo "需要 Python 3.12 或 3.13。当前解释器："
    "$py" --version
    exit 1
fi
if ! "$py" -c "import torch, stable_baselines3" >/dev/null 2>&1; then
    echo "这个 Python 还没有训练依赖。在仓库根目录执行："
    echo "  $py -m venv .venv"
    echo "  .venv/bin/python -m pip install -r requirements.txt"
    exit 1
fi

if [ $# -eq 0 ]; then
    exec "$py" -m peak_racing start --choose
fi
exec "$py" -m peak_racing start "$@"
