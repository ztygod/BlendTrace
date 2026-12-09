#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import starlette, uvicorn' 2>/dev/null; then
  echo "请先运行 bash scripts/setup-macos.sh 安装依赖和权重。" >&2
  exit 1
fi

exec .venv/bin/python -m uvicorn web.backend.app:app --host 127.0.0.1 --port "${1:-8000}"
