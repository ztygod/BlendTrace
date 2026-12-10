#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import starlette, uvicorn' 2>/dev/null; then
  echo "请先运行 bash scripts/setup-macos.sh 安装依赖和权重。" >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "请先安装 Node.js（20.19+ 或 22.12+）和 npm。" >&2
  exit 1
fi

frontend=web/frontend
installed_lock="$frontend/node_modules/.package-lock.json"
if [ ! -f "$installed_lock" ] || [ "$frontend/package-lock.json" -nt "$installed_lock" ]; then
  npm --prefix "$frontend" ci --include=dev --no-audit --no-fund
fi
npm --prefix "$frontend" run build

exec .venv/bin/python -m uvicorn web.backend.app:app --host 127.0.0.1 --port "${1:-8000}"
