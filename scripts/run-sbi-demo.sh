#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ "$#" -gt 0 ] && [ "$1" = "--help" ]; then
  echo "用法  bash scripts/run-sbi-demo.sh [--device auto|cpu|mps] [--retina-device cpu|mps]"
  exit 0
fi
if [ ! -x .venv/bin/python ] || [ ! -f weights/FFraw.tar ]; then
  echo "请先运行 bash scripts/setup-macos.sh 安装环境和 FFraw 权重。" >&2
  exit 1
fi

samples=examples/public-video-check
sample_source=https://raw.githubusercontent.com/mattgroh/cognitive-science-detecting-deepfakes/b482f95a0168a227c8dcc9472de5574b9e5afd1d/videos
mkdir -p "$samples" runs/public-video-demo
scratch="$(mktemp -d runs/public-video-demo/.download.XXXXXXXX)"
trap 'rm -rf -- "$scratch"' EXIT

fetch_sample() {
  local filename="$1" hash="$2" file="$samples/$1" candidate="$samples/$1"
  if [ ! -f "$file" ]; then
    candidate="$scratch/$filename"
    curl --fail --location --silent --show-error --retry 2 "$sample_source/$filename" -o "$candidate"
  fi
  if [ "$(shasum -a 256 < "$candidate" | cut -d ' ' -f 1)" != "$hash" ]; then
    echo "样例文件 $file 的 SHA-256 校验失败。" >&2
    return 1
  fi
  if [ "$candidate" != "$file" ]; then
    mv "$candidate" "$file"
  fi
}

fetch_sample Kim_10s_b.mp4 e6e653e6ca6583a621ff5e382d82271fec57bff6c47beb837c68ae9fda840d73
fetch_sample Kim_10s_a.mp4 592edd06a057dff9fba28598492fdcd3e262b6822e91fee722ed31f59221cdf5

output="$(mktemp -d runs/public-video-demo/run.XXXXXXXX)"
echo "正在用 FFraw.tar 评测两段视频，每段抽取 32 帧。"
.venv/bin/python -m blendtrace video "$samples/Kim_10s_b.mp4" "$@" \
  --weights weights/FFraw.tar --frames 32 --out "$output/real.json" >/dev/null
.venv/bin/python -m blendtrace video "$samples/Kim_10s_a.mp4" "$@" \
  --weights weights/FFraw.tar --frames 32 --out "$output/fake.json" >/dev/null

.venv/bin/python - "$output" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
for label, filename in (("真实视频", "real.json"), ("伪造视频", "fake.json")):
    report = json.loads((output / filename).read_text())
    print(f"{label}  判假分数 {report['score']:.6f}  有效帧 {report['valid_frames']}/{report['sampled_frames']}")
print(f"逐帧结果保存在 {output.resolve()}")
PY
