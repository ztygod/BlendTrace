#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"
export UV_CACHE_DIR="$root/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$root/.cache/uv-python"
export CMAKE_BUILD_PARALLEL_LEVEL=4

command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv
fi
if ! command -v cmake >/dev/null; then
  uv pip install --python .venv/bin/python 'cmake==3.31.10'
  export PATH="$root/.venv/bin:$PATH"
fi
uv pip install --python .venv/bin/python -r requirements-macos.txt

scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

vendor() {
  local url="$1" revision="$2" target="$3"
  shift 3
  if [ -f "$target/UPSTREAM_COMMIT" ] && [ "$(cat "$target/UPSTREAM_COMMIT")" = "$revision" ]; then
    return
  fi
  if [ -e "$target" ]; then
    echo "Preserving local directory at $target. Expected upstream commit: $revision" >&2
    return 1
  fi
  git init -q "$scratch/checkout"
  git -C "$scratch/checkout" fetch -q --depth=1 "$url" "$revision"
  mkdir -p "$scratch/archive" "$(dirname "$target")"
  git -C "$scratch/checkout" archive "$revision" "$@" | tar -x -C "$scratch/archive"
  printf '%s\n' "$revision" > "$scratch/archive/UPSTREAM_COMMIT"
  mv "$scratch/archive" "$target"
  rm -rf -- "$scratch/checkout"
}

download() {
  local url="$1" hash="$2" target="$3" actual
  if [ -f "$target" ]; then
    actual="$(shasum -a 256 < "$target" | cut -d ' ' -f 1)"
    if [ "$actual" = "$hash" ]; then
      return
    fi
    echo "Preserving existing file with unexpected checksum: $target" >&2
    return 1
  fi
  mkdir -p "$(dirname "$target")"
  curl --fail --location --silent --show-error --retry 2 "$url" -o "$scratch/download"
  actual="$(shasum -a 256 < "$scratch/download" | cut -d ' ' -f 1)"
  if [ "$actual" != "$hash" ]; then
    echo "Wrong checksum for $target ($actual), expected $hash" >&2
    return 1
  fi
  mv "$scratch/download" "$target"
}

vendor https://github.com/mapooon/SelfBlendedImages.git d6d9a351f32334ae9a3a250872c05836e0dd0f2c vendor/sbi
vendor https://github.com/AlgoHunt/Face-Xray.git ab1ea187bb1867c2246339c26d0237eece0f1dd6 vendor/face_xray DeepFakeMask.py LICENSE README.md

download 'https://drive.usercontent.google.com/download?id=12sLyqBp0VFwdpA-oZLdIOkOTkz_ZnIhV&export=download&confirm=t' \
  e477fc1789f8c1d2147cffe86a47eb37a24adedae10b106b7d47c1eeb73777e2 weights/FFraw.tar
download 'https://drive.usercontent.google.com/download?id=1X0-NYT8KPursLZZdxduRQju6E52hauV0&export=download&confirm=t' \
  2b05c2ba36ccb9e9f4f9e1aae9acd443ae2e6400ce725f56104fdb175d3c3267 weights/FFc23.tar
download https://raw.githubusercontent.com/codeniko/shape_predictor_81_face_landmarks/master/shape_predictor_81_face_landmarks.dat \
  8cae4375589dd915d9a0a881101bed1bbb4e9887e35e63b024388f1ca25ff869 weights/shape_predictor_81_face_landmarks.dat

torch_cache=".cache/torch/hub/checkpoints"
download https://github.com/ternaus/retinaface/releases/download/0.01/retinaface_resnet50_2020-07-20-f168fae3c.zip \
  f168fae3ce6d6d3af69dd712049bfe857d3bc1422f715ac8ddfdf552ed7070ef "$torch_cache/retinaface_resnet50_2020-07-20-f168fae3c.zip"
download https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/adv-efficientnet-b4-44fb3a87.pth \
  44fb3a87ef763da422a700d9d1f62328263ce3d86074e92766d28e3e1ceb2408 "$torch_cache/adv-efficientnet-b4-44fb3a87.pth"
download https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/adv-efficientnet-b1-0f3ce85a.pth \
  0f3ce85a0ecbc16831f7f9e6202f35dd34a6642ba571984bf5281b6aa860d47a "$torch_cache/adv-efficientnet-b1-0f3ce85a.pth"

download https://download.pytorch.org/models/resnet34-b627a593.pth \
  b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f "$torch_cache/resnet34-b627a593.pth"
download https://download.pytorch.org/models/resnet50-0676ba61.pth \
  0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a "$torch_cache/resnet50-0676ba61.pth"
download https://download.pytorch.org/models/resnet152-394f9c45.pth \
  394f9c45966e3651a89bbb78a48410a6755854ce4a5ab64927cf1c7247f85e58 "$torch_cache/resnet152-394f9c45.pth"
download https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-cadene/xception-43020ad28.pth \
  43020ad2812c333d9f8e202b9fef94e579d07addb6582d69a1f68bbaec21aa90 "$torch_cache/xception-43020ad28.pth"

splits=https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits
download "$splits/train.json" e59386911255e6fb0a79a7808ec2210536b8c0474268342694c4bca766d1b347 "data/FaceForensics++/train.json"
download "$splits/val.json" b48cc511f66938e05356aaa9c67e150b1e3638c355db3d745225b0022884b36e "data/FaceForensics++/val.json"
download "$splits/test.json" 886f5a0da623c25820692e0d8dc33d197ddb1db527a7f1cfcb9bcbca60fe4f40 "data/FaceForensics++/test.json"

download https://raw.githubusercontent.com/ahaliassos/LipForensics/d0bf5553bfb9676f1771d590472b26a3a76de894/data/datasets/DFDC/dfdc_all_vids.txt \
  45c86980b4fc5ebe909aeb197fd194350f696f190c9fc66344a172a8659c2e2a data/manifests/dfdc_all_vids.txt

.venv/bin/python -m blendtrace doctor
