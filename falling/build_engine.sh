#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
size=${1:-320}
case "$size" in 320|640) ;; *) echo 'Usage: bash build_engine.sh [320|640]' >&2; exit 2;; esac
trt=/usr/src/tensorrt/bin/trtexec
if [[ ! -x "$trt" ]]; then
    trt=$(command -v trtexec) || { echo 'Missing trtexec. Check the JetPack installation.' >&2; exit 1; }
fi
base="cup_v8n_${size}"
[[ -s "$base.onnx" ]] || { echo "Missing $base.onnx in $(pwd). See README.md." >&2; exit 1; }
engine="${base}_fp16.engine"
tmp=$(mktemp -d .engine-build.XXXXXX)
trap 'rm -f "$tmp/model.engine"; rmdir "$tmp"' EXIT
"$trt" --onnx="$base.onnx" --saveEngine="$tmp/model.engine" --workspace=512 --fp16 2>&1 | tee "${base}_build.log"
[[ -s "$tmp/model.engine" ]] || { echo 'TensorRT did not write an engine.' >&2; exit 1; }
mv "$tmp/model.engine" "$engine"
echo "Saved $engine"
