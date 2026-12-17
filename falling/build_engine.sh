#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Local Jetson build from cup_v8n_<size>.onnx:
  ./build_engine.sh [320|640]

Mac export and remote TensorRT build:
  ./build_engine.sh --pt yolo26n.pt --ssh jetson@10.10.16.127 \
    --remote-dir /home/jetson/topst_project/tracking_bottles/falling \
    --engine yolov26_480x640_fp16.engine

  -p, --pt FILE          Local YOLO detection checkpoint (default: yolo26n.pt)
  -s, --ssh USER@HOST    SSH destination (default: JETSON_HOST or jetson@10.10.16.127)
  -r, --remote-dir DIR   Existing absolute directory on the Jetson
  -e, --engine NAME      Engine filename, with or without .engine
      --size HxW         Input height and width (default: 480x640)
      --export-only      Only write the checked ONNX next to this script
      --deploy           Deploy using defaults
  -h, --help             Show this help

COCO models export bottle and cup. Other detection models keep their own classes.
The ONNX, engine and build log share a basename. Successful runs replace matching outputs.
Set PYTHON to select the Python interpreter for export.
HELP
}
die() { echo "$*" >&2; exit 2; }
caller=$PWD
cd "$(dirname "$0")"

# Preserve the original no-argument and numeric Jetson commands.
if [[ $# == 0 || ${1:-} == 320 || ${1:-} == 640 ]]; then
    (( $# <= 1 )) || die "Use --size HxW for remote deployment."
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
    exit 0
fi

pt=yolo26n.pt
host=${JETSON_HOST:-jetson@10.10.16.127}
remote=/home/jetson/topst_project/tracking_bottles/falling
engine=
size=480x640
export_only=0
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --deploy) shift; continue ;;
        --export-only) export_only=1; shift; continue ;;
        [0-9]*x[0-9]*) size=$1; shift; continue ;;
        -p|--pt|--model|-s|--ssh|--host|-r|--remote-dir|--remote-path|-e|--engine|--size)
            [[ $# -ge 2 && -n $2 && $2 != -* ]] || die "Missing value for $1"
            case "$1" in
                -p|--pt|--model)
                    pt=$2
                    if [[ $pt != /* && -f "$caller/$pt" ]]; then pt="$caller/$pt"; fi ;;
                -s|--ssh|--host) host=$2 ;;
                -r|--remote-dir|--remote-path) remote=$2 ;;
                -e|--engine) engine=$2 ;;
                --size) size=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
done
[[ $size =~ ^[1-9][0-9]{0,3}x[1-9][0-9]{0,3}$ ]] || die "Expected HEIGHTxWIDTH"
h=${size%x*}
w=${size#*x}
(( h % 32 == 0 && w % 32 == 0 )) || die "Height and width must be multiples of 32."
[[ $pt == *.pt && -f $pt && -s $pt ]] || die "Missing or invalid checkpoint: $pt"
# ssh joins remote arguments into a shell command. Allow only literal path components.
[[ $host =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]] || die "Expected user@host"
[[ $remote =~ ^/[a-zA-Z0-9_./-]+$ && $remote/ != */../* ]] || die "Expected an absolute remote path without spaces or .."
stem=${pt##*/}
stem=${stem%.pt}
if [[ $stem == yolo26n ]]; then stem=yolov26; fi
base=${engine:-${stem}_${size}_fp16.engine}
base=${base%.engine}
[[ $base =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || die "Use a filename without a directory or spaces for --engine"

# Prefer an explicitly selected interpreter or a project-local export environment.
py=${PYTHON:-}
if [[ -z $py ]]; then
    for candidate in .venv-export/bin/python ../.venv-export/bin/python python3 \
        "$HOME/projects/study/On_Device_AI/jetson_board/yolo/.venv-2/bin/python"; do
        if "$candidate" -c 'import importlib.util as u; assert all(u.find_spec(m) for m in ("torch","onnx","ultralytics"))' 2>/dev/null; then
            py=$candidate
            break
        fi
    done
fi
[[ -n $py ]] || { echo "Set PYTHON to an interpreter with torch, onnx and ultralytics (YOLO26 support)." >&2; exit 1; }

echo "[1/3] Exporting $pt with $py"
YOLO_AUTOINSTALL=false "$py" - "$h" "$w" "$base.onnx" "$pt" <<'PY'
import sys
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn
from ultralytics import YOLO

h, w = map(int, sys.argv[1:3])
dst = Path(sys.argv[3])
# Keep the original checkpoint and any existing yolo26n.onnx intact.
with TemporaryDirectory(dir=".") as tmp:
    model = YOLO(copy2(sys.argv[4], tmp))
    if model.task != "detect":
        raise ValueError("Expected a YOLO detection checkpoint")
    net = model.model.cpu().float().eval()
    head = net.model[-1]
    head.end2end = False
    # Reduce standard COCO heads only. Custom models may already be trained for a subset.
    if head.nc == 80 and net.names[39] == "bottle" and net.names[41] == "cup":
        keep = [39, 41]
        with torch.no_grad():
            for branch in head.cv3:
                old = branch[-1]
                if not isinstance(old, nn.Conv2d) or old.out_channels != 80 or old.kernel_size != (1, 1):
                    raise ValueError("Unexpected YOLO26 classification layer")
                new = nn.Conv2d(old.in_channels, 2, 1)
                new.weight.copy_(old.weight[keep])
                new.bias.copy_(old.bias[keep])
                branch[-1] = new.eval()
        head.nc = net.nc = net.yaml["nc"] = 2
        head.no = 4 * head.reg_max + head.nc
        net.names = {0: "bottle", 1: "cup"}
    print("Output classes:", net.names)
    if net.names != {0: "bottle", 1: "cup"}:
        print("Warning: main.py expects bottle=0, cup=1. Adapt its decoder before inference.")

    # fp16 in the filename refers to the target TensorRT build. ONNX stays FP32.
    result = Path(model.export(format="onnx", imgsz=(h, w), batch=1, device="cpu",
                               opset=12, dynamic=False, simplify=False, half=False,
                               end2end=False))
    graph = onnx.load(str(result))
    onnx.checker.check_model(graph, full_check=True)

    shapes = [[d.dim_value for d in t.type.tensor_type.shape.dim]
              for t in list(graph.graph.input) + list(graph.graph.output)]
    if (len(shapes) != 2 or shapes[0] != [1, 3, h, w] or len(shapes[1]) != 3
            or shapes[1][:2] != [1, 4 + head.nc] or shapes[1][2] <= 0):
        raise ValueError(f"Unexpected ONNX shapes: {shapes}")
    result.replace(dst)
    print("ONNX OK:", dst, shapes)
PY
if (( export_only )); then exit 0; fi

# Reuse one SSH login for the upload and remote build.
sockdir=$(mktemp -d /tmp/y26.XXXXXXXX)
socket="$sockdir/ssh"
cleanup() {
    ssh -S "$socket" -O exit "$host" >/dev/null 2>&1 || true
    rmdir "$sockdir" 2>/dev/null || true
}
trap cleanup EXIT
opts=(-o "ControlPath=$socket" -o ServerAliveInterval=30)
echo "[2/3] Uploading $base.onnx to $host:$remote"
ssh "${opts[@]}" -MNf -o ControlPersist=120 "$host"
ssh "${opts[@]}" "$host" "test -d $remote && test -w $remote" || die "Remote directory missing or not writable: $remote"
upload=".$base.${sockdir##*/}.upload.onnx"
scp "${opts[@]}" "$base.onnx" "$host:$remote/$upload"
digest=$(shasum -a 256 "$base.onnx" | awk '{print $1}')

echo "[3/3] Building $base.engine on $host"
ssh "${opts[@]}" "$host" bash -s -- "$remote" "$base" "$upload" "$digest" <<'REMOTE'
set -euo pipefail
cd "$1"
base=$2
upload=$3
digest=$4
tmp="$upload.engine"
trap 'rm -f -- "$upload" "$tmp"' EXIT
echo "$digest  $upload" | sha256sum -c -
trt=/usr/src/tensorrt/bin/trtexec
if [[ ! -x $trt ]]; then
    trt=$(command -v trtexec) || { echo "trtexec not found" >&2; exit 1; }
fi
# Serialize builds of the same output name, and publish only after success.
exec 9>".${base}.lock"
flock -n 9 || { echo "Another build is active for $base" >&2; exit 1; }
"$trt" --onnx="$upload" --saveEngine="$tmp" --workspace=512 --fp16 \
    2>&1 | tee "$base.log"
test -s "$tmp"
mv -f -- "$upload" "$base.onnx"
mv -f -- "$tmp" "$base.engine"
echo "Ready: $PWD/$base.engine"
REMOTE
