#!/usr/bin/env bash
# GPU server only. Uses an isolated venv over the existing RoboDojo conda environment.
# First install: git clone https://github.com/apple-aiml-research/ml-depth-pro.git ~/cleanrua/ml-depth-pro
# ~/miniconda3/envs/RoboDojo/bin/python -m venv --system-site-packages ~/cleanrua/depth-pro-venv
# ~/cleanrua/depth-pro-venv/bin/pip install -e ~/cleanrua/ml-depth-pro
# Download checkpoints with ml-depth-pro/get_pretrained_models.sh from that checkout.
set -euo pipefail
GEOMETRY_BASE=${GEOMETRY_BASE:-$HOME/cleanrua}
GPU=${GPU:-8}
PORT=${PORT:-6010}
MIN_FREE_MIB=${MIN_FREE_MIB:-10000}
# The user authorized any idle GPU after the original 6–9 pool filled up.
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'GPU must be a nonnegative index' >&2; exit 1; }
while true; do
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free >= MIN_FREE_MIB )); then break; fi
    echo "Waiting for GPU $GPU: $free MiB free, need $MIN_FREE_MIB MiB"
    sleep 30
done
cd "$(dirname "$0")/../.."
exec env CUDA_VISIBLE_DEVICES="$GPU" "$GEOMETRY_BASE/depth-pro-venv/bin/python" -u \
    scripts/geometry/depth_server.py --checkpoint "$GEOMETRY_BASE/ml-depth-pro/checkpoints/depth_pro.pt" \
    --host 127.0.0.1 --port "$PORT" --device cuda:0 --precision float16
