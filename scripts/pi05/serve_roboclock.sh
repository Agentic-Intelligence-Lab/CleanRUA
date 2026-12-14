#!/usr/bin/env bash
# Start XPolicyLab's Pi0.5 policy server with RoboClock's official fine-tuned checkpoint (Roboclockai/pi05-roboclock).
# Usage: serve_roboclock.sh [ROBODOJO_ROOT] [ROBOCLOCK_CKPT_DIR]
#   GPU=<index> picks the GPU (default: the one with the most free memory); PORT defaults to 6002.
#   Registers pi05_roboclock_train45_time (max_token_len=288) so long time-stamped prompts are never truncated.
set -euo pipefail

ROOT=${1:-/export/code/RoboDojo}
CKPT=${2:-/export/code/roboclock/checkpoints/pi05-roboclock}
STEP=${STEP:-7108}
PORT=${PORT:-6002}
HOST=${HOST:-localhost}
GPU=${GPU:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)}

POLICY_DIR=$ROOT/XPolicyLab/policy/Pi_05
cd "$POLICY_DIR"
source openpi/.venv/bin/activate

echo "RoboClock fine-tuned Pi0.5 (step $STEP) on GPU $GPU, $HOST:$PORT, checkpoint $CKPT"
exec env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 CUDA_VISIBLE_DEVICES="$GPU" \
  PYTHONPATH="$ROOT:$ROOT/XPolicyLab:$POLICY_DIR/openpi/src" python -c '
import dataclasses, sys
import openpi.training.config as _config
base = _config.get_config("pi05_base_aloha_full_sim_arx-x5_seed_0")
cfg = dataclasses.replace(base, name="pi05_roboclock_train45_time", model=dataclasses.replace(base.model, max_token_len=288))
_config._CONFIGS_DICT[cfg.name] = cfg
import setup_policy_server
sys.argv = [
    "setup_policy_server.py",
    "--config_path", "deploy.yml",
    "--overrides",
    *sys.argv[1:],
]
setup_policy_server.main(setup_policy_server.parse_args_and_config())
' \
  port="$PORT" host="$HOST" bench_name=RoboDojo task_name=roboclock_lab \
  ckpt_name=pi05-roboclock model_path="$CKPT" checkpoint_num="$STEP" \
  train_config_name=pi05_roboclock_train45_time repo_id=arx_x5_sim \
  env_cfg_type=arx_x5 seed=0 policy_name=Pi_05 action_type=joint action_dim=14
