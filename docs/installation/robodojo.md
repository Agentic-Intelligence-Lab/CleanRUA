# RoboDojo Installation

Simulation benchmark on **Isaac Sim** with **two ARX X5 6-DoF arms** (`head`, `left_wrist`, `right_wrist` RGB cameras).

| Mode | Single-File Entry Points | VLA Policy Server Required |
|---|---|---|
| **Direct** | `cleanrua.direct_robodojo` · `direct_memory_robodojo` · `direct_depth_robodojo` | No |
| **CaP** | `cleanrua.cap_robodojo` · `cap_memory_robodojo` · `cap_depth_robodojo` | No |
| **Delegate** | `cleanrua.delegate_robodojo` · `delegate_memory_robodojo` · `delegate_depth_robodojo` · `cap_delegate_robodojo` | **Yes (`ws://localhost:6000`)** |
| **Monitor** | `cleanrua.monitor_robodojo` · `monitor_memory_robodojo` · `monitor_depth_robodojo` | **Yes (`ws://localhost:6000`)** |

---

## 1. Install Simulator & Agent Dependencies

Install [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo#readme) and its assets (Python 3.11). In the RoboDojo environment, install CleanRUA's client packages:

```sh
pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' \
  'scipy>=1.14' 'tensorboardX>=2.6' tensorboard moviepy websockets
export OMNI_KIT_ACCEPT_EULA=YES
```

---

## 2. Configure MLLM API

```sh
export CLEANRUA_MODEL_NAME=YOUR_VISION_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY
```

---

## 3. Mount Pi0.5 Inference (`Delegate` & `Monitor`)

Skip this step if running **Direct** or **CaP** only. `Delegate`, `Monitor`, and `cap_delegate` connect to XPolicyLab's multi-task **Pi0.5** WebSocket server on port `6000` via [`scripts/pi05/serve.sh`](../../scripts/pi05/serve.sh) (and [`scripts/pi05/tunnel.sh`](../../scripts/pi05/tunnel.sh) when hosted on a remote GPU server).

### Step 3.1 One-Time Environment & Checkpoint Setup

```sh
cd /path/to/RoboDojo/XPolicyLab/policy/Pi_05 && bash install.sh

hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision 269457a3b42d8d0ae69898a601f2c1487c2f826e --local-dir /path/to/robodojo-pi05 \
  --include "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/params/*" \
            "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/assets/*" \
            "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/_CHECKPOINT_METADATA"
```

### Step 3.2 Start & Mount the Policy Server

- **Option A — Local GPU machine**: Run [`scripts/pi05/serve.sh`](../../scripts/pi05/serve.sh) directly:
  ```sh
  GPU=0 PORT=6000 bash scripts/pi05/serve.sh \
    /path/to/RoboDojo \
    /path/to/robodojo-pi05/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0
  ```
- **Option B — Remote GPU server + SSH tunnel**: Start [`scripts/pi05/serve.sh`](../../scripts/pi05/serve.sh) on the remote GPU host as above, then forward `localhost:6000` on the simulator machine with [`scripts/pi05/tunnel.sh`](../../scripts/pi05/tunnel.sh):
  ```sh
  PORT=6000 LOCAL_PORT=6000 bash scripts/pi05/tunnel.sh user@gpu-host 22
  ```

> **VRAM note:** Isaac Sim uses ~7 GB and Pi0.5 uses ~8.5 GB. On a 16 GB GPU, stop the Pi0.5 server when running `Direct` or `CaP`, or mount Pi0.5 from a separate GPU via Option B.

---

## 4. Run Agents & Verify

```sh
# Model-only paradigms (no VLA server needed)
python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
python -m cleanrua.cap_robodojo    --native-root /path/to/RoboDojo --task stack_blocks

# VLA-backed paradigms (connects to --policy-url ws://localhost:6000 by default)
python -m cleanrua.delegate_robodojo --native-root /path/to/RoboDojo --task stack_bowls
python -m cleanrua.monitor_robodojo  --native-root /path/to/RoboDojo --task stack_bowls

# Optional: RGB-D metric depth (--depth-images) or cross-episode playbook memory (--memory-dir DIR --learn)
python -m cleanrua.direct_depth_robodojo  --native-root /path/to/RoboDojo --task stack_blocks --depth-images
python -m cleanrua.cap_memory_robodojo    --native-root /path/to/RoboDojo --task stack_blocks --memory-dir runs/mem --learn

# Quick smoke check (no model API required)
python tests/smoke_robodojo.py --native-root /path/to/RoboDojo
```
