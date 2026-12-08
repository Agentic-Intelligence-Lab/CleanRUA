# DexJoCo Installation

Dexterous manipulation benchmark on **MuJoCo** with **Franka Panda arms and 16-DoF Allegro hands** (single-arm and bimanual tasks).

| Mode | Single-File Entry Points | VLA Policy Server Required |
|---|---|---|
| **Direct** | `cleanrua.direct_dexjoco` · `direct_memory_dexjoco` | No |
| **CaP** | `cleanrua.cap_dexjoco` · `cap_memory_dexjoco` · `cap_explore_dexjoco` | No |
| **Delegate** | `cleanrua.delegate_dexjoco` · `delegate_memory_dexjoco` · `cap_delegate_dexjoco` | **Yes (`ws://localhost:6001`)** |
| **Monitor** | `cleanrua.monitor_dexjoco` · `monitor_memory_dexjoco` | **Yes (`ws://localhost:6001`)** |

---

## 1. Install Simulator & Agent Dependencies

Install [DexJoCo](https://github.com/brave-eai/dexjoco#installation) (`dexjoco` conda environment), then install CleanRUA's client packages:

```sh
conda activate dexjoco
pip install 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' 'tensorboardX>=2.6' moviepy websockets
```

*(MuJoCo renders via headless EGL automatically unless `MUJOCO_GL` is overridden.)*

---

## 2. Configure MLLM API

```sh
export CLEANRUA_MODEL_NAME=YOUR_VISION_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY
```

---

## 3. Mount Pi0.5 Inference (`Delegate` & `Monitor`)

Skip this step if running **Direct** or **CaP** only. `Delegate`, `Monitor`, and `cap_delegate` connect to DexJoCo's multi-task **OpenPI Pi0.5** WebSocket server on port `6001` via [`scripts/pi05/serve_dexjoco.sh`](../../scripts/pi05/serve_dexjoco.sh) (and [`scripts/pi05/tunnel.sh`](../../scripts/pi05/tunnel.sh) for remote GPU mounting).

### Step 3.1 One-Time Environment & Checkpoint Setup

1. Install DexJoCo's `openpi` environment:
   ```sh
   cd /path/to/dexjoco/openpi && bash install.bash
   ```
2. Download the official multi-task Pi0.5 checkpoint from [`DexJoCo/DexJoCo-Pi05`](https://huggingface.co/DexJoCo/DexJoCo-Pi05) to `/path/to/pi05_dexjoco_multi_task`.

### Step 3.2 Start & Mount the Policy Server

- **Option A — Local GPU machine**: Run [`scripts/pi05/serve_dexjoco.sh`](../../scripts/pi05/serve_dexjoco.sh) (~8.6 GB VRAM; keep port `6001` firewalled from public interfaces):
  ```sh
  GPU=0 PORT=6001 bash scripts/pi05/serve_dexjoco.sh \
    /path/to/dexjoco \
    /path/to/pi05_dexjoco_multi_task
  ```
- **Option B — Remote GPU server + SSH tunnel**: Start [`scripts/pi05/serve_dexjoco.sh`](../../scripts/pi05/serve_dexjoco.sh) on the remote GPU host as above, then forward port `6001` locally with [`scripts/pi05/tunnel.sh`](../../scripts/pi05/tunnel.sh):
  ```sh
  PORT=6001 LOCAL_PORT=6001 bash scripts/pi05/tunnel.sh user@gpu-host 22
  ```

---

## 4. Run Agents & Verify

```sh
# Model-only paradigms (no VLA server needed)
python -m cleanrua.direct_dexjoco --native-root /path/to/dexjoco --task click_mouse --seed 0
python -m cleanrua.cap_dexjoco    --native-root /path/to/dexjoco --task pick_bucket --seed 0

# VLA-backed paradigms (connects to --policy-url ws://localhost:6001 by default)
python -m cleanrua.delegate_dexjoco     --native-root /path/to/dexjoco --task pick_bucket --seed 0
python -m cleanrua.monitor_dexjoco      --native-root /path/to/dexjoco --task pick_bucket --seed 0
python -m cleanrua.cap_delegate_dexjoco --native-root /path/to/dexjoco --task pick_bucket --seed 0

# Cross-episode playbook memory (--memory-dir DIR --learn)
python -m cleanrua.direct_memory_dexjoco --native-root /path/to/dexjoco --task click_mouse --memory-dir runs/mem --learn
```
