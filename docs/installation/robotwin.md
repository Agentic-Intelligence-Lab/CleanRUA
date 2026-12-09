# RoboTwin Installation

Dual-arm manipulation benchmark on **SAPIEN** ([RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin), verified at commit `11702113eb0ef07d57222e2de88770d020b925c5`).

| Mode | Single-File Entry Points | VLA Policy Inference Required |
|---|---|---|
| **Direct** | `cleanrua.experimental.direct_robotwin` | No |
| **CaP** | `cleanrua.experimental.cap_robotwin` | No |
| **Delegate** | `cleanrua.experimental.delegate_robotwin` | **Yes (local subprocess or `--policy-url`)** |
| **Monitor** | `cleanrua.experimental.monitor_robotwin` | **Yes (local subprocess or `--policy-url`)** |

---

## 1. Install Simulator & Agent Dependencies

Follow RoboTwin 2.0's [upstream guide](https://robotwin-platform.github.io/doc/usage/install-and-download.html) (SAPIEN, Vulkan, cuRobo, MPLib, and robot/object assets), then install CleanRUA's client packages in the simulator environment:

```sh
git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git /path/to/RoboTwin
cd /path/to/RoboTwin
git checkout 11702113eb0ef07d57222e2de88770d020b925c5
git submodule update --init --recursive
bash scripts/_install.sh
bash scripts/_download_assets.sh

pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' \
  'tensorboardX>=2.6' pillow scipy pyyaml moviepy imageio-ffmpeg websockets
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

Skip this step if running **Direct** or **CaP** only. RoboTwin supports **local zero-server subprocess mounting** via [`cleanrua/experimental/robotwin_policy.py`](../../cleanrua/experimental/robotwin_policy.py) (recommended) as well as **remote WebSocket mounting**.

### Step 3.1 One-Time OpenPI & Checkpoint Setup

1. Install OpenPI inside RoboTwin's bundled `XPolicyLab` and cache the PaliGemma tokenizer once:
   ```sh
   cd /path/to/RoboTwin/XPolicyLab/policy/Pi_05 && bash install.sh
   openpi/.venv/bin/python -c 'from openpi.models.tokenizer import PaligemmaTokenizer; PaligemmaTokenizer()'
   ```
2. Download and extract the official **Aloha AgileX joint-action Pi0.5** checkpoint (~12.4 GB archive):
   ```sh
   hf download TianxingChen/RoboTwin2.0 \
     cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0.tar.gz \
     --repo-type dataset --revision 3dc3b798668feb99ac61cc9086d84cbcc3d79186 \
     --local-dir checkpoints/robotwin-pi05
   tar -xzf checkpoints/robotwin-pi05/cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0.tar.gz \
     -C checkpoints/robotwin-pi05
   ```

### Step 3.2 Mount Inference in the Agent

- **Option A — Local subprocess worker (recommended, no separate server script needed)**:  
  Pass `--policy-checkpoint` and `--policy-python` directly to the agent. [`cleanrua/experimental/robotwin_policy.py`](../../cleanrua/experimental/robotwin_policy.py) lazily spawns the OpenPI interpreter over a private Unix socket pair (~10.7 GiB total VRAM for simulator + Pi0.5):
  ```sh
  python -m cleanrua.experimental.delegate_robotwin --native-root /path/to/RoboTwin \
    --task click_bell --seed 100001 \
    --policy-checkpoint checkpoints/robotwin-pi05/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999 \
    --policy-python /path/to/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python
  ```
- **Option B — Remote/standalone XPolicyLab server + SSH tunnel**:  
  If hosting an XPolicyLab policy server on another GPU machine, forward its port locally with [`scripts/pi05/tunnel.sh`](../../scripts/pi05/tunnel.sh) (`PORT=6000 LOCAL_PORT=6000 bash scripts/pi05/tunnel.sh user@gpu-host`) and pass `--policy-url ws://localhost:6000 --policy-action-type joint` instead of `--policy-checkpoint`.

---

## 4. Run Agents & Verify

*(Note: `--seed` is the exact RoboTwin scene seed, e.g. `100000`.)*

```sh
# Model-only paradigms
python -m cleanrua.experimental.direct_robotwin --native-root /path/to/RoboTwin --task stack_blocks_two --seed 100000
python -m cleanrua.experimental.cap_robotwin    --native-root /path/to/RoboTwin --task stack_blocks_two --seed 100000

# Monitor with local Pi0.5 subprocess worker
python -m cleanrua.experimental.monitor_robotwin --native-root /path/to/RoboTwin --task click_bell --seed 100001 \
  --policy-checkpoint checkpoints/robotwin-pi05/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999 \
  --policy-python /path/to/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python

# Quick simulator smoke check (no model API or VLA required)
python tests/smoke_robotwin.py --native-root /path/to/RoboTwin --task stack_blocks_two --seed 100000
```
