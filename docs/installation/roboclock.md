# RoboClock Installation

Time-critical simulation benchmark on **Isaac Sim** with **two ARX X5 arms**, measuring both physical completion and latency-aligned temporal deadlines (`LTSR`).

| Mode | Single-File Entry Points | VLA Policy Server Required |
|---|---|---|
| **Direct** | `cleanrua.direct_roboclock` · `direct_memory_roboclock` | No |
| **CaP** | `cleanrua.cap_roboclock` · `cap_memory_roboclock` | No |
| **Delegate** | `cleanrua.delegate_roboclock` | **Yes (`ws://localhost:6002`)** |
| **Monitor** | `cleanrua.monitor_roboclock` | **Yes (`ws://localhost:6002`)** |

---

## 1. Install Simulator & Agent Dependencies

Install [RoboClock](https://github.com/roboclockai/roboclock#-quick-start) and its rendering assets:
- Domains `lab`, `hospital`, `household`: **Python 3.11 + Isaac Sim 5.1**
- Domains `industry`, `sports`: **Python 3.12 + Isaac Sim 6.0.1**

Inside that environment, install CleanRUA's client packages:

```sh
pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' Pillow scipy numpy
export OMNI_KIT_ACCEPT_EULA=YES
```

*(On headless SSH sessions with a stale forwarded X11 `DISPLAY`, prefix commands with `env -u DISPLAY`.)*

---

## 2. Configure MLLM API

```sh
export CLEANRUA_MODEL_NAME=YOUR_VISION_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY
```

---

## 3. Mount Fine-Tuned Pi0.5 Inference (`Delegate` & `Monitor`)

Skip this step if running **Direct** or **CaP** only. `Delegate` and `Monitor` connect to RoboClock's official fine-tuned [`Roboclockai/pi05-roboclock`](https://huggingface.co/Roboclockai/pi05-roboclock) checkpoint (`step 7108`, `max_token_len=288`) served over XPolicyLab's WebSocket protocol on port `6002` via [`scripts/pi05/serve_roboclock.sh`](../../scripts/pi05/serve_roboclock.sh):

```sh
hf download Roboclockai/pi05-roboclock --local-dir /path/to/pi05-roboclock

GPU=0 PORT=6002 bash scripts/pi05/serve_roboclock.sh \
  /path/to/RoboDojo \
  /path/to/pi05-roboclock
```

---

## 4. Run Agents & Verify

```sh
# Direct & CaP (--inference-latency measured charges real model decision time against task deadlines; use zero for TSR)
python -m cleanrua.direct_roboclock --native-root /path/to/roboclock --domain lab --task B1 --difficulty easy --seed 0
python -m cleanrua.cap_roboclock    --native-root /path/to/roboclock --domain lab --task B1 --difficulty easy --seed 0

# VLA-backed paradigms (connects to --policy-url ws://localhost:6002 by default)
python -m cleanrua.delegate_roboclock --native-root /path/to/roboclock --domain lab --task B1 --difficulty easy --seed 0
python -m cleanrua.monitor_roboclock  --native-root /path/to/roboclock --domain lab --task B1 --difficulty easy --seed 0

# Quick simulator smoke check (no model API required)
python tests/smoke_roboclock.py --native-root /path/to/roboclock --domain lab --task B1
```
