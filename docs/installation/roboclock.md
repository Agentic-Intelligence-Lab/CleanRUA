# RoboClock Installation

Time-critical simulation benchmark on **Isaac Sim** with **two ARX X5 arms**, measuring both physical completion and latency-aligned temporal deadlines (`LTSR`).

| Mode | Single-File Entry Points | VLA Policy Server Required |
|---|---|---|
| **Direct** | `cleanrua.direct_roboclock` | No |
| **CaP** | `cleanrua.cap_roboclock` | No |

*(RoboClock does not currently define `Delegate` or `Monitor` VLA modes.)*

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

## 3. Run Agents & Verify

```sh
# Direct & CaP (--inference-latency measured charges real model decision time against task deadlines; use zero for TSR)
python -m cleanrua.direct_roboclock --native-root /path/to/roboclock --domain lab --task B1 --difficulty easy --seed 0
python -m cleanrua.cap_roboclock    --native-root /path/to/roboclock --domain lab --task B1 --difficulty easy --seed 0

# Quick simulator smoke check (no model API required)
python tests/smoke_roboclock.py --native-root /path/to/roboclock --domain lab --task B1
```
