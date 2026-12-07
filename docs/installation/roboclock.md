# RoboClock

RoboClock support uses its native Gym environment, clock and physical/temporal scoring.
[`direct_roboclock.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_roboclock.py) exposes `move`, `hold` and `give_up`;
[`cap_roboclock.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/cap_roboclock.py) exposes `run_code` and `give_up`, with persistent
Python variables and `robot.state()`, `robot.time()`, `robot.move()` and `robot.hold()`.
Both are complete single-file agents. Only simulation and URDF kinematics are shared in
[`roboclock_env.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua_utils/roboclock_env.py).

## Installation and running agents

Install RoboClock and its rendering assets following its [upstream guide](https://github.com/roboclockai/roboclock#-quick-start).
The examples below assume its checkout is at `references/roboclock`; this dependency is not bundled with CleanRUA.
Use Python 3.11 with Isaac Sim 5.1 for `lab`, `hospital` or `household`. `industry` and `sports`
require Python 3.12 with Isaac Sim 6.0.1. Install the CleanRUA client dependencies in that environment.
For headless SSH sessions with a stale forwarded display, prefix the launch with `env -u DISPLAY`;
set `OMNI_KIT_ACCEPT_EULA=YES` as in RoboClock's installation guide:

```sh
pip install httpx tyro 'pydantic>=2' Pillow scipy gymnasium numpy
export CLEANRUA_MODEL_NAME=YOUR_MODEL
export CLEANRUA_BASE_URL=YOUR_PROVIDER
export CLEANRUA_API_KEY=YOUR_API_KEY
python -m cleanrua.direct_roboclock --native-root references/roboclock --domain lab --task B1 --difficulty easy --seed 0
python -m cleanrua.cap_roboclock --native-root references/roboclock --domain lab --task B1 --difficulty easy --seed 0
```

## Session bridge

For in-session model calls without an external API, use the existing bridge instead:

```sh
python -m scripts.memory.session_bridge --directory runs/roboclock_bridge \
  --context-mode isolated --module cleanrua.direct_roboclock -- \
  --native-root references/roboclock --domain lab --task B1 --difficulty easy --seed 0
# Replace the module with cleanrua.cap_roboclock for CaP; use a new bridge directory.
```

Each bridge request needs a fresh request-only actor and its receipt; see the
[session workflow](robodojo.md#6-scene-depth-variants).
The bridge supplies transport, not an automatic model worker, and cannot enforce full HTTP-model equivalence.

## Timing and control

The default `--inference-latency measured` replays the wall time of each model decision,
including transport, retries and bridge dispatch/wait, under the **previous motor targets**.
Rendering and local motion/program execution are outside that measurement. `--control-delay`
adds simulated seconds once per decision. No additional model query or interface delay is charged for
individual moves within a CaP program. A native deadline reached during replay cancels the new action.
`--inference-latency zero` skips model latency but retains control delay: this measures TSR,
not latency-aligned LTSR. Session dispatch time is included in measured runs, so those timings
are not a substitute for a model server's deployment latency. Only block-and-replay is implemented.

Poses use RoboClock's native tool point (local +Z toward the fingers), with world metres and
fixed-axis XYZ Euler radians. Joint paths use observation-calibrated IK and 0.6 rad/s interpolation;
they do not provide obstacle avoidance. Requested gripper changes follow measured pose arrival.
`hold` takes seconds. `give_up` keeps the previous targets active until native termination;
there is no tool to declare success. Programs execute trusted Python, as in the other CaP variants.

## Results and validation

Each run saves current camera frames, tool feedback, query timings, a manifest and `result.json`
with native `task_success`, `temporal_success`, `joint_success` and stage `score`.
`success` aliases `joint_success`. Completed native episodes also enter `episodes.jsonl`;
safeguard/model-error interruptions remain in `result.json` with `benchmark_complete=false`.

```sh
# Requires the RoboClock source checkout; no simulator or model API is started.
python -m unittest discover -s tests -p test_roboclock.py -v
# Real simulator: both variants, three cameras, latency replay and a 1 cm lift; no model API.
python tests/smoke_roboclock.py --native-root references/roboclock --domain lab --task B1
```

Validation on 2026-12-07: 18 RoboClock CPU tests and 5 session-bridge regression tests passed.
Both Direct and CaP passed a real `lab/B1` control smoke test with three cameras, latency replay
and a 1 cm tool lift. GPU validation currently covers `lab/B1` on Isaac Sim 5.1.

One complete Direct trial used the isolated session bridge with measured latency:

| Task | Difficulty / seed | Episodes | Physical / temporal success | Score | Model calls | End |
|---|---|---|---|---|---|---|
| `lab/B1` hotplate alarm | Easy / 0 | 1 | No / No | 0 | 4 | Native 120 s horizon |

Each model call took 27.8–31.4 s including session overhead, exceeding the 4.69 s alarm-response
window. The first action therefore started after the response deadline. Wall time was 165 s;
no external model API was used. This single integration trial does not estimate model quality
or deployment latency. See the [machine-readable result](../assets/results/roboclock-session-b1.json).
