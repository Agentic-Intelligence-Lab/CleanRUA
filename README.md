# CleanRUA (Clean Implementations of Robot-Use Agents)

[Documentation](https://cleanrua.agentic-intelligence-lab.org/) | [News](docs/news.md) | [Examples](docs/examples.md) | [Paper](https://arxiv.org/) | [License](LICENSE) <!-- TODO: link the CleanRUA paper once it has an arXiv ID. -->

Following the *CleanRL* design philosophy, CleanRUA provides single-file, high-quality implementations of robot-use agents for reproducible research. Each code file contains a whole agent, including the prompt, tools, and the interaction loop. The environments are plain Gymnasium environments.

<img alt="Successful episodes, from left to right: Direct stacking blocks on RoboDojo, Monitor lifting the bucket with the boxed food inside on DexJoCo, Direct stacking two blocks on RoboTwin, and a real Franka arm stacking the red cube on the blue cube with Qwen4-Max" src="docs/demo.gif" width="100%" />

## Get started

> [!NOTE]
> It takes two steps to run CleanRUA:
>
> - **Install an environment.** Each one is a plain Gymnasium environment, simulated or real.
>
>   | Environment | Type | Robot | Installation |
>   |---|---|---|---|
>   | RoboDojo | Simulation | Two ARX X5 arms | [Guide](docs/installation/robodojo.md) |
>   | RoboClock | Simulation | Two ARX X5 arms, time-critical tasks | [Guide](#roboclock) |
>   | DexJoCo | Simulation | Panda arms with Allegro hands | [Guide](docs/installation/dexjoco.md) |
>   | RoboTwin | Simulation | Dual arms (native embodiment) | [Guide](docs/installation/robotwin.md) |
>   | Franka | Real world | Franka arms, your own drivers | [Guide](docs/environments/franka.md) |
>
> - **Run an agent.** Each agent file pairs one algorithm with one environment, configure your MLLM and start the agent.
>   ```sh
>   export CLEANRUA_MODEL_NAME=YOUR_MODEL
>   export CLEANRUA_BASE_URL=YOUR_PROVIDER
>   export CLEANRUA_API_KEY=YOUR_API_KEY
>   # Solve the RoboDojo tasks with the `direct` mode.
>   python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
>   ```

## Algorithms implemented

| Algorithm | Description | Variants implemented |
|---|---|---|
| Direct | <img src="docs/paradigms/direct.svg" width="360" alt="Direct: the MLLM sends a target pose to inverse kinematics, which moves the robot." /><br>An MLLM moves the arms with motion tools. | [`direct_robodojo.py`](cleanrua/direct_robodojo.py)<br>[`direct_roboclock.py`](cleanrua/direct_roboclock.py)<br>[`direct_robotwin.py`](cleanrua/direct_robotwin.py)<br>[`direct_dexjoco.py`](cleanrua/direct_dexjoco.py)<br>[`direct_franka.py`](cleanrua/direct_franka.py) |
| CaP | <img src="docs/paradigms/cap.svg" width="360" alt="CaP: the MLLM sends a program to a Python robot API, which moves the robot." /><br>An MLLM writes Python programs that move the arms through a robot API. | [`cap_robodojo.py`](cleanrua/cap_robodojo.py)<br>[`cap_roboclock.py`](cleanrua/cap_roboclock.py)<br>[`cap_robotwin.py`](cleanrua/cap_robotwin.py)<br>[`cap_dexjoco.py`](cleanrua/cap_dexjoco.py)<br>[`cap_delegate_robodojo.py`](cleanrua/cap_delegate_robodojo.py)<br>[`cap_delegate_dexjoco.py`](cleanrua/cap_delegate_dexjoco.py)<br>[`cap_explore_dexjoco.py`](cleanrua/cap_explore_dexjoco.py) |
| Delegate | <img src="docs/paradigms/delegate.svg" width="360" alt="Delegate: the MLLM sends an instruction to a VLA, Pi0.5, which moves the robot." /><br>An MLLM gives sub-task instructions to a VLA and can also move the arms itself. | [`delegate_robodojo.py`](cleanrua/delegate_robodojo.py)<br>[`delegate_robotwin.py`](cleanrua/delegate_robotwin.py)<br>[`delegate_dexjoco.py`](cleanrua/delegate_dexjoco.py) |
| Monitor | <img src="docs/paradigms/monitor.svg" width="360" alt="Monitor: a VLA works on the task instruction while the MLLM lets it go on or corrects the robot." /><br>A VLA does the task; an MLLM watches it and corrects failures with motion tools. | [`monitor_robodojo.py`](cleanrua/monitor_robodojo.py)<br>[`monitor_robotwin.py`](cleanrua/monitor_robotwin.py)<br>[`monitor_dexjoco.py`](cleanrua/monitor_dexjoco.py) |


RoboDojo also has self-contained scene-depth variants:
[`direct_depth_robodojo.py`](cleanrua/direct_depth_robodojo.py),
[`cap_depth_robodojo.py`](cleanrua/cap_depth_robodojo.py),
[`delegate_depth_robodojo.py`](cleanrua/delegate_depth_robodojo.py), and
[`monitor_depth_robodojo.py`](cleanrua/monitor_depth_robodojo.py).
They query RGB-aligned metric depth for visible surface geometry; optional depth previews use `--depth-images`.
See the [depth and session-bridge guide](docs/installation/robodojo.md#6-scene-depth-variants).

## RoboClock

RoboClock support uses its native Gym environment, clock and physical/temporal scoring.
[`direct_roboclock.py`](cleanrua/direct_roboclock.py) exposes `move`, `hold` and `give_up`;
[`cap_roboclock.py`](cleanrua/cap_roboclock.py) exposes `run_code` and `give_up`, with persistent
Python variables and `robot.state()`, `robot.time()`, `robot.move()` and `robot.hold()`.
Both are complete single-file agents. Only simulation and URDF kinematics are shared in
[`roboclock_env.py`](cleanrua_utils/roboclock_env.py).

Install RoboClock and its rendering assets following its [upstream guide](https://github.com/roboclockai/roboclock#-quick-start).
The examples below assume its checkout is at `references/roboclock`; this dependency is not bundled with CleanRUA.
Use Python 3.11 with Isaac Sim 5.1 for `lab`, `hospital` or `household`. `industry` and `sports`
require Python 3.12 with Isaac Sim 6.0.1. Install the CleanRUA client dependencies in that environment.
For headless SSH sessions with a stale forwarded display, prefix the launch with `env -u DISPLAY`;
set `OMNI_KIT_ACCEPT_EULA=YES` as in RoboClock's installation guide:

```sh
pip install httpx tyro pydantic Pillow scipy gymnasium numpy
python -m cleanrua.direct_roboclock --native-root references/roboclock --domain lab --task B1 --difficulty easy --seed 0
python -m cleanrua.cap_roboclock --native-root references/roboclock --domain lab --task B1 --difficulty easy --seed 0
```

These commands use the `CLEANRUA_MODEL_NAME`, `CLEANRUA_BASE_URL` and `CLEANRUA_API_KEY` settings above.
For in-session model calls without an external API, use the existing bridge instead:

```sh
python -m scripts.memory.session_bridge --directory runs/roboclock_bridge \
  --context-mode isolated --module cleanrua.direct_roboclock -- \
  --native-root references/roboclock --domain lab --task B1 --difficulty easy --seed 0
# Replace the module with cleanrua.cap_roboclock for CaP; use a new bridge directory.
```

Each bridge request needs a fresh request-only actor and its receipt; see the
[session workflow](docs/installation/robodojo.md#6-scene-depth-variants).
The bridge supplies transport, not an automatic model worker, and cannot enforce full HTTP-model equivalence.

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
or deployment latency. See the [machine-readable result](docs/assets/results/roboclock-session-b1.json).

## Cite us

```bibtex
@misc{cleanrua2026yuan,
  title        = {CleanRUA: Clean Implementations of Robot-Use Agents},
  author       = {Mingqi Yuan, Xudong Wu, Dongchen Zheng, Le Xu, Qijun He, Xiaoquan Sun, Jiayu Chen},
  year         = {2026},
  howpublished = {\url{https://github.com/Agentic-Intelligence-Lab/CleanRUA}},
}
```

## Acknowledgements

CleanRUA builds on many open projects, listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md). We thank their authors.

## License

CleanRUA is released under the [MIT License](LICENSE).
