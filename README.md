# CleanRUA (Clean Implementations of Robot-Use Agents)

[Project Page](https://cleanrua.agentic-intelligence-lab.org/) | [Evaluation Summary](docs/evaluation.md) | [Paper](https://arxiv.org/) | [License](LICENSE) <!-- TODO: link the CleanRUA paper once it has an arXiv ID. -->

Following the *CleanRL* design philosophy, CleanRUA provides single-file, high-quality implementations of robot-use agents for reproducible research. Each code file contains a whole agent, including the prompt, tools, and the interaction loop. The environments are plain Gymnasium environments.

<img alt="Successful episodes, from left to right: Direct stacking blocks on RoboDojo, Monitor lifting the bucket with the boxed food inside on DexJoCo, Direct stacking two blocks on RoboTwin, and a real Franka arm stacking the red cube on the blue cube with Qwen4-Max" src="docs/assets/demo.gif" width="100%" />

## Get started

> [!NOTE]
> It takes two steps to run CleanRUA:
>
> - **Install an environment.** Each one is a plain Gymnasium environment, simulated or real, with its own concise setup and VLA policy mounting guide:
>
>   | Environment | Type | Robot | VLA Mounting (`Delegate` / `Monitor`) | Installation |
>   |---|---|---|---|---|
>   | RoboDojo | Simulation | Two ARX X5 arms | [`scripts/pi05/serve.sh`](scripts/pi05/serve.sh) (`ws://localhost:6000`) + [`tunnel.sh`](scripts/pi05/tunnel.sh) | [Guide](docs/installation/robodojo.md) |
>   | RoboClock | Simulation | Two ARX X5 arms, time-critical tasks | — (Model-only `Direct` / `CaP`) | [Guide](docs/installation/roboclock.md) |
>   | DexJoCo | Simulation | Panda arms with Allegro hands | [`scripts/pi05/serve_dexjoco.sh`](scripts/pi05/serve_dexjoco.sh) (`ws://localhost:6001`) + [`tunnel.sh`](scripts/pi05/tunnel.sh) | [Guide](docs/installation/dexjoco.md) |
>   | RoboTwin | Simulation | Dual arms (native embodiment) | [`cleanrua_utils/robotwin_policy.py`](cleanrua_utils/robotwin_policy.py) (`--policy-checkpoint`) or `--policy-url` | [Guide](docs/installation/robotwin.md) |
>   | Franka | Real world | Franka arms, your own drivers | — (`station.json` hardware drivers) | [Guide](docs/installation/franka.md) |
>
> - **Run an agent.** Each agent file pairs one algorithm with one environment; configure your MLLM and start the agent.
>   ```sh
>   export CLEANRUA_MODEL_NAME=YOUR_MODEL
>   export CLEANRUA_BASE_URL=YOUR_PROVIDER
>   export CLEANRUA_API_KEY=YOUR_API_KEY
>   # Solve RoboDojo tasks with the `direct` mode.
>   python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
>   ```

## Algorithms implemented

| Algorithm | Description | Variants implemented |
|---|---|---|
| Direct | <img src="docs/assets/paradigms/direct.svg" width="360" alt="Direct: the MLLM sends a target pose to inverse kinematics, which moves the robot." /><br>An MLLM moves the arms with motion tools. | [`direct_robodojo.py`](cleanrua/direct_robodojo.py)<br>[`direct_roboclock.py`](cleanrua/direct_roboclock.py)<br>[`direct_robotwin.py`](cleanrua/direct_robotwin.py)<br>[`direct_dexjoco.py`](cleanrua/direct_dexjoco.py)<br>[`direct_franka.py`](cleanrua/direct_franka.py)<br>[`direct_memory_robodojo.py`](cleanrua/direct_memory_robodojo.py)<br>[`direct_memory_dexjoco.py`](cleanrua/direct_memory_dexjoco.py) |
| CaP | <img src="docs/assets/paradigms/cap.svg" width="360" alt="CaP: the MLLM sends a program to a Python robot API, which moves the robot." /><br>An MLLM writes Python programs that move the arms through a robot API. | [`cap_robodojo.py`](cleanrua/cap_robodojo.py)<br>[`cap_roboclock.py`](cleanrua/cap_roboclock.py)<br>[`cap_robotwin.py`](cleanrua/cap_robotwin.py)<br>[`cap_dexjoco.py`](cleanrua/cap_dexjoco.py)<br>[`cap_delegate_robodojo.py`](cleanrua/cap_delegate_robodojo.py)<br>[`cap_delegate_dexjoco.py`](cleanrua/cap_delegate_dexjoco.py)<br>[`cap_explore_dexjoco.py`](cleanrua/cap_explore_dexjoco.py)<br>[`cap_memory_robodojo.py`](cleanrua/cap_memory_robodojo.py)<br>[`cap_memory_dexjoco.py`](cleanrua/cap_memory_dexjoco.py) |
| Delegate | <img src="docs/assets/paradigms/delegate.svg" width="360" alt="Delegate: the MLLM sends an instruction to a VLA, Pi0.5, which moves the robot." /><br>An MLLM gives sub-task instructions to a VLA and can also move the arms itself. | [`delegate_robodojo.py`](cleanrua/delegate_robodojo.py)<br>[`delegate_robotwin.py`](cleanrua/delegate_robotwin.py)<br>[`delegate_dexjoco.py`](cleanrua/delegate_dexjoco.py)<br>[`delegate_memory_robodojo.py`](cleanrua/delegate_memory_robodojo.py)<br>[`delegate_memory_dexjoco.py`](cleanrua/delegate_memory_dexjoco.py) |
| Monitor | <img src="docs/assets/paradigms/monitor.svg" width="360" alt="Monitor: a VLA works on the task instruction while the MLLM lets it go on or corrects the robot." /><br>A VLA does the task; an MLLM watches it and corrects failures with motion tools. | [`monitor_robodojo.py`](cleanrua/monitor_robodojo.py)<br>[`monitor_robotwin.py`](cleanrua/monitor_robotwin.py)<br>[`monitor_dexjoco.py`](cleanrua/monitor_dexjoco.py)<br>[`monitor_memory_robodojo.py`](cleanrua/monitor_memory_robodojo.py)<br>[`monitor_memory_dexjoco.py`](cleanrua/monitor_memory_dexjoco.py) |

RoboDojo also provides self-contained RGB-D metric-depth agents ([`direct_depth_robodojo.py`](cleanrua/direct_depth_robodojo.py), [`cap_depth_robodojo.py`](cleanrua/cap_depth_robodojo.py), [`delegate_depth_robodojo.py`](cleanrua/delegate_depth_robodojo.py), [`monitor_depth_robodojo.py`](cleanrua/monitor_depth_robodojo.py)). Benchmark and validation results across all environments are summarized in [docs/evaluation.md](docs/evaluation.md).

## Cite us

```bibtex
@misc{cleanrua2026yuan,
  title        = {CleanRUA: Clean Implementations of Robot-Use Agents},
  author       = {Mingqi Yuan, Xudong Wu, Dongchen Zheng, Jiayu Chen},
  year         = {2026},
  howpublished = {\url{https://github.com/Agentic-Intelligence-Lab/CleanRUA}},
}
```

## Acknowledgements

CleanRUA builds on many open projects, listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md). We thank their authors.

## License

CleanRUA is released under the [MIT License](LICENSE).
