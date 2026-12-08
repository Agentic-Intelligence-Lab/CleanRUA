# CleanRUA (Clean Implementations of Robot-Use Agents)

[Project Page](https://cleanrua.agentic-intelligence-lab.org/) | [Installation](docs/installation.md) | [Evaluation](docs/evaluation.md) | [Paper](https://arxiv.org/) | [License](LICENSE) <!-- TODO: link the CleanRUA paper once it has an arXiv ID. -->

Following the *CleanRL* design philosophy, CleanRUA provides single-file, high-quality implementations of robot-use agents for reproducible research. The highlighted features are:

- Each code file contains a whole agent, including the prompt, tools, and the interaction loop.
- The environments are plain Gymnasium environments, from simulation benchmarks to real Franka arms.
- CleanRUA aims to reveal the lower bound of a model's embodied capability through the most minimal harness.

<img alt="Successful episodes, from left to right: Direct stacking blocks on RoboDojo, Monitor lifting the bucket with the boxed food inside on DexJoCo, Direct stacking two blocks on RoboTwin, and a real Franka arm stacking the red cube on the blue cube with Qwen4-Max" src="docs/assets/demo.gif" width="100%" />

## Get started

> [!NOTE]
> It takes two steps to run CleanRUA:
>
> - **Install an environment.** Each one is a plain Gymnasium environment, simulated or real.
>
>   | Environment | Type | Robot | Installation |
>   |---|---|---|---|
>   | RoboDojo | Simulation | Two ARX X5 arms | [Guide](docs/installation/robodojo.md) |
>   | RoboClock | Simulation | Two ARX X5 arms, time-critical tasks | [Guide](docs/installation/roboclock.md) |
>   | DexJoCo | Simulation | Panda arms with Allegro hands | [Guide](docs/installation/dexjoco.md) |
>   | Franka | Real world | Franka arms, your own drivers | [Guide](docs/installation/franka.md) |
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

| Type | Environment | 🕹️ Direct | 💻 CaP | 🤝 Delegate | 👀 Monitor |
|---|---|---|---|---|---|
| **Simulation** | RoboDojo | [`direct_robodojo.py`](cleanrua/direct_robodojo.py)<br>[`direct_depth_robodojo.py`](cleanrua/direct_depth_robodojo.py)<br>[`direct_solve_robodojo.py`](cleanrua/direct_solve_robodojo.py)<br>[`direct_memory_robodojo.py`](cleanrua/direct_memory_robodojo.py) | [`cap_robodojo.py`](cleanrua/cap_robodojo.py)<br>[`cap_depth_robodojo.py`](cleanrua/cap_depth_robodojo.py)<br>[`cap_memory_robodojo.py`](cleanrua/cap_memory_robodojo.py) | [`delegate_robodojo.py`](cleanrua/delegate_robodojo.py)<br>[`delegate_depth_robodojo.py`](cleanrua/delegate_depth_robodojo.py)<br>[`delegate_memory_robodojo.py`](cleanrua/delegate_memory_robodojo.py) | [`monitor_robodojo.py`](cleanrua/monitor_robodojo.py)<br>[`monitor_depth_robodojo.py`](cleanrua/monitor_depth_robodojo.py)<br>[`monitor_memory_robodojo.py`](cleanrua/monitor_memory_robodojo.py) |
|  | RoboClock | [`direct_roboclock.py`](cleanrua/direct_roboclock.py) | [`cap_roboclock.py`](cleanrua/cap_roboclock.py) | — | — |
|  | DexJoCo | [`direct_dexjoco.py`](cleanrua/direct_dexjoco.py)<br>[`direct_memory_dexjoco.py`](cleanrua/direct_memory_dexjoco.py) | [`cap_dexjoco.py`](cleanrua/cap_dexjoco.py)<br>[`cap_explore_dexjoco.py`](cleanrua/cap_explore_dexjoco.py)<br>[`cap_memory_dexjoco.py`](cleanrua/cap_memory_dexjoco.py) | [`delegate_dexjoco.py`](cleanrua/delegate_dexjoco.py)<br>[`delegate_memory_dexjoco.py`](cleanrua/delegate_memory_dexjoco.py) | [`monitor_dexjoco.py`](cleanrua/monitor_dexjoco.py)<br>[`monitor_memory_dexjoco.py`](cleanrua/monitor_memory_dexjoco.py) |
| **Real world** | Franka | [`direct_franka.py`](cleanrua/direct_franka.py) | — | — | — |

- `Direct`: An MLLM moves the arms itself with motion tools, sending target poses to inverse kinematics.
- `CaP`: An MLLM writes Python programs that move the arms through a robot API.
- `Delegate`: An MLLM breaks the task into sub-task instructions for a VLA, and can also move the arms itself.
- `Monitor`: A VLA does the task while an MLLM watches it, letting it go on or correcting failures with motion tools.

Variants: a file named after the paradigm and environment alone is the plain paradigm; `depth` adds metric-depth queries, `solve` plans sparse ordered keyposes following SOLVE, `explore` compiles its exploration into a Python policy, and `memory` keeps a per-task playbook across episodes.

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
