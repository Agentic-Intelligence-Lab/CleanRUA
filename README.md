# CleanRUA (Clean Implementations of Robot-Use Agents)

[Project Page](https://cleanrua.agentic-intelligence-lab.org/) | [Installation](docs/installation.md) | [Evaluation](docs/evaluation.md) | [Paper](https://arxiv.org/) | [License](LICENSE) <!-- TODO: link the CleanRUA paper once it has an arXiv ID. -->

Following the *CleanRL* design philosophy, CleanRUA provides single-file, high-quality implementations of robot-use agents for reproducible research. The highlighted features are:

- Each code file contains a whole agent, including the prompt, tools, and the interaction loop.
- The environments are plain Gymnasium environments, from simulation benchmarks to real robots.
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
>   | ARX X5 | Real world | ARX X5 arms, your own drivers | [Guide](docs/installation/arx.md) |
>
> - **Run an agent.** Each agent file pairs one algorithm with one environment, configure your MLLM and start the agent.
>   ```sh
>   export CLEANRUA_MODEL_NAME=YOUR_MODEL
>   export CLEANRUA_BASE_URL=YOUR_PROVIDER
>   export CLEANRUA_API_KEY=YOUR_API_KEY
>   # Solve RoboDojo tasks with the `direct` mode.
>   python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
>   ```

## Algorithms Implemented

- `Direct`: An MLLM moves the arms itself with motion tools, sending target poses to inverse kinematics.
  + [`direct_robodojo.py`](cleanrua/direct_robodojo.py)
  + [`direct_roboclock.py`](cleanrua/direct_roboclock.py)
  + [`direct_dexjoco.py`](cleanrua/direct_dexjoco.py)
  + [`direct_franka.py`](cleanrua/direct_franka.py)
  + [`direct_arx.py`](cleanrua/direct_arx.py)
- `CaP`: An MLLM writes Python programs that move the arms through a robot API.
  + [`cap_robodojo.py`](cleanrua/cap_robodojo.py)
  + [`cap_roboclock.py`](cleanrua/cap_roboclock.py)
  + [`cap_dexjoco.py`](cleanrua/cap_dexjoco.py)
- `Memory`: Keeps a per-task playbook across episodes (Direct and CaP).
  + [`direct_memory_robodojo.py`](cleanrua/direct_memory_robodojo.py)
  + [`direct_memory_roboclock.py`](cleanrua/direct_memory_roboclock.py)
  + [`direct_memory_dexjoco.py`](cleanrua/direct_memory_dexjoco.py)
  + [`cap_memory_robodojo.py`](cleanrua/cap_memory_robodojo.py)
  + [`cap_memory_roboclock.py`](cleanrua/cap_memory_roboclock.py)
  + [`cap_memory_dexjoco.py`](cleanrua/cap_memory_dexjoco.py)
- `Adaptive Thinking`: Dynamically allocates per-turn reasoning effort across low, medium, and high tiers via a training-free per-episode controller (Direct and CaP).
  + [`direct_adaptive_robodojo.py`](cleanrua/direct_adaptive_robodojo.py)
  + [`direct_adaptive_roboclock.py`](cleanrua/direct_adaptive_roboclock.py)
  + [`direct_adaptive_dexjoco.py`](cleanrua/direct_adaptive_dexjoco.py)
  + [`cap_adaptive_robodojo.py`](cleanrua/cap_adaptive_robodojo.py)
  + [`cap_adaptive_roboclock.py`](cleanrua/cap_adaptive_roboclock.py)
  + [`cap_adaptive_dexjoco.py`](cleanrua/cap_adaptive_dexjoco.py)
- `Delegate`: An MLLM breaks the task into sub-task instructions for a VLA, and can also move the arms itself.
  + [`delegate_robodojo.py`](cleanrua/delegate_robodojo.py)
  + [`delegate_roboclock.py`](cleanrua/delegate_roboclock.py)
  + [`delegate_dexjoco.py`](cleanrua/delegate_dexjoco.py)
- `Monitor`: A VLA does the task while an MLLM watches it, letting it go on or correcting failures with motion tools.
  + [`monitor_robodojo.py`](cleanrua/monitor_robodojo.py)
  + [`monitor_roboclock.py`](cleanrua/monitor_roboclock.py)
  + [`monitor_dexjoco.py`](cleanrua/monitor_dexjoco.py)

## Evaluation Results

We evaluate 7 frontier MLLMs across all 4 minimal-harness RUA paradigms (`Direct`, `CaP`, `Delegate`, `Monitor`), cross-layout single-file playbook memory (`Direct+Memory`, `CaP+Memory`), and adaptive thinking (`Direct+Adaptive`, `CaP+Adaptive`) on 5 representative tasks spanning RoboDojo, DexJoCo, and RoboClock (528 core + memory episodes and 130 adaptive thinking episodes, zero excluded runs).

<img alt="Average performance of 7 frontier MLLMs across Direct, CaP, Delegate, and Monitor paradigms" src="docs/assets/figures/q1_paradigms_overview.png" width="100%" />

More detailed evaluation results can be found in [docs/evaluation.md](docs/evaluation.md).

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
