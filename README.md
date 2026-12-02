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

| Algorithm | What the MLLM emits | What executes it | Implementations |
|---|---|---|---|
| **Direct**<br><img src="docs/paradigms/direct.svg" width="360" alt="Direct: the MLLM sends a target pose to inverse kinematics, which moves the robot; images and state return." /> | A target pose, one motion per turn | Inverse kinematics | [`direct_robodojo.py`](cleanrua/direct_robodojo.py)<br>[`direct_robotwin.py`](cleanrua/direct_robotwin.py)<br>[`direct_dexjoco.py`](cleanrua/direct_dexjoco.py)<br>[`direct_franka.py`](cleanrua/direct_franka.py) |
| **CaP**<br><img src="docs/paradigms/cap.svg" width="360" alt="CaP: the MLLM sends a program to a Python robot API, which moves the robot; images and state return." /> | A Python program | A robot API called by the program | [`cap_robodojo.py`](cleanrua/cap_robodojo.py)<br>[`cap_robotwin.py`](cleanrua/cap_robotwin.py)<br>[`cap_dexjoco.py`](cleanrua/cap_dexjoco.py)<br>[`cap_delegate_robodojo.py`](cleanrua/cap_delegate_robodojo.py)<br>[`cap_delegate_dexjoco.py`](cleanrua/cap_delegate_dexjoco.py)<br>[`cap_explore_dexjoco.py`](cleanrua/cap_explore_dexjoco.py) |
| **Delegate**<br><img src="docs/paradigms/delegate.svg" width="360" alt="Delegate: the MLLM sends an instruction to a VLA (Pi0.5), which moves the robot; images and state return." /> | A sub-task instruction | A VLA (such as Pi0.5) | [`delegate_robodojo.py`](cleanrua/delegate_robodojo.py)<br>[`delegate_robotwin.py`](cleanrua/delegate_robotwin.py)<br>[`delegate_dexjoco.py`](cleanrua/delegate_dexjoco.py) |
| **Monitor**<br><img src="docs/paradigms/monitor.svg" width="360" alt="Monitor: the MLLM sends go-on or correction signals to a VLA running the task instruction, which moves the robot; images and state return." /> | "Continue", or a correction | A VLA with the task instruction, plus the MLLM's motion tools | [`monitor_robodojo.py`](cleanrua/monitor_robodojo.py)<br>[`monitor_robotwin.py`](cleanrua/monitor_robotwin.py)<br>[`monitor_dexjoco.py`](cleanrua/monitor_dexjoco.py) |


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
