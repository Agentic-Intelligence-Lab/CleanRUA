# CleanRUA (Clean Implementations of Robot-Use Agents)

[Documentation](https://cleanrua.agentic-intelligence-lab.org/) | [News](docs/news.md) | [Examples](docs/examples.md) | [Paper](https://arxiv.org/) | [License](LICENSE) <!-- TODO: link the CleanRUA paper once it has an arXiv ID. -->

Following the *CleanRL* design philosophy, CleanRUA provides single-file, high-quality implementations of robot-use agents for reproducible research. Each code file contains a whole agent, including the prompt, tools, and the interaction loop. The environments are plain Gymnasium environments.

<img alt="Successful episodes, from left to right: Direct stacking blocks on RoboDojo, Monitor lifting the bucket with the boxed food inside on DexJoCo, and a real Franka arm stacking the red cube on the blue cube with Qwen4-Max" src="docs/demo.gif" width="100%" />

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

| Algorithm | Description | Prototype | Variants implemented |
|---|---|---|---|
| Direct | <img src="docs/paradigms/direct.svg" width="360" alt="Direct: the MLLM sends a target pose to inverse kinematics, which moves the robot." /><br>An MLLM moves the arms with motion tools. | [`direct.py`](cleanrua/direct.py) | [`direct_robodojo.py`](cleanrua/direct_robodojo.py)<br>[`direct_robotwin.py`](cleanrua/direct_robotwin.py)<br>[`direct_franka.py`](cleanrua/direct_franka.py) |
| CaP | <img src="docs/paradigms/cap.svg" width="360" alt="CaP: the MLLM sends a program to a Python robot API, which moves the robot." /><br>An MLLM writes Python programs that move the arms through a robot API. | [`cap.py`](cleanrua/cap.py) | [`cap_robodojo.py`](cleanrua/cap_robodojo.py)<br>[`cap_robotwin.py`](cleanrua/cap_robotwin.py)<br>[`cap_delegate_robodojo.py`](cleanrua/cap_delegate_robodojo.py)<br>[`cap_delegate_dexjoco.py`](cleanrua/cap_delegate_dexjoco.py)<br>[`cap_explore_dexjoco.py`](cleanrua/cap_explore_dexjoco.py) |
| Delegate | <img src="docs/paradigms/delegate.svg" width="360" alt="Delegate: the MLLM sends an instruction to a VLA, Pi0.5, which moves the robot." /><br>An MLLM gives sub-task instructions to a VLA and can also move the arms itself. | [`delegate.py`](cleanrua/delegate.py) | [`delegate_robodojo.py`](cleanrua/delegate_robodojo.py)<br>[`delegate_robotwin.py`](cleanrua/delegate_robotwin.py)<br>[`delegate_dexjoco.py`](cleanrua/delegate_dexjoco.py) |
| Monitor | <img src="docs/paradigms/monitor.svg" width="360" alt="Monitor: a VLA works on the task instruction while the MLLM lets it go on or corrects the robot." /><br>A VLA does the task; an MLLM watches it and corrects failures with motion tools. | [`monitor.py`](cleanrua/monitor.py) | [`monitor_robodojo.py`](cleanrua/monitor_robodojo.py)<br>[`monitor_robotwin.py`](cleanrua/monitor_robotwin.py)<br>[`monitor_dexjoco.py`](cleanrua/monitor_dexjoco.py) |

Agents that learn across episodes wrap a paradigm: [`memory.py`](cleanrua/memory.py) is the prototype of carrying lessons from one episode of a task into the next.

## RoboTwin 2.0

All four paradigms run native RoboTwin tasks as independent single-file agents. Direct and CaP use native
end-effector planning; Delegate and Monitor additionally use the official Pi_05 joint-action checkpoint.
The VLA runs in a local child process with its own OpenPI environment, without a policy server.
Task setup, exact scene seeds, action limits and success checks remain native.

After [installing RoboTwin](docs/installation/robotwin.md), the current conversation can supply high-level model
replies through the session bridge, without an external model API:

```sh
python -m scripts.memory.session_bridge --directory runs/robotwin-direct-session \
  --module cleanrua.direct_robotwin -- --native-root /path/to/RoboTwin \
  --task stack_blocks_two --seed 100001 --no-capture-video
```

Read the bridge's `request.json` and camera images, then write a tool call to `reply.json` as described in the
[run guide](docs/installation/robotwin.md#run-using-the-current-conversation). The same guide covers CaP and
local checkpoint setup for Delegate/Monitor.

[Local validation](docs/experiments/robotwin.md) covers 14 completed Direct/CaP episodes and eight completed
Delegate/Monitor episodes across pressing, stacking, sorting and handover tasks. These shared-conversation
development checks include high-level corrections, rejected seeds and initialization failures; they are not
independent benchmark or standalone VLA success rates.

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
