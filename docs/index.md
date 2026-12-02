# Overview

CleanRUA (Clean Implementations of Robot-Use Agents) provides single-file implementations of robot-use agents
for research, following [CleanRL](https://github.com/vwxyzjn/cleanrl). Each file contains a whole agent: its
prompt, its tools and the interaction loop. The environments are plain [Gymnasium](https://gymnasium.farama.org/)
environments.

![Successful episodes, from left to right: Direct stacking blocks on RoboDojo, Monitor lifting the bucket with the boxed food inside on DexJoCo, and a real Franka arm stacking the red cube on the blue cube with Qwen4-Max](demo.gif){ width="100%" }

- **Single file.** One algorithm per file, readable top to bottom.
- **Plain environments.** Tools and models live in the agent, not in the environment.
- **Official verdicts.** Success always comes from the environment's own check.

Start with the installation guide for [RoboDojo](installation/robodojo.md),
[DexJoCo](installation/dexjoco.md) or [RoboTwin](installation/robotwin.md), then read the
[algorithms overview](algorithms/overview.md). To run on a real robot, set up a
[Franka workstation](environments/franka.md).

RoboTwin supports all four paradigms, including local inference with the official Pi_05 checkpoint for Delegate
and Monitor. The [session bridge](installation/robotwin.md#run-using-the-current-conversation) lets the current
conversation supply high-level model replies without an external model API. See the
[local validation report](experiments/robotwin.md) for task coverage, corrections and limitations.

## Citing CleanRUA

```bibtex
@misc{cleanrua2026yuan,
  title        = {CleanRUA: Clean Implementations of Robot-Use Agents},
  author       = {Mingqi Yuan, Xudong Wu, Jiayu Chen},
  year         = {2026},
  howpublished = {\url{https://github.com/Agentic-Intelligence-Lab/CleanRUA}},
}
```
