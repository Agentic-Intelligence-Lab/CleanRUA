# Overview

CleanRUA classifies robot-use agents by two questions: **what does the MLLM send each turn**, and **what turns
it into robot motion**. The answers decide the shape of the interaction loop, so each paradigm is one algorithm
and one file.

![Four paradigms. Direct: the MLLM sends a target pose to inverse kinematics. CaP: it sends a program to a Python robot API. Delegate: it sends a sub-task instruction to a VLA. Monitor: a VLA works on the task while the MLLM lets it continue or corrects the robot directly. In all four, camera images and robot state return to the MLLM.](../paradigms.svg){ width="100%" }

| Algorithm | The MLLM sends | Motion comes from | Based on |
|---|---|---|---|
| [Direct](direct.md) | One motion tool call, such as a target pose | Inverse kinematics | [uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent) Clean mode; [GPT-6 Astra on RoboDojo](https://arxiv.org/abs/2609.24170) |
| [CaP](cap.md) | A Python program | A robot API called by the program | [Code as Policies](https://arxiv.org/abs/2209.07753); [CaP-X](https://arxiv.org/abs/2603.22435) |
| [Delegate](delegate.md) | A sub-task instruction for a VLA | A VLA (such as Pi0.5) | [uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent) hybrid mode; [Hi Robot](https://arxiv.org/abs/2502.19417) |
| [Monitor](monitor.md) | "Continue", or a correction | A VLA with the task instruction, and the MLLM's motion tools | [Spotter](https://arxiv.org/abs/2609.36808); [GPT 6 Astra as an Embodied Policy](https://github.com/anonymous-report-421/GPT-as-Policy) |

Each paradigm also has a prototype of 70 to 100 lines that shows the algorithm without an environment:
[`direct.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct.py), [`cap.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/cap.py), [`delegate.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/delegate.py) and
[`monitor.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/monitor.py). A prototype calls the MLLM and runs the loop against a three-method robot
interface, `observe`, `ik` and `step`, plus a VLA `policy` where the paradigm uses one. Read it first; the agent
files add the robot conventions, the environment and the bookkeeping of a real run.

A variant changes one aspect of a paradigm and adds a word to its file name, so each file still implements one
algorithm: `cap_delegate` lets CaP programs call the VLA, `cap_jev` and `direct_jev` compact the history with
Jev, and `delegate_memory` and `cap_explore` learn across episodes. Learning across episodes wraps a paradigm
rather than replacing it; its prototype is
[`memory.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/memory.py), which runs any
paradigm with a text memory per task and rewrites the memory from each episode's official outcome.

## What every agent shares

Each agent file has the same layout, top to bottom:

1. `Args`: every hyperparameter, parsed with [tyro](https://github.com/brentyi/tyro). `--help` lists them.
2. `RoboDojoWrapper`: a `gym.Wrapper` that turns the joint-level environment into a tool-calling one. Tools are
   `@Tool` methods: the signature becomes the argument schema and the docstring the description shown to the
   model. A tool runs as a generator of joint-level actions, and `step()` executes them one by one with
   `for motion in self.parse_action(action)()`.
3. `SYSTEM_PROMPT`: the robot conventions and the paradigm's rules.
4. `RUAgent`: the policy. It sends the current images and state to the model and returns one tool call.
5. The main loop: reset, ask the agent, step the environment, log, and finally record the environment's verdict.

The interaction itself follows the Gymnasium API: the action is `{'name': tool, 'arguments': JSON}`, and the
observation is the environment observation plus `feedback`, a JSON string describing how the tool call went. A tool
that raises `ValueError` returns the error as feedback instead of crashing.

Defaults shared by all agents:

| Setting | Default |
|---|---|
| Context | System prompt, task text, the last 4 tool calls with their results (text only), and the current observation with all three camera images |
| Task text | The native instruction, per-task requirements from uni-robot-agent (for example returning the arms), and the initial grasp-site poses |
| Budgets | 60 decisions, 1,000,000 tokens and 1,800 seconds per episode |
| Model API | Chat Completions with `tool_choice=required`, one tool call per turn and `stream=False` |

## Logged outputs

Each run writes to `runs/<task>__<exp_name>__<seed>__<time>/`:

| Output | Content |
|---|---|
| `result.json` | Stop reason, official success and score, decisions, tokens, total reward and elapsed time |
| `trajectory.jsonl` | Every model reply, tool call, feedback and arm state |
| `images/` | The camera images shown to the model at each decision |
| `videos/` | All three cameras side by side, when `--capture-video` is on |
| TensorBoard | `charts/total_tokens`, `reward`, `native_steps`, `tool_ok`, `success` and `score` |

`finish` only ends the episode. Success and score always come from the environment's own check, which the agent
never sees.

## On RoboTwin

All four paradigms are independent single-file agents. Direct/CaP use native end-effector planning; Delegate/Monitor
also use official Pi_05 joint actions. `cleanrua_utils/robotwin_env.py` contains only simulator adaptation, and
`cleanrua_utils/robotwin_policy.py` isolates local OpenPI inference from simulator dependencies. Prompts, tool
semantics, decisions and episode loops remain in each agent file.

See [setup](../installation/robotwin.md), [observations and actions](../environments/robotwin.md), and
[local validation](../experiments/robotwin.md). The current-conversation controller and its accumulated experience
make those checks different from the independent model comparisons on the evaluation page.
