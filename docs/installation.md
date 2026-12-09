# Installation

CleanRUA has no package to build. A run needs three things: a **simulator or robot** exposed as a Gymnasium environment, an **MLLM** behind an OpenAI-compatible API, and, for `Delegate` and `Monitor` only, a **VLA policy server**. Every agent is a single file run as a module from the repository root.

## 1. Get the code

```sh
git clone https://github.com/Agentic-Intelligence-Lab/CleanRUA.git
cd CleanRUA  # run every command below from here
```

## 2. Install an environment

Each environment keeps its own Python environment and simulator. Install the simulator by following its upstream guide, then install CleanRUA's client packages into the same Python environment. The per-environment guides give the exact commands:

| Environment | Simulator · Python | Robot | VLA (Pi0.5) port | Guide |
|---|---|---|---|---|
| RoboDojo | Isaac Sim · 3.11 | Two ARX X5 arms | `6000` | [robodojo.md](installation/robodojo.md) |
| RoboClock | Isaac Sim 5.1 / 6.0.1 · 3.11 / 3.12 | Two ARX X5 arms, time-critical tasks | — | [roboclock.md](installation/roboclock.md) |
| DexJoCo | MuJoCo · `dexjoco` conda env | Panda arms with Allegro hands | `6001` | [dexjoco.md](installation/dexjoco.md) |
| RoboTwin | SAPIEN · RoboTwin 2.0 env | Dual arms (native embodiment) | subprocess or `--policy-url` | [robotwin.md](installation/robotwin.md) |
| Franka | Real world · your driver env | Franka arms, your own drivers | — | [franka.md](installation/franka.md) |

The client packages are almost the same everywhere:

```sh
pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' \
  'scipy>=1.14' 'tensorboardX>=2.6' tensorboard pillow moviepy websockets
export OMNI_KIT_ACCEPT_EULA=YES  # Isaac Sim environments only
```

Check the simulator before spending tokens; the smoke tests make no model calls:

```sh
python tests/smoke_robodojo.py --native-root /path/to/RoboDojo
```

## 3. Configure the MLLM

Agents read the model from three environment variables:

```sh
export CLEANRUA_MODEL_NAME=YOUR_VISION_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY
```

The model must accept images and tool calls. A few flags cover provider differences:

| Flag | Use |
|---|---|
| `--model-env`, `--base-url-env`, `--api-key-env` | Read the model, URL and key from other variable names, e.g. to switch between providers. |
| `--provider aliyun` | Alibaba Cloud Bailian with thinking turned off (`enable_thinking=False`). |
| `--reasoning-effort high` | Send a reasoning effort with every request; the default leaves it to the provider. |
| `--tool-choice auto` | For providers that refuse `tool_choice="required"` while reasoning. |
| `--max-output-tokens 32768` | The default. A reply cut off before its tool call fails as `no tool call`; lower it only for providers that cap `max_tokens`. |

## 4. (Optional) Start a VLA policy server

Skip this step for `Direct` and `CaP`. `Delegate` and `Monitor` send instructions to a multi-task **Pi0.5** policy over WebSocket (`--policy-url`, `ws://localhost:6000` for RoboDojo and `ws://localhost:6001` for DexJoCo). [`scripts/pi05/`](../scripts/pi05) starts the server on a local GPU or forwards it from a remote one over SSH; see the environment guides for checkpoints.

> [!NOTE]
> Isaac Sim takes about 7 GB of GPU memory and Pi0.5 about 8.5 GB. On a 16 GB GPU, serve Pi0.5 from another GPU or stop it while running `Direct` or `CaP`.

## 5. Run an agent

Agent files are named `<paradigm>[_<variant>]_<environment>.py`. The paradigm is one of `direct`, `cap`, `delegate` and `monitor`; a variant adds one ability:

| Variant | Ability | Example flags |
|---|---|---|
| none | The base paradigm. | |
| `depth` | Direct with metric scene depth: a `depth_points` tool, optionally depth images (RoboDojo, DexJoCo). | `--depth-images`, `--no-depth-queries` |
| `solve` | Direct through sparse ordered keyposes and cross-view 3D point queries, following SOLVE (RoboDojo, DexJoCo). | `--max-point-queries` |
| `memory` | A per-task playbook rewritten after each episode, kept in `runs/memory/<agent>/<task>.md` by default (Direct, CaP). | `--memory-dir DIR`, `--no-learn` to freeze it |
| `rax` | CaP that explores over a few attempts, compiles a program, and once verified runs it without the MLLM, following RAX (RoboDojo, DexJoCo). | `--memory-dir DIR`, `--attempts`, `--verify-runs`, `--no-learn` to only run the program |

```sh
python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
python -m cleanrua.direct_solve_robodojo --native-root /path/to/RoboDojo --task stack_bowls
python -m cleanrua.direct_robodojo --help  # every option, with its default
```

Each episode stops on success, `finish`, or a budget: `--max-decisions`, `--max-total-tokens` and `--episode-timeout`. It writes `runs/<task>__<agent>__<seed>__<time>/`:

| File | Content |
|---|---|
| `result.json` | Success, score, stop reason, steps and token usage. |
| `trajectory.jsonl` | Every model request, reply and tool result. |
| `images/`, `videos/` | Camera frames and episode videos (`--no-capture-video` turns videos off). |
| `events.out.tfevents.*` | TensorBoard scalars: `tensorboard --logdir runs`. |

## 6. Run a benchmark

[`cleanrua_utils/benchmark.py`](../cleanrua_utils/benchmark.py) runs episodes in separate processes, kills stuck ones, and summarizes the results:

```sh
python -m cleanrua_utils.benchmark run --native-root /path/to/RoboDojo \
  --algorithms direct cap --tasks stack_bowls stack_blocks --repeats 3
python -m cleanrua_utils.benchmark summary runs/benchmark
```

Arguments after `--` go to every agent. Use `--benchmark dexjoco` or `--benchmark robotwin` with `--seeds 0-9` for the other simulators. Published results are in [evaluation.md](evaluation.md).

## Troubleshooting

- **Isaac Sim waits for input or hangs at exit.** Set `OMNI_KIT_ACCEPT_EULA=YES`, and run headless with an empty `DISPLAY` (`env -u DISPLAY ...`) so Kit does not open a dialog.
- **`model_error: no tool call`.** The reply ran out of output tokens, usually inside reasoning, or the provider capped `max_tokens` below the 32768 default.
- **CUDA out of memory.** Run one Isaac Sim process per 8 GB of GPU memory, and keep Pi0.5 off the simulator's GPU when memory is tight.
- **Unit tests.** They run on the CPU without a simulator or model: `python -m unittest discover -s tests -p "test_*.py"`.
