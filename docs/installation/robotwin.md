# RoboTwin

CleanRUA runs [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) directly, with four independent
single-file agents. The environment retains RoboTwin's task setup, motion planner and success checks.
The integration targets the XPolicyLab-era checkout; source compatibility was checked against
`11702113eb0ef07d57222e2de88770d020b925c5`.

| Paradigm | Entry point | Main control tool | VLA required |
|---|---|---|---|
| Direct | `cleanrua.direct_robotwin` | `move` | No |
| CaP | `cleanrua.cap_robotwin` | `run_code` | No |
| Delegate | `cleanrua.delegate_robotwin` | `actor_act` with subtask and active arms | Yes |
| Monitor | `cleanrua.monitor_robotwin` | `run_policy` with the original task | Yes |

Each agent owns its prompt, tools and loop. Shared utilities handle native simulation and local policy transport;
see the [environment contract](../environments/robotwin.md) for action and episode semantics.

## Install the simulator

Use a separate Python environment and follow the upstream
[installation instructions](https://robotwin-platform.github.io/doc/usage/install-and-download.html).
RoboTwin needs SAPIEN, NVIDIA Vulkan rendering, cuRobo, MPLib, and its robot/object assets.
Installing the Python dependencies alone does not install the assets.

```sh
git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git /path/to/RoboTwin
cd /path/to/RoboTwin
git checkout 11702113eb0ef07d57222e2de88770d020b925c5
git submodule update --init --recursive
bash scripts/_install.sh
bash scripts/_download_assets.sh
```

In the same environment, install the agent dependencies, then run from the CleanRUA checkout:

```sh
pip install httpx tyro 'pydantic>=2' tensorboardX pillow scipy pyyaml gymnasium moviepy imageio-ffmpeg
cd /path/to/CleanRUA
python -m cleanrua.direct_robotwin --help
python tests/smoke_robotwin.py --native-root /path/to/RoboTwin --task stack_blocks_two --seed 100000
```

Use one simulator per process. RoboTwin imports global modules and accesses some assets relative to its checkout;
the adapter restores the caller's working directory after native operations.

## Run using the current conversation

No external model API is needed. The existing session bridge runs the unchanged entry point and puts model
requests and decoded images in numbered directories:

```sh
python -m scripts.memory.session_bridge --directory runs/robotwin-direct-session \
  --module cleanrua.direct_robotwin -- \
  --native-root /path/to/RoboTwin --task stack_blocks_two --task-config demo_clean \
  --seed 100000 --max-decisions 20 --no-capture-video
```

Read each `request.json` and its `image_*.png` files in the conversation. Atomically write `reply.json` with one
of the tools requested by that agent, for example:

```json
{"name": "capture_scene", "arguments": {}}
```

For CaP, select `--module cleanrua.cap_robotwin`. Its motion tool is `run_code`, with a Python string in `code`;
`robot.state()`, `robot.move(...)` and `robot.hold(...)` are documented in the request. Names persist within an
episode. For example:

```sh
python -m scripts.memory.session_bridge --directory runs/robotwin-cap-session \
  --module cleanrua.cap_robotwin -- --native-root /path/to/RoboTwin \
  --task stack_blocks_two --seed 100001 --no-capture-video
```

A first reply can inspect state without executing motion:

```json
{"name": "run_code", "arguments": {"code": "print(robot.state())"}}
```

No generated code is run against a real robot.

Choose a new bridge directory for every run. The bridge intercepts model HTTP traffic in-process and sets dummy
credentials. `session.json` records that token usage is unavailable; zero counters in the episode result are
placeholders, not measured zero cost. The episode still writes `trajectory.jsonl`, camera images and `result.json`.

## Task setup and seeds

`--seed` is the **exact scene seed**, default `100000`, rather than an index that is multiplied by 100000.
`--task-config` selects an upstream configuration, default `demo_clean`; `demo_randomized` requires background
textures and clutter assets as well. Robot embodiment comes from that configuration.

By default, reset runs the native expert once to check that exact seed and obtain scene-dependent instruction
metadata, then creates a fresh scene with the same seed for the agent. Expert actions and object state are not
passed to the agent. Failed or unstable seeds raise an error; they are never silently replaced. Task text is
produced by the native local template generator, without a model API.

To skip expert verification, provide an explicit instruction matching the native task:

```sh
python -m scripts.memory.session_bridge --directory runs/robotwin-cap-unchecked-session \
  --module cleanrua.cap_robotwin -- --native-root /path/to/RoboTwin \
  --task stack_blocks_two --seed 100000 --no-expert-check \
  --instruction 'Move both blocks to the center and stack the green block on the red block.'
```

Such episodes are marked `expert_checked: false` in the reset log. Do not report them as the official
expert-filtered evaluation protocol.

## Delegate and Monitor

The official [RoboTwin cotrain Pi_05 checkpoint](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/cotrain_ckpt/Pi_05)
is an **Aloha AgileX joint-action** model. Its release is confirmed by a
[RoboTwin maintainer](https://github.com/RoboTwin-Platform/RoboTwin/issues/487).
Download it with the Hugging Face CLI (older installations call the executable `huggingface-cli`):

```sh
hf download TianxingChen/RoboTwin2.0 \
  cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0.tar.gz \
  --repo-type dataset --revision 3dc3b798668feb99ac61cc9086d84cbcc3d79186 \
  --local-dir checkpoints/robotwin-pi05
tar -xzf checkpoints/robotwin-pi05/cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0.tar.gz \
  -C checkpoints/robotwin-pi05
```

The archive is approximately 12.4 GB; allow another 13 GB for extraction. The verified archive SHA-256 is
`957b07d4319746c70ed5173c2b0ae11b96872410d139931de603d9b4c974ee1c`.
The extracted model is step `29999`, with `params/` and
`assets/RoboTwin_lerobot_v30/norm_stats.json`. Both are required.

Install OpenPI in its own environment using `XPolicyLab/policy/Pi_05/install.sh` in the native checkout.
The simulator and model can use different Python interpreters. `--policy-python` selects the OpenPI interpreter;
`--openpi-root` defaults to `native-root/XPolicyLab/policy/Pi_05/openpi`. Source compatibility was checked at
XPolicyLab commit `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`.
OpenPI's PaliGemma tokenizer must already be cached (`~/.cache/openpi/big_vision/paligemma_tokenizer.model`).
To prepare it once in the OpenPI environment:

```sh
python -c 'from openpi.models.tokenizer import PaligemmaTokenizer; PaligemmaTokenizer()'
```

Run either agent from the simulator environment, using the session bridge for the high-level model:

```sh
python -m scripts.memory.session_bridge --directory runs/robotwin-delegate-session \
  --module cleanrua.delegate_robotwin -- --native-root /path/to/RoboTwin \
  --task click_bell --seed 100001 --no-capture-video \
  --policy-checkpoint checkpoints/robotwin-pi05/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999 \
  --policy-python /path/to/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python

python -m scripts.memory.session_bridge --directory runs/robotwin-monitor-session \
  --module cleanrua.monitor_robotwin -- --native-root /path/to/RoboTwin \
  --task click_bell --seed 100001 --no-capture-video \
  --policy-checkpoint checkpoints/robotwin-pi05/RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999 \
  --policy-python /path/to/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python
```

`cleanrua_utils/robotwin_policy.py` starts a lazy local child process connected by an inherited Unix socket pair; it does not
start a network service. The model loads after native expert verification, and stays loaded between chunks.
`--policy-device cuda` is the default; `cpu` is also accepted. `--policy-timeout` bounds each call, including the
first load and compilation. A worker failure ends the episode and is recorded as `runtime_error`; see `policy.log`.
On a local RTX 4090 Laptop with 16 GiB VRAM, the simulator and model used about 10.7 GiB together in the bell test.

The adapter uses upstream `Pi0Config(pi05=True)`, Aloha transforms with `adapt_to_pi=False`, checkpoint-owned
quantile normalization, and delta-to-absolute joint reconstruction. Inputs are native RGB from head and both wrists,
plus `[left joints(6), left opening, right joints(6), right opening]`. No RGB/BGR swap, sign flip or TCP offset is
applied to the VLA state. OpenPI returns 50 absolute joint targets per prediction; by default each tool executes
25, discards the remainder, and reobserves before the next prediction. Native `qpos` control executes these actions.
The MLLM's `move` and `hold` tools continue to use native `ee` planning.

Delegate sends the requested subtask and holds inactive arms at their measured joint positions and current gripper
commands. Monitor always sends the original task and controls both arms. Neither treats chunk completion as success.
Both validate all targets in the executed prefix before moving; non-finite, wrong-dimensional or mixed action spaces
are rejected. Gripper targets are clipped to [0, 1].

An existing XPolicyLab endpoint remains optional: supply `--policy-url` instead of `--policy-checkpoint`, with
`--policy-action-type joint` or `ee` matching its checkpoint. Joint actions must contain `left_arm_joint_state` and
`right_arm_joint_state`; pose actions must contain `left_ee_pose` and `right_ee_pose` (xyz + wxyz). Both require
`left_ee_joint_state` and `right_ee_joint_state` (one opening each). Missing arms are not silently filled in.

During local validation, native cuRobo warmup sometimes segfaulted before the first model request. The failures
were retained in the experiment logs. Later runs used the following process-local settings, without modifying
native planner code or task predicates:

```sh
export PYTHONFAULTHANDLER=1 TORCH_JIT=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
```

These settings are a tested workaround for this installation, not a confirmed fix for the upstream crash;
disabling TorchScript alone did not eliminate it. A failure before reset completes is an initialization failure,
not a VLA task outcome. Preserve its log when retrying the same exact seed.

## Checks and batch evaluation

```sh
python -m pytest tests/test_robotwin.py -q
python tests/smoke_robotwin.py --native-root /path/to/RoboTwin --task stack_blocks_two --seed 100000
```

The CPU tests use a native-shaped test double. The smoke test uses SAPIEN and native planning, without any model.
For model-backed batches, `cleanrua_utils.benchmark` accepts `--benchmark robotwin`, the four basic algorithms,
and exact scene seeds, for example `--seeds 100000-100009`. The batch runner does not automatically drive the
interactive session bridge; use individual bridge commands for conversation-driven testing.

## Recorded validation

The [local validation report](../experiments/robotwin.md) records Direct/CaP task completion, official Pi_05
Delegate/Monitor episodes, correction behavior, failed launches, interface checks and limitations.
Its [portable result data](../assets/results/robotwin-validation.json) is tracked with the documentation;
large raw logs, videos and model weights remain local and ignored by Git.
