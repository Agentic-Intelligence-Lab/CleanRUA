# RoboTwin local validation

The four basic paradigms were checked on native RoboTwin 2.0 on 2026-12-01 and 2026-12-02. The expanded
Direct/CaP batch completed 14 episodes and the Delegate/Monitor batch completed eight; all reached native success.
Expert rejections, failed launches and earlier manually stopped attempts are recorded separately below.
The [portable JSON](../assets/results/robotwin-validation.json) contains episode counts and provenance.

These are development diagnostics in a shared conversation, with geometry priors and experience from earlier
attempts. They are not independent trials, a generalization estimate, or standalone VLA success rates.
The session controller used `scripts/memory/session_bridge.py`; no external model API or remote machine was used.
All simulation and trained-policy inference ran locally. See [installation](../installation/robotwin.md) to reproduce
the setup and [the environment contract](../environments/robotwin.md) for action semantics.

## Protocol

Tasks used `demo_clean`, Aloha AgileX and exact scene seeds. Reset ran the native expert to validate each seed,
then recreated the scene for the agent. The agent received RGB and robot state, without expert trajectories or
object ground truth. Rejected seeds were retained in the accounting instead of silently replaced.
All seven Direct/CaP pairs and four Delegate/Monitor pairs had identical initial images within each pair.

Success comes from the native task predicate and success latch. One native action executes a planned trajectory
with variable physical duration; counts below are neither physics ticks nor seconds. Final placement does not
prove a handover occurred, so saved RGB was additionally inspected for the completed handover episodes.
Session token usage is unavailable: `null` in the portable data, with zero placeholders in raw agent results.
`model_s` includes waiting for conversation replies and is not model inference latency.

## Direct and CaP

The expanded batch planned 16 cases: seven completed pairs and one expert-rejected pair. The 14 completed
episodes used 1,320 native actions and 127 high-level decisions, with no tool errors.

| Task | Exact seed | Direct actions / decisions | CaP actions / decisions |
|---|---:|---:|---:|
| `click_bell` | 100001 | 26 / 2 | 26 / 1 |
| `click_bell` | 100002 | 23 / 2 | 22 / 1 |
| `stack_blocks_two` | 100001 | 85 / 10 | 84 / 6 |
| `stack_blocks_two` | 100002 | 102 / 14 | 103 / 8 |
| `handover_block` | 100002 | 129 / 15 | 129 / 11 |
| `handover_block` | 100003 | 117 / 15 | 118 / 11 |
| `blocks_ranking_rgb` | 100001 | 180 / 21 | 176 / 10 |

Both algorithms' `handover_block` seed 100001 cases were rejected by the native expert before model control.
CaP's first sorting launch exited before initialization completed, without a traceback; its cause is unknown.
Retrying the same seed succeeded, giving 17 launches for the 16 planned cases. Direct recovered one sorting
motion stall. Saved RGB confirms actual transfers in all four completed handover episodes.

Earlier exploration at seed 100000 informed these runs and is included in the portable data. Direct and CaP each
completed bell and stacking. Both handover attempts were manually stopped after unsuccessful progress:
Direct after 26 decisions / 255 actions, CaP after 23 decisions / 388 actions. They have no final native verdict
and are recorded as manually aborted with `success: null`, rather than counted as completed episodes.

The first nine expanded completions preceded the CaP timeout correction; the final five used the corrected code.
The fix ends an episode if a cancelled Python worker remains alive, preserving already executed actions instead
of reusing its namespace. The data retains each case's source revision label.

## Delegate and Monitor

Eight episodes used the official cotrain Pi_05 checkpoint in a local child process. All eight reached native
success. Each table cell gives total native actions, with high-level end-effector actions in parentheses;
the remaining actions came from the VLA in joint space.

| Task | Exact seed | Delegate actions (EE) | Monitor actions (EE) |
|---|---:|---:|---:|
| `click_bell`, right side | 100001 | 68 (0) | 66 (0) |
| `click_bell`, left side | 100002 | 158 (4) | 157 (3) |
| `stack_blocks_two` | 100001 | 344 (1) | 303 (2) |
| `handover_block` | 100002 | 416 (15) | 277 (0) |

The 1,789 actions comprise 1,764 VLA joint actions and 25 high-level EE actions:

- Both left-side bell runs stalled above the button after 150 VLA actions. Delegate used four EE correction
  actions and Monitor three; each then succeeded with four more VLA actions. A full 50-action horizon and changed
  subtask instructions alone had not resolved Delegate's stall.
- Delegate completed a real handover but drifted behind the target pad under short placement instructions.
  Returning the left arm home and restoring the original instruction alone did not recover it. Four `move`
  calls in total used 15 actions: eight to return the left arm, one to regrasp, three to lift and three to translate.
  Continuing the VLA with the original task then finished placement.
- Stacking deliberately checked control transitions: Monitor began with a 2 cm displacement in two EE actions;
  Delegate inserted a one-action `hold` between left/right subtask phases.

Saved RGB confirms actual transfers in both handover episodes. Delegate's inactive joints stayed unchanged
during VLA calls. A separate EE correction in the left-bell run changed one held-arm joint by 0.00002 radians;
subsequent VLA calls held that measured state. These checks establish the masking and resumption behavior;
they do not measure an improvement over a standalone VLA baseline.

Three native initialization segfaults occurred before model control: two launches of Delegate's right-bell case
and one of Monitor's stacking case. They were retained separately and retried at the same seeds. Later launches
used the process-local settings in the [installation guide](../installation/robotwin.md#delegate-and-monitor).
Those settings are a tested workaround, not a confirmed root-cause fix. No model-controlled failure was discarded.

The first five completed cases used the initial policy transport. Delegate's handover and both left-side bell
cases exercised the final Unix socket-pair transport, whose deadline covers sending RGB as well as model load
and inference. Thus this batch spans implementation revisions rather than one frozen source snapshot.

## Interface and runtime checks

The native no-model smoke check on `stack_blocks_two`, seed 100000, moved the left end effector up 2 cm in two
actions with 1.7 mm final position error. Initial bridge checks exercised Direct translation, rotation and gripper
control in four actions, and CaP coordinated movement, persistent variables and hold in five actions. These short
checks did not attempt task completion.

The 21 RoboTwin CPU tests use native-shaped test doubles. They cover native action validation and termination,
chunk boundaries, active-arm masks, fixed versus rewritten instructions, malformed policy output, local IPC with
large RGB payloads, blocked sends, timeout cleanup and worker launch failure. Complete entry-point/bridge checks
also covered all four agents with deterministic policy doubles. Five additional failure scenarios checked invalid
arm recovery, CaP exception/namespace behavior, malformed bridge tools, native-budget truncation inside a program,
and an unresponsive CaP worker that had already executed three actions. These are interface checks, not additional
trained-policy episodes.

Input conversion matched upstream XPolicyLab's `encode_obs` element for element: three RGB arrays of shape
`(3, 240, 320)` and a 14-value joint/gripper state. Warmed policy inference was approximately 0.2 seconds per
50-action prediction; episode `policy_s` also includes model loading and compilation. Simulator and policy used
about 10.7 GiB together on the local RTX 4090 Laptop GPU with 16 GiB VRAM.

## Provenance and retained evidence

| Component | Tested revision |
|---|---|
| RoboTwin | `11702113eb0ef07d57222e2de88770d020b925c5` |
| XPolicyLab | `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` |
| Hugging Face dataset | `TianxingChen/RoboTwin2.0`, revision `3dc3b798668feb99ac61cc9086d84cbcc3d79186` |
| Checkpoint | `cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0.tar.gz`, step `29999` |

The [official checkpoint directory](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/cotrain_ckpt/Pi_05)
and [maintainer confirmation](https://github.com/RoboTwin-Platform/RoboTwin/issues/487) identify the released weights.
Archive SHA-256: `957b07d4319746c70ed5173c2b0ae11b96872410d139931de603d9b4c974ee1c`.
The simulator environment used SAPIEN 3.0.0b1, MPLib 0.2.1, cuRobo 0.7.8 and Torch 2.7.0+cu128.
The separate policy environment used JAX 0.5.3, Flax 0.10.2 and Orbax 0.11.13.

The tracked [result JSON](../assets/results/robotwin-validation.json) preserves compact episode records, unsuccessful
attempt accounting and upstream revisions. Raw trajectories, images, launch logs and per-run source snapshots are
local artifacts under `runs/robotwin-representative-20261201/`, `runs/robotwin-expanded-20261201/` and
`runs/robotwin-vla-20261202/`; they are ignored by Git and are not bundled with this report. The latter contains
`verification.json`, `visual_checks.json`, `paired_initialization.json` and `upstream_equivalence.json`.
