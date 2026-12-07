# Direct

## Overview

The MLLM controls the robot one motion at a time. Each turn it calls a motion tool, usually `move` with an
absolute grasp-site pose for one or both arms. Inverse kinematics turns the pose into joint targets, and the
model sees the resulting images and state before its next call.

Based on uni-robot-agent's [Clean mode](https://github.com/Open-RUA/uni-robot-agent), a four-tool baseline, and
on direct LLM control as evaluated in [GPT-6 Astra on RoboDojo](https://arxiv.org/abs/2609.24170).

| Variant | Description |
|---|---|
| [`direct_robotwin.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_robotwin.py) | RoboTwin 2.0, native end-effector planning; [setup](../installation/robotwin.md) |
| [`direct_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_robodojo.py) | RoboDojo, two ARX X5 arms |
| [`direct_solve_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_solve_robodojo.py) | RoboDojo with sparse ordered keypose sequences (`move_eef`, arrive-then-actuate with slip monitoring) and zero-step multi-view 3D pixel queries (`query_points`) |
| [`direct_dexjoco.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_dexjoco.py) | DexJoCo, Panda arms with Allegro hands; `move` takes flange poses and 16 finger joint targets per hand ([below](#on-dexjoco)) |
| [`direct_memory_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_memory_robodojo.py) | Direct on RoboDojo with one persistent markdown playbook per task, rewritten after learning episodes (`--memory-dir`, `--learn` / `--no-learn`) |
| [`direct_memory_dexjoco.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_memory_dexjoco.py) | Direct on DexJoCo with one persistent markdown playbook per task (`--memory-dir`, `--learn` / `--no-learn`) |
| [`direct_geometry_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/experimental/direct_geometry_robodojo.py) | Experimental: `point(camera,u,v)`, `measure(camera,box)`, `ray`, `point_at_height` and `triangulate`; `--depth-source none/sim/predicted` selects table-plane geometry, simulator depth or an external metric-depth HTTP service (`--depth-url`). Optional `--depth-image-cameras head` adds pseudocolor depth; default off. |
| [`direct_franka.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_franka.py) | A real [Franka workstation](../environments/franka.md), one or two arms. `move` splits a long motion into checked segments; there is no `hold`, and the operator judges the outcome |
| [`direct_adaptive_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/experimental/direct_adaptive_robodojo.py) | Experimental: adaptive thinking. Decisions reason fast (`--fast-effort`, default low) unless they are the first, follow a failed or stalled step, or the fast reply calls `deliberate` or `finish`; those are made with slow thinking (`--slow-effort`, default xhigh) |
| [`direct_ucb_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/experimental/direct_ucb_robodojo.py) | Experimental: a UCB1 bandit picks each decision's reasoning effort from what the last tool result says (first decision, last step worked, last step failed or stalled). A step that works earns 1, minus `--token-cost` per 1,000 completion tokens; the statistics persist across episodes in `--memory-dir` |
| [`direct_jev_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/experimental/direct_jev_robodojo.py) | Experimental: keeps the whole history and compacts it with Jev, as [`cap_jev`](cap.md#cap_jev) does |
| [`direct_stream_robodojo.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/experimental/direct_stream_robodojo.py) | Experimental: streams each model reply, so long reasoning never hits the request timeout, and records each decision's wait before the first token and reasoning time |

## Usage

```sh
python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_blocks
python -m cleanrua.direct_dexjoco --native-root /path/to/dexjoco --task click_mouse
python -m cleanrua.direct_franka --config station.json --task "Stack the red cube on the blue cube."
```

## Tools

| Tool | What it does |
|---|---|
| `move(targets, profile, max_steps)` | Moves one or both arms toward absolute grasp-site poses `[x, y, z, roll, pitch, yaw]`, with an optional gripper opening per arm |
| `hold(steps)` | Advances physics for 1 to 40 control steps while the arms hold |
| `capture_scene()` | Returns fresh images and state without moving |
| `finish(status, summary)` | Ends the episode when the model judges the task done |

## Implementation details

The defaults below describe RoboDojo. See [On RoboTwin](#on-robotwin) for its native action semantics.

1. **Control point.** Poses refer to each arm's grasp site, the centre between the finger pads, 14.93 cm in
   front of link6. The offset comes from uni-robot-agent's `x5_grasp_site.urdf`. Orientations are fixed-axis
   XYZ Euler angles. The observation adds this `pose` to each arm.
2. **Profiles.** `standard` moves 4 cm per control step and stops within 3 cm and 0.1 rad; `approach` 4 cm,
   2 cm and 0.05 rad; `precision` 1 cm, 5 mm and 0.05 rad. Rotation uses part of each step's displacement,
   because rotating link6 also moves the grasp site.
3. **Stopping.** `move` stops when every pose is within tolerance and requested fingers have stopped moving
   (`targets_reached`), when an arm improves by less than a tenth of the tolerance over three steps
   (`stalled`), on an inverse-kinematics failure (`ik_failed`), or after `max_steps` (at most 24). Feedback
   gives each arm's position and orientation error.
4. **Inverse kinematics.** RoboDojo's native cuRobo solver targets link6. A waypoint without a solution, or whose
   solution would jump a joint by more than 1 rad, stops `move` with `ik_failed`; the arms stay where they are,
   and the feedback gives how far each still is from its goal.
5. **Gripper.** Openings are normalized: 0 closed, 1 open. The observation reports both the measured opening and
   the last command, because the fingers can stop on an object before reaching the command.
6. **Model requests.** A request that fails with a dropped connection, a timeout, 429 or 5xx is retried up to
   `--request-retries` times (default 3) with backoff; any other failure ends the episode, whose verdict is still
   recorded.

## Functional checks

!!! note
    One episode per task on RoboDojo seed 0, with GPT-6 Astra through an OpenAI-compatible API, run on
    2026-11-17. These check that the agent works; they are not success rates.

| Task | Score | Decisions | Tokens |
|---|---|---|---|
| general_pickup | **100** (success) | 6 | 35k |
| stack_blocks | **100** (success) | 46 | 265k |
| stack_bowls | 15 | 60 (budget) | 339k |
| push_T | 0 | 60 (budget) | 363k |

In `stack_bowls`, 11 of the 58 `move` calls failed on inverse kinematics and 5 stalled.

`direct_jev` gave no clear gain (2026-11-19, one episode each): `stack_blocks_by_language` still succeeded, with
329k tokens instead of 207k, and `put_bottles_into_dustbin` scored 25 instead of 10 but still ran out of steps.
Direct's failures come from inverse kinematics and step limits more than from its context.

## On DexJoCo

`direct_dexjoco.py` has the same four tools, without an action model. Its `move` differs from RoboDojo's:

1. **Control point.** Poses are each arm's flange, where the Allegro hand mounts, as `[x, y, z, roll, pitch, yaw]`.
   DexJoCo's operational-space controller tracks them, so there is no inverse kinematics to fail.
2. **Steps.** The commanded pose advances at most 1 cm and 0.05 rad per control step; the call stops within 1 cm
   and 0.05 rad, on a stall, or after `max_steps` (at most 150).
3. **Fingers.** An optional `hand` gives 16 joint targets in radians (index, middle, ring, thumb), clipped to the
   Allegro joint limits and approached at most 0.1 rad per control step. A call reaches its targets only once the
   finger command has arrived; fingers that stop short of it may be touching an object, which the model reads by
   comparing `hand` with `hand_command`.

This is the setting of the online agent that [PyRUA-Dex](https://vme0522.github.io/PyRUA-Dex/) compares with: the
model sees images, flange poses and hand joints, and commands poses and finger targets itself.

## On RoboTwin

`direct_robotwin.py` exposes `move`, `hold`, `capture_scene` and `finish`, without a VLA. Targets are native world
end-effector poses, expressed as `[x, y, z, roll, pitch, yaw]` with fixed-axis XYZ Euler angles. For the tested
Aloha AgileX robot this frame is 0.12 m behind the TCP along local +X. Grippers use 0 closed and 1 open; reported
opening is a control value, not contact sensing.

`standard`, `approach` and `precision` advance positions by at most 4, 2 and 1 cm per waypoint. Each waypoint
executes a native planned trajectory, so action counts are not physics ticks. `move` stops on arrival, a stall,
the requested limit (at most 24), or native episode termination. Inspect `targets_reached` and `stop_reason`:
`ok: true` alone does not establish arrival. `finish` cannot override the native task verdict.

See [setup](../installation/robotwin.md) and the [environment contract](../environments/robotwin.md).
