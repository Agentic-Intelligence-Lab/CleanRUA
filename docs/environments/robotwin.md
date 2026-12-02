# RoboTwin

[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) provides dual-arm manipulation tasks in SAPIEN.
See [installation and session testing](../installation/robotwin.md) for setup and the four agent commands.

`cleanrua_utils/robotwin_env.py` contains only the environment. Each agent defines its own tools, prompts, model
client, interaction loop and logging in `cleanrua/<paradigm>_robotwin.py`.
`cleanrua_utils/robotwin_policy.py` supplies only the local OpenPI inference adapter; it does not choose tasks,
arms or corrections. See [local validation](../experiments/robotwin.md) for the tested task coverage.

## Observation

| Field | Meaning |
|---|---|
| `arms[arm].ee_pose` | Native world end-effector pose `[x,y,z,qw,qx,qy,qz]` |
| `arms[arm].joints` | Measured arm joint positions |
| `arms[arm].gripper` | Native interpolated gripper control value, 0 closed to 1 open; **not measured finger opening** |
| `arms[arm].gripper_command` | Last commanded normalized gripper target |
| `cameras[name].rgb` | Native RGB image |
| `cameras[name].intrinsic_K` | Native OpenCV camera intrinsics |
| `cameras[name].T_world_from_optical` | Inverse of native OpenCV extrinsics; optical axes x right, y down, z forward |
| `native_steps` | Number of native `take_action` calls |

Camera names are `head`, `left_wrist`, `right_wrist`. The agent wrapper adds `arms[arm].pose` with fixed-axis XYZ
Euler angles, and textual tool feedback. Neither object ground truth nor success labels are included in model
observations. For Aloha AgileX, the native end-effector frame is **0.12 m behind the TCP along local +X**; it is not RoboDojo's
link6 or grasp-site frame.

## Action and termination

```python
{
    'poses': {'left': [x, y, z, qw, qx, qy, qz], 'right': [...]},
    'grippers': {'left': 1.0, 'right': 1.0},
}
```

The environment packs left pose/opening, then right pose/opening and calls native `take_action(..., 'ee')`.
For VLA control, replace `poses` with `joints`, containing six absolute joint positions per arm for Aloha AgileX.
The adapter packs left joints/opening then right joints/opening and calls native `take_action(..., 'qpos')`.
A single action cannot mix the two spaces. Quaternions are normalized; invalid values are rejected before
execution. Native planning, interpolation, physics and success checks execute unchanged. A planning failure may hold an arm while its gripper moves:
the agent's motion tools use measured pose errors and report a stall rather than assuming arrival.

One environment step executes a whole native planned action, with variable physical duration. The native task's
step limit counts these actions, **not physics ticks or fixed seconds**. Recorded videos use 10 frames/s for
playback only. `capture_scene` adds no physics steps; `hold` does consume native actions.

Native latched success terminates the episode with reward 1. Exhausting the native action budget without success
truncates it. Further steps require reset. At the end, `evaluate()` uses the native success latch or current task
predicate. `finish` is an agent claim; it cannot override this verdict. RoboTwin has no partial-credit score here.

CaP cancels a program that sends no robot request for 60 seconds. If its Python thread remains alive after
cancellation, the episode ends with `runtime_error`: the next program must not share a namespace with a worker
that can still issue commands. The result retains the native actions executed before the error.

## Episodes and policy state

Reset checks the exact seed with the native expert, then creates a fresh scene with that seed. Expert trajectories
and object state are not exposed to either model. Rejected seeds raise an error instead of advancing to a different
scene. Skipping the expert requires an explicit instruction and is logged as `expert_checked: false`.

Delegate can change the instruction and active arms at each `actor_act` call. Monitor fixes both to the original
task and both arms. The official Pi_05 adapter consumes all three native RGB cameras and 14 state values:
left joints, left opening, right joints, right opening. Its checkpoint requires Aloha AgileX; other embodiments
are rejected on the local Pi_05 path. Every chunk reobserves after prior actions or high-level corrections.

Local model load, image transmission and inference share the configured per-call timeout. A failed worker ends
the episode as `runtime_error` and is closed. Task failure, runtime failure and expert rejection are separate
outcomes; see [evaluation accounting](../get-started/evaluation.md#robotwin-local-validation).
