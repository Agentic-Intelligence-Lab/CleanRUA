# Franka (real world)

[`cleanrua_utils/franka_env.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua_utils/franka_env.py)
wraps a real Franka workstation, with one or two arms and any number of RGB cameras, as a `gym.Env`. Your site
supplies the drivers that talk to the hardware; the environment checks every target against the limits you
measured before anything moves, and stops every device on a fault. Real-world support is new: for now
[Direct](../algorithms/direct.md) runs on it, through
[`direct_franka.py`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/cleanrua/direct_franka.py).

![A real Franka arm stacking the red cube on the blue cube, driven by Qwen4-Max](../assets/franka_stack_cube.gif){ width="60%" }

```python
from cleanrua_utils.franka_env import FrankaEnv

env = FrankaEnv('station.json', enable_motion=True)
observation, info = env.reset()   # Nothing moves: prepare the scene first.
```

## Spaces

**Action**: one blocking motion.

```python
{'arms': {arm: {'pose': (6,),       # station-frame TCP target [x, y, z, roll, pitch, yaw]
                'gripper': float}}} # opening after arrival, 0 closed to 1 open; None keeps it
```

Arms left out hold still. Two arms move in one motion only through a site coordinator.

**Observation**:

```python
{'arms':    {arm: {'pose': (6,),        # measured station-frame TCP
                   'joints': (7,),      # radians
                   'gripper': float}},  # measured opening
 'cameras': {name: {'rgb': (H, W, 3),
                    'intrinsic_K': (3, 3),               # when calibrated
                    'T_station_from_optical': (4, 4)}},  # when calibrated
 'native_steps': int}                   # motions executed
```

Poses are metres and fixed-axis XYZ radians. There is no automatic reset, reward or success check: the operator
prepares the scene before each episode and judges the outcome, which `direct_franka.py` asks for at the end.

## Methods

| Method | What it does |
|---|---|
| `limits()` | Each arm's base in the station frame, its TCP workspace and its largest single motion |
| `evaluate()` | `{'success': None, 'score': None}`: on a real workstation the operator judges the outcome |

## 1. Connect your devices

Use a Linux Python environment that can import your station's drivers, with the
[RoboDojo installation](../get-started/installation_robodojo.md)'s agent dependencies (`numpy`, `scipy`, `pillow`,
`httpx`, `gymnasium`, `pydantic`, `tyro`, `tensorboardX`). Install `opencv-python` to read a camera by its device
index or path.

Write a `station.json`. This read-only configuration has one arm with an integrated gripper and one camera;
replace the driver names with your own importable classes and put constructor parameters in `args`:

```json
{
  "arms": {
    "right": {"driver": "my_station:Arm", "args": {}}
  },
  "cameras": {
    "front": {"driver": "my_station:Camera", "args": {}}
  }
}
```

| Driver | Must provide |
|---|---|
| Arm | `state()` returning the measured `pose` (base-frame TCP `[x, y, z, roll, pitch, yaw]`, metres and radians), seven `joints` and the `gripper` opening from 0 (closed) to 1 (open); for motion, blocking `move_pose(pose)` and `set_gripper(opening)`, and `stop()` |
| Tool | Only for a gripper with its own driver, set as the arm's `tool`: `state()` with `gripper`, `set_gripper(opening)` and `stop()` |
| Camera | `read()` returning a fresh `(H, W, 3)` `uint8` RGB image, and `close()`. A device index or path instead of a driver spec uses OpenCV |
| Coordinator | Only to move two arms in one motion: blocking `move_poses({arm: base-frame pose})` and `stop()`; it is constructed with `arms={name: arm driver}` |

A driver raises `ValueError` only when it refuses a command **before sending anything** to the hardware, for
example when its planner finds no collision-free path. The agent then gets the error and can try another
target. Any other exception is a fault: the environment stops every device, disables motion and ends the episode.
Trajectory planning and whole-arm collision checking are the drivers' job.

Optional `camera_calibration` entries, keyed by camera name, add `intrinsic_K` and `T_station_from_optical` to
the observation, so the model can see them.

Run the read-only check, which needs no model and moves nothing:

```sh
python -m cleanrua_utils.franka_env station.json
```

It saves one PNG per camera in `runs/franka_check/` and prints the measured state and limits. Check the arm
names, the measured TCP, the gripper opening and that each camera name matches its image.

## 2. Measure each arm's workspace

1. Fit the tool you will use and make sure the arm driver reports its calibrated TCP. With your station's
   teleoperation or hand guiding, visit the task area, including pickup, placement and transfer heights, and
   record the driver's `state()['pose'][:3]` at each point. These are in the arm's base frame, in metres.
2. Take the minimum and maximum along each axis, then bring the faces inward for table clearance, fixtures and
   the arm's useful reach. A box around sampled points can include corners you never tested.
3. Write them as `workspace_m: [[xmin, ymin, zmin], [xmax, ymax, zmax]]` under the arm, and set
   `max_translation_m` and `max_rotation_rad`, the largest single motion. `arrival_translation_m` (default
   0.005) and `arrival_rotation_rad` (default 0.05) set how close a motion must end to its target; a motion that
   stops farther away is treated as a fault, since it may have hit something.

```json
"right": {"driver": "my_station:Arm", "args": {},
          "workspace_m": [[0.30, -0.25, 0.02], [0.65, 0.25, 0.45]],
          "max_translation_m": 0.10, "max_rotation_rad": 0.5}
```

For two arms, measure each in its own base frame and set each arm's `station_T_base` to the measured pose of
its base in the shared station frame, as `[x, y, z, roll, pitch, yaw]`. One arm defaults to the identity, so its
station frame is its base frame. Run the read-only check again and compare the printed limits with what you
wrote.

## 3. Run an agent

```sh
export CLEANRUA_MODEL_NAME=YOUR_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY
python -m cleanrua.direct_franka --config station.json --task "Stack the red cube on the blue cube."
```

This moves the robot. Keep the emergency stop within reach. When the episode ends, the agent asks you whether
the task succeeded and records the answer in `result.json`; `--no-ask-outcome` skips the question.

## Practical notes

- Each call to `move` can cover more than one motion: a target farther than the per-motion limits is split into
  at most 10 equal motions, each checked before it runs.
- `--step-limit` (default 100) caps the motions per episode, and `--max-decisions`, `--max-total-tokens` and
  `--episode-timeout` cap the model.
- With `--capture-video` on, the video has one frame per motion, all cameras side by side.
