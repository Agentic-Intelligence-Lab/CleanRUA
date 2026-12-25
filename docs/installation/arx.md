# ARX X5 (Real World) Installation

[`ARXEnv`](../../cleanrua_utils/arx_env.py) uses the [Franka workstation interface](franka.md)
for single- or dual-arm X5 stations. Each X5 arm reports six joints. TCP poses, gripper
openings, camera observations, limits and Direct tools follow the same conventions as Franka.

## 1. Install dependencies

Use the Python environment where your own arm and camera drivers are importable.

```sh
pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' \
  'scipy>=1.14' 'tensorboardX>=2.6' Pillow numpy moviepy
```

Install OpenCV if you use camera device indices or paths. A driver that returns RGB directly
does not need OpenCV.

## 2. Configure the workstation and check observations

Create `station.json`. Replace the example driver names and limits with your own.
The numbers below illustrate the format. Measure your station before enabling motion.

```json
{
  "arms": {
    "right": {
      "driver": "my_station:X5Arm",
      "args": {},
      "workspace_m": [[0.30, -0.25, 0.02], [0.55, 0.25, 0.45]],
      "max_translation_m": 0.03,
      "max_rotation_rad": 0.15
    }
  },
  "cameras": {
    "front": {"driver": "my_station:Camera", "args": {}}
  }
}
```

- Arm `state()` returns `pose` (base-frame TCP XYZ and fixed-axis XYZ Euler angles in metres and radians), `joints` (six angles) and `gripper` (0 closed, 1 open). An optional `tool` supplies the gripper state and commands separately.
- Provide blocking `move_pose(pose)`, `set_gripper(opening)` and `stop()`. Drivers handle IK, path and collision checks, hardware limits, and gripper verification. Raise `ValueError` only for a refusal before dispatch. Raise `RuntimeError` on a fault or uncertain outcome.
- Camera drivers provide `read()` returning H × W × 3 uint8 RGB and `close()`. Supply fixed calibration under `camera_calibration`, keyed by camera name.
- For two arms, add a second arm profile and measured `station_T_base` transforms. To move both together, supply a `coordinator` driver accepting `arms=` and implementing blocking `move_poses({arm: pose})` and `stop()`. Without it, command one arm per motion.

Drivers must leave the robot stationary during construction and observation. This command reads state and saves snapshots to `runs/arx_check/`:

```sh
python -m cleanrua_utils.arx_env station.json
```

## 3. Run Direct

Configure the [model API](../installation.md#3-configure-the-mllm). Unlike the observation check,
Direct enables motion. Verify your drivers and workspace first and keep an independent emergency stop accessible.

```sh
python -m cleanrua.direct_arx --config station.json --task "Stack the red cube on the blue cube."
```

To test without hardware, model credentials or camera access, run
`python -m unittest discover -s tests -p 'test_direct_arx.py'`.
