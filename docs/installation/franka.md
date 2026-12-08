# Franka (Real World) Installation

Real-world hardware wrapper ([`cleanrua_utils/franka_env.py`](../../cleanrua_utils/franka_env.py)) turning a **single- or dual-arm Franka workstation** with RGB cameras into a safety-checked `gym.Env`.

| Mode | Single-File Entry Point | VLA Policy Server Required |
|---|---|---|
| **Direct** | `cleanrua.direct_franka` | No |

*(Real-world workstation support currently provides `Direct`; every command is checked against measured workspace bounds and per-step displacement caps before motion, and any hardware fault immediately halts all devices.)*

<img src="../assets/franka_stack_cube.gif" width="460" alt="Real Franka arm stacking red cube on blue cube with Qwen4-Max" />

---

## 1. Install Dependencies

In the Linux Python environment that imports your station's arm and camera drivers:

```sh
pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' \
  'scipy>=1.14' 'tensorboardX>=2.6' Pillow numpy opencv-python
```

---

## 2. Write `station.json` & Verify Read-Only Hardware State

Create `station.json` pointing to your importable driver classes and measured base-frame workspace limits (in metres and radians):

```json
{
  "arms": {
    "right": {
      "driver": "my_station:Arm",
      "args": {},
      "workspace_m": [[0.30, -0.25, 0.02], [0.65, 0.25, 0.45]],
      "max_translation_m": 0.10,
      "max_rotation_rad": 0.50
    }
  },
  "cameras": {
    "front": {"driver": "my_station:Camera", "args": {}}
  }
}
```

- **Arm driver contract**: `state() -> {'pose': [x,y,z,r,p,y], 'joints': (7,), 'gripper': float(0..1)}`, blocking `move_pose(pose)`, `set_gripper(opening)`, and `stop()` (raise `ValueError` only when rejecting a target *before* moving hardware).
- **Camera driver contract**: `read() -> uint8 RGB (H, W, 3)` and `close()` (or pass an integer device index / `/dev/video*` path directly to use OpenCV).
-*(Optional)* Add `station_T_base` + a `coordinator` (`move_poses`) for simultaneous dual-arm motion, and `camera_calibration` (`intrinsic_K`, `T_station_from_optical`) when calibrated.

Run the **zero-motion read-only check** to verify arm poses, limits, and saved camera snapshots (`runs/franka_check/`):

```sh
python -m cleanrua_utils.franka_env station.json
```

---

## 3. Configure MLLM API & Run

Keep the physical emergency stop within reach before enabling motion:

```sh
export CLEANRUA_MODEL_NAME=YOUR_VISION_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY

python -m cleanrua.direct_franka --config station.json --task "Stack the red cube on the blue cube."
```
