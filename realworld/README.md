# CleanRUA on a real workstation

Run these commands from the repository root. Start with a read-only observation, define the TCP workspace for each arm, then choose Direct, CaP Explore, Delegate or Monitor.

## 1. Connect your devices

Use a Linux Python environment that can import your station's hardware drivers. The launcher and upstream model client use the following packages:

```sh
python -m pip install numpy scipy pillow httpx 'gymnasium>=1.2,<2' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' tensorboardX PyYAML
```

Install OpenCV (`opencv-python`) if you use a video device index or path. CaP execution and replay also need working Linux bubblewrap (`bwrap`) and NumPy importable by `/usr/bin/python3` inside the worker.

Create a local `station.json`. This minimal read-only configuration assumes an integrated gripper. Replace both example driver names with your importable classes and put any constructor parameters in `args`.

```json
{
  "arms": {
    "left": {
      "driver": "my_station:Arm",
      "args": {},
      "end_effector": "gripper"
    }
  },
  "cameras": {
    "front": {"driver": "my_station:Camera", "args": {}}
  }
}
```

- **Arm.** `state()` returns the measured `pose` (base-frame TCP XYZ in metres, then fixed-axis XYZ roll/pitch/yaw in radians), seven `joints` in radians and `gripper` opening from 0 (closed) to 1 (open). For motion, provide blocking `move_pose(base_pose)`, `set_gripper(opening)` and `stop()`. For a separate gripper, add a `tool` driver spec to the arm. Its `state()` provides the opening and it implements the gripper command and stop.
- **Cameras.** Add one entry per view. A camera driver provides `read()` returning a fresh RGB `uint8` array of shape H×W×3, and `close()`. Optional `camera_calibration` entries use the same camera names. Include `intrinsics.width` and `intrinsics.height` for the actual stream; include the intrinsics and calibrated transforms you want the model to see.
- **Other embodiments.** The default ENV is `realworld.envs.franka_env:FrankaEnv`. Set the top-level `env` to your own `module:Class` to replace it. See the [environment implementation](envs/franka_env.py) for the observation, action and capability interfaces.

Run the check with no model credentials or motion flag:

```sh
python -m realworld direct --config station.json --check
```

Open the printed `result.json` and the PNG files beside it. Verify the arm name, measured TCP, gripper opening and correspondence between camera names and images.

## 2. Determine each arm's workspace

1. Fit the tool you intend to use and confirm that the arm driver reports its calibrated TCP. Use your station's teleoperation or hand-guiding interface to sample the intended task area, including pickup, placement and transfer height. Record `state()["pose"][:3]` from the **arm driver** at each point. These coordinates are in that arm's base frame, in metres. The ENV reports poses in the station frame, which can differ.
2. Calculate the minimum and maximum along each axis. Use these as candidate bounds, then bring the faces inward as needed for table clearance, fixtures and the useful reach of the arm. A box derived from sampled points can include untested corners. The site planner is responsible for reachability and whole-arm collision checking.
3. Write `workspace_m` under the corresponding arm as `[[xmin, ymin, zmin], [xmax, ymax, zmax]]`, using your measured numbers. Set positive `max_translation_m` (maximum distance in one move) and `max_rotation_rad` (maximum angle in one move). Run the read-only check again and inspect `capabilities.arms.left` or `capabilities.arms.right`. This version reads the bounds from the file; sampling and writing them are manual.

For two arms, repeat the measurements in each arm's own base frame. Set each arm's `station_T_base` to the measured pose of its base in the shared station frame, as XYZ and roll/pitch/yaw. Single-arm setups default to the identity transform. Either arm can be addressed independently. A two-target command requires a site `coordinator` that implements blocking `move_poses({arm: base_pose, ...})` and `stop()`.

## 3. Run a method

Set the base URL and model ID for your vision- and tool-capable Chat Completions endpoint. For CaP, use an endpoint that returns token usage. In Bash, enter the key without echoing it:

```bash
export CLEANRUA_BASE_URL='https://YOUR_PROVIDER/v1'
export CLEANRUA_MODEL_NAME='YOUR_MODEL'
read -rsp 'API key: ' CLEANRUA_API_KEY; echo
export CLEANRUA_API_KEY
TASK='Stack the red block on the blue block.'
```

Choose **one** command. Each enables physical motion:

```bash
python -m realworld direct   --config station.json --enable-motion --task "$TASK"
python -m realworld cap      --config station.json --enable-motion --task "$TASK" --memory-dir runs/block-memory
python -m realworld delegate --config station.json --enable-motion --task "$TASK" --policy-config policy.json
python -m realworld monitor  --config station.json --enable-motion --task "$TASK" --policy-config policy.json
```

- **Direct** asks the model for the next named motion or `finish`. **CaP Explore** asks for Python code, executes it in an isolated worker and compiles a candidate controller.
- **Delegate and Monitor** require a local `policy.json` with `driver` and `args`. The driver is callable or provides `predict(observation, instruction)` returning a chunk of actions. Delegate supplies the model's phase instruction; Monitor supplies the user's original task.
- Override model settings per run, for example with `--model qwen4-max --reasoning-effort xhigh --tool-choice auto`. The default decision limit is 50. Set `--max-decisions 0` for unlimited decision turns; CaP also enforces its time and token budgets.
- The CLI prints the result path. The run directory includes `trajectory.jsonl`. When a driver confirms a trajectory was rejected before dispatch, the run records a `rejected-trajectory-*.json` receipt. Direct or CaP exploration can use it to revise the next action. Execution faults stop the run.

## 4. Review and replay a CaP controller

With the CaP command above, inspect `runs/block-memory/notes.md` and `runs/block-memory/controller.py`. Reusing that memory directory for **learning** first executes its existing controller on the current physical scene, then uses the rehearsal feedback in exploration. Use a fresh memory directory for a different task.

To execute only the reviewed program on a newly prepared scene:

```sh
python -m realworld cap --config station.json --enable-motion --replay runs/block-memory/controller.py
```

Replay uses zero model requests. A normal return means the program completed; assess the physical outcome separately. If compilation failed after exploration, use `python -m realworld compile --run-dir RUN_DIR` with model credentials to retry from the saved inputs without opening hardware.
