# Installation: RoboDojo

## 1. RoboDojo

Install [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo#readme) and its assets. In its Python 3.11
environment, from the CleanRUA directory:

```sh
pip install 'gymnasium>=1.2,<2' 'httpx>=0.28,<1' 'pydantic>=2.11,<3' 'tyro>=0.9,<1' \
  'scipy>=1.14' 'tensorboardX>=2.6' tensorboard moviepy
export OMNI_KIT_ACCEPT_EULA=YES   # Otherwise Isaac Sim waits for an interactive prompt.
```

## 2. Model API

A Chat Completions model with vision, tool calling and usage reporting (add `--provider aliyun` for Alibaba Cloud):

```sh
export CLEANRUA_MODEL_NAME=YOUR_VISION_MODEL
export CLEANRUA_BASE_URL=https://YOUR_PROVIDER/v1
export CLEANRUA_API_KEY=YOUR_API_KEY
```

## 3. Pi0.5

Delegate, Monitor and `cap_delegate` need XPolicyLab's Pi0.5 server, which ships inside RoboDojo. One checkpoint
serves every task:

```sh
cd /path/to/RoboDojo/XPolicyLab/policy/Pi_05 && bash install.sh
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision 269457a3b42d8d0ae69898a601f2c1487c2f826e --local-dir /tmp/robodojo-hf \
  --include "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/params/*" \
            "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/assets/*" \
            "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/_CHECKPOINT_METADATA"
CKPT=/tmp/robodojo-hf/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0
source openpi/.venv/bin/activate
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
PYTHONPATH=/path/to/RoboDojo:$PWD/openpi/src python ../../setup_policy_server.py --config_path deploy.yml \
  --overrides port=6000 host=localhost bench_name=RoboDojo task_name=stack_bowls ckpt_name=$CKPT \
  env_cfg_type=arx_x5 seed=0 policy_name=Pi_05 action_type=joint action_dim=14
```

It listens on port 6000 after about 15 seconds and uses about 8.5 GB of GPU memory; on a 16 GB GPU, stop it before
running Direct or CaP. To serve it from another GPU host, run
[`scripts/pi05/serve.sh`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/scripts/pi05/serve.sh) there and [`scripts/pi05/tunnel.sh`](https://github.com/Agentic-Intelligence-Lab/CleanRUA/blob/main/scripts/pi05/tunnel.sh)
here.

## 4. Run

```sh
python -m cleanrua.direct_robodojo --native-root /path/to/RoboDojo --task stack_bowls
python -m cleanrua.delegate_robodojo --native-root /path/to/RoboDojo --task stack_bowls
tensorboard --logdir runs
```

`--task` takes any task in `RoboDojo/task/RoboDojo/config`, and `--help` lists every option. Each run writes
TensorBoard scalars, `trajectory.jsonl`, the images shown to the model, videos and `result.json` to
`runs/<task>__<exp_name>__<seed>__<time>/`. CaP agents run the model's programs without a sandbox.

## 5. Tests

```sh
python -m unittest discover -s tests -q                            # CPU: no simulator or model
python tests/smoke_robodojo.py --native-root /path/to/RoboDojo     # GPU: native control, no model
```

## 6. Scene depth variants

`direct_depth_robodojo`, `cap_depth_robodojo`, `delegate_depth_robodojo` and
`monitor_depth_robodojo` keep their base paradigm and add RGB-aligned simulated metric depth.
Each remains a complete single-file agent. Depth comes from the camera sensor, without object poses,
segmentation labels, model weights or a depth service. Delegate and Monitor still require their Pi0.5 server.

Direct, Delegate and Monitor expose `depth_points(camera, pixels)`; CaP exposes
`robot.depth_points(camera, pixels)` inside `run_code`. Supply integer `[u, v]` pairs (column, row)
in the original RGB resolution. Results preserve pixel correspondence and report optical-axis `depth_m`,
world `points_xyz`, validity and sampled surface statistics. Invalid pixels return `null`; an all-invalid
query is an error. Surface points are not object centers or grasp poses. Queries advance no physics;
the cache refreshes after motion and reset. CaP services sensor queries on the simulator thread.

Add `--depth-images` for fixed-scale previews: blue=0m, cyan=0.5m, green=1m, yellow=1.5m,
red=2m, white>2m and magenta=invalid. Numeric queries work with or without previews.

Direct and CaP support three controlled observation conditions in the **same entry point**:

| Condition | Flags |
| --- | --- |
| RGB and rendered-camera calibration | `--no-depth-images --no-depth-queries` |
| RGB, calibration and dense depth previews | `--depth-images --no-depth-queries` |
| RGB, calibration, previews and numeric depth queries | `--depth-images --depth-queries` |

Disabling queries removes their tool documentation and rejects requests before any sensor read. In the RGB
condition no depth sensor is read. Prompts describe only the enabled capabilities. CaP programs are not
sandboxed: evaluation actors must use the documented `robot` API, not inspect wrapper or simulator internals.

### Motion planning and feedback

Both ordinary and depth Direct/CaP entry points accept `--motion-planner ik` (the unchanged default) or
`--motion-planner curobo`. CuRobo calls the native joint-path planner, retimes along its polyline using joint
velocity limits, and executes through the same Gymnasium `step`. It does not fall back to IK on failure.
Both arms must plan successfully before either moves. Gripper changes occur after measured pose arrival,
with six control steps of dwell. Profiles select arrival tolerances in this mode, not Cartesian increments.
The native collision model includes the table and self-collision; it is not a collision map of every scene
object or the other arm. This is a common CleanRUA controller, not an exact reproduction of JustRUA retiming.

Use `--control-cap 20` to limit physics steps between model observations. The cap covers the **whole tool
call**, including all motions in one CaP program. At the cap the remaining trajectory/program is cancelled,
not resumed; subsequent program statements might not execute. A discarded gripper change is not latched.
Planning, depth queries and camera capture do not spend physics steps. Keep the planner and cap identical
across observation conditions. Omitting the cap preserves existing behavior.

The native control smoke test needs no model:

```sh
python tests/smoke_depth_robodojo.py --native-root /path/to/RoboDojo \
  --task stack_blocks --output runs/native_depth_smoke.json
```

Check `passed: true` in its JSON, not only the process exit code: Isaac shutdown can mask a Python exception.

### Session transport and isolation

To supply decisions from the current conversation without an external model API:

```sh
python -m scripts.memory.session_bridge --directory runs/depth_direct_bridge \
  --module cleanrua.direct_depth_robodojo -- \
  --native-root /path/to/RoboDojo --task stack_bowls --depth-images
```

Use `cleanrua.cap_depth_robodojo` and a fresh bridge directory for CaP. For each numbered request,
inspect `request.json` and its images, then atomically write `reply.json` with
`{"name": "tool_name", "arguments": {...}}`. This preserves the agent's prompt, tools and episode loop.
The bridge uses no API credentials and makes no model network requests. Session token usage is unavailable;
agent usage counters must not be interpreted as zero-cost measurements.

**A continuing conversation is not equivalent to a stateless HTTP model call.** The bridge preserves the
agent's request, but a responder in that conversation also sees earlier discussion, observations and tool
output outside the request. Requested model, reasoning effort and output limits do not configure the
responding session. System-message roles and available tools also differ. The earlier 40-episode depth
comparison used this continuing-conversation workflow and should be treated as exploratory.

Stateless means no **implicit** context between requests: explicit history inside `messages` is allowed.
For an isolated-session experiment, use `--context-mode isolated` and dispatch **each request**, including
retries, to a new actor with no inherited conversation. Starting one fresh actor per episode is insufficient.
The actor may read only that request and its image attachments, then return one action without executing it.
Do not give it results, layouts, previous request directories, summaries or scratch-computation tools. CaP
computation belongs inside the submitted `run_code` action. Obtain any required authorization to create
independent actors before dispatch; the bridge does not create them itself.

Each request directory contains:

- `request.http.json`: exact original request bytes, without authorization headers.
- `request.json` and `image_N.*`: actor-readable request and losslessly decoded images, preserving image detail.
- `manifest.json`: request ID and hashes of original bytes, actor request and image bytes.

The dispatcher attaches a receipt to the usual reply:

```json
{
  "name": "hold",
  "arguments": {"steps": 1},
  "_session": {
    "actor_id": "unique-fresh-actor-id",
    "request_id": "from-manifest",
    "http_sha256": "from-manifest",
    "context": "request-only"
  }
}
```

Isolated mode rejects missing/stale receipts, reused actor IDs, modified requests and modified images.
These are **transport and dispatch checks**, not proof that an actor saw no other context. Filesystem access
is instruction-restricted, not sandbox-enforced. Neither bridge mode claims full HTTP-model equivalence;
metadata explicitly records this and that model parameters and token usage are not controlled/measured.

### Frozen comparison plan

The session experiment runner freezes the two self-contained depth entry points, environment adapter,
bridge and layouts. RGB-only uses the same entry point with depth disabled, avoiding controller drift.
The plan covers `stack_blocks`, `stack_bowls`, `insert_tubes` and `fill_egg_holder`, Direct and CaP, all three
observation conditions, and five fixed layouts (20–24): **120 episodes**. It rotates condition order, keeps
the native step budget, uses a 20-control cap and four explicit text-history pairs. It makes no model calls
until a dispatcher supplies replies. Model settings remain a documented limitation of session testing.

```sh
python -m scripts.geometry.session_depth_experiment prepare \
  --root runs/depth_isolated --native-root /path/to/RoboDojo --planner curobo
python -m scripts.geometry.session_depth_experiment run --root runs/depth_isolated --job e001
python -m scripts.geometry.session_depth_experiment audit --root runs/depth_isolated
```

`run` executes one selected job and waits on the isolated mailbox; never answer it from the coordinating
conversation. It refuses to overwrite an existing trial. `audit` retains incomplete/error trials, validates
frozen files and receipts, and rejects actor reuse across episodes. Inspect trajectories for empty grasps,
drops, fine-placement failures and collisions separately from tool/IK errors; successful tool execution is
not evidence of successful manipulation. Report success/score for all trials and step savings on matched
pairs where both conditions succeeded, without silently dropping failed trials.

An authorized coordinating conversation can automate dispatch with `codex_tui.create_thread`: create a new
task for every request, never resume/fork a previous actor, and supply only the request directory and the
fixed response instructions. The actor reads the request and all its images and writes `actor_reply.json`;
it does not execute the robot action. `scripts.geometry.session_dispatch` records that task ID and attaches
the bridge receipt without editing the action. Completed actor traces are retained as `actor_trace.json`,
and tasks can be archived after the response is committed. Trace checks and canary tests provide evidence
of non-inheritance, not a sandbox guarantee or full HTTP-model equivalence.

```sh
python -m scripts.geometry.session_dispatch status --root runs/depth_isolated
python -m scripts.geometry.session_depth_report --root runs/depth_isolated
```

The report includes every finished trial, including model/runtime error terminations, in its success and
score denominators. Unstarted trials are not failures. Step comparisons use only matched layouts where
both conditions succeeded. Episode wall time includes orchestration waits; actor trace duration is a
separate measurement and neither should be described as raw HTTP inference latency.

Launch long episodes through `session_dispatch launch --root ... --job e001`, which detaches the runner
from the coordinating tool session. If an external interruption kills a process before a native verdict,
preserve the entire attempt under `infrastructure_interruptions/` with its exit status and last executed
step before retrying the same frozen job. The report lists these interruptions separately; an unavailable
verdict is not a measured task failure. Do not use this recovery path to rerun scored failures.
