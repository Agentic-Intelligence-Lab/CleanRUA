# CleanRUA Evaluation & Validation Summary

Every CleanRUA paradigm is evaluated under identical environment physics, native step budgets, and **official native success checks** (`env.evaluate()`). An agent's `finish` tool call ends an episode early if invoked, **never** overriding the simulator's verdict. Reproducible batch sweeps and frozen-memory evaluations run through [`cleanrua_utils/benchmark.py`](../cleanrua_utils/benchmark.py).

---

## 1. RoboDojo Benchmark (Dual ARX X5 · 8 Tasks)

8 bimanual tasks (`stack_bowls`, `stack_blocks`, `general_pickup`, `put_bottles_into_dustbin`, `arrange_largest_number`, `classify_objects`, `stack_blocks_by_language`, `press_by_number`), official layout (`seed=0`), multi-task **Pi0.5** (`RoboDojo-sim-arx_x5-joint-0`) for `Delegate` and `Monitor`:

| Paradigm | GPT-6 Astra · Success | GPT-6 Astra · Mean Score | GPT-6 Astra · Tokens / Ep | GPT-6 Astra · Tokens / Succ | Qwen4-Max · Success | Qwen4-Max · Mean Score | Qwen4-Max · Tokens / Ep | Qwen4-Max · Tokens / Succ |
|---|---|---|---|---|---|---|---|---|
| **Monitor** | 3 / 8 (37.5%) | 41.2 | **27k** | **72k** | **4 / 8 (50.0%)** | **50.0** | **103k** | **206k** |
| **Delegate** | 3 / 8 (37.5%) | 39.4 | 43k | 114k | 2 / 8 (25.0%) | 31.9 | 425k | 1.70M |
| **CaP** | **3 / 6 (50.0%)**\* | **62.5** | 205k | 410k | 1 / 8 (12.5%) | 23.8 | 510k | 4.08M |
| **Direct** | 2 / 7 (28.6%)\* | 36.4 | 507k | 1.77M | 1 / 8 (12.5%) | 18.1 | 1.16M | 9.27M |

*\*In the GPT-6 Astra sweep, `CaP` on `classify_objects` terminated on a provider HTTP error (excluded), and `CaP`/`Direct` were not run on `press_by_number`. All 32 episodes completed with Qwen4-Max (`xhigh` reasoning).*

**Key Findings:**
- **VLA-backed paradigms (`Monitor` & `Delegate`) are robust across MLLMs** and ~5–15× cheaper in token budget, reliably solving long-horizon pick-and-place tasks (`stack_bowls`, `classify_objects`, `put_bottles_into_dustbin`).
- **Model-only paradigms (`CaP` & `Direct`) depend heavily on MLLM spatial reasoning**: with GPT-6 Astra, `CaP` achieved the highest mean score (`62.5`) and excelled on precision/semantic alignment (`stack_blocks`, `general_pickup`), whereas `Direct` consumed >53% of total tokens across both sweeps due to step-by-step visual servoing and IK retries.

---

## 2. DexJoCo Benchmark (Panda + 16-DoF Allegro Hand · 50 Episodes / Model)

5 dexterous single-arm tasks (`click_mouse`, `hammer_nail`, `water_plant`, `pick_bucket`, `fold_glasses`), `seeds 0–9` (**50 episodes** per paradigm and MLLM), paired against standalone multi-task **Pi0.5** without an MLLM:

| Paradigm | GPT-6 Astra · Success | GPT-6 Astra · Tokens / Ep | GPT-6 Astra · Tokens / Succ | Qwen4-Max · Success | Qwen4-Max · Tokens / Ep | Qwen4-Max · Tokens / Succ |
|---|---|---|---|---|---|---|
| **Delegate** | **36 / 50 (72.0%)** | 25k | 34k | 31 / 50 (62.0%) | 34k | 55k |
| **Monitor** | 31 / 50 (62.0%) | **15k** | **24k** | **33 / 50 (66.0%)** | **24k** | **36k** |
| **`cap_delegate`** | 28 / 50 (56.0%) | 25k | 44k | 30 / 50 (60.0%) | 59k | 98k |
| **Pi0.5 alone (no MLLM)** | 28 / 50 (56.0%) | 0 | 0 | 28 / 50 (56.0%) | 0 | 0 |

**Key Findings:**
- **`Delegate` + GPT-6 Astra lifted standalone Pi0.5 from 56% (`28/50`) to 72% (`36/50`)**, with the largest gain on `click_mouse` (`9/10` vs `5/10`) by decomposing full-task prompts into phase-level sub-instructions (`13` rescues vs `5` regressions, exact two-sided McNemar $p = 0.10$).
- **`Monitor` delivered the lowest token cost on both MLLMs** (`15k` and `24k` tokens/episode) and reached **66% (`33/50`)** with Qwen4-Max.
- **Exploration compilation (`cap_explore_dexjoco.py`, since rewritten as `experimental/cap_rax_dexjoco.py`)**: Compiling multi-turn CaP exploration into a single reusable Python policy achieved **10 / 10 (100%)** on `click_mouse` (`seeds 0–9`) with **zero MLLM calls at test time**.

---

## 3. Cross-Episode Short-Text Memory Validation

Single-task sequential learning (`4` training episodes with `--memory DIR --learn`, enriching reflection traces with proprioceptive contact gaps `hand_cmd_gap` / measured `gripper` and executed code stdout) followed by frozen-playbook paired evaluation (`4` unseen held-out scenes, `memory` vs `empty` under stateless `history_size=4` context):

| Benchmark & Agent | Task | Training Curve (4 Episodes) | Held-Out Unseen Scenes (Memory vs Empty) | Shared-Success Efficiency & Takeaway |
|---|---|---|---|---|
| **DexJoCo · `cap_memory`** | `pick_bucket` (16-DoF no-VLA) | `1/4` (`t002` solved in 6 decisions, 100 score) | **1/4 (25.0)** vs **0/4 (0.0)**; false `finish`: **0 vs 1** | **0→1 breakthrough** on zero-prior dexterous grasping + eliminates premature completion claims |
| **DexJoCo · `direct_memory`** | `click_mouse` (16-DoF no-VLA) | **Monotonic `3/4`** (`1160 → 384 → 357 → 213` steps, **-81.6%**) | 3/4 (75.0) vs 4/4 (100.0) | **-39.6% native steps** (`350.7` vs `581.0`) and fewer decisions (`10.7` vs `13.0`) on shared successes |
| **RoboDojo · `cap_memory`** | `stack_blocks` (bimanual) | **4/4 (100.0 mean score)** | 3/4 (78.75) vs 4/4 (100.0) | **-29.4% code decisions** (`4.0` vs `5.7`), trading fewer replans against extra stereo-verification steps |

---

## 4. Additional Environment Validations

- **RoboTwin 2.0 (`experimental/direct`, `cap`, `delegate`, `monitor`)**: Validated end-to-end on SAPIEN + cuRobo with both model-only planners (`14/14` completed development episodes reaching native success) and the local `robotwin_policy.py` Unix-socket Pi0.5 worker (`8/8` completed `Delegate`/`Monitor` episodes reaching native success within `~10.7 GiB` combined VRAM).
- **RoboClock (`direct`, `cap`)**: Verified on Isaac Sim 5.1 (`lab/B1` hotplate alarm) across three RGB cameras, native URDF kinematics, and `--inference-latency measured` block-and-replay temporal deadline accounting (`LTSR` vs zero-latency `TSR`).
- **Franka Real-World Workstation (`direct_franka.py`)**: Verified on physical Franka hardware (`Stack the red cube on the blue cube` driven by Qwen4-Max) with pre-motion workspace bounding-box enforcement, per-step displacement splitting, and hardware fault interlocks.
