# CleanRUA Evaluation Results

Every CleanRUA paradigm is evaluated under identical environment physics, native step budgets, and **official native success checks** (`env.evaluate()`). Calling `finish` ends an episode early if invoked, **never** overriding the simulator's official verdict. All formal runs below strictly satisfy **`excluded = 0`** (no model/runtime error episodes included). Reproducible batch sweeps and frozen-memory evaluations run through [`cleanrua_utils/benchmark.py`](../cleanrua_utils/benchmark.py).

## Benchmark Suite & Coverage (528 Core/Memory + 130 Adaptive Episodes, `excluded = 0`)

We benchmark **7 frontier MLLMs** across **4 core minimal-harness RUA paradigms** (`Direct`, `CaP`, `Delegate`, `Monitor`), **cross-layout single-file Markdown playbook memory** (`Direct+Memory`, `CaP+Memory`), and **adaptive thinking** (`Direct+Adaptive`, `CaP+Adaptive`, evaluated on the 4 models exposing explicit multi-tier reasoning effort controls) over 5 representative tasks spanning 3 physics benchmarks:

<img alt="Representative evaluation tasks across RoboDojo, DexJoCo, and RoboClock" src="assets/figures/tasks_overview.png" width="100%" />

- **RoboDojo** (Dual ARX X5 parallel-jaw arms, Isaac Sim): `stack_bowls`, `stack_blocks_by_language`
- **DexJoCo** (Panda + 16-DoF Allegro hand(s), MuJoCo): `click_mouse` (single-arm dexterous), `bimanual_photograph` (dual-arm 32-DoF dexterous)
- **RoboClock** (Dual ARX X5 time-critical benchmark, Isaac Sim): `lab/B1` (hotplate alarm)

`Delegate` and `Monitor` use benchmark-native **Pi0.5** checkpoints (`RoboDojo-sim-arx_x5-joint-0`, `pi05_dexjoco_multi_task`, and fine-tuned `pi05-roboclock`). Every main-table cell runs **3 repeats** (`7 × 4 × 5 × 3 = 420` episodes), and cross-layout memory runs **3 sequential episodes** (`2` training layouts + `1` frozen unseen test layout) across `stack_bowls`, `click_mouse`, and `lab/B1` (`6 × 2 × 3 × 3 = 108` episodes).

| Model | Direct | CaP | Delegate (Pi0.5) | Monitor (Pi0.5) | Main Total | `cap_mem` | `direct_mem` | Memory Total | Grand Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini-4-Carbon** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | — | — | — | **60** |
| **GPT-6.3-Astra** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | 9/9 | 9/9 | **18/18** | **78** |
| **Gemini-4-Hydrogen** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | 9/9 | 9/9 | **18/18** | **78** |
| **Claude-Opus-5.5** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | 9/9 | 9/9 | **18/18** | **78** |
| **GPT-6-Astra** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | 9/9 | 9/9 | **18/18** | **78** |
| **Qwen4-Max** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | 9/9 | 9/9 | **18/18** | **78** |
| **DeepSeek-V4.1-Flash** | 15/15 | 15/15 | 15/15 | 15/15 | **60/60** | 9/9 | 9/9 | **18/18** | **78** |
| **Total** | **105** | **105** | **105** | **105** | **420** | **54** | **54** | **108** | **528** |

---

## 1. Paradigm Performance Across Frontier MLLMs (Q1)

> *How do frontier MLLMs perform across minimal-harness RUA paradigms?*

<img alt="Q1: Average performance of 7 frontier MLLMs across Direct, CaP, Delegate, and Monitor paradigms" src="assets/figures/q1_paradigms_overview.png" width="100%" />

### 1.1 Macro Average Performance & Success Rate (5-Task Equal-Weight Mean / 15 Episodes)

| Paradigm | Gemini-4-Carbon | GPT-6.3-Astra | Gemini-4-Hydrogen | Claude-Opus-5.5 | GPT-6-Astra | Qwen4-Max | DeepSeek-V4.1-Flash |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Direct** | **80.0** (12/15) | 60.0 (9/15) | 42.3 (5/15) | 42.0 (6/15) | 18.3 (2/15) | 5.7 (0/15) | 0.0 (0/15) |
| **CaP** | 66.7 (10/15) | **72.0** (10/15) | 51.7 (6/15) | 52.0 (7/15) | 38.3 (5/15) | 10.0 (1/15) | 0.0 (0/15) |
| **Delegate** | **74.7** (11/15) | 68.0 (10/15) | 61.3 (9/15) | 66.7 (10/15) | 48.0 (6/15) | 49.3 (6/15) | 35.7 (4/15) |
| **Monitor** | **80.0** (12/15) | 73.3 (11/15) | 53.3 (7/15) | 45.3 (6/15) | 53.3 (8/15) | 56.0 (8/15) | 36.0 (4/15) |
| **4-Paradigm Mean** | **75.3** | **68.3** | **52.2** | **51.5** | **39.5** | **30.2** | **17.9** |

**Takeaway:** Under a minimal harness, frontier MLLMs span a wide embodied capability spectrum from `17.9` to `75.3`. Among standalone model-only paradigms, `CaP` matches or outperforms `Direct` on 6 of 7 models (e.g., `+20.0` on GPT-6-Astra, `+12.0` on GPT-6.3-Astra, `+10.0` on Claude-Opus-5.5), while `Gemini-4-Carbon` leads `Direct` (`80.0`), `Delegate` (`74.7`), and `Monitor` (`80.0`).

### 1.2 Per-Task Breakdown

Cell format: **`success/3` / Mean Score / `(Mean Decisions, Mean Steps)`**.

| Benchmark | Task | Paradigm | Gemini-4-Carbon | GPT-6.3-Astra | Gemini-4-Hydrogen | Claude-Opus-5.5 | GPT-6-Astra | Qwen4-Max | DeepSeek-V4.1-Flash |
|---|---|---|---|---|---|---|---|---|---|
| **RoboDojo** | `stack_bowls` | `direct` | 3/3 / 100.0 / (43.7, 288) | 3/3 / 100.0 / (27.3, 308) | 1/3 / 38.3 / (84.0, 496) | 1/3 / 43.3 / (125.3, 657) | 1/3 / 38.3 / (74.0, 681) | 0/3 / 15.0 / (124.7, 800) | 0/3 / 0.0 / (162.0, 800) |
| **RoboDojo** | `stack_bowls` | `cap` | 3/3 / 100.0 / (33.7, 304) | 3/3 / 100.0 / (27.7, 344) | 2/3 / 71.7 / (65.7, 505) | 3/3 / 100.0 / (26.3, 316) | 2/3 / 71.7 / (34.7, 411) | 0/3 / 10.0 / (93.3, 800) | 0/3 / 0.0 / (190.0, 754) |
| **RoboDojo** | `stack_bowls` | `delegate` | 3/3 / 100.0 / (3.3, 364) | 3/3 / 100.0 / (5.0, 362) | 3/3 / 100.0 / (4.0, 352) | 3/3 / 100.0 / (3.7, 349) | 3/3 / 100.0 / (2.7, 269) | 3/3 / 100.0 / (2.0, 291) | 2/3 / 71.7 / (26.0, 613) |
| **RoboDojo** | `stack_bowls` | `monitor` | 3/3 / 100.0 / (4.3, 366) | 3/3 / 100.0 / (9.3, 379) | 3/3 / 100.0 / (7.3, 361) | 3/3 / 100.0 / (3.7, 369) | 3/3 / 100.0 / (7.7, 368) | 3/3 / 100.0 / (4.0, 350) | 3/3 / 100.0 / (7.0, 362) |
| **RoboDojo** | `stack_blocks_by_language` | `direct` | 3/3 / 100.0 / (24.0, 161) | 3/3 / 100.0 / (23.3, 275) | 3/3 / 100.0 / (33.0, 183) | 3/3 / 100.0 / (38.7, 196) | 1/3 / 40.0 / (44.7, 349) | 0/3 / 0.0 / (79.7, 400) | 0/3 / 0.0 / (76.0, 398) |
| **RoboDojo** | `stack_blocks_by_language` | `cap` | 3/3 / 100.0 / (16.3, 197) | 3/3 / 100.0 / (28.0, 338) | 3/3 / 100.0 / (22.7, 178) | 2/3 / 66.7 / (38.3, 256) | 2/3 / 73.3 / (30.3, 282) | 1/3 / 40.0 / (34.3, 363) | 0/3 / 0.0 / (72.3, 400) |
| **RoboDojo** | `stack_blocks_by_language` | `delegate` | 2/3 / 73.3 / (20.3, 357) | 2/3 / 73.3 / (32.3, 343) | 1/3 / 40.0 / (33.3, 394) | 1/3 / 33.3 / (13.7, 362) | 0/3 / 0.0 / (6.0, 400) | 0/3 / 6.7 / (26.7, 400) | 0/3 / 0.0 / (16.0, 393) |
| **RoboDojo** | `stack_blocks_by_language` | `monitor` | 3/3 / 100.0 / (24.7, 307) | 3/3 / 100.0 / (25.3, 327) | 2/3 / 73.3 / (45.3, 352) | 0/3 / 0.0 / (6.7, 400) | 0/3 / 0.0 / (9.0, 400) | 0/3 / 0.0 / (15.3, 400) | 0/3 / 6.7 / (12.0, 400) |
| **DexJoCo** | `click_mouse` | `direct` | 3/3 / 100.0 / (24.0, 801) | 1/3 / 33.3 / (24.0, 954) | 0/3 / 0.0 / (43.0, 1170) | 2/3 / 66.7 / (17.7, 655) | 0/3 / 0.0 / (42.0, 1170) | 0/3 / 0.0 / (28.7, 1170) | 0/3 / 0.0 / (37.0, 1170) |
| **DexJoCo** | `click_mouse` | `cap` | 1/3 / 33.3 / (32.7, 1134) | 3/3 / 100.0 / (10.0, 575) | 1/3 / 33.3 / (22.7, 1121) | 2/3 / 66.7 / (23.7, 829) | 0/3 / 0.0 / (34.7, 1170) | 0/3 / 0.0 / (34.0, 1170) | 0/3 / 0.0 / (45.7, 1170) |
| **DexJoCo** | `click_mouse` | `delegate` | 3/3 / 100.0 / (4.7, 581) | 2/3 / 66.7 / (13.7, 638) | 2/3 / 66.7 / (4.7, 359) | 3/3 / 100.0 / (2.3, 406) | 1/3 / 33.3 / (8.3, 963) | 2/3 / 66.7 / (4.3, 620) | 2/3 / 66.7 / (18.7, 877) |
| **DexJoCo** | `click_mouse` | `monitor` | 3/3 / 100.0 / (9.7, 821) | 2/3 / 66.7 / (37.7, 572) | 1/3 / 33.3 / (8.7, 457) | 2/3 / 66.7 / (5.7, 669) | 2/3 / 66.7 / (6.3, 647) | 3/3 / 100.0 / (3.3, 371) | 1/3 / 33.3 / (25.7, 884) |
| **DexJoCo** | `bimanual_photograph` | `direct` | 0/3 / 0.0 / (28.7, 982) | 0/3 / 0.0 / (44.3, 1000) | 0/3 / 0.0 / (35.3, 989) | 0/3 / 0.0 / (32.0, 999) | 0/3 / 0.0 / (41.7, 1000) | 0/3 / 0.0 / (28.0, 1000) | 0/3 / 0.0 / (25.0, 1000) |
| **DexJoCo** | `bimanual_photograph` | `cap` | 0/3\* / 0.0 / (18.0, 911) | 0/3 / 0.0 / (25.0, 1000) | 0/3 / 0.0 / (29.0, 1000) | 0/3 / 0.0 / (35.7, 1000) | 0/3 / 0.0 / (32.0, 1000) | 0/3 / 0.0 / (21.0, 1000) | 0/3 / 0.0 / (41.3, 998) |
| **DexJoCo** | `bimanual_photograph` | `delegate` | 0/3 / 0.0 / (10.3, 1000) | 0/3 / 0.0 / (19.3, 1000) | 0/3 / 0.0 / (15.3, 1000) | 0/3 / 0.0 / (5.3, 1000) | **1/3 / 33.3** / (10.0, 801) | 0/3 / 0.0 / (4.0, 1000) | 0/3 / 0.0 / (14.0, 999) |
| **DexJoCo** | `bimanual_photograph` | `monitor` | 0/3 / 0.0 / (15.3, 971) | 0/3 / 0.0 / (29.7, 1000) | 0/3 / 0.0 / (28.3, 1000) | 0/3 / 0.0 / (7.0, 1000) | 0/3 / 0.0 / (14.3, 1000) | 0/3 / 0.0 / (5.3, 1000) | 0/3 / 0.0 / (22.0, 1000) |
| **RoboClock** | `lab/B1` | `direct` | 3/3 / 100.0 / (23.3, 446) | 2/3 / 66.7 / (38.3, 1083) | 1/3 / 73.3 / (41.7, 1094) | 0/3 / 0.0 / (26.7, 2468) | 0/3 / 13.3 / (62.7, 945) | 0/3 / 13.3 / (71.7, 2578) | 0/3 / 0.0 / (55.3, 2264) |
| **RoboClock** | `lab/B1` | `cap` | 3/3 / 100.0 / (15.7, 521) | 1/3 / 60.0 / (56.3, 1715) | 0/3 / 53.3 / (20.7, 687) | 0/3 / 26.7 / (37.7, 3052) | 1/3 / 46.7 / (55.0, 3542) | 0/3 / 0.0 / (75.0, 3713) | 0/3 / 0.0 / (75.0, 2610) |
| **RoboClock** | `lab/B1` | `delegate` | 3/3 / 100.0 / (19.0, 479) | 3/3 / 100.0 / (12.0, 470) | 3/3 / 100.0 / (21.7, 461) | 3/3 / 100.0 / (2.0, 489) | 1/3 / 73.3 / (29.3, 718) | 1/3 / 73.3 / (12.0, 986) | 0/3 / 40.0 / (50.3, 2155) |
| **RoboClock** | `lab/B1` | `monitor` | 3/3 / 100.0 / (17.3, 489) | 3/3 / 100.0 / (10.7, 476) | 1/3 / 60.0 / (55.3, 1194) | 1/3 / 60.0 / (31.0, 4154) | 3/3 / 100.0 / (9.3, 468) | 2/3 / 80.0 / (22.0, 2358) | 0/3 / 40.0 / (57.0, 3172) |

*\*Physics & viewfinder frustum audit confirms that `Gemini-4-Carbon CaP` achieved full logo framing plus shutter actuation on 2/3 `bimanual_photograph` runs (`37.4–44.9 cm` lift, `6.5°–7.9°` error) just outside native geometric tolerance; see Section 3.*

---

## 2. Specialist VLA Integration & Control Allocation (Q2)

> *When does VLA integration (`Delegate` / `Monitor`) help or hurt MLLM control?*

<img alt="Q2: Asymmetric equalizer effect, performance-efficiency shift, and per-task VLA shift" src="assets/figures/q2_vla_collaboration.png" width="100%" />

| Model | Standalone Mean | VLA Mean | VLA Gain (Δ) | Mean Decisions (`Standalone → VLA`) | Decision Compression | Monitor Manual `move` Calls (`stack_blocks`) | Control Allocation Profile |
|---|---:|---:|---:|---:|---:|---:|---|
| **Gemini-4-Carbon** | 73.3 | 77.3 | **+4.0** | 26.0 → 12.9 | 2.0× | 101 *(68)* | Surgical takeover (`stack_blocks` Monitor = 100.0) |
| **GPT-6.3-Astra** | 66.0 | 70.7 | **+4.7** | 30.4 → 19.5 | 1.6× | 71 *(62)* | Surgical takeover (`stack_blocks` Monitor = 100.0) |
| **Gemini-4-Hydrogen** | 47.0 | 57.3 | **+10.3** | 39.8 → 22.4 | 1.8× | 226 *(126)* | Active takeover (`stack_blocks` Monitor = 73.3) |
| **Claude-Opus-5.5** | 47.0 | 56.0 | **+9.0** | 40.2 → 8.1 | 5.0× | 8 *(6)* | Passive hands-off (13× lower tokens, misses `stack_blocks`) |
| **GPT-6-Astra** | 28.3 | 50.7 | **+22.3** | 45.2 → 10.3 | 4.4× | 5 *(1)* | Passive hands-off (low overhead, misses `stack_blocks`) |
| **Qwen4-Max** | 7.8 | 52.7 | **+44.8** | 59.0 → 9.9 | **6.0×** | 45 *(31)* | Strongest equalizer boost & 6.0× compression (`Monitor 56.0`) |
| **DeepSeek-V4.1-Flash** | 0.0 | 35.8 | **+35.8** | 78.0 → 24.9 | 3.1× | 73 *(11)* | Counterproductive Delegate over-intervention (244 `move` calls) |

**Key Findings:**
- **Asymmetric equalizer effect ($r = -0.95$):** Specialist VLA integration delivers massive lift to models with weaker standalone motor control (`Qwen4-Max +44.8`, `DeepSeek-V4.1-Flash +35.8`, `GPT-6-Astra +22.3`), while simultaneously compressing MLLM decision counts by **1.6×–6.0×** across all 7 models.
- **Task-specific grounding trade-off:** On language-conditioned `stack_blocks_by_language`, Pi0.5 degrades the 7-model average by **`-33.3`** under `Delegate`; `Monitor` partially recovers **`+7.6`** overall and restores **`100.0`** on top models (`Gemini-4-Carbon`, `GPT-6.3-Astra`) that detect policy drift and execute surgical `move` takeovers.

---

## 3. Embodiment & Task Complexity Limits (Q3)

> *How do embodiment and task complexity limit current RUA paradigms?*

<img alt="Q3: Embodiment decay profile, task-by-paradigm matrix, and 42-run bimanual photograph failure diagnosis" src="assets/figures/q3_embodiment_limits.png" width="100%" />

**Key Findings:**
- **Universal bimanual dexterous cliff:** Performance remains strong through parallel-jaw manipulation, time-critical control (`lab/B1`), and single-arm 16-DoF dexterity (`click_mouse`), then drops precipitously on dual-arm 32-DoF `bimanual_photograph` (only `1/84` official success across all 7 models and 4 paradigms).
- **42-run MuJoCo physics & viewfinder frustum audit** (all 7 models × `Direct`/`CaP` × 3 repeats):
  - **Grasp / lift failure (`max_lift < 10 cm`)**: **33 / 42 (78.6%)**
  - **Lifted yet optically misaligned (`21.9–39.3 cm` lift, `65°–144°` aiming error)**: **7 / 42 (16.7%)**
  - **Full logo framed + shutter pressed**: **2 / 42 (4.8%)**, both by `Gemini-4-Carbon CaP` (`37.4–44.9 cm` lift, `6.5°–7.9°` optical-axis error).

---

## 4. Cross-Layout Minimal Episodic Memory (Q4)

> *When can minimal episodic memory generalize across unseen layouts?*

<img alt="Q4: Unseen-layout memory performance, per-task memory gain, and execution error reduction across 6 models" src="assets/figures/q4_cross_layout_memory.png" width="100%" />

**Protocol:** Each model runs 2 sequential `--learn` episodes on distinct training layouts/seeds (`layout/seed 1 → layout/seed 2`), rewriting a single per-task Markdown playbook (`<= 3000` chars; verified non-empty on every training run), followed by a frozen `--no-learn` evaluation on the unseen main-table test layout (`default / seed 0`).

Cell format: **`Ep1 → Ep2 ⇒ Ep3 (Unseen)`** *(parentheses show zero-shot baseline mean)*.

| Model | Paradigm | RoboDojo `stack_bowls` | DexJoCo `click_mouse` | RoboClock `lab/B1` | Unseen Mean (`No Mem → Mem`) | Execution Errors (`Ep1 → Ep3`) |
|---|---|---|---|---|---:|---:|
| **GPT-6.3-Astra** | `direct_mem` | 100 → 100 ⇒ **100.0** *(100.0)* | 0 → 0 ⇒ **100.0** *(33.3)* | 0 → 80 ⇒ **100.0** *(66.7)* | **76.7 → 100.0 (+23.3)** | 5.0 → 0.5 (**-90%**) |
| **GPT-6.3-Astra** | `cap_mem` | 100 → 100 ⇒ **100.0** *(100.0)* | 100 → 100 ⇒ **100.0** *(100.0)* | 100 → 100 ⇒ **100.0** *(60.0)* | *(6-condition mean above)* | *(4 IK conditions above)* |
| **Claude-Opus-5.5** | `direct_mem` | 15 → 15 ⇒ **15.0** *(43.3)* | 0 → 100 ⇒ **100.0** *(66.7)* | 100 → 40 ⇒ **100.0** *(0.0)* | **50.6 → 71.7 (+21.1)** | 10.5 → 9.3 (**-12%**) |
| **Claude-Opus-5.5** | `cap_mem` | 0 → 15 ⇒ **15.0** *(100.0)* | 0 → 0 ⇒ **100.0** *(66.7)* | 0 → 100 ⇒ **100.0** *(26.7)* | *(above)* | *(above)* |
| **Gemini-4-Hydrogen** | `direct_mem` | 100 → 15 ⇒ **15.0** *(38.3)* | 0 → 100 ⇒ **0.0** *(0.0)* | 0 → 40 ⇒ **80.0** *(73.3)* | **45.0 → 31.7 (-13.3)** | 10.3 → 1.5 (**-85%**) |
| **Gemini-4-Hydrogen** | `cap_mem` | 100 → 100 ⇒ **15.0** *(71.7)* | 100 → 100 ⇒ **0.0** *(33.3)* | 0 → 0 ⇒ **80.0** *(53.3)* | *(above)* | *(above)* |
| **GPT-6-Astra** | `direct_mem` | 15 → 100 ⇒ **15.0** *(38.3)* | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 40 ⇒ **40.0** *(13.3)* | **28.3 → 32.5 (+4.2)** | 10.5 → 1.8 (**-83%**) |
| **GPT-6-Astra** | `cap_mem` | 15 → 0 ⇒ **100.0** *(71.7)* | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 80 ⇒ **40.0** *(46.7)* | *(above)* | *(above)* |
| **Qwen4-Max** | `direct_mem` | 0 → 100 ⇒ **15.0** *(15.0)* | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 0 ⇒ **0.0** *(13.3)* | **6.4 → 21.7 (+15.3)** | 20.5 → 7.3 (**-65%**) |
| **Qwen4-Max** | `cap_mem` | 0 → 0 ⇒ **15.0** *(10.0)* | 0 → 100 ⇒ **100.0** *(0.0)* | 0 → 0 ⇒ **0.0** *(0.0)* | *(above)* | *(above)* |
| **DeepSeek-V4.1-Flash** | `direct_mem` | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 0 ⇒ **0.0** *(0.0)* | **0.0 → 0.0 (+0.0)** | 47.0 → 21.3 (**-55%**) |
| **DeepSeek-V4.1-Flash** | `cap_mem` | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 0 ⇒ **0.0** *(0.0)* | 0 → 0 ⇒ **0.0** *(0.0)* | *(above)* | *(above)* |

**Key Findings:**
- **Capability-dependent generalization:** Strong planners (`GPT-6.3-Astra` reaching **6/6 perfect 100.0** unseen scores, `+23.3`; `Claude-Opus-5.5` `+21.1`, jumping `0.0 → 100.0` on `lab/B1 Direct` and `26.7 → 100.0` on `lab/B1 CaP`) generalize minimal text playbooks reliably across unseen layouts, and `Qwen4-Max` unlocks a `0.0 → 100.0` breakthrough on `click_mouse CaP` in just 4 decisions (`+15.3` overall). Conversely, memorizing brittle coordinates or reflecting on all-failure rollouts can induce negative transfer (`Gemini-4-Hydrogen -13.3`).
- **Universal execution-error reduction:** Even when task score remains `0.0`, **all 6 models** consistently reduce tool/IK execution errors from `Ep 1 → Ep 3 (Unseen)` by **12%–90%** (`DeepSeek -55%`, `Qwen4-Max -65%`, `GPT-6 -83%`, `Hydrogen -85%`, `GPT-6.3 -90%`).

---

## 5. Adaptive Thinking & Dynamic Reasoning Allocation (Q5)

> *Can adaptive thinking improve reasoning efficiency without sacrificing embodied performance?*

<img alt="Q5: Efficiency-performance frontier, five-task reasoning token shift, and adaptive effort allocation across models and tasks" src="assets/figures/q5_adaptive_thinking.png" width="100%" />

**Protocol:** On the 4 models exposing explicit multi-tier reasoning effort controls (`Gemini-4-Carbon`, `Gemini-4-Hydrogen`, `GPT-6.3-Astra`, `GPT-6-Astra`), our single-file training-free controller (`*_adaptive_*.py`) dynamically routes each decision across `low`, `medium`, and `high` reasoning tiers while resetting all internal state at every episode boundary. All 6 adaptive implementations preserve byte-identical environment wrappers, exact base system prompts (with a 4-line routing instruction appended), and a single shared hyperparameter configuration across all three benchmarks (`130` formal adaptive, static-tier, and ablation episodes, `excluded = 0`).

### 5.1 Static Effort Tiers vs. Adaptive Thinking on RoboDojo

| Model | Scope | Fixed Low | Fixed Medium | Fixed High | Adaptive | Token Change vs. High |
|---|---|---:|---:|---:|---:|---:|
| **GPT-6.3-Astra** | Direct + CaP (4 cells) | 90.0 *(643 rea)* | 100.0 *(898 rea)* | 100.0 *(3,751 rea)* | **100.0** *(1,740 rea)* | **-53.6%** |
| **GPT-6-Astra** | Direct + CaP (4 cells) | 33.8 *(6,186 rea)* | 38.8 *(5,245 rea)* | 55.8 *(9,549 rea)* | **91.7** *(9,632 rea)* | +0.9% *(+35.8 score)* |
| **Gemini-4-Hydrogen** | CaP same-bridge (2 cells) | 0.0 *(11.4k rea)* | — | 57.5 *(754.8k rea)* | **100.0** *(70.6k rea)* | **-90.6%** *(+42.5 score)* |
| **Gemini-4-Carbon\*** | Direct + CaP (4 cells) | — | — | 100.0 *(1.48M\* rea)* | **100.0** *(288.3k rea)* | **-80.5%\*** *(-34.6% dec)* |

### 5.2 Five-Task Generalization (`Fixed High → Adaptive`)

| Model | Scope | Score (`High → Adaptive`) | Reasoning Tokens (`High → Adaptive`) | Latency / Decisions Note |
|---|---|---:|---:|---|
| **GPT-6.3-Astra** | All 5 tasks (`30 vs 30`) | 66.0 → **66.7 (+0.7)** | 7,425 → **3,398 (-54.2%)** | Latency **-31.9%** (`845s → 576s`); `-43%` to `-59%` token cuts across every task |
| **GPT-6-Astra** | All 5 tasks (`30 vs 30`) | 28.3 → **44.7 (+16.3)** | 11,208 → **10,028 (-10.5%)** | `-65.7%` tokens on `lab/B1`; overhead rises on DexJoCo where `High` already scores `0/3` |
| **Gemini-4-Carbon\*** | RoboDojo + RoboClock (`6/6`) | 100.0 → **100.0 (6/6)** | 1.31M\* → **254.4k (-80.6%\*)** | Decisions **-32.3%** (`26.1 → 17.7`); median single-pass `low` (`19.4s`) is **23.0×** faster than `high` (`446.7s`) |
| **Gemini-4-Carbon\*** | All 5 tasks (`9` cells, `n=1`) | 81.5 → 66.7 | 1.29M\* → **442.1k (-65.7%\*)** | Automatically scales `High` tier share to `75%` on `bimanual_photograph` |

*\*Note: `Gemini-4-Carbon`'s direct-API fixed-high baseline did not report `reasoning_tokens`; its fixed-high token reference is estimated from its empirically measured single-pass high-tier median (`50,162` reasoning tokens/decision across `44` turns) multiplied by verified baseline decision counts. All adaptive token counts and per-tier latencies are directly measured from `trajectory.jsonl`.*

**Key Findings:**
- **Pareto improvement over static tiers:** Fixed `low` effort collapses performance (`GPT-6.3` drops to `90.0`, `GPT-6` to `33.8`, `Hydrogen` to `0.0`), while fixed `high` wastes substantial reasoning budget on routine steps. Adaptive thinking matches or exceeds fixed `high` while slashing reasoning tokens by **54%–91%** on solvable RoboDojo tasks.
- **Cross-benchmark generalization & capability boundary:** Across all 5 tasks (`30 vs 30`), `GPT-6.3-Astra` cuts reasoning tokens by **43%–59%** on every task (`-54.2%` overall, `-31.9%` latency) while improving score (`66.0 → 66.7`), and `GPT-6-Astra` gains `+16.3` points overall (`-10.5%` tokens) while revealing an honest boundary condition when tasks lie beyond the model's fixed-high ceiling (`click_mouse` and `bimanual_photograph`).
- **Task-adaptive effort scaling without per-task tuning:** Averaged across `Gemini-4-Carbon`, `GPT-6.3-Astra`, and `GPT-6-Astra`, the controller automatically raises `high`-tier share monotonically with task complexity from **33%** (`stack_blocks_by_language`) and **37%** (`stack_bowls`) to **46%** (`lab/B1`), **56%** (`click_mouse`), and **66%** (`bimanual_photograph`).

---

## 6. Additional Environment Validations

- **RoboTwin 2.0 (`cleanrua/experimental/`):** Validated end-to-end on SAPIEN + cuRobo with both model-only planners (`14/14` completed development episodes reaching native success) and the local `robotwin_policy.py` Unix-socket Pi0.5 worker (`8/8` `Delegate`/`Monitor` episodes reaching native success within `~10.7 GiB` combined VRAM).
- **RoboClock Measured-Latency Accounting:** Verified on Isaac Sim 5.1 (`lab/B1`) with both `--inference-latency zero` and `--inference-latency measured` block-and-replay deadline accounting (`LTSR` vs zero-latency `TSR`).
- **Franka Real-World Workstation (`cleanrua/direct_franka.py`):** Verified on physical Franka hardware (`Stack the red cube on the blue cube` driven by Qwen4-Max) with pre-motion workspace bounding-box enforcement, per-step displacement splitting, and hardware fault interlocks.
