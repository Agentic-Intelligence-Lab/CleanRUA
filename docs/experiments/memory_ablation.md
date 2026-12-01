# Testing the independent effect of text memory

The existing bridge runs establish that memory can be updated and read across processes. They do not isolate
its benefit: a single conversation retained earlier experience even when the disk memory was empty.

The [completed 24-episode results](memory_ablation_results.md) and
[machine-readable evidence summary](memory_ablation_2026-12-01.json) are available. Frozen memory succeeded
in 8/12 episodes versus 12/12 with empty memory. One observation-order deviation is retained and flagged;
the report includes a sensitivity analysis and does not claim a fully protocol-compliant confirmation.

RAX separates exploration from evaluation, freezes the learned workspace, and uses unseen layouts and a fresh
agent copy for each agent-in-the-loop evaluation. Its learned workspace contains more than short text memory,
so its result is not an ablation of this prototype. We adopt the evaluation separation, not its skill library
or code compilation architecture. See [RAX, Appendix 10.2–10.3](https://arxiv.org/html/2610.22496v1#S10.SS2).

## Fixed comparison

`scripts/memory/paired_experiment.py` prepares 24 episodes: three tasks (`general_pickup`, `stack_bowls`,
`stack_blocks`), four saved native layouts per task, and two conditions per layout. Both conditions run the
same complete Direct Memory entry point with `--no-learn`; one reads the previously learned task text and the
other reads an empty file. There is no prompt, controller, observation, or budget change between conditions.

The frozen texts come from the preceding two learning episodes per task on collection 0, layout 0. Evaluation
uses collection 1, layouts 0–3. Preparation copies the layouts and refuses a canonical JSON duplicate of the
training layout. This is a small fixed test set, not an estimate over all RoboDojo tasks or all training runs.

Pair order is randomized with a recorded seed; within each task, memory runs first for two layouts and empty
memory first for two. Each episode requires a new conversation with no inherited turns, using only its own
bridge requests and images. The coordinator must not provide action advice, previous outcomes, or training
trajectories. Shared filesystem access is not an OS sandbox: this isolation also depends on the evaluator
following its access instructions, and that limitation must be reported.

All simulation runs locally, one process at a time. No external model API is used. The episode budget is 200
decisions and 3600 seconds, with native step limits. Agent and native versions, frozen texts, layout files,
and launch arguments are recorded. Text updates and evaluation reflections are forbidden. Do not retry a
failed task, change the selected layouts, or revise memory after inspecting evaluation results.

## Outcomes and interpretation

The primary endpoint is paired native success (memory minus empty), with an exact two-sided McNemar test.
All scheduled episodes must be accounted for before the script reports the test; incomplete schedules remain
incomplete. Report paired wins, losses, ties, raw outcomes, and effect size, including negative results.
This small sample can detect only large effects. A nonsignificant result is not evidence of equivalence.

Secondary outcomes are native score, tool errors, decisions, and native steps. Compare costs jointly with
success; a fast failure or early native termination is not an efficiency gain. For tasks requiring arm return,
report terminal position and orientation residuals separately. The agent now saves terminal images even
without reflection. Actual conversation tokens and model-only latency remain unavailable.

Errors, timeouts, and early exits are reported, not silently dropped. An infrastructure interruption without
a result must be documented; it cannot be replaced by a successful retry without changing the study status.
An invalid or incomplete run leaves the experiment inconclusive. Any subsequent memory revision and new
evaluation set form a separate experiment, not a continuation chosen to obtain a favorable p-value.

The estimate concerns these particular frozen texts under this evaluation protocol. It does not estimate the
expected benefit of learning memory from scratch: that would also require independent training replications.
Because memory adds prompt content and tokens, this two-condition experiment cannot distinguish learned
content from every possible generic reminder. A later preregistered generic-text control can test that.

## Commands

```sh
python -m scripts.memory.paired_experiment prepare \
  --root runs/memory_ablation/2026-12-01 \
  --memories runs/memory_multitask/2026-12-01/local_code/runs/memory
python -m scripts.memory.paired_experiment launch \
  --root runs/memory_ablation/2026-12-01 --job e001
python -m scripts.memory.paired_experiment summary \
  --root runs/memory_ablation/2026-12-01
```

Before evaluation, explicitly authorize the creation of independent evaluator agents if the current session
requires that authorization. Record each evaluator's unique ID and `fork_turns: "none"` in its episode's
`actor.json`. The script launches only the simulator and bridge; it never chooses or replays robot actions.
The primary coordinator remains outside the episode's action decisions.
