# Focused memory learning on stack blocks

The [completed results](memory_stack_blocks_results.md) account for all 24 episodes: 11/12 training successes,
then 6/6 frozen-memory successes versus 5/6 with empty memory on new layouts. This is one discordant pair;
costs and return-pose diagnostics do not support a claim of uniform improvement. See the report and
[audited evidence](memory_stack_blocks_2026-12-02.json) for the full comparison.

The previous three-task comparison used only two learning episodes per task. Its frozen text did not improve
success. This development round concentrates on `stack_blocks` and gives one memory chain more experience
before testing it. The task exercises grasping, placement, stack stability, failure recovery and completion
judgment; it was also the weakest memory result in the previous comparison.

The planned schedule is 12 learning episodes followed by 12 frozen evaluation episodes. Training starts from
empty memory and visits collection 0 layouts 1–6 twice, with a recorded randomized order in each pass. Each
episode receives exactly the previous learning episode's memory and rewrites it once after observing the
native outcome. Both successes and failures remain in the record. The second pass revisits training layouts;
its results describe learning and familiarity, not unseen-layout generalization.

After all 12 learning episodes, the final text is frozen. Evaluation pairs that text with empty memory on
collection 2 layouts 0–5. No intermediate checkpoint is selected using evaluation performance. All selected
layouts are canonically distinct from each other and from the previous study's training/test layouts.
The fixed evaluation set has six pairs and remains a small development check, not a definitive statistical
test of the learning method. Report every outcome and the paired success difference; calculate the exact
two-sided McNemar test only after the full schedule is complete.

The learning curve records native success, score, decisions, native steps, tool errors, false completion and
memory changes for each episode and each six-episode pass. Completing the schedule does not itself mean the
task is reliably solved. Inspect failures and return-pose residuals separately from native success, and do not
claim cheaper execution from early failed exits. There is only one training chain, so its result does not
estimate variability across independent learning runs.

Every episode uses a fresh conversation with no inherited turns. Only that episode's bridge requests, images
and feedback may inform actions; during learning, the real post-episode reflection request supplies the old
memory, trajectory, final images and native verdict. Images must be viewed before a separate reply-writing
tool call. Filesystem isolation is instruction-based. Full within-episode conversation history and unknown
token usage remain limitations of this bridge experiment.

All simulation is local, one process at a time, with no external model API. The original short-text memory,
robot tools and controller are unchanged. `scripts/memory/task_learning.py` only prepares frozen code/layout
copies, hands memory between episodes, launches the program and audits records. It supplies no robot actions,
task recipes, skills or recovery policy. Native budget is 550 steps, with 200 decisions and a 3600-second
episode limit. There are no replacement attempts or changes to the frozen experiment after viewing results.

The run is stored at `runs/memory_stack_blocks/2026-12-02/`; the directory date labels an overnight study,
which started on 2026-12-01 UTC. Its manifest contains the exact schedule and hashes. Each episode retains
its input/output memory, bridge observations/replies, trajectory, terminal images, native result and actor
identity. Completed result/trajectory/memory snapshots receive hash receipts before the next launch.

```sh
python -m scripts.memory.task_learning prepare --root runs/memory_stack_blocks/2026-12-02
python -m scripts.memory.task_learning launch --root runs/memory_stack_blocks/2026-12-02 --job t001
python -m scripts.memory.task_learning summary --root runs/memory_stack_blocks/2026-12-02
```

Preparation refuses an existing directory; launch refuses missing preceding results, altered evidence and
an existing simulator process. A new independent bridge actor must be supplied for each launch. Raw run
artifacts remain local under the Git-ignored `runs/` directory.
