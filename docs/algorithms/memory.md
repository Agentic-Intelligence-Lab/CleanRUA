# Short text memory

`cleanrua/memory.py` shows the prototype: load one task's text, run an agent, and rewrite that text once after a
learning episode. `direct_memory_robodojo.py` and `delegate_memory_dexjoco.py` are complete single-file agents.
The reflection keeps observed success criteria, failures and evidence counts; it avoids coordinates and fixed
command sequences. There is no retrieval, planner, skill library or separate critic.

Use `--memory-dir DIR --learn` to update `<task>.md`; use `--memory-dir DIR --no-learn` to read without updating.
`--playbook-chars` bounds the text (default 3000). Empty, non-text or failed reflections preserve the previous memory.
Each run saves `playbook_before.md`, `playbook_after.md`, the trajectory and the official result. Use one learning
process per memory directory. Memory is a hypothesis; the current observation takes precedence.
During frozen evaluation the length limit applies only to the text read into the agent; it does not truncate the
stored file. In learning mode the next reflection replaces the stored text, using the previous memory as input.

For held-out evaluation on DexJoCo, use the existing benchmark `--memory DIR --learn` / `--memory DIR` workflow;
it checks seed separation and freezes a hashed copy. RoboDojo's Gym reset supports only seed 0, but `--layout`
can load a different saved native layout. Distinguish the reset seed from the layout collection and index;
hold out layout files, record their hashes, and pair memory and empty-memory runs on identical files.
Repeating the default layout only checks the memory loop; it does not establish generalization.
The [paired ablation protocol](../experiments/memory_ablation.md) describes a fixed comparison using fresh
conversation contexts, frozen task text, and identical held-out layouts for memory and empty-memory runs.
In the [completed local comparison](../experiments/memory_ablation_results.md), frozen memory succeeded
in 8/12 episodes versus 12/12 with empty memory. The memory loop works, but this experiment does not support
an independent performance benefit; the report records the protocol deviation and limits of the comparison.
The [single-task learning study](../experiments/memory_stack_blocks.md) increased training to 12 episodes
from empty memory on `stack_blocks`. Its [completed results](../experiments/memory_stack_blocks_results.md)
show 11/12 training successes and 6/6 frozen-memory versus 5/6 empty-memory successes on new layouts.
That one paired success difference and the mixed costs do not establish a stable memory benefit.

## Current-conversation bridge

On the local machine, from the repository root (adjust the native checkout path if needed):

```sh
CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES python -m scripts.memory.session_bridge \
  --directory runs/memory_bridge/learn --module cleanrua.experimental.direct_memory_robodojo -- \
  --native-root /home/ymq/code/RoboDojo --task stack_blocks --memory-dir runs/task_memory \
  --learn --no-capture-video --output-dir runs/memory_train
```

No model key is needed. The transport writes each real model request to `001/request.json`, `002/request.json`,
etc., with embedded images decoded alongside it. The current conversation reads the request and images and
atomically writes `reply.json` in that numbered folder:

```json
{"name":"hold","arguments":{"steps":1}}
```

After a learning episode the request has no `tools`: it contains the official result and asks for reflection.
Respond with `{"content":"- A short evidence-backed lesson."}`. The agent itself then writes the memory.
For a frozen run, copy the learned memory directory, pass `--no-learn`, and choose a new bridge directory.
The bridge refuses an existing mailbox to prevent replaying stale replies.

This launches the complete agent entry point; the bridge replaces only HTTP transport. It supplies no actions,
perception, reflection or retry policy. The conversation supplies both action decisions and reflection. No
network model request is made. Delegate still needs its Pi0.5 action-model service, so the entirely service-free
smoke test uses Direct. The conversation retains its own context between runs: this is a functional check,
not a controlled memory-effect experiment.

`session.json` marks token usage unavailable. Agent token counters are placeholders because this interface does
not report session tokens; do not interpret them as zero inference cost or use them in cost comparisons.
