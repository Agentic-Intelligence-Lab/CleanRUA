# Short text memory

`cleanrua/memory.py` shows the prototype: load one task's text, run an agent, and rewrite that text once after a
learning episode. `direct_memory_robodojo.py` and `delegate_memory_dexjoco.py` are complete single-file agents.
The reflection keeps observed success criteria, failures and evidence counts; it avoids coordinates and fixed
command sequences. There is no retrieval, planner, skill library or separate critic.

Use `--memory-dir DIR --learn` to update `<task>.md`; use `--memory-dir DIR --no-learn` to read without updating.
`--playbook-chars` bounds the text (default 3000). Empty or failed reflections preserve the previous memory.
Each run saves `playbook_before.md`, `playbook_after.md`, the trajectory and the official result. Use one learning
process per memory directory. Memory is a hypothesis; the current observation takes precedence.

For held-out evaluation on DexJoCo, use the existing benchmark `--memory DIR --learn` / `--memory DIR` workflow;
it checks seed separation and freezes a hashed copy. RoboDojo only supports seed 0: repeated episodes there can
check that the memory loop works, but cannot establish generalization to unseen scenes.

## Current-conversation bridge

On the GPU server, from the repository root:

```sh
CUDA_VISIBLE_DEVICES=6 OMNI_KIT_ACCEPT_EULA=YES python -m scripts.memory.session_bridge \
  --directory runs/memory_bridge/learn --module cleanrua.experimental.direct_memory_robodojo -- \
  --native-root /export/code/RoboDojo --task stack_blocks --memory-dir runs/task_memory \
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
