"""Prepare, run locally, and audit a fixed paired text-memory ablation.

This is experiment bookkeeping, not an agent: it never selects actions or supplies model replies.
Each episode must have a newly created, history-free conversation driving its session bridge.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess

TASKS = ('general_pickup', 'stack_bowls', 'stack_blocks')
SOURCES = ('cleanrua/experimental/direct_memory_robodojo.py', 'cleanrua/robodojo_task_requirements.json',
           'cleanrua_utils/robodojo_env.py', 'scripts/memory/session_bridge.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def schedule(tasks=TASKS, layouts=range(4), seed=20261201):
    """Randomize pair order and balance which condition runs first within each task."""
    rng = random.Random(seed)
    pairs = []
    for task in tasks:
        ids = list(layouts)
        first = ['memory' if i % 2 else 'empty' for i in range(len(ids))]
        rng.shuffle(first)
        pairs.extend((task, index, condition) for index, condition in zip(ids, first))
    rng.shuffle(pairs)
    jobs = []
    for task, index, first in pairs:
        for condition in (first, 'memory' if first == 'empty' else 'empty'):
            jobs.append({'id': f'e{len(jobs) + 1:03}', 'task': task, 'layout_index': index,
                         'condition': condition, 'pair': f'{task}:{index}'})
    return jobs


def prepare(root, repo, native, memories):
    root.mkdir(parents=True, exist_ok=False)
    source = root / 'code'
    for name in SOURCES:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
    layouts = native / 'Assets/Eval_Layout/RoboDojo/arx_x5'
    memory_hashes, train_hashes, layout_hashes = {}, {}, {}
    for task in TASKS:
        target = root / 'frozen' / f'{task}.md'
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(memories / task / f'{task}.md', target)
        if not 0 < len(target.read_text()) <= 3000:
            raise ValueError(f'Expected nonempty bounded memory: {task}')
        memory_hashes[task] = digest(target)
        train = layouts / '0' / f'{task}_0.json'
        train_hashes[task] = digest(train)
        for index in range(4):
            target = root / 'layouts' / f'{task}_{index}.json'
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(layouts / '1' / target.name, target)
            # Check canonical JSON too; whitespace-only differences are not unseen layouts.
            if json.loads(target.read_text()) == json.loads(train.read_text()):
                raise ValueError(f'Test layout duplicates training: {target}')
            layout_hashes[f'{task}:{index}'] = digest(target)
    manifest = {
        'jobs': schedule(), 'sources': {name: digest(source / name) for name in SOURCES},
        'native_root': str(native),
        'native_commit': subprocess.check_output(['git', '-C', str(native), 'rev-parse', 'HEAD'], text=True).strip(),
        'memory_sources': str(memories), 'memory_hashes': memory_hashes,
        'training_layouts': 'collection 0, index 0; earlier two learning episodes per task',
        'training_layout_hashes': train_hashes, 'evaluation_collection': 1, 'layout_hashes': layout_hashes,
        'max_decisions': 200, 'episode_timeout': 3600, 'learn': False,
        'primary': 'paired native success difference (memory minus empty); exact two-sided McNemar',
        'secondary': 'native score, errors, decisions, steps; steps are not a benefit if caused by incomplete return',
        'interpretation': 'Effect of these frozen texts in fresh session contexts; not a full training-method estimate',
        'planned_episodes': 24, 'external_model_api_calls': 0, 'token_usage_available': False,
    }
    write_json(root / 'manifest.json', manifest)
    (root / 'manifest.sha256').write_text(digest(root / 'manifest.json') + '\n')
    return manifest


def verify(root):
    if digest(root / 'manifest.json') != (root / 'manifest.sha256').read_text().strip():
        raise ValueError('Manifest changed after registration')
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['sources'].items():
        if digest(root / 'code' / name) != expected:
            raise ValueError(f'Source changed: {name}')
    for task, expected in manifest['memory_hashes'].items():
        if digest(root / 'frozen' / f'{task}.md') != expected:
            raise ValueError(f'Frozen memory changed: {task}')
    for pair, expected in manifest['layout_hashes'].items():
        task, index = pair.split(':')
        if digest(root / 'layouts' / f'{task}_{index}.json') != expected:
            raise ValueError(f'Layout changed: {pair}')
    return manifest


def launch(root, job_id, python):
    manifest = verify(root)
    job = next(job for job in manifest['jobs'] if job['id'] == job_id)
    native = manifest['native_root']
    if subprocess.check_output(['git', '-C', native, 'rev-parse', 'HEAD'], text=True).strip() != manifest['native_commit']:
        raise ValueError('Native checkout changed')
    for prior in manifest['jobs']:
        if prior['id'] == job_id:
            break
        if not list((root / 'episodes' / prior['id'] / 'runs').glob('*/result.json')):
            raise ValueError(f'Previous scheduled episode is incomplete: {prior["id"]}')
    for record in (root / 'episodes').glob('*/launch.json'):
        pid = json.loads(record.read_text())['pid']
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        raise ValueError(f'An earlier local process still exists: {pid}')
    folder = root / 'episodes' / job_id
    folder.mkdir(parents=True, exist_ok=False)
    memory = folder / 'memory'
    memory.mkdir()
    text = (root / 'frozen' / f'{job["task"]}.md').read_bytes() if job['condition'] == 'memory' else b''
    (memory / f'{job["task"]}.md').write_bytes(text)
    argv = [str(python), '-u', '-m', 'scripts.memory.session_bridge', '--directory', str(folder / 'bridge'),
            '--module', 'cleanrua.experimental.direct_memory_robodojo', '--', '--native-root', native,
            '--task', job['task'], '--layout', str(root / 'layouts' / f'{job["task"]}_{job["layout_index"]}.json'),
            '--memory-dir', str(memory), '--no-learn', '--max-decisions', str(manifest['max_decisions']),
            '--episode-timeout', str(manifest['episode_timeout']), '--no-capture-video', '--output-dir', str(folder / 'runs')]
    with (folder / 'simulator.log').open('w') as log:
        process = subprocess.Popen(argv, cwd=root / 'code', stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'OMNI_KIT_ACCEPT_EULA': 'YES'},
                                   start_new_session=True)
    write_json(folder / 'launch.json', {'pid': process.pid, 'argv': argv})
    return {'job': job_id, 'pid': process.pid, 'mailbox': str(folder / 'bridge')}


def paired_statistics(rows):
    pairs = {}
    for row in rows:
        cells = pairs.setdefault(row['pair'], {})
        if row['condition'] in cells:
            raise ValueError('Duplicate condition in a pair')
        cells[row['condition']] = row
    complete = [cells for cells in pairs.values() if set(cells) == {'memory', 'empty'}]
    wins = sum(c['memory']['success'] and not c['empty']['success'] for c in complete)
    losses = sum(c['empty']['success'] and not c['memory']['success'] for c in complete)
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2 ** discordant)
    return {'complete_pairs': len(complete), 'memory_only_success': wins, 'empty_only_success': losses,
            'success_difference': (wins - losses) / len(complete) if complete else None,
            'exact_mcnemar_two_sided_p': p if complete else None}


def summarize(root):
    manifest = verify(root)
    rows, missing, actors = [], [], set()
    for job in manifest['jobs']:
        folder = root / 'episodes' / job['id']
        paths = list((folder / 'runs').glob('*/result.json'))
        if not paths:
            missing.append(job['id'])
            continue
        if len(paths) != 1:
            raise ValueError(f'Multiple attempts, audit required: {job["id"]}')
        actor = json.loads((folder / 'actor.json').read_text())
        if actor['fork_turns'] != 'none' or actor['id'] in actors:
            raise ValueError('Each episode requires a new context with no inherited turns')
        actors.add(actor['id'])
        path, result = paths[0], json.loads(paths[0].read_text())
        expected = (root / 'frozen' / f'{job["task"]}.md').read_bytes() if job['condition'] == 'memory' else b''
        for memory in (path.with_name('playbook_before.md'), path.with_name('playbook_after.md'),
                       folder / 'memory' / f'{job["task"]}.md'):
            if memory.read_bytes() != expected:
                raise ValueError(f'Memory mismatch: {memory}')
        requests = [json.loads(p.read_text()) for p in sorted((folder / 'bridge').glob('*/request.json'))]
        if not requests or any('tools' not in request for request in requests) or result.get('reflection_requests', 0):
            raise ValueError('Evaluation must not reflect')
        task_prompt = requests[0]['messages'][1]['content']
        if (expected and expected.decode() not in task_prompt) or (not expected and 'Lessons from earlier episodes' in task_prompt):
            raise ValueError('Incorrect memory injection')
        rows.append({**job, **{key: result[key] for key in ('success', 'score', 'stop_reason', 'decisions',
                                                         'native_steps', 'tool_errors')},
                     'result': str(path.relative_to(root))})
    # Do not perform repeated significance testing on a partially observed schedule.
    return {'complete': not missing, 'missing': missing, 'episodes': rows,
            'statistics': paired_statistics(rows) if not missing else None,
            'audit': 'sources, layout files, memory injection, no reflection, unique actor contexts verified for completed rows'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'launch', 'summary'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--native', type=Path, default=Path('/home/ymq/code/RoboDojo'))
    parser.add_argument('--memories', type=Path)
    parser.add_argument('--python', type=Path, default=Path('/home/ymq/miniconda3/envs/RoboDojo/bin/python'))
    parser.add_argument('--job')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == 'prepare':
        if args.memories is None:
            parser.error('--memories is required for prepare')
        value = prepare(root, args.repo.resolve(), args.native.resolve(), args.memories.resolve())
    elif args.command == 'launch':
        value = launch(root, args.job, args.python.resolve())
    else:
        value = summarize(root)
        write_json(root / 'summary.json', value)
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
