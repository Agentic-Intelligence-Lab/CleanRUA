"""Bookkeeping for one task's sequential learning and frozen paired evaluation.

No policy or robot actions live here. Each episode needs a fresh conversation driving the bridge.
"""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

from scripts.memory.paired_experiment import SOURCES, digest, paired_statistics, schedule, write_json

TASK = 'stack_blocks'


def jobs(seed=20261202):
    rng = random.Random(seed)
    training = []
    for cycle in range(2):
        indices = list(range(1, 7))
        rng.shuffle(indices)
        for index in indices:
            training.append(dict(id=f't{len(training)+1:03}', task=TASK, phase='train',
                                 collection=0, layout_index=index, cycle=cycle+1, condition='learn'))
    evaluation = [{**job, 'phase': 'eval', 'collection': 2}
                  for job in schedule(tasks=(TASK,), layouts=range(6), seed=seed)]
    return training + evaluation


def native_state(native):
    return {key: subprocess.check_output(['git', '-C', str(native), *args], text=True)
            for key, args in [('commit', ['rev-parse', 'HEAD']), ('status', ['status', '--porcelain']),
                              ('submodules', ['submodule', 'status'])]}


def prepare(root, repo, native):
    planned = jobs()
    layouts = native / 'Assets/Eval_Layout/RoboDojo/arx_x5'
    originals = {f'{j["collection"]}/{TASK}_{j["layout_index"]}.json':
                 layouts / str(j['collection']) / f'{TASK}_{j["layout_index"]}.json' for j in planned}
    canonical = [json.dumps(json.loads(p.read_text()), sort_keys=True) for p in originals.values()]
    if len(set(canonical)) != len(originals):
        raise ValueError('Training and evaluation layouts must all be distinct')
    # The previous study's held-out layouts are development evidence now, not fresh tests.
    old = [layouts / '1' / f'{TASK}_{i}.json' for i in range(4)] + [layouts / '0' / f'{TASK}_0.json']
    if set(canonical) & {json.dumps(json.loads(p.read_text()), sort_keys=True) for p in old}:
        raise ValueError('Selected layout duplicates an earlier study layout')
    root.mkdir(parents=True, exist_ok=False)
    for name in SOURCES:
        target = root / 'code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / name, target)
    for name, source in originals.items():
        target = root / 'layouts' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    manifest = dict(task=TASK, jobs=planned, sources={n: digest(root/'code'/n) for n in SOURCES},
                    layouts={n: digest(root/'layouts'/n) for n in originals},
                    native_root=str(native), native_state=native_state(native),
                    max_decisions=200, episode_timeout=3600, initial_memory='',
                    training='12 episodes: collection 0 indices 1-6, two randomized passes',
                    evaluation='12 episodes: collection 2 indices 0-5, paired frozen vs empty',
                    selection='Use final t012 memory, never select a checkpoint by evaluation results',
                    purpose='Single-task development and learning curve; one training chain, not replicated training',
                    contexts='fresh fork_turns=none per episode; instruction-only filesystem isolation',
                    tokens_available=False)
    write_json(root/'manifest.json', manifest)
    (root/'manifest.sha256').write_text(digest(root/'manifest.json')+'\n')
    return manifest


def verify(root):
    if digest(root/'manifest.json') != (root/'manifest.sha256').read_text().strip():
        raise ValueError('Manifest changed')
    manifest = json.loads((root/'manifest.json').read_text())
    for prefix, key in [('code', 'sources'), ('layouts', 'layouts')]:
        for name, expected in manifest[key].items():
            if digest(root/prefix/name) != expected:
                raise ValueError(f'Changed {prefix}: {name}')
    return manifest


def result_path(root, job):
    paths = list((root/'episodes'/job['id']/'runs').glob('*/result.json'))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one result for {job["id"]}: {len(paths)}')
    return paths[0]


def memory_input(root, manifest, job):
    training = [j for j in manifest['jobs'] if j['phase'] == 'train']
    if job['phase'] == 'train':
        i = training.index(job)
        return result_path(root, training[i-1]).with_name('playbook_after.md').read_bytes() if i else b''
    if job['condition'] == 'empty':
        return b''
    return result_path(root, training[-1]).with_name('playbook_after.md').read_bytes()


def audit_episode(root, manifest, job):
    folder = root/'episodes'/job['id']
    path = result_path(root, job)
    result = json.loads(path.read_text())
    actor = json.loads((folder/'actor.json').read_text())
    if actor['fork_turns'] != 'none':
        raise ValueError('Fresh episode context required')
    expected = memory_input(root, manifest, job)
    before = path.with_name('playbook_before.md').read_bytes()
    after = path.with_name('playbook_after.md').read_bytes()
    requests = [json.loads(p.read_text()) for p in sorted((folder/'bridge').glob('*/request.json'))]
    reflections = sum('tools' not in req for req in requests)
    if before != expected or (folder/'memory'/f'{TASK}.md').read_bytes() != after:
        raise ValueError('Broken memory chain or snapshot')
    if len(after.decode()) > 3000:
        raise ValueError('Memory exceeds bound')
    prompt = requests[0]['messages'][1]['content']
    suffix = '\nLessons from earlier episodes (use only when consistent with current observations):\n'
    if (before and not prompt.endswith(suffix+before.decode())) or (not before and suffix in prompt):
        raise ValueError('Wrong memory injection')
    if job['phase'] == 'eval' and (after != before or reflections):
        raise ValueError('Evaluation changed memory or reflected')
    events = [json.loads(line) for line in path.with_name('trajectory.jsonl').read_text().splitlines()]
    if sum(e['feedback']['steps'] for e in events if e['event']=='step') != result['native_steps']:
        raise ValueError('Native step count mismatch')
    evidence = [path, path.with_name('trajectory.jsonl'), path.with_name('playbook_before.md'),
                path.with_name('playbook_after.md')]
    hashes = {str(p.relative_to(folder)): digest(p) for p in evidence}
    receipt = folder/'receipt.json'
    if receipt.exists() and json.loads(receipt.read_text()) != hashes:
        raise ValueError('Completed episode evidence changed')
    write_json(receipt, hashes)
    return {**job, 'actor':actor['id'], **{k:result.get(k) for k in
            ['success','score','decisions','native_steps','stop_reason','tool_errors','reflection_error']},
            'reflections':reflections, 'memory_chars_before':len(before.decode()),
            'memory_chars_after':len(after.decode()), 'result':str(path.relative_to(root))}


def summary(root):
    manifest = verify(root)
    rows, missing = [], []
    for job in manifest['jobs']:
        if list((root/'episodes'/job['id']/'runs').glob('*/result.json')):
            rows.append(audit_episode(root, manifest, job))
        else:
            missing.append(job['id'])
    if len({r['actor'] for r in rows}) != len(rows):
        raise ValueError('Reused actor context')
    value = dict(complete=not missing, missing=missing, episodes=rows,
                 statistics=paired_statistics([r for r in rows if r['phase']=='eval']) if not missing else None)
    write_json(root/'summary.json', value)
    return value


def launch(root, job_id, python):
    manifest = verify(root)
    if native_state(manifest['native_root']) != manifest['native_state']:
        raise ValueError('Native checkout changed')
    job = next(j for j in manifest['jobs'] if j['id']==job_id)
    for prior in manifest['jobs']:
        if prior == job:
            break
        audit_episode(root, manifest, prior)
    for record in (root/'episodes').glob('*/launch.json'):
        try:
            os.kill(json.loads(record.read_text())['pid'], 0)
        except ProcessLookupError:
            continue
        raise ValueError(f'An episode process still exists: {record}')
    folder = root/'episodes'/job_id
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'memory').mkdir()
    (folder/'memory'/f'{TASK}.md').write_bytes(memory_input(root, manifest, job))
    argv = [str(python), '-u', '-m', 'scripts.memory.session_bridge', '--directory', str(folder/'bridge'),
            '--module', 'cleanrua.experimental.direct_memory_robodojo', '--', '--native-root', manifest['native_root'],
            '--task', TASK, '--layout', str(root/'layouts'/str(job['collection'])/f'{TASK}_{job["layout_index"]}.json'),
            '--memory-dir', str(folder/'memory'), '--learn' if job['phase']=='train' else '--no-learn',
            '--max-decisions', str(manifest['max_decisions']), '--episode-timeout', str(manifest['episode_timeout']),
            '--no-capture-video', '--output-dir', str(folder/'runs')]
    with (folder/'simulator.log').open('w') as log:
        process = subprocess.Popen(argv, cwd=root/'code', stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','OMNI_KIT_ACCEPT_EULA':'YES'},
                                   start_new_session=True)
    write_json(folder/'launch.json', dict(pid=process.pid, argv=argv))
    return dict(job=job_id, pid=process.pid, mailbox=str(folder/'bridge'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','launch','summary'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--native', type=Path, default=Path('/home/ymq/code/RoboDojo'))
    parser.add_argument('--python', type=Path, default=Path('/home/ymq/miniconda3/envs/RoboDojo/bin/python'))
    parser.add_argument('--job')
    args = parser.parse_args()
    root = args.root.resolve()
    value = prepare(root,args.repo.resolve(),args.native.resolve()) if args.command=='prepare' else (
        launch(root,args.job,args.python.resolve()) if args.command=='launch' else summary(root))
    print(json.dumps(value,indent=2))


if __name__ == '__main__':
    main()
