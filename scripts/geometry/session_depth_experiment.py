"""Prepare and run one frozen depth-ablation episode through a request-isolated session mailbox.

No model client or actor launcher lives here. Each request needs a new non-inheriting actor, explicitly
authorized by the user. Receipts are audited separately; the bridge flag does not create isolation.
prepare freezes 4 tasks x 2 paradigms x 3 observations x 5 layouts; run executes only the selected job.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

SOURCES = ('cleanrua/experimental/direct_depth_robodojo.py', 'cleanrua/experimental/cap_depth_robodojo.py',
           'cleanrua_utils/__init__.py', 'cleanrua_utils/robodojo_env.py',
           'cleanrua_utils/robodojo_task_requirements.json', 'scripts/memory/session_bridge.py',
           'scripts/geometry/session_depth_experiment.py')
CONDITIONS = ('rgb', 'depth_image', 'depth_image_points')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, native_root, planner):
    root.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[2]
    sources, layouts = {}, {}
    for name in SOURCES:
        target = root / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project / name, target)
        sources[name] = digest(target)
    tasks = ('stack_blocks', 'stack_bowls', 'insert_tubes', 'fill_egg_holder')
    jobs = []
    blocks = list(itertools.product(tasks, ('direct', 'cap'), range(20, 25)))
    random.Random(42).shuffle(blocks)
    for task, family, layout_id in blocks:
        name = f'{task}_{layout_id}.json'
        target = root / 'layouts' / name
        target.parent.mkdir(exist_ok=True)
        if name not in layouts:
            shutil.copyfile(native_root / 'Assets/Eval_Layout/RoboDojo/arx_x5/0' / name, target)
            layouts[name] = digest(target)
        offset = (layout_id + (family == 'cap')) % len(CONDITIONS)
        for condition in CONDITIONS[offset:] + CONDITIONS[:offset]:
            jobs.append({'id': f'e{len(jobs) + 1:03d}', 'task': task, 'family': family,
                         'condition': condition, 'layout': name, 'pair': f'{task}:{family}:{layout_id}'})
    plan = {'kind': 'isolated-session-depth-ablation', 'http_model_equivalent': False,
            'actor_required': 'fresh non-inheriting context for EACH HTTP request, including retries',
            'actor_access': 'only request.json and its images; no other files, shell computation or prior turns',
            'isolation_limit': 'filesystem access is instruction-restricted, not sandbox-enforced',
            'model_parameters_enforced': False, 'usage_available': False,
            'native_root': str(native_root.resolve()), 'source_hashes': sources, 'layout_hashes': layouts,
            'motion_planner': planner, 'control_cap': 20, 'history_size': 4, 'max_decisions': 200,
            'episode_timeout': 14400, 'requested_max_output_tokens': 1024,
            'native_commit': subprocess.check_output(['git', '-C', str(native_root), 'rev-parse', 'HEAD'], text=True).strip(),
            'native_dirty': bool(subprocess.check_output(['git', '-C', str(native_root), 'status', '--porcelain'], text=True)),
            'jobs': jobs}
    (root / 'plan.json').write_text(json.dumps(plan, indent=2))
    (root / 'plan.sha256').write_text(digest(root / 'plan.json'))
    print(json.dumps({'root': str(root), 'jobs': len(jobs), 'status': 'prepared, not executed'}))


def verify(root):
    if digest(root / 'plan.json') != (root / 'plan.sha256').read_text():
        raise ValueError('Plan changed after freezing')
    plan = json.loads((root / 'plan.json').read_text())
    for section, hashes in (('source', plan['source_hashes']), ('layouts', plan['layout_hashes'])):
        for name, expected in hashes.items():
            if digest(root / section / name) != expected:
                raise ValueError(f'Frozen {section} changed: {name}')
    return plan


def run(root, job_id):
    plan = verify(root)
    job = next(job for job in plan['jobs'] if job['id'] == job_id)
    folder = root / 'episodes' / job_id
    folder.mkdir(parents=True, exist_ok=False)  # Never silently rerun or replace a failed trial.
    command = [sys.executable, '-u', '-m', 'scripts.memory.session_bridge',
               '--directory', str(folder / 'bridge'), '--context-mode', 'isolated',
               '--module', f'cleanrua.experimental.{job["family"]}_depth_robodojo', '--',
               '--native-root', plan['native_root'], '--task', job['task'],
               '--layout', str(root / 'layouts' / job['layout']), '--output-dir', str(folder / 'runs'),
               '--motion-planner', plan['motion_planner'], '--control-cap', str(plan['control_cap']),
               '--history-size', str(plan['history_size']), '--max-decisions', str(plan['max_decisions']),
               '--max-output-tokens', str(plan['requested_max_output_tokens']),
               '--episode-timeout', str(plan['episode_timeout']), '--request-retries', '0', '--no-capture-video',
               '--depth-images' if job['condition'] != 'rgb' else '--no-depth-images',
               '--depth-queries' if job['condition'] == 'depth_image_points' else '--no-depth-queries']
    environment = {**os.environ, 'OMNI_KIT_ACCEPT_EULA': 'YES', 'PYTHONPATH': str(root / 'source')}
    (folder / 'command.json').write_text(json.dumps(command, indent=2))
    with (folder / 'console.log').open('w') as output:
        completed = subprocess.run(command, cwd=root / 'source', env=environment, stdout=output, stderr=subprocess.STDOUT)
    (folder / 'process.json').write_text(json.dumps({'returncode': completed.returncode}))
    return completed.returncode


def audit(root):
    from scripts.memory.session_bridge import verify_request
    plan, actors, rows = verify(root), set(), []
    for job in plan['jobs']:
        folder = root / 'episodes' / job['id']
        results = list(folder.glob('runs/*/result.json'))
        row = {**job, 'state': 'not_started' if not folder.exists() else 'incomplete', 'requests': 0}
        if len(results) > 1:
            raise ValueError(f'Multiple results for {job["id"]}')
        for request in sorted(folder.glob('bridge/*/request.json')):
            manifest = verify_request(request.parent)
            row['requests'] += 1
            receipt_path = request.with_name('receipt.json')
            if not receipt_path.exists():
                row['unanswered_requests'] = row.get('unanswered_requests', 0) + 1
                continue
            receipt = json.loads(receipt_path.read_text())
            if (manifest['context_mode'] != 'isolated' or receipt['context'] != 'request-only'
                    or receipt['request_id'] != manifest['request_id']
                    or receipt['http_sha256'] != manifest['http_sha256'] or receipt['actor_id'] in actors):
                raise ValueError(f'Invalid or reused actor receipt: {receipt_path}')
            actors.add(receipt['actor_id'])
        if results:
            result = json.loads(results[0].read_text())
            row.update(state='completed', result=result)
            if result['stop_reason'].startswith(('model_error', 'runtime_error')):
                row['state'] = 'error_retained'
        rows.append(row)
    report = {'http_model_equivalent': False, 'context_isolation_proven': False,
              'receipt_checks_passed': True, 'episodes': rows,
              'completed': sum(row['state'] == 'completed' for row in rows), 'planned': len(rows)}
    (root / 'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'audit'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, default=Path('../RoboDojo'))
    parser.add_argument('--planner', choices=('ik', 'curobo'), default='curobo')
    parser.add_argument('--job')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'prepare':
        prepare(root, args.native_root.resolve(), args.planner)
    elif args.action == 'run':
        if not args.job:
            parser.error('run requires --job')
        sys.exit(run(root, args.job))
    else:
        audit(root)
