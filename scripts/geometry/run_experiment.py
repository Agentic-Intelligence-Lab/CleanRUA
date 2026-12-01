"""Run the GEOMETRY_SPEC matrix on the GPU server, one episode per selected GPU.

smoke executes one episode per condition; full requires all smoke checks and completes the same 44-job plan.
Every command is recorded. Tokens from incomplete episodes count toward the shared 15M-token stop threshold.
Source ~/cleanrua/gpt.env in the shell first; this script never prints or copies credentials.
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen


def plan():
    jobs = []
    for benchmark, families, seeds, repeats in [('robodojo', ('direct', 'cap'), (0,), 3),
                                               ('dexjoco', ('cap_delegate',), range(5), 1)]:
        for family in families:
            for source in ('baseline', 'none', 'sim', 'predicted'):
                for seed in seeds:
                    for repeat in range(repeats):
                        jobs.append({'id': f'{benchmark}_{family}_{source}_s{seed}_r{repeat}',
                                     'benchmark': benchmark, 'family': family, 'source': source,
                                     'seed': seed, 'repeat': repeat, 'smoke': seed == 0 and repeat == 0})
    return jobs


def used_tokens(root, job_id='*'):
    # One process has one trajectory; final result repeats its usage and must not be counted twice.
    totals = Counter()
    runs = [p for section in ('jobs', 'invalid_attempts', 'pilot_attempts') for p in root.glob(f'{section}/{job_id}/*')]
    for run in runs:
        if not run.is_dir():
            continue
        highest = 0
        if (run / 'result.json').exists():
            highest = json.loads((run / 'result.json').read_text()).get('total_tokens', 0) or 0
        trajectory = run / 'trajectory.jsonl'
        for line in trajectory.read_text().splitlines() if trajectory.exists() else ():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # A crash can leave the final JSONL line incomplete.
            highest = max(highest, record.get('total_tokens', 0))
        totals[run.parent.name] += highest
    audit = root / 'provider_requests.jsonl'
    proxy = Counter()
    for line in audit.read_text().splitlines() if audit.exists() else ():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if job_id == '*' or record.get('scope') == job_id:
            proxy[record.get('scope', '')] += record.get('total_tokens', 0) or 0
    for scope, tokens in proxy.items():
        offset = root / 'proxy_offsets' / f'{scope}.json'
        if offset.exists():
            # Counts complete provider responses even if a downstream process died before recording usage.
            totals[scope] = max(totals[scope], json.loads(offset.read_text())['tokens_before_proxy'] + tokens)
    return sum(totals.values())


def result(root, job):
    paths = list((root / 'jobs' / job['id']).glob('*/result.json'))
    if len(paths) > 1:
        raise ValueError(f"Multiple results for {job['id']}; audit them before continuing")
    return json.loads(paths[0].read_text()) if paths else None


def archive_error(root, job):
    """Infrastructure failures do not become negative task outcomes; their costs still count."""
    outcome = result(root, job)
    if not outcome or not outcome['stop_reason'].startswith(('model_error', 'killed')):
        return False
    run = next((root / 'jobs' / job['id']).glob('*/result.json')).parent
    archive = root / 'invalid_attempts' / job['id'] / run.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run), str(archive))
    print(f"Archived infrastructure interruption: {job['id']} {outcome['stop_reason']}", flush=True)
    return True


def smoke_ok(root, job):
    outcome = result(root, job)
    if not outcome or outcome.get('model') != 'gpt-6-astra' or outcome['stop_reason'].startswith(('model_error', 'killed')):
        return False
    if job['source'] == 'baseline':
        return True
    # Coordinates are logged even when the program did not print its geometry result.
    for path in (root / 'jobs' / job['id']).glob('*/trajectory.jsonl'):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            for measurement in record.get('feedback', {}).get('geometry_results', []):
                value = measurement['result']
                point = (value if measurement['name'] in ('point', 'point_at_height') else
                         value.get('center') if measurement['name'] == 'measure' else
                         value.get('point') if measurement['name'] == 'triangulate' else None)
                if point and len(point) == 3 and all(isinstance(x, (int, float)) and abs(x) < 5 for x in point):
                    return True
    return False


def ready_for_full(root, job):
    return all(smoke_ok(root, smoke) for smoke in plan() if smoke['smoke']
               and (smoke['benchmark'], smoke['family']) == (job['benchmark'], job['family']))


def command(args, job, remaining):
    benchmark, family, source = job['benchmark'], job['family'], job['source']
    task = 'stack_blocks' if benchmark == 'robodojo' else 'pick_bucket'
    algorithm = family if source == 'baseline' else f'{family}_geometry'
    python = str(Path.home() / 'miniconda3/envs' / ('RoboDojo' if benchmark == 'robodojo' else 'dexjoco') / 'bin/python')
    cmd = [python, '-u', '-m', 'cleanrua_utils.benchmark', 'run', '--benchmark', benchmark,
           '--algorithms', algorithm, '--tasks', task, '--seeds', str(job['seed']),
           '--native-root', str(args.robodojo_root if benchmark == 'robodojo' else args.dexjoco_root),
           '--output-dir', str(args.output_dir / 'jobs' / job['id']), '--episode-timeout', '4200', '--',
           '--max-output-tokens', '16384', '--request-timeout', '900', '--episode-timeout', '3600',
           '--max-total-tokens', str(min(2_000_000, remaining))]
    if benchmark == 'dexjoco':
        cmd += ['--policy-url', args.policy_url]
    if source != 'baseline':
        cmd += ['--depth-source', source]
        if source == 'predicted':
            cmd += ['--depth-url', args.depth_url]
    return cmd


def run_job(args, job, gpu, remaining, adopted_pid=None):
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMNI_KIT_ACCEPT_EULA': 'YES',
                   'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl', 'MUJOCO_EGL_DEVICE_ID': '0'}
    proxy = args.output_dir / 'model_proxy.json'
    if job['source'] == 'predicted':
        health = args.depth_url.rsplit('/', 1)[0] + '/health'
        with urlopen(health, timeout=10) as response:
            if response.status != 200:
                raise ValueError('Depth service is not healthy; no episode launched')
    if job['benchmark'] == 'dexjoco':
        endpoint = urlsplit(args.policy_url)
        with socket.create_connection((endpoint.hostname, endpoint.port or 80), timeout=10):
            pass
    ceiling = used_tokens(args.output_dir, job['id']) + remaining
    for attempt in range(args.retries + 1):
        if adopted_pid is not None:
            print(f"Adopting existing benchmark PID {adopted_pid}: {job['id']}", flush=True)
            while not result(args.output_dir, job):
                try:
                    os.kill(adopted_pid, 0)
                except ProcessLookupError:
                    raise ValueError(f"Adopted episode {job['id']} ended without a result") from None
                time.sleep(10)
            adopted_pid = None
        else:
            if proxy.exists():
                offset = args.output_dir / 'proxy_offsets' / f'{job["id"]}.json'
                if not offset.exists():
                    offset.parent.mkdir(parents=True, exist_ok=True)
                    offset.write_text(json.dumps({'tokens_before_proxy': used_tokens(args.output_dir, job['id'])}))
                environment['CLEANRUA_BASE_URL'] = json.loads(proxy.read_text())['base_url'].rstrip('/') + '/' + job['id']
            budget = ceiling - used_tokens(args.output_dir, job['id'])
            if budget < 100_000:
                raise ValueError(f"Not enough reserved tokens to retry {job['id']}; stop and report")
            required = 11000 if job['benchmark'] == 'robodojo' else 1500
            while int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                    '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip()) < required:
                time.sleep(30)
            cmd = command(args, job, budget)
            with (args.output_dir / 'commands.jsonl').open('a') as log:
                log.write(json.dumps({'job': job, 'command': cmd, 'gpu': gpu, 'attempt': attempt,
                                      'model_transport': 'retry_proxy' if proxy.exists() else 'direct',
                                      'tokens_before': used_tokens(args.output_dir)}) + '\n')
            print(f'GPU {gpu}: {shlex.join(cmd)}', flush=True)
            # Keep the episode alive if the dispatcher or its terminal needs recovery.
            subprocess.run(cmd, env=environment, check=True, start_new_session=True)
        outcome = result(args.output_dir, job)
        if not outcome:
            raise ValueError(f"Episode {job['id']} did not produce result.json")
        if archive_error(args.output_dir, job):
            if attempt == args.retries:
                raise ValueError(f"Episode {job['id']} exhausted its infrastructure retries; stop and inspect")
            continue
        if job['smoke'] and not smoke_ok(args.output_dir, job):
            raise ValueError(f"Smoke {job['id']} needs inspection: no successful geometry result")
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('plan', 'smoke', 'full', 'auto'), default='plan',
                        help='auto expands each algorithm family after its four smoke conditions pass')
    parser.add_argument('--gpu', type=int, default=6, help='single GPU, unless --gpus is provided')
    parser.add_argument('--gpus', type=int, nargs='+', help='worker GPU indices; repeat an index for multiple slots')
    parser.add_argument('--retries', type=int, default=2, help='bounded retries of model/transport interruptions')
    parser.add_argument('--adopt', type=Path, help='audited JSON mapping job ID to existing benchmark pid and gpu')
    parser.add_argument('--robodojo-root', type=Path, default=Path('/export/code/RoboDojo'))
    parser.add_argument('--dexjoco-root', type=Path, default=Path('/export/code/dexjoco'))
    parser.add_argument('--benchmark', choices=('all', 'robodojo', 'dexjoco'), default='all')
    parser.add_argument('--depth-url', default='http://127.0.0.1:6010/predict')
    parser.add_argument('--policy-url', default='ws://127.0.0.1:6001')
    parser.add_argument('--output-dir', type=Path, default=Path('runs/geometry/2026-11-27'))
    args = parser.parse_args()
    gpus = args.gpus or [args.gpu]
    if min(gpus) < 0 or args.retries < 0:
        raise ValueError('GPU indices and retry count must be nonnegative')
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_files = [Path('cleanrua') / f'{name}.py' for name in
                    ('direct_robodojo', 'cap_robodojo', 'cap_delegate_dexjoco')]
    source_files += list(Path('cleanrua/experimental').glob('*geometry*.py'))
    source_files += [Path('cleanrua_utils') / name for name in ('robodojo_env.py', 'dexjoco_env.py', 'benchmark.py')]
    source_files += list(Path('scripts/geometry').glob('*.py'))
    sources = {'commit': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                        text=True, check=True).stdout.strip(),
               'sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(source_files)}}
    snapshot = args.output_dir / 'source_manifest.json'
    if snapshot.exists():
        original = json.loads(snapshot.read_text())
        core = lambda value: {p: sha for p, sha in value['sha256'].items()
                              if p.startswith(('cleanrua/', 'cleanrua_utils/'))}
        if original['commit'] != sources['commit'] or core(original) != core(sources):
            raise ValueError('Agent/environment source changed since this matrix was prepared; use a new output directory')
        # Recovery/report scripts can evolve without changing the evaluated algorithms; retain every revision.
        with (args.output_dir / 'orchestration_revisions.jsonl').open('a') as log:
            log.write(json.dumps({'time': time.time(), 'sources': sources}) + '\n')
    else:
        snapshot.write_text(json.dumps(sources, indent=2))
    jobs = plan()
    manifest = [{'job': job, 'command': command(args, job, 2_000_000), 'gpu_pool': gpus,
                 'environment': {'CLEANRUA_MODEL_NAME': 'gpt-6-astra'}} for job in jobs]
    (args.output_dir / 'plan.json').write_text(json.dumps(manifest, indent=2))
    if args.phase == 'plan':
        print(f'{len(jobs)} episodes, {sum(job["smoke"] for job in jobs)} smoke episodes; {args.output_dir / "plan.json"}')
        return
    jobs = [job for job in jobs if args.benchmark in ('all', job['benchmark'])]
    adopted = json.loads(args.adopt.read_text()) if args.adopt else {}
    if os.environ.get('CLEANRUA_MODEL_NAME') != 'gpt-6-astra':
        raise ValueError('Source ~/cleanrua/gpt.env and set CLEANRUA_MODEL_NAME=gpt-6-astra')
    if not os.environ.get('CLEANRUA_API_KEY') or not os.environ.get('CLEANRUA_BASE_URL'):
        raise ValueError('Missing model credentials; source ~/cleanrua/gpt.env without printing it')
    # One owner prevents concurrent launches from racing the shared token budget.
    lock = args.output_dir / 'runner.lock'
    with lock.open('x') as owner:
        owner.write(str(os.getpid()))
    try:
        if args.phase == 'full':
            pending = [job['id'] for job in jobs if job['smoke'] and not smoke_ok(args.output_dir, job)]
            if pending:
                raise ValueError(f'Smoke checks not satisfied: {pending}; inspect geometry coordinates and errors first')
        for job in jobs:
            archive_error(args.output_dir, job)
        pending = [job for job in jobs if (args.phase != 'smoke' or job['smoke'])
                   and not result(args.output_dir, job)]
        for job in pending:
            job_dir = args.output_dir / 'jobs' / job['id']
            if list(job_dir.glob('*/trajectory.jsonl')) and job['id'] not in adopted:
                raise ValueError(f'Incomplete prior episode in {job_dir}; audit its usage before retrying')
        active = {}
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            while pending or active:
                for slot, (future, reservation) in list(active.items()):
                    if future.done():
                        future.result()  # Stop scheduling on errors; finish already authorized in-flight episodes.
                        del active[slot]
                # Reserve each in-flight episode's full budget. Live tokens are conservatively counted too.
                remaining = 15_000_000 - used_tokens(args.output_dir) - sum(r for _, r in active.values())
                for slot, gpu in enumerate(gpus):
                    if slot in active or not pending or remaining < 100_000:
                        continue
                    # Prefer adopting an in-flight episode on its actual GPU before starting another one.
                    index = next((i for i, j in enumerate(pending)
                                  if adopted.get(j['id'], {}).get('gpu') == gpu), None)
                    if index is not None:
                        job = pending.pop(index)
                        budget = min(2_000_000, remaining)
                        active[slot] = (pool.submit(run_job, args, job, gpu, budget, adopted[job['id']]['pid']), budget)
                        remaining -= budget
                        continue
                    index = next((i for i, j in enumerate(pending) if j['id'] not in adopted
                                  and (args.phase != 'auto' or j['smoke'] or ready_for_full(args.output_dir, j))), None)
                    if index is None:
                        continue
                    required = 11000 if pending[index]['benchmark'] == 'robodojo' else 1500
                    free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
                    if free < required:
                        continue
                    budget = min(2_000_000, remaining)
                    job = pending.pop(index)
                    active[slot] = (pool.submit(run_job, args, job, gpu, budget), budget)
                    remaining -= budget
                if pending and not active and remaining < 100_000:
                    print('TOKEN_LIMIT: less than 100,000 tokens left below the shared 15M cap; stop and report', flush=True)
                    return
                if pending or active:
                    time.sleep(10)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
