"""Local mailbox administration for authorized one-request Codex actors. Never chooses robot actions.

The coordinating conversation calls create_thread for each request; this script only checks artifacts,
launches frozen episodes, records actor IDs and attaches receipts to actors' unmodified responses.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.geometry.session_depth_experiment import verify
from scripts.memory.session_bridge import verify_request


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def status(root, limit):
    plan = verify(root)
    jobs = plan['jobs'][:limit]
    completed, summaries = 0, []
    for job in jobs:
        episode = root / 'episodes' / job['id']
        if not episode.exists():
            return {'state': 'launch', 'job': job, 'completed': completed, 'results': summaries}
        process = episode / 'process.json'
        if process.exists():
            results = list(episode.glob('runs/*/result.json'))
            if len(results) != 1:
                return {'state': 'error', 'job': job['id'], 'error': 'Finished process has no unique result'}
            result = json.loads(results[0].read_text())
            summaries.append({**job, **{k: result.get(k) for k in ('success', 'score', 'decisions', 'native_steps', 'stop_reason')}})
            completed += 1
            continue
        for request in sorted(episode.glob('bridge/*/request.json')):
            folder = request.parent
            if (folder / 'reply.json').exists():
                continue
            verify_request(folder)
            actor = folder / 'actor.json'
            if actor.exists():
                return {'state': 'actor', 'job': job['id'], 'folder': str(folder),
                        'actor': json.loads(actor.read_text()),
                        'answer_ready': (folder / 'actor_reply.json').exists(), 'completed': completed}
            return {'state': 'request', 'job': job['id'], 'folder': str(folder), 'completed': completed}
        return {'state': 'simulation', 'job': job['id'], 'completed': completed}
    return {'state': 'done', 'completed': completed, 'results': summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'launch', 'register', 'commit', 'trace'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=120)
    parser.add_argument('--job')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--actor')
    parser.add_argument('--json')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'status':
        print(json.dumps(status(root, args.limit)))
        return
    if args.action == 'launch':
        plan = verify(root)
        if args.job not in {job['id'] for job in plan['jobs']} or (root / 'episodes' / args.job).exists():
            raise ValueError('Unknown or already started trial')
        command = [sys.executable, '-u', '-m', 'scripts.geometry.session_depth_experiment',
                   'run', '--root', str(root), '--job', args.job]
        launches = root / 'launches'
        launches.mkdir(exist_ok=True)
        with (launches / f'{args.job}.log').open('x') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       env=os.environ.copy(), start_new_session=True)
        save(launches / f'{args.job}.json', {'pid': process.pid, 'command': command, 'time': time.time()})
        print(json.dumps({'launched': args.job, 'pid': process.pid}))
        return
    folder = args.folder.resolve()
    folder.relative_to(root / 'episodes')
    manifest = verify_request(folder)
    if args.action == 'register':
        if (folder / 'reply.json').exists():
            raise ValueError('Request already answered')
        for path in root.glob('episodes/*/bridge/*/actor.json'):
            if json.loads(path.read_text())['actor_id'] == args.actor:
                raise ValueError('Actor already assigned to a request')
        with (folder / 'actor.json').open('x') as output:
            json.dump({'actor_id': args.actor, 'request_id': manifest['request_id'], 'time': time.time(),
                       'backend': 'codex_tui.create_thread', 'model_override': False,
                       'context': 'new task, request-only instructions'}, output, indent=2)
    elif args.action == 'trace':
        save(folder / 'actor_trace.json', json.loads(args.json))
    elif args.action == 'commit':
        actor = json.loads((folder / 'actor.json').read_text())
        if actor['actor_id'] != args.actor or actor['request_id'] != manifest['request_id']:
            raise ValueError('Actor/request mismatch')
        if (folder / 'reply.json').exists():
            raise ValueError('Request already answered')
        raw = (folder / 'actor_reply.json').read_bytes()
        reply = json.loads(raw)
        if not isinstance(reply, dict) or '_session' in reply:
            raise ValueError('Actor must return only its model response, without a dispatcher receipt')
        save(folder / 'actor_response_audit.json', {'sha256': hashlib.sha256(raw).hexdigest(),
             'time': time.time(), 'response_modified': False})
        reply['_session'] = {'actor_id': args.actor, 'request_id': manifest['request_id'],
                             'http_sha256': manifest['http_sha256'], 'context': 'request-only'}
        save(folder / 'reply.json', reply)
    print(json.dumps({'action': args.action, 'folder': str(folder), 'actor': args.actor}))


if __name__ == '__main__':
    main()
