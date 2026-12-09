"""Exercise all four RoboDojo memory entry points with a fake simulator and file-based session replies."""
import contextlib
import hashlib
import io
import json
import runpy
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import httpx

from cleanrua import cap_memory_robodojo, direct_memory_robodojo as memory
from cleanrua.experimental import delegate_memory_robodojo, monitor_memory_robodojo
from cleanrua_utils import robodojo_env
from scripts.memory.session_bridge import SessionTransport
from test_delegate_robodojo import FakePolicy
from test_direct_robodojo import FakeRoboDojo


class ClosableFakePolicy(FakePolicy):
    def close(self):
        self.calls.append(('close', None))


class MemoryLoopTest(unittest.TestCase):
    def run_episode(self, root, learn, reflection='- Verify contact from the new observation (1 failure).',
                    run_name=None, playbook_chars=3000, module=memory, action_reply=None):
        folder = root / (run_name or f'{module.__name__.split(".")[-1]}_{"learn" if learn else "frozen"}')
        transport = SessionTransport(folder / 'bridge', 5.)
        requests = []
        errors = []
        stopped = threading.Event()
        default_action = action_reply or {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'test'}}
        action_queue = list(default_action) if isinstance(default_action, list) else None

        def reply():
            try:
                while not stopped.wait(.01):
                    for path in sorted(transport.directory.glob('*/request.json')):
                        if path.with_name('reply.json').exists():
                            continue
                        request = json.loads(path.read_text())
                        requests.append(request)
                        if 'tools' in request:
                            value = action_queue.pop(0) if action_queue else default_action
                        else:
                            value = {'content': reflection}
                        tmp = path.with_name('reply.tmp')
                        tmp.write_text(json.dumps(value))
                        tmp.replace(path.with_name('reply.json'))
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=reply)
        thread.start()
        args = module.Args(output_dir=folder / 'runs', memory_dir=root / 'memory', task='stack_blocks',
                           capture_video=False, learn=learn, max_decisions=2, playbook_chars=playbook_chars,
                           request_retries=0)
        variables = {'CLEANRUA_MODEL_NAME': 'codex-session', 'CLEANRUA_BASE_URL': 'http://session.invalid/v1',
                     'CLEANRUA_API_KEY': 'unused-session-bridge'}
        client_mod = types.ModuleType('client_server.ws.model_client')
        client_mod.WsModelClient = lambda **kw: ClosableFakePolicy()
        fake_modules = {'client_server': types.ModuleType('client_server'),
                        'client_server.ws': types.ModuleType('client_server.ws'),
                        'client_server.ws.model_client': client_mod}
        try:
            with mock.patch.dict('os.environ', variables), mock.patch.dict(sys.modules, fake_modules), \
                 mock.patch('tyro.cli', return_value=args), \
                 mock.patch.object(robodojo_env, 'RoboDojoEnv', side_effect=lambda *a, **kw: FakeRoboDojo()), \
                 mock.patch.object(httpx, 'HTTPTransport', return_value=transport), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertWarns(RuntimeWarning):  # Module already imported for its Args above.
                    runpy.run_module(module.__name__, run_name='__main__')
        finally:
            stopped.set()
            thread.join(2)
        self.assertFalse(errors, errors)
        result_path = next((folder / 'runs').glob('*/result.json'))
        return requests, json.loads(result_path.read_text()), result_path.parent

    def test_full_learning_then_frozen_entry_point_uses_memory_and_never_reflects_on_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            requests, result, run = self.run_episode(root, True, run_name='learn')
            self.assertEqual(len(requests), 2)
            self.assertFalse(result['success'])  # The submitted finish claim cannot override the environment.
            self.assertIsNone(result['reflection_error'])
            self.assertIn('Official outcome: failure', requests[1]['messages'][1]['content'][0]['text'])
            self.assertNotIn('Official outcome:', json.dumps(requests[0]))
            self.assertEqual((run / 'playbook_before.md').read_text(), '')
            path = root / 'memory/stack_blocks.md'
            before = path.read_bytes()
            requests, result, run = self.run_episode(root, False, run_name='frozen')
            self.assertEqual(len(requests), 1)
            self.assertIn(before.decode(), requests[0]['messages'][1]['content'])
            self.assertEqual((run / 'playbook_before.md').read_bytes(), before)
            self.assertEqual((run / 'playbook_after.md').read_bytes(), before)
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), hashlib.sha256(before).digest())
            self.assertNotIn('reflection_requests', result)
            self.assertTrue(list((run / 'images').glob('final_*.png')))
            events = [json.loads(line) for line in (run / 'trajectory.jsonl').read_text().splitlines()]
            terminal = next(event for event in events if event['event'] == 'terminal')
            self.assertEqual(terminal['native_steps'], result['native_steps'])

    def test_cap_delegate_and_monitor_memory_entry_points_record_traces_and_update_playbooks(self):
        cases = (
            (cap_memory_robodojo, [
                {'name': 'run_code', 'arguments': {'code': 'robot.hold(steps=2)\nprint("held_ok")'}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'held_ok'),
            (delegate_memory_robodojo, [
                {'name': 'actor_act', 'arguments': {'instruction': 'pick block', 'active_groups': ['left'],
                                                    'actions_per_chunk': 2, 'max_chunks': 1}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'actor_act'),
            (monitor_memory_robodojo, [
                {'name': 'run_policy', 'arguments': {'chunks': 1}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'run_policy'),
        )
        for module, actions, expected_trace in cases:
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                requests, result, _ = self.run_episode(root, True, reflection=f'- Lesson for {module.__name__}.',
                                                       module=module, action_reply=actions)
                self.assertEqual(len(requests), 3)
                reflection_text = requests[2]['messages'][1]['content'][0]['text']
                self.assertIn(expected_trace, reflection_text)
                self.assertIn('arms=', reflection_text)
                self.assertIsNone(result['reflection_error'])
                self.assertEqual((root / 'memory/stack_blocks.md').read_text(), f'- Lesson for {module.__name__}.')

    def test_empty_reflection_preserves_memory_and_records_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'memory/stack_blocks.md'
            path.parent.mkdir()
            path.write_text('- Existing evidence.')
            _, result, _ = self.run_episode(root, True, '   ', run_name='learn')
            self.assertEqual(path.read_text(), '- Existing evidence.')
            self.assertIn('empty memory', result['reflection_error'])

    def test_second_learning_reads_latest_memory_and_frozen_limit_does_not_rewrite_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = '- Contact remains unverified (1 failure).'
            self.run_episode(root, True, first, run_name='learn1')
            updated = '- Do not claim success without observing contact (2 failures).'
            requests, result, run = self.run_episode(root, True, updated, run_name='learn2', playbook_chars=50)
            self.assertIn(first, requests[0]['messages'][1]['content'])
            self.assertIn(first, requests[1]['messages'][1]['content'][0]['text'])
            self.assertEqual((run / 'playbook_before.md').read_text(), first)
            path = root / 'memory/stack_blocks.md'
            self.assertEqual(path.read_text(), updated[:50])
            self.assertEqual(result['playbook_chars'], 50)
            before = path.read_bytes()
            requests, result, run = self.run_episode(root, False, run_name='frozen', playbook_chars=20)
            self.assertEqual(len(requests), 1)
            self.assertEqual((run / 'playbook_before.md').read_text(), updated[:20])
            self.assertEqual((run / 'playbook_after.md').read_text(), updated[:20])
            self.assertEqual(path.read_bytes(), before)

    def test_bridge_times_out_without_network_or_reusing_a_mailbox(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'bridge'
            transport = SessionTransport(folder, .01)
            with self.assertRaises(FileExistsError):
                SessionTransport(folder, .01)
            with httpx.Client(transport=transport) as client:
                with self.assertRaises(httpx.ReadTimeout):
                    client.post('http://session.invalid', json={'messages': []})

    def test_failed_reflection_transport_preserves_previous_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'memory/stack_blocks.md'
            path.parent.mkdir()
            path.write_text('- Existing evidence.')
            _, result, _ = self.run_episode(root, True, None, run_name='learn')
            self.assertEqual(path.read_text(), '- Existing evidence.')
            self.assertIn('ReadError', result['reflection_error'])


if __name__ == '__main__':
    unittest.main()
