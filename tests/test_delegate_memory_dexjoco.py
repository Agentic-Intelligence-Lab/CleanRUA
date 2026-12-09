"""CPU tests for all four DexJoCo memory agents and reflection invariants across all eight memory modules."""
import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np

from cleanrua import cap_memory_dexjoco, cap_memory_robodojo, direct_memory_dexjoco, direct_memory_robodojo
from cleanrua.experimental import (
    delegate_memory_dexjoco as memory,
    delegate_memory_robodojo,
    monitor_memory_dexjoco,
    monitor_memory_robodojo,
)
from cleanrua_utils import dexjoco_env
from scripts.memory.session_bridge import SessionTransport
from test_delegate_dexjoco import FakeDexJoCo, FakePolicy

ALL_MEMORY_MODULES = (
    direct_memory_robodojo, cap_memory_robodojo, delegate_memory_robodojo, monitor_memory_robodojo,
    direct_memory_dexjoco, cap_memory_dexjoco, delegate_memory_dexjoco := memory, monitor_memory_dexjoco,
)


class EvaluableFakeDexJoCo(FakeDexJoCo):
    def evaluate(self):
        return {'success': self.steps >= 2, 'score': 100. if self.steps >= 2 else 0.}


class ReflectTest(unittest.TestCase):
    def test_nontext_reflection_is_a_recordable_error_for_all_eight_agents(self):
        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        for module in ALL_MEMORY_MODULES:
            with self.subTest(module=module.__name__), mock.patch.dict(os.environ, variables):
                agent = module.RUAgent(module.Args(request_retries=0), tools=[])
                base_url = agent.client.base_url
                agent.client.close()
                agent.client = httpx.Client(base_url=base_url, transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json={
                        'usage': {}, 'choices': [{'message': {'content': [{'text': 'invalid shape'}]}}]})))
                agent.reset('Task: test.', step_limit=10)
                try:
                    with self.assertRaisesRegex(ValueError, 'non-text'):
                        agent.reflect('Task: test.', '- Existing memory.', 'Official outcome: failure.', {'cameras': {}})
                finally:
                    agent.close()

    def test_reflection_sees_episode_outcome_and_images_retries_503_and_counts_usage(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return httpx.Response(503, text='busy')
            return httpx.Response(200, json={
                'usage': {'total_tokens': 30, 'prompt_tokens': 25, 'completion_tokens': 5},
                'choices': [{'message': {'role': 'assistant', 'content': '  - Lift the bucket higher.  ' + 'x' * 50}}]})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        with mock.patch.dict(os.environ, variables):
            agent = memory.RUAgent(memory.Args(playbook_chars=40, request_retries=1), tools=[])
        base_url = agent.client.base_url
        agent.client.close()
        agent.client = httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))
        agent.reset('Task: pick the bucket.', step_limit=1200)
        observation = {'cameras': {'front': {'rgb': np.zeros((8, 8, 3), np.uint8)}}}
        try:
            with mock.patch('time.sleep'):
                playbook = agent.reflect('Pick the bucket.', '- Old lesson.',
                                         '1. actor_act(...) -> {}\nOfficial outcome: failure.', observation)
        finally:
            agent.close()

        self.assertEqual(len(requests), 2)
        self.assertEqual(playbook, ('- Lift the bucket higher.  ' + 'x' * 50)[:40])
        request = requests[-1]
        self.assertNotIn('tools', request)  # A plain text reply, not a tool call.
        self.assertIn('at most 40 characters', request['messages'][0]['content'])
        text = request['messages'][1]['content'][0]['text']
        for part in ('Pick the bucket.', '- Old lesson.', 'Official outcome: failure.'):
            self.assertIn(part, text)
        self.assertEqual([p['type'] for p in request['messages'][1]['content']], ['text', 'text', 'image_url'])
        self.assertEqual((agent.usage['total_tokens'], agent.usage['reflection_requests'], agent.usage['retries']),
                         (30, 1, 1))

    def test_all_four_dexjoco_memory_entry_points_learn_and_freeze(self):
        cases = (
            (direct_memory_dexjoco, [
                {'name': 'hold', 'arguments': {'steps': 2}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'hand_cmd_gap'),
            (cap_memory_dexjoco, [
                {'name': 'run_code', 'arguments': {'code': 'robot.hold(steps=2)\nprint("dex_cap_ok")'}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'dex_cap_ok'),
            (memory, [
                {'name': 'actor_act', 'arguments': {'instruction': 'place box', 'steps': 2}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'inferences'),
            (monitor_memory_dexjoco, [
                {'name': 'run_policy', 'arguments': {'steps': 2}},
                {'name': 'finish', 'arguments': {'status': 'success', 'summary': 'done'}},
            ], 'inferences'),
        )
        variables = {'CLEANRUA_MODEL_NAME': 'codex-session', 'CLEANRUA_BASE_URL': 'http://session.invalid/v1',
                     'CLEANRUA_API_KEY': 'unused-session-bridge'}
        ws_mod = types.ModuleType('openpi_client.websocket_client_policy')
        ws_mod.WebsocketClientPolicy = lambda url: FakePolicy()
        fake_modules = {'openpi_client': types.ModuleType('openpi_client'),
                        'openpi_client.websocket_client_policy': ws_mod}

        for module, actions, expected_trace in cases:
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for phase, learn in (('learn', True), ('frozen', False)):
                    folder = root / phase
                    transport = SessionTransport(folder / 'bridge', 5.)
                    seen, stopped, queue_actions = [], threading.Event(), list(actions)

                    def responder():
                        while not stopped.wait(.01):
                            for path in sorted(transport.directory.glob('*/request.json')):
                                if path.with_name('reply.json').exists():
                                    continue
                                req = json.loads(path.read_text())
                                seen.append(req)
                                val = queue_actions.pop(0) if 'tools' in req else {'content': f'- Dex lesson ({module.__name__}).'}
                                tmp = path.with_name('reply.tmp')
                                tmp.write_text(json.dumps(val))
                                tmp.replace(path.with_name('reply.json'))

                    thread = threading.Thread(target=responder)
                    thread.start()
                    args = module.Args(output_dir=folder / 'runs', memory_dir=root / 'memory', task='pick_bucket',
                                       capture_video=False, learn=learn, max_decisions=2, request_retries=0)
                    try:
                        with mock.patch.dict(os.environ, variables), mock.patch.dict(sys.modules, fake_modules), \
                             mock.patch('tyro.cli', return_value=args), \
                             mock.patch.object(dexjoco_env, 'DexJoCoEnv', side_effect=lambda *a, **kw: EvaluableFakeDexJoCo()), \
                             mock.patch.object(httpx, 'HTTPTransport', return_value=transport), \
                             contextlib.redirect_stdout(io.StringIO()):
                            with self.assertWarns(RuntimeWarning):
                                runpy.run_module(module.__name__, run_name='__main__')
                    finally:
                        stopped.set()
                        thread.join(2)

                    result_path = next((folder / 'runs').glob('*/result.json'))
                    result = json.loads(result_path.read_text())
                    self.assertTrue(result['success'])
                    self.assertTrue(result['finish_correct'])
                    if learn:
                        self.assertEqual(len(seen), 3)
                        self.assertIn(expected_trace, seen[2]['messages'][1]['content'][0]['text'])
                        self.assertIn('Official outcome: success', seen[2]['messages'][1]['content'][0]['text'])
                    else:
                        self.assertEqual(len(seen), 2)
                        self.assertIn(f'- Dex lesson ({module.__name__}).', seen[0]['messages'][1]['content'])
                        self.assertNotIn('reflection_requests', result)


if __name__ == '__main__':
    unittest.main()
