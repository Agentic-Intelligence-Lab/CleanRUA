"""Request fidelity and dispatch receipts. These tests do not certify model-context isolation."""
import base64
import copy
import json
from pathlib import Path
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import httpx

from scripts.memory.session_bridge import SessionTransport, main as bridge_main, verify_request


class SessionBridgeTest(unittest.TestCase):
    def exchange(self, transport, body, *, actor='fresh-actor', receipt=True, mutate=None, content=False):
        folder = transport.directory / f'{transport.sequence + 1:03d}'
        errors = []

        def respond():
            try:
                deadline = time.monotonic() + 3
                while not (folder / 'request.json').exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError('request not published')
                    time.sleep(.005)
                manifest = verify_request(folder)
                reply = {'content': 'one response'} if content else {'name': 'move', 'arguments': {'x': 1}}
                if receipt:
                    reply['_session'] = {'actor_id': actor, 'request_id': manifest['request_id'],
                                         'http_sha256': manifest['http_sha256'], 'context': 'request-only'}
                if mutate:
                    mutate(folder, reply)
                temporary = folder / 'reply.tmp'
                temporary.write_text(json.dumps(reply))
                temporary.replace(folder / 'reply.json')
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=respond)
        worker.start()
        try:
            return transport.handle_request(httpx.Request('POST', 'http://session.invalid/v1/chat/completions',
                headers={'Authorization': 'Bearer MUST_NOT_BE_SAVED'}, json=body))
        finally:
            worker.join(4)
            self.assertFalse(errors, errors)

    def body(self):
        return {'model': 'requested-model', 'reasoning_effort': 'medium', 'max_tokens': 1024,
                'stream': False, 'parallel_tool_calls': False, 'tool_choice': 'required',
                'messages': [{'role': 'system', 'content': 'only the supplied context'},
                             {'role': 'user', 'content': [
                                 {'type': 'text', 'text': 'current observation'},
                                 {'type': 'image_url', 'image_url': {
                                     'url': 'data:image/png;base64,' + base64.b64encode(b'pixel-bytes').decode(),
                                     'detail': 'high'}}]}],
                'tools': [{'type': 'function', 'function': {'name': 'move', 'parameters': {
                    'type': 'object', 'properties': {'x': {'type': 'integer'}}}}}]}

    def test_roundtrip_preserves_all_request_fields_and_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            bridge = SessionTransport(Path(directory) / 'bridge', 3, 'isolated')
            body = self.body()
            response = self.exchange(bridge, body)
            folder = bridge.directory / '001'
            self.assertEqual(json.loads((folder / 'request.http.json').read_text()), body)
            manifest = verify_request(folder)
            self.assertFalse(manifest['http_model_equivalent'])
            self.assertFalse(manifest['model_parameters_enforced'])
            self.assertEqual((folder / 'image_0.png').read_bytes(), b'pixel-bytes')
            self.assertNotIn('MUST_NOT_BE_SAVED', ''.join(p.read_text() for p in folder.glob('*.json')))
            function = response.json()['choices'][0]['message']['tool_calls'][0]['function']
            self.assertEqual(function, {'name': 'move', 'arguments': '{"x": 1}'})
            self.assertEqual(response.json()['usage'], {})

    def test_requests_do_not_implicitly_accumulate_history_and_actors_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            bridge = SessionTransport(Path(directory) / 'bridge', 3, 'isolated')
            first, second = self.body(), self.body()
            first['messages'][0]['content'] = 'FIRST_REQUEST_ONLY_CANARY'
            self.exchange(bridge, first, actor='a')
            self.exchange(bridge, second, actor='b')
            self.assertNotIn('FIRST_REQUEST_ONLY_CANARY', (bridge.directory / '002/request.json').read_text())
            with self.assertRaises(httpx.ReadError):
                self.exchange(bridge, second, actor='b')

    def test_missing_stale_receipts_and_changed_images_are_rejected(self):
        mutations = [lambda folder, reply: reply['_session'].update(request_id='old'),
                     lambda folder, reply: reply['_session'].update(http_sha256='old'),
                     lambda folder, reply: (folder / 'image_0.png').write_bytes(b'changed'),
                     lambda folder, reply: (folder / 'request.json').write_text('{}')]
        with tempfile.TemporaryDirectory() as directory:
            bridge = SessionTransport(Path(directory) / 'bridge', 3, 'isolated')
            with self.assertRaises(httpx.ReadError):
                self.exchange(bridge, self.body(), receipt=False)
            for index, mutation in enumerate(mutations):
                with self.subTest(index=index), self.assertRaises(httpx.ReadError):
                    self.exchange(bridge, self.body(), actor=f'actor-{index}', mutate=mutation)

    def test_auto_allows_text_and_explicit_history_is_not_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            bridge = SessionTransport(Path(directory) / 'bridge', 3)
            body = copy.deepcopy(self.body())
            body['tool_choice'] = 'auto'
            body['messages'].insert(1, {'role': 'assistant', 'content': 'explicit prior turn'})
            result = self.exchange(bridge, body, content=True, receipt=False)
            self.assertEqual(result.json()['choices'][0]['message']['content'], 'one response')
            self.assertIn('explicit prior turn', (bridge.directory / '001/request.json').read_text())

    def test_named_and_disabled_tool_choice_are_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            bridge = SessionTransport(Path(directory) / 'bridge', 3)
            body = self.body()
            body['tools'].append({'type': 'function', 'function': {'name': 'hold', 'parameters': {}}})
            for choice in ('none', {'type': 'function', 'function': {'name': 'hold'}}):
                body['tool_choice'] = choice
                with self.assertRaises(httpx.ReadError):
                    self.exchange(bridge, body)

    def test_model_name_flag_sets_env_and_session_metadata(self):
        seen = {}
        with tempfile.TemporaryDirectory() as directory:
            bridge_dir = Path(directory) / 'bridge'
            argv = ['session_bridge.py', '--directory', str(bridge_dir), '--module', 'dummy.agent',
                    '--model-name', 'gemini-4-hydrogen', '--', '--task', 'click_mouse']
            with patch.object(sys, 'argv', argv), patch('runpy.run_module', side_effect=lambda mod, run_name: seen.update(
                    module=mod, model=os.environ.get('CLEANRUA_MODEL_NAME'), argv=list(sys.argv))):
                bridge_main()
            meta = json.loads((bridge_dir / 'session.json').read_text())
            self.assertEqual(seen['model'], 'gemini-4-hydrogen')
            self.assertEqual(meta['model_name'], 'gemini-4-hydrogen')


if __name__ == '__main__':
    unittest.main()
