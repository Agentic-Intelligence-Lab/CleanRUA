"""Exercise actor registration and lossless response handoff against the actual isolated bridge."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import httpx

from scripts.geometry import session_dispatch
from scripts.memory.session_bridge import SessionTransport


class DispatchTest(unittest.TestCase):
    def command(self, root, action, folder, actor):
        argv = ['dispatch', action, '--root', str(root), '--folder', str(folder), '--actor', actor]
        with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            session_dispatch.main()

    def test_isolated_handoff_preserves_actor_action_and_refuses_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bridge = SessionTransport(root / 'episodes/e001/bridge', 5, 'isolated')
            responses, errors = [], []
            body = {'messages': [{'role': 'user', 'content': 'current observation'}], 'tool_choice': 'required',
                    'tools': [{'function': {'name': 'run_code'}}]}

            def request():
                try:
                    responses.append(bridge.handle_request(httpx.Request('POST', 'http://session.invalid', json=body)))
                except Exception as exc:
                    errors.append(exc)

            for number in (1, 2):
                worker = threading.Thread(target=request)
                worker.start()
                folder = bridge.directory / f'{number:03d}'
                deadline = time.monotonic() + 3
                while not (folder / 'request.json').exists():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.005)
                if number == 2:
                    with self.assertRaisesRegex(ValueError, 'already assigned'):
                        self.command(root, 'register', folder, 'actor-1')
                actor = f'actor-{number}'
                self.command(root, 'register', folder, actor)
                action = {'name': 'run_code', 'arguments': {'code': 'print("literal $ and ` are not shell code")'}}
                (folder / 'actor_reply.json').write_text(json.dumps(action))
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    self.command(root, 'commit', folder, 'different-actor')
                self.command(root, 'commit', folder, actor)
                with self.assertRaisesRegex(ValueError, 'already answered'):
                    self.command(root, 'commit', folder, actor)
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertFalse(errors, errors)
                function = responses[-1].json()['choices'][0]['message']['tool_calls'][0]['function']
                self.assertEqual(json.loads(function['arguments']), action['arguments'])
                self.assertEqual(function['name'], action['name'])
                self.assertEqual(json.loads((folder / 'receipt.json').read_text())['actor_id'], actor)


if __name__ == '__main__':
    unittest.main()
