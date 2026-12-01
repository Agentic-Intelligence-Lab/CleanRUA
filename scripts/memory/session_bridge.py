"""Run an unchanged agent entry point with the current conversation supplying model replies.

Usage: python -m scripts.memory.session_bridge --directory runs/bridge --module
cleanrua.experimental.direct_memory_robodojo -- --task stack_blocks ...

Each numbered directory contains request.json and decoded image_N.png. Read the request, then atomically write
reply.json: {"name": "move", "arguments": {...}} for an action, or {"content": "lessons"} for reflection.
This only replaces the HTTP transport. Prompts, history, tools, episode loop and reflection remain in the agent.
No API credentials or network model requests are used. Session token usage is unavailable (not zero-cost).
"""
import argparse
import base64
import json
import os
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

import httpx


class SessionTransport(httpx.BaseTransport):
    def __init__(self, directory: Path, timeout: float):
        self.directory, self.timeout, self.sequence = directory, timeout, 0
        directory.mkdir(parents=True, exist_ok=False)

    def handle_request(self, request):
        self.sequence += 1
        folder = self.directory / f'{self.sequence:03d}'
        folder.mkdir()
        body = json.loads(request.content)
        number = 0
        for message in body['messages']:
            if isinstance(message.get('content'), list):
                for part in message['content']:
                    if part['type'] == 'image_url':
                        encoded = part['image_url']['url'].split(',', 1)[1]
                        name = f'image_{number}.png'
                        (folder / name).write_bytes(base64.b64decode(encoded))
                        part['image_url']['url'] = name
                        number += 1
        # Write request last: its existence means images are ready. Never serialize request headers.
        temporary = folder / 'request.tmp'
        temporary.write_text(json.dumps(body, indent=2))
        temporary.replace(folder / 'request.json')
        deadline = time.monotonic() + self.timeout
        while not (folder / 'reply.json').exists():
            if time.monotonic() >= deadline:
                raise httpx.ReadTimeout('Session bridge reply timed out', request=request)
            time.sleep(.1)
        try:
            reply = json.loads((folder / 'reply.json').read_text())
            if 'tools' in body:
                if reply['name'] not in {tool['function']['name'] for tool in body['tools']}:
                    raise ValueError('Unknown tool')
                message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': f'session_{self.sequence}', 'type': 'function', 'function': {
                        'name': reply['name'], 'arguments': json.dumps(reply['arguments'])}}]}
            else:
                if not isinstance(reply['content'], str):
                    raise ValueError('Reflection content must be text')
                message = {'role': 'assistant', 'content': reply['content']}
        except (ValueError, KeyError, TypeError) as exc:
            raise httpx.ReadError(f'Invalid session reply: {type(exc).__name__}', request=request) from None
        # The existing loops accept absent usage fields. Metadata below distinguishes unavailable usage.
        return httpx.Response(200, json={'choices': [{'message': message}], 'usage': {}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--module', required=True)
    parser.add_argument('--timeout', type=float, default=1800.)
    args, remaining = parser.parse_known_args()
    transport = SessionTransport(args.directory, args.timeout)
    # Placeholder credentials never leave the process; all model traffic goes to the mailbox transport.
    variables = {'CLEANRUA_MODEL_NAME': 'codex-session', 'CLEANRUA_BASE_URL': 'http://session.invalid/v1',
                 'CLEANRUA_API_KEY': 'unused-session-bridge'}
    (args.directory / 'session.json').write_text(json.dumps({
        'driver': 'current conversation', 'module': args.module, 'arguments': remaining,
        'usage_available': False, 'note': 'Agent usage counters are placeholders; actual session tokens are unknown.'}, indent=2))
    sys.argv = [args.module, *(remaining[1:] if remaining[:1] == ['--'] else remaining)]
    with patch.dict(os.environ, variables), patch.object(httpx, 'HTTPTransport', return_value=transport):
        runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
