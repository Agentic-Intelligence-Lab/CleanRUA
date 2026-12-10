"""Run an unchanged agent entry point with the current conversation supplying model replies.

Usage: python -m scripts.memory.session_bridge --directory runs/bridge --module
cleanrua.direct_memory_robodojo -- --task stack_blocks ...

Each numbered directory contains request.json and decoded image_N.*. Read the request, then atomically write
reply.json: {"name": "move", "arguments": {...}} for an action, or {"content": "lessons"} for reflection.
This replaces the HTTP transport, NOT the model execution environment. A continuing conversation has context
outside the request and is not a stateless API substitute. --context-mode isolated requires a different,
non-inheriting actor for EVERY request, including retries, with a request-bound receipt in reply['_session'].
Receipts attest dispatch; they cannot prove context isolation or enforce model/sampling/system settings.
Prompts, explicit history, tools, episode loop and reflection remain in the agent. No model network requests
are used. Session token usage is unavailable (not zero-cost). Neither mode is fully HTTP-model equivalent.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import uuid
from unittest.mock import patch

import httpx


class SessionTransport(httpx.BaseTransport):
    def __init__(self, directory: Path, timeout: float, context_mode: str = 'manual'):
        if context_mode not in ('manual', 'isolated'):
            raise ValueError('context_mode must be manual or isolated')
        self.directory, self.timeout, self.sequence = directory, timeout, 0
        self.context_mode, self.actors = context_mode, set()
        directory.mkdir(parents=True, exist_ok=False)

    def handle_request(self, request):
        self.sequence += 1
        folder = self.directory / f'{self.sequence:03d}'
        folder.mkdir()
        body = json.loads(request.content)
        (folder / 'request.http.json').write_bytes(request.content)
        manifest = {'request_id': uuid.uuid4().hex, 'context_mode': self.context_mode,
                    'http_sha256': hashlib.sha256(request.content).hexdigest(), 'images': [],
                    'http_model_equivalent': False, 'model_parameters_enforced': False}
        number = 0
        for message in body['messages']:
            if isinstance(message.get('content'), list):
                for part in message['content']:
                    if part['type'] == 'image_url':
                        url = part['image_url']['url']
                        header, encoded = url.split(',', 1)
                        if header not in ('data:image/png;base64', 'data:image/jpeg;base64',
                                          'data:image/webp;base64'):
                            raise httpx.ReadError('Session bridge requires inline PNG, JPEG or WebP', request=request)
                        suffix = {'png': 'png', 'jpeg': 'jpg', 'webp': 'webp'}[header.split('/')[1].split(';')[0]]
                        name = f'image_{number}.{suffix}'
                        data = base64.b64decode(encoded, validate=True)
                        (folder / name).write_bytes(data)
                        manifest['images'].append({'name': name, 'header': header,
                                                   'sha256': hashlib.sha256(data).hexdigest()})
                        part['image_url']['url'] = name
                        number += 1
        # Write request last: its existence means images are ready. Never serialize request headers.
        temporary = folder / 'request.tmp'
        temporary.write_text(json.dumps(body, indent=2))
        manifest['actor_sha256'] = hashlib.sha256(temporary.read_bytes()).hexdigest()
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        temporary.replace(folder / 'request.json')
        deadline = time.monotonic() + self.timeout
        while not (folder / 'reply.json').exists():
            if time.monotonic() >= deadline:
                raise httpx.ReadTimeout('Session bridge reply timed out', request=request)
            time.sleep(.1)
        try:
            if verify_request(folder) != manifest:
                raise ValueError('Request manifest changed after dispatch')
            reply = json.loads((folder / 'reply.json').read_text())
            if self.context_mode == 'isolated':
                receipt = reply['_session']
                actor = receipt['actor_id']
                if (receipt['request_id'] != manifest['request_id']
                        or receipt['http_sha256'] != manifest['http_sha256']
                        or receipt['context'] != 'request-only'
                        or not isinstance(actor, str) or not actor.strip() or actor in self.actors):
                    raise ValueError('Missing, stale or reused isolated actor receipt')
                self.actors.add(actor)
                (folder / 'receipt.json').write_text(json.dumps(receipt, indent=2))
            if 'name' in reply:
                if reply['name'] not in {tool['function']['name'] for tool in body['tools']}:
                    raise ValueError('Unknown tool')
                choice = body.get('tool_choice')
                if choice == 'none' or (isinstance(choice, dict) and reply['name'] != choice['function']['name']):
                    raise ValueError('Reply violates the requested tool_choice')
                if not isinstance(reply['arguments'], dict):
                    raise ValueError('Tool arguments must be an object')
                message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'id': f'session_{self.sequence}', 'type': 'function', 'function': {
                        'name': reply['name'], 'arguments': json.dumps(reply['arguments'])}}]}
            else:
                if body.get('tool_choice') == 'required' or isinstance(body.get('tool_choice'), dict):
                    raise ValueError('This request requires a tool call')
                if not isinstance(reply['content'], str):
                    raise ValueError('Reflection content must be text')
                message = {'role': 'assistant', 'content': reply['content']}
        except (ValueError, KeyError, TypeError) as exc:
            raise httpx.ReadError(f'Invalid session reply: {type(exc).__name__}', request=request) from None
        # The existing loops accept absent usage fields. Metadata below distinguishes unavailable usage.
        return httpx.Response(200, json={'choices': [{'message': message}], 'usage': {}})


def verify_request(folder: Path) -> dict:
    """Check exact HTTP bytes, decoded images and lossless reconstruction of the actor-facing request.

    This verifies transport integrity, not what a model actually saw. Never read another request here.
    """
    manifest = json.loads((folder / 'manifest.json').read_text())
    raw, actor = (folder / 'request.http.json').read_bytes(), (folder / 'request.json').read_bytes()
    if (hashlib.sha256(raw).hexdigest() != manifest['http_sha256']
            or hashlib.sha256(actor).hexdigest() != manifest['actor_sha256']):
        raise ValueError('Request changed after dispatch')
    images = {}
    for entry in manifest['images']:
        name = entry['name']
        if Path(name).name != name:
            raise ValueError('Image must be inside the request directory')
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('Image changed after dispatch')
        images[name] = entry['header'] + ',' + base64.b64encode(data).decode()
    reconstructed = json.loads(actor)
    for message in reconstructed['messages']:
        if isinstance(message.get('content'), list):
            for part in message['content']:
                if part['type'] == 'image_url':
                    part['image_url']['url'] = images[part['image_url']['url']]
    if reconstructed != json.loads(raw):
        raise ValueError('Actor request differs from the HTTP request')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--module', required=True)
    parser.add_argument('--timeout', type=float, default=1800.)
    parser.add_argument('--context-mode', choices=('manual', 'isolated'), default='manual')
    parser.add_argument('--model-name', default='codex-session',
                        help='model label recorded by the agent (default: codex-session)')
    args, remaining = parser.parse_known_args()
    transport = SessionTransport(args.directory, args.timeout, args.context_mode)
    # Placeholder credentials never leave the process; all model traffic goes to the mailbox transport.
    variables = {'CLEANRUA_MODEL_NAME': args.model_name, 'CLEANRUA_BASE_URL': 'http://session.invalid/v1',
                 'CLEANRUA_API_KEY': 'unused-session-bridge'}
    (args.directory / 'session.json').write_text(json.dumps({
        'driver': 'isolated actor per request' if args.context_mode == 'isolated' else 'current conversation',
        'model_name': args.model_name, 'module': args.module, 'arguments': remaining,
        'context_mode': args.context_mode, 'http_model_equivalent': False,
        'isolation_enforcement': 'request-bound actor receipt' if args.context_mode == 'isolated' else 'none',
        'model_parameters_enforced': False,
        'usage_available': False, 'note': 'Agent usage counters are placeholders; actual session tokens are unknown.'}, indent=2))
    sys.argv = [args.module, *(remaining[1:] if remaining[:1] == ['--'] else remaining)]
    with patch.dict(os.environ, variables), patch.object(httpx, 'HTTPTransport', return_value=transport):
        runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
