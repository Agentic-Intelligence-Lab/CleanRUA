"""Optional local transport retry proxy for the experiment's unstable model endpoint.

Source gpt.env before starting this process. Agents and model parameters stay unchanged.
Optional upstream SSE is buffered into a complete JSON response before tools execute.
No images, prompts, credentials or URLs are logged.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx


def collect_stream(response):
    """Buffer Chat Completions SSE into the JSON interface used by the unchanged agents."""
    result, choices = {}, {}
    for line in response.iter_lines():
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        chunk = json.loads(data)
        for key in ('id', 'model', 'created', 'system_fingerprint', 'usage'):
            if chunk.get(key) is not None:
                result[key] = chunk[key]
        for choice in chunk.get('choices', []):
            index = choice['index']
            target = choices.setdefault(index, {'index': index, 'message': {'role': 'assistant', 'content': None},
                                                 'finish_reason': None})
            delta = choice.get('delta', {})
            for key, value in delta.items():
                if key != 'tool_calls' and value is not None:
                    target['message'][key] = ((target['message'].get(key) or '') + value
                                              if key != 'role' else value)
            calls = target.setdefault('_calls', {})
            for call in delta.get('tool_calls', []):
                tool = calls.setdefault(call['index'], {'id': '', 'type': 'function',
                                                        'function': {'name': '', 'arguments': ''}})
                if call.get('id'):
                    tool['id'] += call['id']
                for key, value in call.get('function', {}).items():
                    tool['function'][key] += value
            if choice.get('finish_reason'):
                target['finish_reason'] = choice['finish_reason']
    if not choices or not result.get('usage'):
        raise ValueError('Incomplete model stream or missing usage')
    for choice in choices.values():
        calls = choice.pop('_calls', {})
        if calls:
            choice['message']['tool_calls'] = [calls[i] for i in sorted(calls)]
        if not choice['finish_reason']:
            raise ValueError('Model stream ended before a complete response')
    result.update(object='chat.completion', choices=[choices[i] for i in sorted(choices)])
    return httpx.Response(200, json=result)


def forward(client, body, authorization, audit, attempts=3, scope='', stream_upstream=False, network_route='direct'):
    for attempt in range(attempts):
        start = time.monotonic()
        record = {'time': time.time(), 'attempt': attempt, 'scope': scope,
                  'upstream_stream': stream_upstream, 'network_route': network_route}
        try:
            headers = {'Authorization': authorization, 'Content-Type': 'application/json'}
            if stream_upstream:
                payload = json.loads(body)
                payload.update(stream=True, stream_options={'include_usage': True})
                with client.stream('POST', 'chat/completions', json=payload, headers=headers) as incoming:
                    if incoming.status_code == 200 and 'text/event-stream' in incoming.headers.get('content-type', ''):
                        response = collect_stream(incoming)
                    else:
                        response = httpx.Response(incoming.status_code, content=incoming.read(), headers=incoming.headers)
            else:
                response = client.post('chat/completions', content=body, headers=headers)
            record['status'] = response.status_code
            try:
                record['total_tokens'] = response.json().get('usage', {}).get('total_tokens', 0) or 0
            except (ValueError, AttributeError):
                pass
            if response.status_code not in (429, 502, 503, 504):
                return response
        except httpx.TransportError as exc:
            record['error'] = type(exc).__name__
        except ValueError:
            record['error'] = 'InvalidCompletionStream'
        finally:
            record['elapsed_s'] = round(time.monotonic() - start, 3)
            with audit.open('a') as log:
                log.write(json.dumps(record) + '\n')
        if attempt + 1 < attempts:
            time.sleep(1 + attempt)
    return httpx.Response(503, json={'error': {'message': 'Upstream transport retries exhausted'}})


def handler(client, audit, stream_upstream=False, max_inflight=2, network_route='direct'):
    slots = threading.BoundedSemaphore(max_inflight)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == '/health' else 404)
            self.end_headers()

        def do_POST(self):
            if not self.path.startswith('/v1/') or not self.path.endswith('/chat/completions'):
                self.send_error(404)
                return
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 20_000_000:
                self.send_error(400)
                return
            scope = self.path[len('/v1/'):-len('/chat/completions')]
            body = self.rfile.read(length)
            with slots:
                response = forward(client, body, self.headers.get('Authorization', ''), audit,
                                   scope=scope, stream_upstream=stream_upstream, network_route=network_route)
            self.send_response(response.status_code)
            self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
            self.send_header('Content-Length', str(len(response.content)))
            self.end_headers()
            try:
                self.wfile.write(response.content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=6011)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--stream-upstream', action='store_true')
    parser.add_argument('--max-inflight', type=int, default=2)
    parser.add_argument('--transport-proxy', help='optional HTTP CONNECT proxy for an alternate network route')
    args = parser.parse_args()
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    # Keep three upstream attempts within the agents' 900-second request deadline.
    client = httpx.Client(base_url=os.environ['CLEANRUA_BASE_URL'].rstrip('/') + '/',
                          timeout=250., transport=httpx.HTTPTransport(retries=2, proxy=args.transport_proxy))
    print(f'Model transport proxy ready on 127.0.0.1:{args.port}', flush=True)
    if args.max_inflight < 1:
        raise ValueError('max-inflight must be positive')
    ThreadingHTTPServer(('127.0.0.1', args.port), handler(client, args.audit, args.stream_upstream,
                       args.max_inflight, 'http_connect' if args.transport_proxy else 'direct')).serve_forever()
