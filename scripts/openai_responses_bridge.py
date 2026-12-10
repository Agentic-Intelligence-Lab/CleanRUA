"""Run an unchanged CleanRUA agent against OpenAI's `/v1/responses` endpoint.

Official OpenAI reasoning models (such as `gpt-6-astra`) reject function tools on `/v1/chat/completions`
unless `reasoning_effort` is `'none'`, requiring `/v1/responses` instead. Wrapping `httpx.HTTPTransport`
keeps every single-file CleanRUA agent untouched while preserving tool calls, reasoning summaries and token usage.

Usage:
    python -m scripts.openai_responses_bridge --module cleanrua.cap_robodojo -- \
        --model-env OAI_MODEL_NAME --base-url-env OAI_BASE_URL --api-key-env OAI_API_KEY --task stack_bowls
"""
import argparse
import json
import runpy
import sys
from unittest.mock import patch

import httpx


def chat_to_responses_body(body: dict) -> dict:
    """Translate a CleanRUA `/chat/completions` JSON payload into an OpenAI `/responses` payload."""
    instructions_parts: list[str] = []
    items: list[dict] = []

    for msg in body.get('messages', []):
        role = msg.get('role')
        content = msg.get('content')
        if role == 'system':
            if isinstance(content, str) and content:
                instructions_parts.append(content)
        elif role == 'user':
            if isinstance(content, str):
                items.append({'role': 'user', 'content': [{'type': 'input_text', 'text': content}]})
            elif isinstance(content, list):
                parts = []
                for part in content:
                    ptype = part.get('type')
                    if ptype == 'text':
                        parts.append({'type': 'input_text', 'text': part.get('text', '')})
                    elif ptype == 'image_url':
                        img = part.get('image_url') or {}
                        parts.append({'type': 'input_image', 'image_url': img['url']})
                items.append({'role': 'user', 'content': parts})
        elif role == 'assistant':
            if isinstance(content, str) and content:
                items.append({'role': 'assistant', 'content': [{'type': 'output_text', 'text': content}]})
            for tc in msg.get('tool_calls') or []:
                fn = tc.get('function') or {}
                items.append({
                    'type': 'function_call',
                    'call_id': tc['id'],
                    'name': fn['name'],
                    'arguments': fn.get('arguments') or '{}',
                })
        elif role == 'tool':
            items.append({
                'type': 'function_call_output',
                'call_id': msg['tool_call_id'],
                'output': content if isinstance(content, str) else json.dumps(content),
            })

    out: dict = {
        'model': body['model'],
        'input': items,
        'stream': False,
    }
    if instructions_parts:
        out['instructions'] = '\n\n'.join(instructions_parts)
    if 'max_tokens' in body:
        out['max_output_tokens'] = body['max_tokens']
    if 'parallel_tool_calls' in body:
        out['parallel_tool_calls'] = body['parallel_tool_calls']
    if 'tools' in body:
        out['tools'] = [
            {
                'type': 'function',
                'name': t['function']['name'],
                'description': t['function'].get('description') or '',
                'parameters': t['function'].get('parameters') or {'type': 'object', 'properties': {}},
            }
            for t in body['tools']
        ]
    if 'tool_choice' in body:
        choice = body['tool_choice']
        if isinstance(choice, dict) and choice.get('type') == 'function':
            out['tool_choice'] = {'type': 'function', 'name': choice['function']['name']}
        else:
            out['tool_choice'] = choice

    reasoning: dict = {'summary': 'auto'}
    if body.get('reasoning_effort'):
        reasoning['effort'] = body['reasoning_effort']
    out['reasoning'] = reasoning
    return out


def responses_to_chat_reply(data: dict) -> dict:
    """Translate an OpenAI `/responses` JSON reply back into `/chat/completions` shape."""
    reasoning_chunks: list[str] = []
    text_chunks: list[str] = []
    tool_calls: list[dict] = []

    for item in data.get('output') or []:
        itype = item.get('type')
        if itype == 'reasoning':
            for s in item.get('summary') or []:
                txt = s.get('text') if isinstance(s, dict) else str(s)
                if txt and txt.strip():
                    reasoning_chunks.append(txt.strip())
        elif itype == 'message':
            for part in item.get('content') or []:
                if part.get('type') in ('output_text', 'text') and part.get('text'):
                    text_chunks.append(part['text'])
        elif itype == 'function_call':
            tool_calls.append({
                'id': item.get('call_id') or item.get('id') or 'call_0',
                'type': 'function',
                'function': {
                    'name': item['name'],
                    'arguments': item.get('arguments') or '{}',
                },
            })

    message: dict = {
        'role': 'assistant',
        'content': '\n'.join(text_chunks) if text_chunks else None,
    }
    if reasoning_chunks:
        message['reasoning_content'] = '\n\n'.join(reasoning_chunks)
    if tool_calls:
        message['tool_calls'] = tool_calls

    finish_reason = 'tool_calls' if tool_calls else 'stop'
    if data.get('status') == 'incomplete':
        reason = (data.get('incomplete_details') or {}).get('reason')
        if reason == 'max_output_tokens':
            finish_reason = 'length'

    usage = data.get('usage') or {}
    in_details = usage.get('input_tokens_details') or {}
    out_details = usage.get('output_tokens_details') or {}
    chat_usage = {
        'prompt_tokens': usage.get('input_tokens') or 0,
        'completion_tokens': usage.get('output_tokens') or 0,
        'total_tokens': usage.get('total_tokens') or 0,
        'prompt_tokens_details': {'cached_tokens': in_details.get('cached_tokens') or 0},
        'completion_tokens_details': {'reasoning_tokens': out_details.get('reasoning_tokens') or 0},
    }
    return {
        'id': data.get('id'),
        'model': data.get('model'),
        'choices': [{'index': 0, 'message': message, 'finish_reason': finish_reason}],
        'usage': chat_usage,
    }


class OpenAIResponsesTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport):
        self.inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == 'POST' and request.url.path.endswith('/chat/completions'):
            new_path = request.url.path[:-len('/chat/completions')] + '/responses'
            body = json.loads(request.content)
            payload = json.dumps(chat_to_responses_body(body)).encode('utf-8')
            headers = [(k, v) for k, v in request.headers.raw if k.lower() != b'content-length']
            headers.append((b'content-length', str(len(payload)).encode('ascii')))
            req = httpx.Request(
                method='POST',
                url=request.url.copy_with(path=new_path),
                headers=headers,
                content=payload,
                extensions=request.extensions,
            )
            resp = self.inner.handle_request(req)
            raw_bytes = resp.read()
            if resp.status_code == 200:
                translated = json.dumps(responses_to_chat_reply(json.loads(raw_bytes))).encode('utf-8')
                out_headers = [(k, v) for k, v in resp.headers.raw
                               if k.lower() not in (b'content-length', b'content-encoding', b'transfer-encoding')]
                out_headers.append((b'content-length', str(len(translated)).encode('ascii')))
                return httpx.Response(200, headers=out_headers, content=translated, request=request)
            return httpx.Response(resp.status_code, headers=resp.headers, content=raw_bytes, request=request)
        return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module', required=True)
    parser.add_argument('--api-key-stdin', default=None,
                        help='environment variable name to populate with one line read from stdin')
    args, remaining = parser.parse_known_args()
    if args.api_key_stdin:
        import os
        os.environ[args.api_key_stdin] = sys.stdin.readline().strip()
    real_http_transport = httpx.HTTPTransport

    def make_transport(*t_args, **t_kwargs):
        return OpenAIResponsesTransport(real_http_transport(*t_args, **t_kwargs))

    sys.argv = [args.module, *(remaining[1:] if remaining[:1] == ['--'] else remaining)]
    with patch.object(httpx, 'HTTPTransport', side_effect=make_transport):
        runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
