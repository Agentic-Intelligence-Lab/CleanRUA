"""Stateless OpenAI-compatible `/v1/chat/completions` HTTP server backed by `codex exec`.

Turns local Codex CLI quota into a standard multi-threaded HTTP API for any CleanRUA agent
(Direct, CaP, Delegate, Monitor, and Memory across RoboDojo, DexJoCo, RoboClock, Franka)
without modifying any agent file:

  1. Start server:
       python -u -m scripts.codex_api_server --port 8787

  2. Point any CleanRUA run at it:
       CLEANRUA_BASE_URL=http://127.0.0.1:8787/v1 \
       CLEANRUA_API_KEY=codex-local \
       CLEANRUA_MODEL_NAME=gpt-6-astra \
       python -m cleanrua.cap_dexjoco --native-root /path/to/dexjoco --task click_mouse

Each HTTP request runs a single-turn, non-interactive `codex exec --ephemeral -s read-only`
inside an isolated temporary directory outside the repository, passing current camera frames
natively via `-i` and enforcing structured tool output via `--output-schema`. No cross-step
image history ever accumulates.
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid


def read_cpu_temp_c() -> float | None:
    best: float | None = None
    for zp in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            ztype = (zp / 'type').read_text(encoding='utf-8').strip().lower()
            if not any(k in ztype for k in ('x86_pkg', 'tcpu', 'cpu', 'coretemp', 'k10temp')):
                continue
            val = int((zp / 'temp').read_text(encoding='utf-8').strip()) / 1000.0
            if best is None or val > best:
                best = val
        except Exception:
            continue
    return best


def wait_for_cool_temp(max_temp_c: float, max_wait_s: float = 60.0) -> None:
    if max_temp_c <= 0:
        return
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        t = read_cpu_temp_c()
        if t is None or t < max_temp_c:
            return
        print(f'[codex_api] thermal pause: cpu={t:.1f}C >= {max_temp_c:.0f}C, sleeping 6s...', flush=True)
        time.sleep(6.0)


def make_cap_schema(tool_names: list[str], has_plan: bool = False, has_horizon: bool = False) -> dict:
    tool_set = set(tool_names)
    props: dict = {
        'name': {'type': 'string', 'enum': sorted(tool_set)},
        'code': {
            'type': 'string',
            'description': "Python program when name is 'run_code'; empty string otherwise.",
        },
    }
    req = ['name', 'code']
    if 'finish' in tool_set:
        props['summary'] = {
            'type': 'string',
            'description': "Completion evidence summary when name is 'finish'; empty string otherwise.",
        }
        req.append('summary')
    if 'give_up' in tool_set or 'deliberate' in tool_set:
        props['reason'] = {
            'type': 'string',
            'description': "Brief reason when name is 'give_up' or 'deliberate'; empty string otherwise.",
        }
        req.append('reason')
    if has_plan:
        props['plan'] = {
            'type': 'string',
            'description': (
                "Concise working plan (<=400 chars) for the next 1-6 fast steps when name is 'run_code'; "
                "empty string otherwise."
            ),
        }
        req.append('plan')
    if has_horizon:
        props['horizon'] = {
            'type': 'integer',
            'description': "Planned number of fast routine steps (1-6) before next replan when name is 'run_code'; 0 otherwise.",
        }
        req.append('horizon')
    return {
        'type': 'object',
        'additionalProperties': False,
        'properties': props,
        'required': req,
    }


CAP_FINISH_SCHEMA = make_cap_schema(['run_code', 'finish'])
CAP_GIVEUP_SCHEMA = make_cap_schema(['run_code', 'give_up'])

TEXT_ONLY_SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'properties': {
        'content': {'type': 'string', 'description': 'Direct text response.'},
    },
    'required': ['content'],
}


def make_generic_tool_schema(tool_names: list[str]) -> dict:
    return {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'name': {'type': 'string', 'enum': sorted(tool_names)},
            'arguments_json': {
                'type': 'string',
                'description': (
                    "Valid JSON object string matching the chosen tool's parameters schema, "
                    'e.g. \'{"targets": [{"arm": "right", "pose": [x,y,z,r,p,y]}]}\' '
                    'or \'{"status": "success", "summary": "..."}\'.'
                ),
            },
        },
        'required': ['name', 'arguments_json'],
    }


def read_codex_default_config() -> dict:
    cfg_path = Path.home() / '.codex' / 'config.toml'
    if not cfg_path.exists():
        return {}
    try:
        data = tomllib.loads(cfg_path.read_text(encoding='utf-8'))
        return {
            'model': data.get('model'),
            'model_reasoning_effort': data.get('model_reasoning_effort'),
        }
    except Exception:
        return {}


def build_prompt_and_images(body: dict, tmpdir: Path) -> tuple[str, list[Path]]:
    """Serialize OpenAI chat messages into a compact prompt and decode inline base64 images."""
    messages = body.get('messages') or []
    tools = body.get('tools') or []
    tool_choice = body.get('tool_choice')

    sections: list[str] = [
        'IMPORTANT EXECUTION MODE: You are serving a single stateless VLM API request. '
        'Do NOT invoke any shell commands or inspect external files; all instructions, state, '
        'history, tool schemas, and camera images are already provided below and attached. '
        'Respond immediately in one turn conforming to the required JSON output schema.'
    ]

    image_paths: list[Path] = []
    history_lines: list[str] = []

    for idx, msg in enumerate(messages):
        role = msg.get('role', '')
        content = msg.get('content')
        if role == 'system':
            if isinstance(content, str) and content.strip():
                sections.append(f'[SYSTEM PROMPT]\n{content}')
        elif role == 'assistant':
            if history_lines or msg.get('tool_calls'):
                if isinstance(content, str) and content.strip():
                    history_lines.append(f'Assistant text: {content}')
                for tc in msg.get('tool_calls') or []:
                    fn = tc.get('function') or {}
                    history_lines.append(f"Assistant tool call -> {fn.get('name')}({fn.get('arguments')})")
        elif role == 'tool':
            history_lines.append(f"Tool result -> {content}")
        elif role == 'user':
            if history_lines:
                sections.append('[RECENT HISTORY]\n' + '\n'.join(history_lines))
                history_lines = []
            if isinstance(content, str):
                label = '[TASK]' if idx <= 1 else '[USER]'
                sections.append(f'{label}\n{content}')
            elif isinstance(content, list):
                obs_lines: list[str] = []
                for part in content:
                    ptype = part.get('type')
                    if ptype == 'text':
                        obs_lines.append(part.get('text', ''))
                    elif ptype == 'image_url':
                        url = (part.get('image_url') or {}).get('url', '')
                        if not url.startswith('data:image/') or ';base64,' not in url:
                            raise ValueError('Only inline data:image/*;base64 URLs are supported')
                        header, encoded = url.split(',', 1)
                        fmt = header.split('/')[1].split(';')[0].lower()
                        ext = {'png': 'png', 'jpeg': 'jpg', 'jpg': 'jpg', 'webp': 'webp'}.get(fmt, 'png')
                        img_idx = len(image_paths)
                        img_file = tmpdir / f'image_{img_idx}.{ext}'
                        img_file.write_bytes(base64.b64decode(encoded))
                        image_paths.append(img_file)
                        obs_lines.append(f'  -> [Attached Image #{img_idx + 1}: {img_file.name}]')
                sections.append('[CURRENT OBSERVATION]\n' + '\n'.join(obs_lines))

    if history_lines:
        sections.append('[RECENT HISTORY]\n' + '\n'.join(history_lines))

    if tools and tool_choice != 'none':
        tool_lines = []
        for t in tools:
            fn = t.get('function') or {}
            tool_lines.append(
                f"- {fn.get('name')}: {fn.get('description', '')}\n"
                f"  parameters={json.dumps(fn.get('parameters') or {})}"
            )
        if isinstance(tool_choice, dict) and tool_choice.get('type') == 'function':
            forced = (tool_choice.get('function') or {}).get('name')
            tool_lines.append(f'\nRequired tool choice: {forced!r}')
        sections.append('[AVAILABLE TOOLS]\n' + '\n'.join(tool_lines))

    return '\n\n'.join(sections), image_paths


def run_codex_turn(
    *,
    codex_bin: str,
    codex_model: str | None,
    reasoning_effort: str | None,
    prompt: str,
    image_paths: list[Path],
    schema: dict,
    tmpdir: Path,
    timeout: float,
) -> tuple[dict, dict, str | None]:
    """Execute one `codex exec` turn and return (parsed_output, chat_usage, reasoning_text)."""
    schema_path = tmpdir / f'schema_{uuid.uuid4().hex[:8]}.json'
    out_path = tmpdir / f'out_{uuid.uuid4().hex[:8]}.json'
    schema_path.write_text(json.dumps(schema, indent=2), encoding='utf-8')

    cmd = [
        codex_bin,
        'exec',
        '--ephemeral',
        '-s', 'read-only',
        '-C', str(tmpdir),
        '--skip-git-repo-check',
        '-c', 'approval_policy="never"',
    ]
    if codex_model:
        cmd += ['-m', codex_model]
    if reasoning_effort:
        cmd += ['-c', f'model_reasoning_effort="{reasoning_effort}"']
    for img in image_paths:
        cmd += ['-i', str(img)]
    cmd += ['--output-schema', str(schema_path), '--json', '-o', str(out_path), '-']

    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()[-1200:]
        raise RuntimeError(f'codex exec exited with code {proc.returncode}: {detail}')
    if not out_path.exists():
        detail = (proc.stderr or proc.stdout or '').strip()[-1200:]
        raise RuntimeError(f'codex exec produced no output file: {detail}')

    raw_final = out_path.read_text(encoding='utf-8').strip()
    parsed = json.loads(raw_final)

    in_tok = out_tok = cached_tok = reason_tok = 0
    reasoning_chunks: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        etype = ev.get('type')
        if etype == 'turn.completed':
            u = ev.get('usage') or {}
            in_tok += int(u.get('input_tokens') or 0)
            out_tok += int(u.get('output_tokens') or 0)
            cached_tok += int(u.get('cached_input_tokens') or 0)
            reason_tok += int(u.get('reasoning_output_tokens') or 0)
        elif etype == 'item.completed':
            item = ev.get('item') or {}
            itype = item.get('type')
            txt = (item.get('text') or '').strip()
            if itype == 'reasoning' and txt:
                reasoning_chunks.append(txt)
            elif itype == 'agent_message' and txt and txt != raw_final:
                reasoning_chunks.append(txt)

    chat_usage = {
        'prompt_tokens': in_tok,
        'completion_tokens': out_tok,
        'total_tokens': in_tok + out_tok,
        'prompt_tokens_details': {'cached_tokens': cached_tok},
        'completion_tokens_details': {'reasoning_tokens': reason_tok},
    }
    reasoning_text = '\n\n'.join(reasoning_chunks) if reasoning_chunks else None
    return parsed, chat_usage, reasoning_text


class CodexAPIHandler(BaseHTTPRequestHandler):
    server_version = 'CleanRUACodexBridge/1.0'

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode('utf-8')
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        cfg = self.server.bridge_config  # type: ignore[attr-defined]
        if self.path in ('/health', '/v1/health'):
            self._send_json(200, {
                'ok': True,
                'codex_bin': cfg['codex_bin'],
                'codex_model': cfg['codex_model'] or cfg['default_cfg'].get('model') or 'codex-default',
                'default_reasoning_effort': cfg['reasoning_effort'] or cfg['default_cfg'].get('model_reasoning_effort'),
            })
            return
        if self.path.rstrip('/') == '/v1/models':
            model_id = cfg['codex_model'] or cfg['default_cfg'].get('model') or 'codex-session'
            self._send_json(200, {
                'object': 'list',
                'data': [{'id': model_id, 'object': 'model', 'owned_by': 'codex-cli'}],
            })
            return
        self._send_json(404, {'error': {'message': f'Not found: {self.path}'}})

    def do_POST(self) -> None:
        if not self.path.rstrip('/').endswith('/chat/completions'):
            self._send_json(404, {'error': {'message': f'Unsupported endpoint: {self.path}'}})
            return

        cfg = self.server.bridge_config  # type: ignore[attr-defined]
        length = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(length))
        except Exception as exc:
            self._send_json(400, {'error': {'message': f'Invalid JSON request body: {exc}'}})
            return

        start_t = time.time()
        tmpdir = Path(tempfile.mkdtemp(prefix='cleanrua_codex_'))
        sem = self.server.exec_sem  # type: ignore[attr-defined]
        sem.acquire()
        try:
            wait_for_cool_temp(cfg['max_temp_c'])
            prompt, image_paths = build_prompt_and_images(body, tmpdir)
            tools = body.get('tools') or []
            tool_choice = body.get('tool_choice')
            use_tools = bool(tools) and tool_choice != 'none'

            req_model = body.get('model') if cfg['forward_request_model'] else None
            codex_model = cfg['codex_model'] or req_model
            effort = body.get('reasoning_effort') or cfg['reasoning_effort']

            if use_tools:
                if isinstance(tool_choice, dict) and tool_choice.get('type') == 'function':
                    tool_names = [(tool_choice.get('function') or {})['name']]
                else:
                    tool_names = [t['function']['name'] for t in tools]
                tool_set = set(tool_names)
                is_cap_tools = 'run_code' in tool_set and tool_set <= {'run_code', 'finish', 'give_up', 'deliberate'}
                run_code_props = next(
                    ((t.get('function') or {}).get('parameters', {}).get('properties', {})
                     for t in tools if (t.get('function') or {}).get('name') == 'run_code'),
                    {},
                )
                has_plan = is_cap_tools and ('plan' in run_code_props)
                has_horizon = is_cap_tools and ('horizon' in run_code_props)
                schema = (
                    make_cap_schema(tool_names, has_plan=has_plan, has_horizon=has_horizon) if is_cap_tools
                    else make_generic_tool_schema(tool_names)
                )

                parsed, usage, reasoning_text = run_codex_turn(
                    codex_bin=cfg['codex_bin'],
                    codex_model=codex_model,
                    reasoning_effort=effort,
                    prompt=prompt,
                    image_paths=image_paths,
                    schema=schema,
                    tmpdir=tmpdir,
                    timeout=cfg['timeout'],
                )

                if is_cap_tools:
                    tool_name = parsed['name']
                    if tool_name == 'run_code':
                        default_hold = 'robot.hold(seconds=0.1)' if 'give_up' in tool_set else 'robot.hold(steps=1)'
                        tool_args = {'code': (parsed.get('code') or '').strip() or default_hold}
                        if has_plan and (parsed.get('plan') or '').strip():
                            tool_args['plan'] = parsed['plan'].strip()
                        if has_horizon and isinstance(parsed.get('horizon'), int) and parsed['horizon'] > 0:
                            tool_args['horizon'] = parsed['horizon']
                    elif tool_name == 'finish':
                        tool_args = {'status': 'success', 'summary': (parsed.get('summary') or '').strip() or 'Verified.'}
                    elif tool_name == 'give_up':
                        tool_args = {'reason': (parsed.get('reason') or '').strip() or 'Unable to complete.'}
                    elif tool_name == 'deliberate':
                        tool_args = {'reason': (parsed.get('reason') or '').strip() or 'Need careful deliberation.'}
                    else:
                        tool_args = {}
                else:
                    tool_name = parsed['name']
                    tool_args = None
                    try:
                        cand = json.loads(parsed.get('arguments_json') or '{}')
                        if isinstance(cand, dict):
                            tool_args = cand
                    except Exception:
                        pass
                    if tool_args is None:
                        fix_parsed, fix_usage, _ = run_codex_turn(
                            codex_bin=cfg['codex_bin'],
                            codex_model=codex_model,
                            reasoning_effort='low',
                            prompt=(
                                f'Convert this argument payload for tool `{tool_name}` into a valid JSON object string:\n'
                                f"{parsed.get('arguments_json')}"
                            ),
                            image_paths=[],
                            schema=schema,
                            tmpdir=tmpdir,
                            timeout=120.0,
                        )
                        usage['prompt_tokens'] += fix_usage['prompt_tokens']
                        usage['completion_tokens'] += fix_usage['completion_tokens']
                        usage['total_tokens'] += fix_usage['total_tokens']
                        cand = json.loads(fix_parsed.get('arguments_json') or '{}')
                        tool_args = cand if isinstance(cand, dict) else {}

                message: dict = {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [{
                        'id': f'call_{uuid.uuid4().hex[:12]}',
                        'type': 'function',
                        'function': {
                            'name': tool_name,
                            'arguments': json.dumps(tool_args),
                        },
                    }],
                }
                if reasoning_text:
                    message['reasoning_content'] = reasoning_text
                finish_reason = 'tool_calls'
            else:
                parsed, usage, reasoning_text = run_codex_turn(
                    codex_bin=cfg['codex_bin'],
                    codex_model=codex_model,
                    reasoning_effort=effort,
                    prompt=prompt,
                    image_paths=image_paths,
                    schema=TEXT_ONLY_SCHEMA,
                    tmpdir=tmpdir,
                    timeout=cfg['timeout'],
                )
                message = {
                    'role': 'assistant',
                    'content': parsed.get('content') or '',
                }
                if reasoning_text:
                    message['reasoning_content'] = reasoning_text
                finish_reason = 'stop'

            elapsed = time.time() - start_t
            reported_model = body.get('model') or codex_model or cfg['default_cfg'].get('model') or 'codex-session'
            print(
                f'[codex_api] status=200 model={reported_model} effort={effort or "default"} imgs={len(image_paths)} '
                f'tokens={usage["total_tokens"]} (cached={usage["prompt_tokens_details"]["cached_tokens"]}, '
                f'reason={usage["completion_tokens_details"]["reasoning_tokens"]}) elapsed={elapsed:.1f}s',
                flush=True,
            )
            self._send_json(200, {
                'id': f'chatcmpl-{uuid.uuid4().hex[:16]}',
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': reported_model,
                'choices': [{'index': 0, 'message': message, 'finish_reason': finish_reason}],
                'usage': usage,
            })
        except Exception as exc:
            elapsed = time.time() - start_t
            err_msg = str(exc)
            status_code = 429 if any(k in err_msg.lower() for k in ('429', 'rate limit', 'quota', 'usage limit')) else 502
            print(f'[codex_api] status={status_code} elapsed={elapsed:.1f}s error={err_msg[:400]}', flush=True)
            self._send_json(status_code, {'error': {'message': err_msg, 'type': 'codex_exec_error'}})
        finally:
            sem.release()
            shutil.rmtree(tmpdir, ignore_errors=True)

    def log_message(self, fmt: str, *args) -> None:
        return  # Keep stdout clean; structured single-line request logs are printed above.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8787)
    parser.add_argument('--codex-bin', default=shutil.which('codex') or 'codex')
    parser.add_argument('--codex-model', default=None,
                        help='explicit model passed via `codex exec -m`; defaults to ~/.codex/config.toml')
    parser.add_argument('--forward-request-model', action='store_true',
                        help='forward request `model` field to `codex exec -m` when --codex-model is unset')
    parser.add_argument('--reasoning-effort', default=None,
                        help='default reasoning effort override if omitted by request')
    parser.add_argument('--timeout', type=float, default=600.0,
                        help='per-request timeout in seconds for `codex exec`')
    parser.add_argument('--max-concurrency', type=int, default=4,
                        help='max concurrent local `codex exec` executions on this bridge')
    parser.add_argument('--max-temp-c', type=float, default=0.0,
                        help='if >0, pause briefly before launching a turn when CPU temp >= this threshold (C)')
    args = parser.parse_args()

    default_cfg = read_codex_default_config()
    server = ThreadingHTTPServer((args.host, args.port), CodexAPIHandler)
    server.bridge_config = {  # type: ignore[attr-defined]
        'codex_bin': args.codex_bin,
        'codex_model': args.codex_model,
        'forward_request_model': args.forward_request_model,
        'reasoning_effort': args.reasoning_effort,
        'timeout': args.timeout,
        'max_temp_c': args.max_temp_c,
        'default_cfg': default_cfg,
    }
    server.exec_sem = threading.Semaphore(max(1, args.max_concurrency))  # type: ignore[attr-defined]
    eff_model = args.codex_model or default_cfg.get('model') or 'codex-default'
    eff_effort = args.reasoning_effort or default_cfg.get('model_reasoning_effort') or 'default'
    print(
        f'codex_api_server listening on http://{args.host}:{args.port}/v1 '
        f'(codex_model={eff_model}, default_effort={eff_effort})',
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
