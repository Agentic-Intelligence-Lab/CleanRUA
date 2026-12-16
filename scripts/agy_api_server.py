"""Stateless OpenAI-compatible `/v1/chat/completions` HTTP server backed by `agy --print`.

Turns Antigravity CLI subscription models (e.g. `claude-opus-5-5-high`, `gemini-4-hydrogen-high`)
into a stateless multi-threaded HTTP API for any CleanRUA paradigm (Direct, CaP, Delegate,
Monitor, and Memory across RoboDojo, DexJoCo, RoboClock) with real token usage reporting and
zero-retry fast stop (`HTTP 402`) on weekly quota exhaustion.
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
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
        print(f'[agy_api] thermal pause: cpu={t:.1f}C >= {max_temp_c:.0f}C, sleeping 6s...', flush=True)
        time.sleep(6.0)


def make_cap_schema(tool_names: list[str], has_plan: bool = False, has_horizon: bool = False) -> dict:
    tool_set = set(tool_names)
    ordered = [t for t in ('run_code', 'deliberate', 'finish', 'give_up') if t in tool_set] + sorted(
        tool_set - {'run_code', 'deliberate', 'finish', 'give_up'}
    )
    props: dict = {
        'name': {'type': 'string', 'enum': ordered},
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


_EFFORT_SUFFIXES = ('-low', '-medium', '-high', '-xhigh')


def resolve_agy_model(base_model: str, reasoning_effort: str | None) -> str:
    """Map an OpenAI `reasoning_effort` value onto the corresponding Antigravity model ID."""
    if not reasoning_effort:
        return base_model
    eff = str(reasoning_effort).strip().lower()
    if eff not in ('low', 'medium', 'high', 'xhigh'):
        return base_model
    stem = base_model
    for suf in _EFFORT_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
            break
    if eff == 'xhigh' and (stem.startswith('claude-') or stem == 'gemini-4-carbon'):
        eff = 'high'
    return f'{stem}-{eff}'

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


def query_agy_quota(agy_bin: str, quota_family: str, five_hour_reserve_pct: int = 0) -> dict:
    """Run `agy usage` and parse remaining weekly and 5-hour limits for `quota_family`."""
    out = {
        'checked_at': time.time(),
        'family': quota_family,
        'weekly_pct': None,
        'weekly_reset': None,
        'five_hour_pct': None,
        'five_hour_reset': None,
        'weekly_exhausted': False,
        'five_hour_exhausted': False,
    }
    try:
        proc = subprocess.run([agy_bin, 'usage'], capture_output=True, text=True, timeout=30.0)
        text = (proc.stdout or '') + '\n' + (proc.stderr or '')
        for raw_line in text.splitlines():
            parts = [p.strip() for p in raw_line.split('\t') if p.strip()]
            if len(parts) < 3 or parts[0].lower() != quota_family.lower():
                continue
            m = re.match(r'(\d+)%', parts[2])
            pct = int(m.group(1)) if m else None
            reset_ts = parts[3] if len(parts) >= 4 else None
            if 'weekly' in parts[1].lower():
                out['weekly_pct'] = pct
                out['weekly_reset'] = reset_ts
            elif 'five hour' in parts[1].lower() or '5 hour' in parts[1].lower():
                out['five_hour_pct'] = pct
                out['five_hour_reset'] = reset_ts
        if out['weekly_pct'] is not None and out['weekly_pct'] <= 0:
            out['weekly_exhausted'] = True
        reserve = five_hour_reserve_pct if (out['weekly_pct'] is None or out['weekly_pct'] > five_hour_reserve_pct) else 0
        if out['five_hour_pct'] is not None and out['five_hour_pct'] <= reserve:
            out['five_hour_exhausted'] = True
    except Exception as exc:
        out['error'] = str(exc)
    return out


def build_prompt_and_images(body: dict, img_dir: Path) -> tuple[str, list[Path]]:
    """Serialize OpenAI chat messages into a compact prompt and decode inline base64 images."""
    messages = body.get('messages') or []
    tools = body.get('tools') or []
    tool_choice = body.get('tool_choice')

    image_paths: list[Path] = []
    body_sections: list[str] = []
    history_lines: list[str] = []

    for idx, msg in enumerate(messages):
        role = msg.get('role', '')
        content = msg.get('content')
        if role == 'system':
            if isinstance(content, str) and content.strip():
                body_sections.append(f'[SYSTEM PROMPT]\n{content}')
        elif role == 'assistant':
            if history_lines or msg.get('tool_calls'):
                if isinstance(content, str) and content.strip():
                    history_lines.append(f'Assistant text: {content}')
                for tc in msg.get('tool_calls') or []:
                    fn = tc.get('function') or {}
                    history_lines.append(f"Assistant tool call -> {fn.get('name')}({fn.get('arguments')})")
        elif role == 'tool':
            history_lines.append(f'Tool result -> {content}')
        elif role == 'user':
            if history_lines:
                body_sections.append('[RECENT HISTORY]\n' + '\n'.join(history_lines))
                history_lines = []
            if isinstance(content, str):
                label = '[TASK]' if idx <= 1 else '[USER]'
                body_sections.append(f'{label}\n{content}')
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
                        img_file = img_dir / f'image_{img_idx}.{ext}'
                        img_file.write_bytes(base64.b64decode(encoded))
                        image_paths.append(img_file)
                        obs_lines.append(f'  -> Image file: {img_file}')
                body_sections.append('[CURRENT OBSERVATION]\n' + '\n'.join(obs_lines))

    if history_lines:
        body_sections.append('[RECENT HISTORY]\n' + '\n'.join(history_lines))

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
        body_sections.append('[AVAILABLE TOOLS]\n' + '\n'.join(tool_lines))

    if image_paths:
        img_list = '\n'.join(str(p) for p in image_paths)
        header_note = (
            'IMPORTANT EXECUTION MODE: You are serving a single stateless VLM API request. '
            'Call `read_file` in parallel on ALL current image files listed below in Turn 1 '
            '(do NOT invoke shell commands or read any other files), then immediately produce your '
            'final JSON response conforming to the required output schema.'
        )
        body_sections.append(f'[CURRENT IMAGES TO VIEW WITH read_file]\n{img_list}')
    else:
        header_note = (
            'IMPORTANT EXECUTION MODE: You are serving a single stateless API request with NO images. '
            'Do NOT call any tools; respond immediately in one turn conforming to the required JSON output schema.'
        )

    return '\n\n'.join([header_note, *body_sections]), image_paths


def run_agy_turn(
    *,
    agy_bin: str,
    agy_model: str,
    prompt: str,
    schema: dict,
    img_dir: Path,
    meta_dir: Path,
    timeout: float,
    clean_ephemeral: bool,
) -> tuple[dict, dict, str | None]:
    """Execute one `agy --print` turn and return (parsed_output, chat_usage, reasoning_text)."""
    schema_path = meta_dir / f'schema_{uuid.uuid4().hex[:8]}.json'
    schema_path.write_text(json.dumps(schema, indent=2), encoding='utf-8')

    cmd = [
        agy_bin,
        '--model', agy_model,
        '--add-dir', str(img_dir),
        '--dangerously-skip-permissions',
        '--disable-slash-commands',
        '--output-format', 'json',
        '--json-schema', str(schema_path),
        f'--print={prompt}',
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(img_dir),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()[-1200:]
        raise RuntimeError(f'agy --print exited with code {proc.returncode}: {detail}')

    raw_stdout = (proc.stdout or '').strip()
    try:
        envelope = json.loads(raw_stdout)
    except Exception:
        # In case extra lines preceded the JSON object, parse the last JSON line.
        lines = [ln.strip() for ln in raw_stdout.splitlines() if ln.strip().startswith('{')]
        if not lines:
            raise RuntimeError(f'agy --print returned non-JSON output: {raw_stdout[-800:]}')
        envelope = json.loads(lines[-1])

    conv_id = envelope.get('conversation_id')
    if clean_ephemeral and isinstance(conv_id, str) and conv_id:
        subprocess.Popen(
            [agy_bin, 'conversations', 'clean', '--yes', conv_id],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    if envelope.get('status') != 'SUCCESS' or 'structured_output' not in envelope:
        raise RuntimeError(f'agy --print unsuccessful envelope: {json.dumps(envelope)[:1000]}')

    parsed = envelope['structured_output']
    u = envelope.get('usage') or {}
    in_tok = int(u.get('input_tokens') or 0)
    out_tok = int(u.get('output_tokens') or 0)
    think_tok = int(u.get('thinking_tokens') or 0)
    cache_tok = int(u.get('cache_read_tokens') or 0)
    tot_tok = int(u.get('total_tokens') or (in_tok + out_tok + think_tok))

    chat_usage = {
        'prompt_tokens': in_tok,
        'completion_tokens': out_tok + think_tok,
        'total_tokens': tot_tok,
        'prompt_tokens_details': {'cached_tokens': cache_tok},
        'completion_tokens_details': {'reasoning_tokens': think_tok},
    }
    resp_txt = (envelope.get('response') or '').strip()
    return parsed, chat_usage, (resp_txt or None)


def _unwrap_embedded_tool_json(
    tool_name: str,
    tool_args: dict,
    allowed_tools: set[str],
    *,
    is_cap_finish: bool = False,
    is_cap_giveup: bool = False,
) -> tuple[str, dict]:
    """Recover intended tool call if `agy --print --json-schema` coerced raw JSON into finish/give_up summary."""
    if tool_name not in ('finish', 'give_up'):
        return tool_name, tool_args
    raw_txt = str(tool_args.get('summary') or tool_args.get('reason') or '').strip()
    if raw_txt.startswith('```'):
        raw_txt = re.sub(r'^```[a-zA-Z0-9_-]*\s*', '', raw_txt)
        raw_txt = re.sub(r'\s*```$', '', raw_txt).strip()
    if not raw_txt.startswith('{'):
        if (is_cap_finish or is_cap_giveup) and 'run_code' in allowed_tools and 'robot.' in raw_txt:
            print(f'[agy_api] unwrapped coerced {tool_name} python -> run_code ({len(raw_txt)} chars)', flush=True)
            return 'run_code', {'code': raw_txt}
        return tool_name, tool_args
    try:
        inner = json.loads(raw_txt)
    except Exception:
        return tool_name, tool_args
    if not isinstance(inner, dict):
        return tool_name, tool_args
    inner_name = inner.get('tool') or inner.get('name')
    inner_args = inner.get('arguments') if isinstance(inner.get('arguments'), dict) else None
    if not isinstance(inner_name, str) or inner_name not in allowed_tools:
        return tool_name, tool_args
    if inner_name == 'run_code' and (is_cap_finish or is_cap_giveup):
        code = (inner_args or {}).get('code') or inner.get('code') or ''
        if isinstance(code, str) and code.strip():
            print(f'[agy_api] unwrapped coerced {tool_name} -> run_code ({len(code)} chars)', flush=True)
            return 'run_code', {'code': code.strip()}
    if inner_name == tool_name and inner_args is not None:
        return tool_name, inner_args
    if inner_name != tool_name and inner_args is not None:
        print(f'[agy_api] unwrapped coerced {tool_name} -> {inner_name}', flush=True)
        return inner_name, inner_args
    return tool_name, tool_args


class AgyAPIHandler(BaseHTTPRequestHandler):
    server_version = 'CleanRUAAgyBridge/1.0'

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

    def _refresh_quota(self, force: bool = False) -> dict:
        srv = self.server  # type: ignore[attr-defined]
        cfg = srv.bridge_config
        with srv.quota_lock:
            now = time.time()
            should_check = (
                force
                or srv.quota_state is None
                or (srv.request_count % 5 == 0 and now - srv.quota_state.get('checked_at', 0) > 25.0)
            )
            if should_check:
                latest = query_agy_quota(cfg['agy_bin'], cfg['quota_family'], cfg['five_hour_reserve_pct'])
                if srv.quota_state and srv.quota_state.get('weekly_exhausted'):
                    latest['weekly_exhausted'] = True
                srv.quota_state = latest
            return dict(srv.quota_state)

    def do_GET(self) -> None:
        srv = self.server  # type: ignore[attr-defined]
        cfg = srv.bridge_config
        if self.path in ('/health', '/v1/health'):
            q = self._refresh_quota(force=False)
            self._send_json(200, {
                'ok': True,
                'agy_model': cfg['agy_model'],
                'quota_family': cfg['quota_family'],
                'request_count': srv.request_count,
                'quota': q,
            })
            return
        if self.path in ('/quota', '/v1/quota'):
            q = self._refresh_quota(force=True)
            self._send_json(200, q)
            return
        self._send_json(404, {'error': {'message': f'Not found: {self.path}'}})

    def do_POST(self) -> None:
        if not self.path.rstrip('/').endswith('/chat/completions'):
            self._send_json(404, {'error': {'message': f'Unsupported endpoint: {self.path}'}})
            return

        srv = self.server  # type: ignore[attr-defined]
        cfg = srv.bridge_config
        length = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(length))
        except Exception as exc:
            self._send_json(400, {'error': {'message': f'Invalid JSON request body: {exc}'}})
            return

        with srv.quota_lock:
            srv.request_count += 1
        q = self._refresh_quota(force=False)
        if q.get('weekly_exhausted'):
            msg = f"WEEKLY_QUOTA_EXHAUSTED ({cfg['quota_family']}): weekly={q.get('weekly_pct')}% reset={q.get('weekly_reset')}"
            print(f'[agy_api] status=402 {msg}', flush=True)
            self._send_json(402, {'error': {'message': msg, 'type': 'weekly_quota_exhausted'}})
            return

        start_t = time.time()
        img_dir = Path(tempfile.mkdtemp(prefix='cleanrua_agy_img_'))
        meta_dir = Path(tempfile.mkdtemp(prefix='cleanrua_agy_meta_'))
        sem = srv.exec_sem
        sem.acquire()
        try:
            wait_for_cool_temp(cfg['max_temp_c'])
            prompt, image_paths = build_prompt_and_images(body, img_dir)
            tools = body.get('tools') or []
            tool_choice = body.get('tool_choice')
            use_tools = bool(tools) and tool_choice != 'none'
            req_effort = body.get('reasoning_effort')
            effective_model = resolve_agy_model(cfg['agy_model'], req_effort)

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

                parsed, usage, reasoning_text = run_agy_turn(
                    agy_bin=cfg['agy_bin'],
                    agy_model=effective_model,
                    prompt=prompt,
                    schema=schema,
                    img_dir=img_dir,
                    meta_dir=meta_dir,
                    timeout=cfg['timeout'],
                    clean_ephemeral=cfg['clean_ephemeral'],
                )

                if is_cap_tools:
                    tool_name = parsed['name']
                    raw_code = (parsed.get('code') or '').strip()
                    if tool_name in ('finish', 'give_up') and raw_code and 'robot.' in raw_code:
                        print(f'[agy_api] recovered coerced {tool_name} with code -> run_code ({len(raw_code)} chars)', flush=True)
                        tool_name = 'run_code'
                    if tool_name == 'run_code':
                        default_hold = 'robot.hold(seconds=0.1)' if 'give_up' in tool_set else 'robot.hold(steps=1)'
                        tool_args = {'code': raw_code or default_hold}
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
                    tool_name, tool_args = _unwrap_embedded_tool_json(
                        tool_name, tool_args, tool_set,
                        is_cap_finish='finish' in tool_set,
                        is_cap_giveup='give_up' in tool_set,
                    )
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
                        fix_parsed, fix_usage, _ = run_agy_turn(
                            agy_bin=cfg['agy_bin'],
                            agy_model=resolve_agy_model(cfg['agy_model'], 'low'),
                            prompt=(
                                f'Convert this argument payload for tool `{tool_name}` into a valid JSON object string:\n'
                                f"{parsed.get('arguments_json')}"
                            ),
                            schema=schema,
                            img_dir=meta_dir,
                            meta_dir=meta_dir,
                            timeout=120.0,
                            clean_ephemeral=cfg['clean_ephemeral'],
                        )
                        usage['prompt_tokens'] += fix_usage['prompt_tokens']
                        usage['completion_tokens'] += fix_usage['completion_tokens']
                        usage['total_tokens'] += fix_usage['total_tokens']
                        cand = json.loads(fix_parsed.get('arguments_json') or '{}')
                        tool_args = cand if isinstance(cand, dict) else {}
                    tool_name, tool_args = _unwrap_embedded_tool_json(tool_name, tool_args, tool_set)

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
                parsed, usage, reasoning_text = run_agy_turn(
                    agy_bin=cfg['agy_bin'],
                    agy_model=effective_model,
                    prompt=prompt,
                    schema=TEXT_ONLY_SCHEMA,
                    img_dir=img_dir,
                    meta_dir=meta_dir,
                    timeout=cfg['timeout'],
                    clean_ephemeral=cfg['clean_ephemeral'],
                )
                message = {
                    'role': 'assistant',
                    'content': parsed.get('content') or '',
                }
                if reasoning_text:
                    message['reasoning_content'] = reasoning_text
                finish_reason = 'stop'

            elapsed = time.time() - start_t
            reported_model = body.get('model') or effective_model
            print(
                f'[agy_api] status=200 model={reported_model} ({effective_model}) effort={req_effort or "default"} '
                f'imgs={len(image_paths)} tokens={usage["total_tokens"]} '
                f'(cached={usage["prompt_tokens_details"]["cached_tokens"]}, '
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
            q_after = self._refresh_quota(force=True)
            if q_after.get('weekly_exhausted') or 'weekly limit' in err_msg.lower():
                with srv.quota_lock:
                    if srv.quota_state:
                        srv.quota_state['weekly_exhausted'] = True
                status_code = 402
                err_msg = (
                    f"WEEKLY_QUOTA_EXHAUSTED ({cfg['quota_family']}): "
                    f"weekly={q_after.get('weekly_pct')}% reset={q_after.get('weekly_reset')} | {err_msg}"
                )
            elif q_after.get('five_hour_exhausted') or any(
                k in err_msg.lower() for k in ('429', 'rate limit', 'quota', 'resource_exhausted', 'five hour')
            ):
                status_code = 429
                err_msg = (
                    f"FIVE_HOUR_OR_RATE_LIMIT ({cfg['quota_family']}): "
                    f"5h={q_after.get('five_hour_pct')}% reset={q_after.get('five_hour_reset')} "
                    f"weekly={q_after.get('weekly_pct')}% | {err_msg}"
                )
            else:
                status_code = 502
            print(f'[agy_api] status={status_code} elapsed={elapsed:.1f}s error={err_msg[:400]}', flush=True)
            self._send_json(status_code, {'error': {'message': err_msg, 'type': 'agy_print_error'}})
        finally:
            sem.release()
            shutil.rmtree(img_dir, ignore_errors=True)
            shutil.rmtree(meta_dir, ignore_errors=True)

    def log_message(self, fmt: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--agy-bin', default=shutil.which('agy') or 'agy')
    parser.add_argument('--agy-model', required=True,
                        help='Antigravity model ID, e.g. claude-opus-5-5-high or gemini-4-hydrogen-high')
    parser.add_argument('--quota-family', default='Claude and GPT models',
                        help='Quota row label in `agy usage` ("Claude and GPT models" or "Gemini Models")')
    parser.add_argument('--timeout', type=float, default=600.0)
    parser.add_argument('--max-concurrency', type=int, default=2,
                        help='Max concurrent local `agy --print` executions on this bridge')
    parser.add_argument('--max-temp-c', type=float, default=0.0,
                        help='If >0, pause briefly before launching a turn when CPU temp >= this threshold (C)')
    parser.add_argument('--five-hour-reserve-pct', type=int, default=0,
                        help='Pause launching new episodes when 5h quota <= reserve% (while weekly > reserve%) so in-flight episodes finish cleanly')
    parser.add_argument('--no-clean-ephemeral', action='store_true')
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), AgyAPIHandler)
    server.bridge_config = {  # type: ignore[attr-defined]
        'agy_bin': args.agy_bin,
        'agy_model': args.agy_model,
        'quota_family': args.quota_family,
        'timeout': args.timeout,
        'max_temp_c': args.max_temp_c,
        'five_hour_reserve_pct': args.five_hour_reserve_pct,
        'clean_ephemeral': not args.no_clean_ephemeral,
    }
    server.exec_sem = threading.Semaphore(max(1, args.max_concurrency))  # type: ignore[attr-defined]
    server.quota_lock = threading.Lock()  # type: ignore[attr-defined]
    server.request_count = 0  # type: ignore[attr-defined]
    server.quota_state = query_agy_quota(args.agy_bin, args.quota_family, args.five_hour_reserve_pct)  # type: ignore[attr-defined]
    print(
        f'agy_api_server listening on http://{args.host}:{args.port}/v1 '
        f'(agy_model={args.agy_model}, quota={server.quota_state})',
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
