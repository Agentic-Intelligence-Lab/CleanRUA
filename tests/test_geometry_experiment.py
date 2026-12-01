"""CPU checks of the external service protocol and experimental budget/resume safeguards."""
import base64
import io
import json
import tempfile
import threading
import unittest
from collections import Counter
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import numpy as np
from PIL import Image

from scripts.geometry.depth_server import handler, predict_depth
from scripts.geometry.model_proxy import collect_stream, forward
from scripts.geometry.run_experiment import archive_error, plan, ready_for_full, result, smoke_ok, used_tokens


class ExperimentTest(unittest.TestCase):
    def test_stream_transport_reassembles_tool_arguments_content_and_usage(self):
        chunks = [
            {'id': 'sample', 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'Check ',
                'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': 'point', 'arguments': '{"u":'}}]}}]},
            {'choices': [{'index': 0, 'delta': {'content': 'geometry.',
                'tool_calls': [{'index': 0, 'function': {'arguments': '123}'}}]}, 'finish_reason': 'tool_calls'}]},
            {'choices': [], 'usage': {'total_tokens': 123, 'prompt_tokens': 100, 'completion_tokens': 23}}]
        text = ': keepalive\n\n' + '\n\n'.join('data: ' + json.dumps(c) for c in chunks) + '\n\ndata: [DONE]\n'
        result = collect_stream(httpx.Response(200, text=text)).json()
        self.assertEqual(result['usage']['total_tokens'], 123)
        message = result['choices'][0]['message']
        self.assertEqual(message['content'], 'Check geometry.')
        self.assertEqual(message['tool_calls'], [{'id': 'call_1', 'type': 'function',
                         'function': {'name': 'point', 'arguments': '{"u":123}'}}])
        with self.assertRaises(ValueError):
            collect_stream(httpx.Response(200, text='data: {"choices":[]}\n\ndata: [DONE]\n'))

    def test_model_transport_retry_preserves_payload_and_never_logs_prompts_or_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = Path(directory) / 'audit.jsonl'
            body = b'{"model":"gpt-6-astra","messages":[{"content":"private prompt"}]}'
            reply = httpx.Response(200, json={'choices': [{'message': {'tool_calls': []}}], 'usage': {'total_tokens': 123}})
            client = mock.Mock()
            client.post.side_effect = [httpx.RemoteProtocolError('private transport detail'), reply]
            with mock.patch('scripts.geometry.model_proxy.time.sleep'):
                actual = forward(client, body, 'Bearer private credential', audit)
            self.assertIs(actual, reply)
            self.assertEqual(client.post.call_count, 2)
            self.assertEqual(client.post.call_args.kwargs['content'], body)
            self.assertEqual(client.post.call_args.kwargs['headers']['Authorization'], 'Bearer private credential')
            self.assertNotIn('private', audit.read_text())

    def test_model_transport_retry_is_bounded_and_keeps_real_request_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = Path(directory) / 'audit.jsonl'
            client = mock.Mock()
            client.post.side_effect = httpx.ReadTimeout('private detail')
            with mock.patch('scripts.geometry.model_proxy.time.sleep'):
                self.assertEqual(forward(client, b'{}', '', audit).status_code, 503)
            self.assertEqual(client.post.call_count, 3)
            client.reset_mock(side_effect=True)
            reply = httpx.Response(400, json={'error': 'invalid arguments'})
            client.post.return_value = reply
            self.assertIs(forward(client, b'{}', '', audit), reply)
            self.assertEqual(client.post.call_count, 1)

    def test_depth_pro_receives_tensor_focal_length_and_returns_independent_metric_array(self):
        import torch
        value = torch.zeros((3, 3, 4))
        depth = torch.full((3, 4), 1.25)

        def infer(image, f_px):
            self.assertIs(image, value)
            self.assertIsInstance(f_px, torch.Tensor)
            self.assertEqual(f_px.device, image.device)
            self.assertEqual(f_px.item(), 100.)
            return {'depth': depth}

        result = predict_depth(SimpleNamespace(infer=infer), lambda image: value, object(), 100.)
        np.testing.assert_allclose(result, 1.25)
        self.assertEqual(result.dtype, np.float32)
        result[:] = 2.
        self.assertTrue(torch.all(depth == 1.25))

    def test_matrix_has_exactly_the_requested_conditions_and_reuses_smoke_episodes(self):
        jobs = plan()
        self.assertEqual(len(jobs), 44)
        self.assertEqual(len({job['id'] for job in jobs}), 44)
        self.assertEqual(sum(job['smoke'] for job in jobs), 12)
        counts = Counter((job['benchmark'], job['family'], job['source']) for job in jobs)
        self.assertTrue(all(n == (3 if key[0] == 'robodojo' else 5) for key, n in counts.items()))
        self.assertEqual({job['seed'] for job in jobs if job['benchmark'] == 'robodojo'}, {0})
        self.assertEqual({job['seed'] for job in jobs if job['benchmark'] == 'dexjoco'}, set(range(5)))

    def test_full_expansion_waits_for_all_four_smokes_of_that_algorithm_family(self):
        job = next(j for j in plan() if j['family'] == 'cap' and not j['smoke'])
        with mock.patch('scripts.geometry.run_experiment.smoke_ok',
                        side_effect=lambda root, smoke: smoke['source'] != 'predicted'):
            self.assertFalse(ready_for_full(Path('/unused'), job))
        with mock.patch('scripts.geometry.run_experiment.smoke_ok', return_value=True) as check:
            self.assertTrue(ready_for_full(Path('/unused'), job))
            self.assertEqual({(c.args[1]['benchmark'], c.args[1]['family']) for c in check.call_args_list},
                             {('robodojo', 'cap')})
            self.assertEqual(check.call_count, 4)

    def test_usage_counts_crashes_and_results_without_double_counting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'jobs/one/run'
            run.mkdir(parents=True)
            (run / 'trajectory.jsonl').write_text('{"event":"action","total_tokens":200}\n'
                                                 '{"event":"action","total_tokens":400}\n{"incomplete":')
            self.assertEqual(used_tokens(root), 400)
            (run / 'result.json').write_text('{"total_tokens":400}')
            self.assertEqual(used_tokens(root), 400)
            second = root / 'jobs/two/run'
            second.mkdir(parents=True)
            (second / 'result.json').write_text('{"total_tokens":150}')
            self.assertEqual(used_tokens(root), 550)

    def test_proxy_usage_counts_undelivered_responses_without_double_counting_agent_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'jobs/one/run'
            run.mkdir(parents=True)
            (run / 'result.json').write_text('{"total_tokens":1000}')
            (root / 'proxy_offsets').mkdir()
            (root / 'proxy_offsets/one.json').write_text('{"tokens_before_proxy":400}')
            (root / 'provider_requests.jsonl').write_text('{"scope":"one","total_tokens":600}\n')
            self.assertEqual(used_tokens(root), 1000)
            with (root / 'provider_requests.jsonl').open('a') as stream:
                stream.write('{"scope":"one","total_tokens":200}\n')  # Response never reached the killed agent.
            self.assertEqual(used_tokens(root), 1200)
            self.assertEqual(used_tokens(root, 'one'), 1200)

    def test_pilot_episode_costs_remain_in_the_shared_budget_after_a_prompt_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = root / 'pilot_attempts/one/run'
            pilot.mkdir(parents=True)
            (pilot / 'result.json').write_text('{"total_tokens":300}')
            final = root / 'jobs/one/run'
            final.mkdir(parents=True)
            (final / 'result.json').write_text('{"total_tokens":600}')
            self.assertEqual(used_tokens(root), 900)
            self.assertEqual(used_tokens(root, 'one'), 900)

    def test_smoke_requires_a_real_geometry_result_and_the_expected_model(self):
        job = next(job for job in plan() if job['source'] == 'sim')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'jobs' / job['id'] / 'run'
            run.mkdir(parents=True)
            outcome = {'model': 'gpt-6-astra', 'stop_reason': 'native_truncated'}
            (run / 'result.json').write_text(json.dumps(outcome))
            (run / 'trajectory.jsonl').write_text('{}\n')
            self.assertFalse(smoke_ok(root, job))
            (run / 'trajectory.jsonl').write_text(json.dumps({'feedback': {'geometry_results': [
                {'name': 'point', 'result': [.1, .2, .8]}]}}) + '\n')
            self.assertTrue(smoke_ok(root, job))
            outcome['model'] = 'other'
            (run / 'result.json').write_text(json.dumps(outcome))
            self.assertFalse(smoke_ok(root, job))

    def test_archived_infrastructure_attempt_retains_usage_and_is_not_a_task_failure(self):
        job = plan()[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'jobs' / job['id'] / 'first'
            run.mkdir(parents=True)
            outcome = {'stop_reason': 'model_error: RemoteProtocolError', 'total_tokens': 400}
            (run / 'result.json').write_text(json.dumps(outcome))
            (run / 'trajectory.jsonl').write_text('{"total_tokens":400}\n')
            self.assertTrue(archive_error(root, job))
            self.assertIsNone(result(root, job))
            self.assertEqual(used_tokens(root), 400)
            self.assertEqual(used_tokens(root, job['id']), 400)
            run = root / 'jobs' / job['id'] / 'second'
            run.mkdir(parents=True)
            outcome = {'stop_reason': 'native_truncated', 'total_tokens': 600}
            (run / 'result.json').write_text(json.dumps(outcome))
            self.assertFalse(archive_error(root, job))  # Real negative outcomes must remain in the experiment.
            self.assertEqual(used_tokens(root), 1000)
            self.assertEqual(result(root, job), outcome)

    def test_smoke_accepts_valid_triangulation_and_explicit_plane_intersection(self):
        job = next(job for job in plan() if job['source'] == 'none')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'jobs' / job['id'] / 'run'
            run.mkdir(parents=True)
            (run / 'result.json').write_text(json.dumps({'model': 'gpt-6-astra', 'stop_reason': 'native_truncated'}))
            for name, value in [('triangulate', {'point': [.1, .2, .8], 'ray_error_m': .001}),
                                ('point_at_height', [.1, .2, .8])]:
                (run / 'trajectory.jsonl').write_text(json.dumps({'feedback': {'geometry_results': [
                    {'name': name, 'result': value}]}}) + '\n')
                self.assertTrue(smoke_ok(root, job))
    def test_external_http_adapter_accepts_rgb_and_k_and_rejects_bad_requests(self):
        calls = []

        def predict(image, focal):
            calls.append((image.size, focal))
            return np.full((image.height, image.width), 1.25, np.float32)

        server = HTTPServer(('127.0.0.1', 0), handler(predict))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            png = io.BytesIO()
            Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(png, format='PNG')
            request = {'rgb_png_base64': base64.b64encode(png.getvalue()).decode(),
                       'intrinsic_K': [[100., 0., 2.], [0., 100., 1.5], [0., 0., 1.]]}
            response = httpx.post(base + '/predict', json=request, trust_env=False)
            self.assertEqual(response.status_code, 200)
            np.testing.assert_allclose(response.json()['depth_m'], np.full((3, 4), 1.25))
            self.assertEqual(calls, [((4, 3), 100.)])
            self.assertEqual(httpx.post(base + '/predict', json={}, trust_env=False).status_code, 400)
            self.assertEqual(httpx.post(base + '/predict', json={**request, 'object_id': 123}, trust_env=False).status_code, 400)
            self.assertEqual(httpx.get(base + '/health', trust_env=False).status_code, 200)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(1.)


if __name__ == '__main__':
    unittest.main()
