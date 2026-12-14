"""CPU tests for RoboClock Delegate and Monitor wrappers, without Isaac Sim or network calls."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from cleanrua import delegate_roboclock as delegate, monitor_roboclock as monitor
from test_roboclock import call, fake_env


class FakeXPLConnection:
    """Fake XPolicyLab server returning 25 Hz RoboDojo joint chunks."""

    def __init__(self, horizon=50, latency_ms=80.0, fail=False):
        self.horizon = horizon
        self.latency_ms = latency_ms
        self.fail = fail
        self.calls = []
        self.closed = False

    def request(self, message_type, payload, *, trial_id=None, step=0):
        self.calls.append((message_type, payload, trial_id, step))
        if message_type == 'infer':
            if self.fail:
                raise ConnectionError('socket closed')
            actions = [{
                'left_arm_joint_state': [.05 * (i + 1)] * 6,
                'left_ee_joint_state': [0.],  # Full squeeze -> -0.01 m before clipping to [0, 0.044].
                'right_arm_joint_state': [-.2] * 6,
                'right_ee_joint_state': [1.5],  # Clipped to 1.0 -> 0.044 m.
            } for i in range(self.horizon)]
            return {'actions': actions, 'latency_ms': self.latency_ms}
        return {'ok': True}

    def close(self):
        self.closed = True


class RoboClockDelegateMonitorTest(unittest.TestCase):
    def test_delegate_resamples_25hz_to_50hz_on_active_arms_and_formats_time_prompt(self):
        policy = FakeXPLConnection()
        env = delegate.RoboClockWrapper(fake_env(), policy, inference_latency='zero')
        env.reset()
        obs, *_ = env.step(call('actor_act', instruction='grasp the beaker', active_groups=['left'],
                                actions_per_chunk=5, max_chunks=2))
        feedback = json.loads(obs['feedback'])
        # 5 steps at 25 Hz -> ceil(5 * 50 / 25) = 10 control steps per chunk * 2 chunks = 20 control steps.
        self.assertEqual(feedback['ok'], True)
        self.assertEqual(feedback['chunks'], 2)
        self.assertEqual(feedback['steps'], 20)
        self.assertEqual(obs['native_steps'], 20)
        # Left arm moved and closed jaws to 0; right arm stayed at initial open jaws (0.044 + 0.044 -> 1.0).
        np.testing.assert_allclose(obs['arms']['left']['joints'], .25, atol=1e-5)
        self.assertAlmostEqual(float(obs['arms']['left']['gripper_command']), 0.)
        np.testing.assert_allclose(obs['arms']['right']['joints'], 0.)
        self.assertAlmostEqual(float(obs['arms']['right']['gripper_command']), 1.)
        infer_calls = [payload['observation'] for mtype, payload, *_ in policy.calls if mtype == 'infer']
        self.assertEqual(len(infer_calls), 2)
        self.assertEqual(infer_calls[0]['instruction'], 'grasp the beaker Time: 0.0 s')
        self.assertEqual(infer_calls[1]['instruction'], 'grasp the beaker Time: 0.2 s')
        # Second chunk preserves unclipped 0.0 squeeze command in policy state, despite native action clipping at 0 m.
        self.assertAlmostEqual(float(infer_calls[1]['state']['left_ee_joint_state'][0]), 0.)
        self.assertIn(b'XPL-RGB1', infer_calls[0]['vision']['cam_head']['color'])

    def test_monitor_runs_both_arms_with_task_instruction_and_charges_measured_vla_latency(self):
        policy = FakeXPLConnection(latency_ms=80.0)
        native = fake_env()
        env = monitor.RoboClockWrapper(native, policy, actions_per_chunk=3, inference_latency='measured')
        env.reset()
        obs, *_ = env.step(call('run_policy', chunks=2), inference_seconds=.1)
        feedback = json.loads(obs['feedback'])
        self.assertEqual(feedback['ok'], True)
        self.assertEqual(feedback['chunks'], 2)
        self.assertEqual(feedback['steps'], 12)  # 3 steps @ 25 Hz = 6 steps @ 50 Hz * 2 chunks.
        self.assertAlmostEqual(feedback['latency_sim_s'], .1)
        self.assertAlmostEqual(feedback['policy_latency_sim_s'], .16)  # 2 chunks * 0.08 s server latency.
        np.testing.assert_allclose(obs['arms']['left']['joints'], .15, atol=1e-5)
        np.testing.assert_allclose(obs['arms']['right']['joints'], -.2, atol=1e-5)
        infer_calls = [payload['observation'] for mtype, payload, *_ in policy.calls if mtype == 'infer']
        self.assertTrue(infer_calls[0]['instruction'].startswith('Wait for the cue. Time:'))

    def test_policy_failure_becomes_runtime_error_and_standalone_files_have_no_cross_imports(self):
        for module, tool, kwargs in (
            (delegate, 'actor_act', {'instruction': 'act', 'active_groups': ['left']}),
            (monitor, 'run_policy', {'chunks': 1}),
        ):
            source = Path(module.__file__).read_text()
            self.assertNotIn('from cleanrua.', source)
            self.assertNotIn('import cleanrua.', source)
            env = module.RoboClockWrapper(fake_env(), FakeXPLConnection(fail=True), inference_latency='zero')
            env.reset()
            with self.assertRaisesRegex(RuntimeError, '^The action model failed: ConnectionError'):
                env.step(call(tool, **kwargs))

    def test_main_entrypoints_produce_schema_valid_roboclock_rows(self):
        from roboclock.evaluation.schema import validate_row
        for module, reply in (
            (delegate, {'name': 'actor_act', 'arguments': {'instruction': 'wait', 'active_groups': ['left'],
                                                           'actions_per_chunk': 1, 'max_chunks': 1}}),
            (monitor, {'name': 'run_policy', 'arguments': {'chunks': 1}}),
        ):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as tmp:
                env = fake_env(.04)
                fake_conn = FakeXPLConnection(horizon=5)
                def response(request):
                    return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': None,
                        'tool_calls': [{'id': 't', 'type': 'function', 'function': {
                            'name': reply['name'], 'arguments': json.dumps(reply['arguments'])}}]}}], 'usage': {}})
                with patch.object(module, 'RoboClockEnv', return_value=env), patch(
                        'roboclock.envs.lab.policies.xpolicylab.Connection', return_value=fake_conn), patch.object(
                        httpx, 'HTTPTransport', return_value=httpx.MockTransport(response)), patch.dict(os.environ, {
                        'CLEANRUA_MODEL_NAME': 'offline', 'CLEANRUA_BASE_URL': 'http://offline.invalid/v1',
                        'CLEANRUA_API_KEY': 'local'}), contextlib.redirect_stdout(io.StringIO()):
                    args = module.Args(output_dir=Path(tmp), max_decisions=2, inference_latency='zero', task='B2')
                    if hasattr(args, 'actions_per_chunk'):
                        args.actions_per_chunk = 1
                    result = module.main(args)
                self.assertTrue(result['benchmark_complete'])
                self.assertEqual(validate_row(result), [])
                self.assertTrue(fake_conn.closed)


if __name__ == '__main__':
    unittest.main()
