"""Clock, observation, action and program contracts; no Isaac runtime or model API."""
import json
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import httpx
import numpy as np

from cleanrua import direct_roboclock as direct, cap_roboclock as cap
from cleanrua_utils.roboclock_env import RoboClockEnv
from scripts.memory.session_bridge import SessionTransport

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'references/roboclock/src'))
from roboclock.envs.observation import Observation


class FakeNative:
    def __init__(self, horizon=20.):
        self.environment_id, self.horizon = 'lab', horizon
        # Explicit limits, in left-six/fingers/right-six/fingers order.
        self.action_space = gym.spaces.Box(np.tile(np.r_[[-3.] * 6, 0., 0.], 2).astype(np.float32),
                                           np.tile(np.r_[[4.] * 6, .044, .044], 2).astype(np.float32))
        self.observation_space = gym.spaces.Dict({'gripper_width': gym.spaces.Box(0., .088, (2,), np.float32)})
        self.reset()

    def reset(self, **kwargs):
        self.task = SimpleNamespace(time=0., terminated=False, metrics=self.metrics, event_log=[])
        self.done, self.render_count, self.actions, self.latencies = False, 0, [], []
        self.q = np.zeros(16, np.float32)
        self.q[[6, 7, 14, 15]] = .044
        return self.get_obs(), {'hidden': 'must never reach policy'}

    def get_obs(self):
        poses = np.concatenate([np.r_[self.q[i:i+3], 1., 0., 0., 0.] for i in (0, 8)])
        state = {'joint_positions': self.q.copy(), 'ee_pose': poses,
                 'gripper_width': np.array([self.q[6:8].sum(), self.q[14:16].sum()]),
                 'sim_time': np.array([self.task.time]), 'instruction': 'Wait for the cue.'}
        def render():
            self.render_count += 1
            return {'rgb': np.full((3, 4, 3), int(self.task.time * 10) % 255, np.uint8)}
        return Observation(state, ('rgb',), render, lambda: self.task.time)

    def advance_latency(self, seconds):
        self.latencies.append((seconds, self.q.copy()))
        self.task.time = min(self.horizon, self.task.time + np.ceil(seconds / .004 - 1e-9) * .004)
        self.done = self.task.time >= self.horizon

    def step(self, action):
        if self.done:
            raise AssertionError('Action executed after deadline')
        self.q = action.copy()
        self.actions.append((self.task.time, action.copy()))
        self.task.time = min(self.horizon, self.task.time + .02)
        self.done = self.task.time >= self.horizon
        return self.get_obs(), 0., False, self.done, {'hidden_score': 100}

    def benchmark_metadata(self):
        return {'simulator': 'fake', 'environment': 'lab'}

    def episode_metadata(self):
        return {'scene_id': 'fake'}

    def metrics(self):
        return {'task_id': 'B2', 'difficulty': 'easy', 'seed': 0, 'category': 'event_reactive',
                'task_success': False, 'manipulation_success': False, 'temporal_success': False,
                'joint_success': False, 'temporal_violations': []}

    def close(self):
        pass


class FakeSolver:
    def calibrated(self, *args):
        return self


def fake_env(horizon=20.):
    env = RoboClockEnv.__new__(RoboClockEnv)
    env.native = FakeNative(horizon)
    env.action_space = env.native.action_space
    env.kinematics = FakeSolver()
    env.control_dt, env.cameras, env.camera_keys = .02, ('head',), {'head': 'rgb'}
    env.observation_space = gym.spaces.Dict({})
    def ik(arm, pose, seed):
        if pose[0] > 1.:
            raise ValueError('unreachable')
        return np.r_[pose[:3], 0., 0., 0.]
    env.solve_ik = ik
    return env


def call(name, **kwargs):
    return {'name': name, 'arguments': json.dumps(kwargs)}


class ClockTest(unittest.TestCase):
    def test_both_variants_charge_once_and_hold_old_targets(self):
        for module in (direct, cap):
            with self.subTest(module=module.__name__):
                native = fake_env()
                env = module.RoboClockWrapper(native, control_delay=.03)
                env.reset(seed=7)
                action = call('hold', seconds=.06) if module is direct else call('run_code', code='robot.hold(.02)\nrobot.hold(.04)')
                obs, *_ = env.step(action, inference_seconds=.11)
                self.assertEqual(len(native.native.latencies), 1)
                self.assertAlmostEqual(native.native.latencies[0][0], .14)
                self.assertAlmostEqual(float(obs['sim_time']), .2)
                self.assertEqual(len(native.native.actions), 3)
                self.assertAlmostEqual(native.native.actions[0][0], .14)
                self.assertEqual(set(obs), {'arms', 'cameras', 'sim_time', 'native_steps', 'feedback'})
                self.assertEqual(native.native.render_count, 2)  # reset + final observation only

    def test_zero_latency_still_charges_interface_delay(self):
        env = direct.RoboClockWrapper(fake_env(), inference_latency='zero', control_delay=.01)
        env.reset()
        obs, *_ = env.step(call('hold', seconds=.02), inference_seconds=100.)
        self.assertAlmostEqual(float(obs['sim_time']), .032)  # .01 rounds up to a physics tick

    def test_deadline_during_inference_drops_action(self):
        for module in (direct, cap):
            env = module.RoboClockWrapper(fake_env(.08))
            env.reset()
            action = call('hold', seconds=.2) if module is direct else call('run_code', code='robot.hold(.2)')
            obs, _, terminated, truncated, _ = env.step(action, inference_seconds=.1)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertFalse(env.unwrapped.native.actions)
            self.assertFalse(json.loads(obs['feedback'])['executed'])
            with self.assertRaises(RuntimeError):
                env.step(action)

    def test_invalid_call_refreshes_images_after_latency(self):
        env = direct.RoboClockWrapper(fake_env())
        env.reset()
        obs, *_ = env.step(call('not_a_tool'), inference_seconds=.2)
        self.assertFalse(json.loads(obs['feedback'])['ok'])
        self.assertTrue((obs['cameras']['head']['rgb'] == 2).all())
        self.assertFalse(env.unwrapped.native.actions)

    def test_give_up_runs_to_native_horizon(self):
        env = direct.RoboClockWrapper(fake_env(.1))
        env.reset()
        obs, _, _, truncated, _ = env.step(call('give_up', reason='Blocked'))
        self.assertTrue(truncated)
        self.assertAlmostEqual(float(obs['sim_time']), .1)
        self.assertTrue(env.finished)

    def test_invalid_latency_is_rejected(self):
        env = direct.RoboClockWrapper(fake_env())
        env.reset()
        for invalid in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                env.charge_latency(invalid)


class MotionTest(unittest.TestCase):
    def test_velocity_bound_arrival_and_delayed_gripper_in_both_modes(self):
        for module in (direct, cap):
            with self.subTest(module=module.__name__):
                env = module.RoboClockWrapper(fake_env())
                initial, _ = env.reset()
                target = [{'arm': 'left', 'pose': [.06, 0, 0, 0, 0, 0], 'gripper': 0.}]
                action = call('move', targets=target) if module is direct else call('run_code', code=f'print(robot.move({target!r}))')
                obs, *_ = env.step(action)
                feedback = json.loads(obs['feedback'])
                self.assertTrue(feedback['ok'], feedback)
                self.assertTrue(feedback['motion']['targets_reached'], feedback)
                actions = np.stack([a for _, a in env.unwrapped.native.actions])
                self.assertLessEqual(np.max(np.abs(np.diff(np.r_[np.zeros(1), actions[:, 0]]))), .6*.02 + 1e-6)
                self.assertTrue((actions[:5, 6:8] > 0).all())
                np.testing.assert_allclose(actions[-1, 6:8], 0)
                np.testing.assert_allclose(actions[:, 8:], np.tile(np.r_[np.zeros(6), .044, .044], (len(actions), 1)))
                self.assertAlmostEqual(float(obs['arms']['left']['pose'][0]), .06, places=5)

    def test_unreachable_second_arm_moves_neither(self):
        env = direct.RoboClockWrapper(fake_env())
        env.reset()
        targets = [{'arm': 'left', 'pose': [.06, 0, 0, 0, 0, 0]}, {'arm': 'right', 'pose': [2., 0, 0, 0, 0, 0]}]
        obs, *_ = env.step(call('move', targets=targets))
        self.assertFalse(json.loads(obs['feedback'])['ok'])
        self.assertFalse(env.unwrapped.native.actions)

    def test_duplicate_nonfinite_and_overlong_targets(self):
        env = direct.RoboClockWrapper(fake_env())
        env.reset()
        target = {'arm': 'left', 'pose': [.2, 0, 0, 0, 0, 0]}
        for action in (call('move', targets=[target, target]),
                       call('move', targets=[{**target, 'pose': [float('nan')]*6}]),
                       call('move', targets=[target], max_seconds=.02)):
            obs, *_ = env.step(action)
            self.assertFalse(json.loads(obs['feedback'])['ok'])
            self.assertFalse(env.unwrapped.native.actions)

    def test_adapter_rejects_wrong_shape_and_limits(self):
        env = fake_env()
        env.reset()
        for action in (np.zeros(15), np.ones(16)*100, np.ones(16)*np.nan):
            with self.assertRaises(ValueError):
                env.step(action)


class ProgramTest(unittest.TestCase):
    def test_namespace_clock_and_error_line(self):
        env = cap.RoboClockWrapper(fake_env())
        env.reset()
        obs, *_ = env.step(call('run_code', code='x = 7\nrobot.hold(.04)\nprint(robot.time())'))
        self.assertEqual(json.loads(obs['feedback'])['output'], '0.04\n')
        obs, *_ = env.step(call('run_code', code='print(x)\nrobot.hold(.02)\n1/0'))
        feedback = json.loads(obs['feedback'])
        self.assertFalse(feedback['ok'])
        self.assertEqual(feedback['steps'], 1)
        self.assertIn('line 3', feedback['error'])
        self.assertEqual(feedback['output'], '7\n')
        env.reset()
        self.assertNotIn('x', env.namespace)

    def test_native_stop_cancels_program_suffix(self):
        env = cap.RoboClockWrapper(fake_env(.06))
        env.reset()
        obs, _, _, truncated, _ = env.step(call('run_code', code='robot.hold(.2)\nsuffix_ran = True'))
        self.assertTrue(truncated)
        self.assertNotIn('suffix_ran', env.namespace)
        self.assertEqual(len(env.unwrapped.native.actions), 3)

    def test_program_can_catch_invalid_target(self):
        env = cap.RoboClockWrapper(fake_env())
        env.reset()
        obs, *_ = env.step(call('run_code', code="try:\n robot.move([{'arm':'bad','pose':[0]*6}])\nexcept ValueError:\n print('caught')\nrobot.hold(.02)"))
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual(feedback['output'], 'caught\n')

    def test_state_is_a_copy(self):
        env = cap.RoboClockWrapper(fake_env())
        env.reset()
        obs, *_ = env.step(call('run_code', code="robot.state()['left']['pose'][0] = 999"))
        self.assertEqual(obs['arms']['left']['pose'][0], 0.)


class ResultTest(unittest.TestCase):
    def test_native_event_stage_score_is_preserved(self):
        env = fake_env()
        env.reset()
        env.native.task.event_log.append({'type': 'power_isolated', 'time': .1})
        verdict = env.evaluate()
        self.assertEqual(verdict['score'], 40.)
        self.assertFalse(verdict['success'])
        self.assertEqual(verdict['score_stages'], ['switch_opened'])

    def test_entrypoints_record_native_completion_and_keep_interruptions_out_of_episodes(self):
        for module in (direct, cap):
            for max_decisions, complete in ((1, False), (3, True)):
                with self.subTest(module=module.__name__, complete=complete), tempfile.TemporaryDirectory() as tmp:
                    env = fake_env(.04)
                    reply = {'name': 'hold', 'arguments': {'seconds': .02}} if module is direct else {
                        'name': 'run_code', 'arguments': {'code': 'robot.hold(.02)'}}
                    def response(request):
                        return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': None,
                            'tool_calls': [{'id': 'tool', 'type': 'function', 'function': {
                                'name': reply['name'], 'arguments': json.dumps(reply['arguments'])}}]}}], 'usage': {}})
                    with patch.object(module, 'RoboClockEnv', return_value=env), patch.object(
                            httpx, 'HTTPTransport', return_value=httpx.MockTransport(response)), patch.dict(os.environ, {
                            'CLEANRUA_MODEL_NAME': 'offline', 'CLEANRUA_BASE_URL': 'http://offline.invalid/v1',
                            'CLEANRUA_API_KEY': 'local'}), contextlib.redirect_stdout(io.StringIO()):
                        result = module.main(module.Args(output_dir=Path(tmp), max_decisions=max_decisions,
                                                         inference_latency='zero', task='B2'))
                    self.assertEqual(result['benchmark_complete'], complete)
                    self.assertEqual(result['stop_reason'], 'native_truncated' if complete else 'max_decisions')
                    self.assertEqual(len(list(Path(tmp).rglob('episodes.jsonl'))), int(complete))
                    self.assertEqual(len(list(Path(tmp).rglob('manifest.json'))), 1)
                    self.assertEqual(len(list(Path(tmp).rglob('result.json'))), 1)
                    from roboclock.evaluation.schema import validate_row
                    self.assertEqual(validate_row(result), [])


class ModelTest(unittest.TestCase):
    def test_session_bridge_transports_both_variants_without_model_network(self):
        for module in (direct, cap):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp) / 'bridge'
                transport = SessionTransport(directory, timeout=5.)
                env = module.RoboClockWrapper(fake_env())
                obs, _ = env.reset()
                errors = []
                def reply():
                    try:
                        request = directory / '001/request.json'
                        deadline = time.monotonic() + 4
                        while not request.exists() and time.monotonic() < deadline:
                            time.sleep(.01)
                        body = json.loads(request.read_text())
                        self.assertEqual(len(list((directory / '001').glob('image_*'))), 1)
                        self.assertIn('sim_time_s', json.dumps(body['messages']))
                        self.assertNotIn('hidden_score', json.dumps(body))
                        result = {'name': 'hold', 'arguments': {'seconds': .02}} if module is direct else {
                            'name': 'run_code', 'arguments': {'code': 'robot.hold(.02)'}}
                        temporary = directory / '001/reply.tmp'
                        temporary.write_text(json.dumps(result))
                        temporary.replace(directory / '001/reply.json')
                    except Exception as exc:
                        errors.append(exc)
                with patch.dict(os.environ, {'CLEANRUA_MODEL_NAME': 'session', 'CLEANRUA_BASE_URL': 'http://session.invalid/v1',
                                             'CLEANRUA_API_KEY': 'local'}), patch.object(httpx, 'HTTPTransport', return_value=transport):
                    agent = module.RUAgent(module.Args(), env.schemas())
                    agent.reset('Wait.')
                    thread = threading.Thread(target=reply)
                    thread.start()
                    action = agent.get_action(obs)
                    thread.join()
                    agent.close()
                    self.assertFalse(errors, errors)
                    obs, *_ = env.step(action)
                    self.assertTrue(json.loads(obs['feedback'])['ok'])

    def test_algorithm_files_do_not_import_each_other(self):
        for module in (direct, cap):
            source = Path(module.__file__).read_text()
            self.assertNotIn('from cleanrua.', source)
            self.assertNotIn('import cleanrua.', source)
            tools = {s['function']['name'] for s in module.RoboClockWrapper(fake_env()).schemas()}
            self.assertEqual(tools, {'move', 'hold', 'give_up'} if module is direct else {'run_code', 'give_up'})

    def test_measured_decision_latency_excludes_image_encoding(self):
        for module in (direct, cap):
            env = module.RoboClockWrapper(fake_env())
            obs, _ = env.reset()
            reply = {'name': 'hold', 'arguments': {'seconds': .02}} if module is direct else {
                'name': 'run_code', 'arguments': {'code': 'robot.hold(.02)'}}
            def response(request):
                return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': None,
                    'tool_calls': [{'id': 't', 'type': 'function', 'function': {
                        'name': reply['name'], 'arguments': json.dumps(reply['arguments'])}}]}}], 'usage': {'total_tokens': 5}})
            original_fromarray = module.Image.fromarray
            def slow_fromarray(arr):
                time.sleep(.08)  # Slow local PNG encoding must not inflate last_decision_s.
                return original_fromarray(arr)
            with patch.dict(os.environ, {'CLEANRUA_MODEL_NAME': 'offline', 'CLEANRUA_BASE_URL': 'http://offline.invalid/v1',
                                         'CLEANRUA_API_KEY': 'local'}), patch.object(module.Image, 'fromarray', side_effect=slow_fromarray):
                agent = module.RUAgent(module.Args(), env.schemas())
                agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(response))
                agent.reset('Wait.')
                agent.get_action(obs)
                agent.close()
            self.assertLess(agent.last_decision_s, .04)


if __name__ == '__main__':
    unittest.main()
