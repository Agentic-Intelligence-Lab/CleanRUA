"""Depth geometry and Direct/CaP boundary tests, without a simulator or a model API."""
import json
import os
import threading
import unittest
from unittest import mock

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from cleanrua import direct_depth_robodojo as direct
from cleanrua.experimental import cap_depth_robodojo as cap
from test_direct_robodojo import FakeRoboDojo


class DepthEnvironment(FakeRoboDojo):
    def __init__(self):
        super().__init__()
        self.owner, self.reads = threading.get_ident(), 0
        self.depth_map = np.full((4, 4), 1.2, np.float32)

    def _obs(self):
        obs = super()._obs()
        frame = obs['cameras']['head']
        frame['intrinsic_K'] = np.array([[8., 0, 1.5], [0, 10., 1.5], [0, 0, 1.]])
        frame['T_world_from_optical'][:3, :3] = Rotation.from_euler('xyz', [.2, -.4, .6]).as_matrix()
        frame['T_world_from_optical'][:3, 3] = [.4, -.2, 1.7]
        return obs

    def depth(self, camera):
        assert threading.get_ident() == self.owner, 'Depth capture must run on the simulator thread'
        self.reads += 1
        return self.depth_map


def call(env, name, **arguments):
    observation, *_ = env.step({'name': name, 'arguments': json.dumps(arguments)})
    return json.loads(observation['feedback'])


class DepthTest(unittest.TestCase):
    def test_backprojection_and_invalid_correspondence(self):
        for module in (direct, cap):
            with self.subTest(module=module.__name__):
                env = module.RoboDojoWrapper(DepthEnvironment())
                env.reset()
                env.unwrapped.depth_map[0, 0] = np.nan
                env.unwrapped.depth_map[1, 1] = np.inf
                env.unwrapped.depth_map[2, 2] = 0
                result = env._depth_points('head', [[0, 0], [1, 1], [2, 2], [3, 1]])
                self.assertEqual(result['valid'], [False, False, False, True])
                self.assertEqual(result['points_xyz'][:3], [None] * 3)
                transform = env.observation['cameras']['head']['T_world_from_optical']
                expected = transform[:3, :3] @ np.array([.225, -.06, 1.2]) + transform[:3, 3]
                np.testing.assert_allclose(result['points_xyz'][3], expected, atol=1e-5)
                json.dumps(result, allow_nan=False)
                self.assertEqual(env.observation['native_steps'], 0)

    def test_validation_errors_do_not_read_sensor(self):
        env = direct.RoboDojoWrapper(DepthEnvironment())
        env.reset()
        for pixels in ([], [[-1, 0]], [[4, 0]], [[0, 4]], [[1, 2, 3]], [[.5, 1]], [[float('nan'), 1]]):
            with self.subTest(pixels=pixels), self.assertRaises(ValueError):
                env._depth_points('head', pixels)
        self.assertFalse(call(env, 'depth_points', camera='absent', pixels=[[0, 0]])['ok'])
        self.assertEqual(env.unwrapped.reads, 0)
        env.unwrapped.depth_map[:] = np.inf
        self.assertFalse(call(env, 'depth_points', camera='head', pixels=[[0, 0]])['ok'])
        self.assertEqual(env.depth_queries, 0)

    def test_cache_refresh_after_motion_and_reset(self):
        for module in (direct, cap):
            env = module.RoboDojoWrapper(DepthEnvironment())
            env.reset()
            env._depth_points('head', [[1, 1]])
            env._depth_points('head', [[2, 2]])
            self.assertEqual(env.unwrapped.reads, 1)
            if module is direct:
                call(env, 'hold')
            else:
                call(env, 'run_code', code='robot.hold()')
            env._depth_points('head', [[1, 1]])
            self.assertEqual(env.unwrapped.reads, 2)
            env.reset()
            env._depth_points('head', [[1, 1]])
            self.assertEqual(env.unwrapped.reads, 3)
            self.assertEqual(env.depth_queries, 1)

    def test_cap_queries_run_on_simulator_thread_and_refresh_within_program(self):
        env = cap.RoboDojoWrapper(DepthEnvironment())
        env.reset()
        feedback = call(env, 'run_code', code="""
a = robot.depth_points('head', [[1, 2]])
robot.hold()
b = robot.depth_points('head', [[1, 2]])
assert a['native_steps'] == 0 and b['native_steps'] == 1
try:
    robot.depth_points('head', [[-1, 0]])
except ValueError:
    print('invalid pixel rejected')
print(b['points_xyz'])
""")
        self.assertTrue(feedback['ok'], feedback)
        self.assertIn('invalid pixel rejected', feedback['output'])
        self.assertEqual((env.unwrapped.reads, feedback['steps']), (2, 1))
        self.assertEqual({t['function']['name'] for t in env.schemas()}, {'run_code', 'finish'})

    def test_direct_tool_and_depth_preview_scale(self):
        env = direct.RoboDojoWrapper(DepthEnvironment())
        env.reset()
        env.unwrapped.depth_map[0] = [float('nan'), 1, 2, 3]
        feedback = call(env, 'depth_points', camera='head', pixels=[[1, 1], [2, 2]])
        self.assertTrue(feedback['ok'])
        self.assertEqual(feedback['steps'], 0)
        self.assertIn('geometry', feedback)
        images, errors = env.depth_images()
        self.assertEqual(errors, {})
        np.testing.assert_array_equal(images['head'][0], [[255, 0, 255], [0, 255, 0], [255, 0, 0], [255, 255, 255]])
        self.assertEqual(env.unwrapped.reads, 1)

    def test_current_rgb_and_depth_previews_reach_the_model_transport(self):
        for module in (direct, cap):
            env = module.RoboDojoWrapper(DepthEnvironment())
            observation, _ = env.reset()
            observation['depth_images'], observation['depth_errors'] = env.depth_images()
            requests = []

            def respond(request):
                requests.append(json.loads(request.content))
                return httpx.Response(200, json={'usage': {}, 'choices': [{'message': {
                    'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': 'test', 'type': 'function', 'function': {
                            'name': 'finish', 'arguments': '{"status":"success","summary":"test"}'}}]}}]})

            with mock.patch.dict(os.environ, {'CLEANRUA_MODEL_NAME': 'test',
                                              'CLEANRUA_BASE_URL': 'http://test.invalid/v1',
                                              'CLEANRUA_API_KEY': 'test'}), mock.patch.object(
                    httpx, 'HTTPTransport', return_value=httpx.MockTransport(respond)):
                agent = module.RUAgent(module.Args(depth_images=True), env.schemas())
                try:
                    agent.reset('Test transport only', 800)
                    agent.get_action(observation)
                    parts = requests[0]['messages'][-1]['content']
                    state = json.loads(parts[0]['text'].removeprefix('Current observation: '))
                    self.assertEqual(state['cameras']['head']['image_size'], [4, 4])
                    self.assertEqual(state['depth_source'], 'sim')
                    self.assertEqual(sum(p['type'] == 'image_url' for p in parts), 2)
                    self.assertEqual(agent.usage['images'], 2)
                finally:
                    agent.close()


if __name__ == '__main__':
    unittest.main()
