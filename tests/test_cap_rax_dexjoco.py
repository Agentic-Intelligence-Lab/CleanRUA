"""CPU tests for the DexJoCo CaP-RAX agent: finger targets and camera reads in programs, scene restarts, and the
compile step. No simulator and no model API."""
import json
import os
import unittest
from unittest import mock

import httpx
import numpy as np

from cleanrua.experimental import cap_rax_dexjoco as rax
from test_delegate_dexjoco import FakeDexJoCo


class CameraDexJoCo(FakeDexJoCo):
    """Adds one fixed camera that sees a flat surface 0.5 m in front of it."""

    success = False

    def _observe(self):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = np.diag([1., -1., -1.]), [0., 0., 1.5]  # Optical z points down.
        camera = {'rgb': np.zeros((4, 4, 3), np.uint8), 'intrinsic_K': np.array([[2., 0, 2], [0, 2., 2], [0, 0, 1]]),
                  'T_world_from_optical': pose}
        self.cameras = {'front': camera}
        return {**super()._observe(), 'cameras': self.cameras}


class RunCodeTest(unittest.TestCase):
    def setUp(self):
        self.native = CameraDexJoCo(('right', 'left'))
        self.env = rax.DexJoCoWrapper(self.native, attempts=2)
        self.env.reset()

    def run_code(self, code):
        obs, *_ = self.env.step({'name': 'run_code', 'arguments': json.dumps({'code': code})})
        return obs, json.loads(obs['feedback'])

    def test_programs_shape_the_fingers_within_limits(self):
        obs, feedback = self.run_code(
            "pose = robot.state()['right']['pose'].tolist()\n"
            "print(robot.move([{'arm': 'right', 'pose': pose, 'hand': [0.3] * 12 + [5.0, 0.3, 0.3, 0.3]}]))")
        self.assertTrue(feedback['ok'], feedback)
        self.assertIn("'stop_reason': 'targets_reached'", feedback['output'])
        self.assertEqual(feedback['steps'], 12)  # The thumb's first joint travels 1.133 rad in 0.1 rad steps.
        np.testing.assert_allclose(obs['arms']['right']['hand'][:12], .3)
        np.testing.assert_allclose(obs['arms']['right']['hand'][12], 1.396)

    def test_programs_read_cameras_without_moving(self):
        obs, feedback = self.run_code(
            "camera = robot.camera('front')\n"
            "print(camera['rgb'].shape, camera['intrinsic_K'][0, 0], camera['T_world_from_optical'][2, 3])")
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual(feedback['output'], '(4, 4, 3) 2.0 1.5\n')
        self.assertEqual(feedback['steps'], 0)
        self.assertIn('Unknown camera', self.run_code("robot.camera('wrist')")[1]['error'])

    def test_attempt_outcomes_and_scene_restart(self):
        obs, feedback = self.run_code('robot.hold(50)\nrobot.hold(50)')  # Runs to the native step limit.
        self.assertTrue(feedback['attempt_over'], feedback)
        self.assertFalse(feedback['task_success'])
        self.assertEqual(feedback['attempts_left'], 1)  # attempts=2: one scene restart remains.
        obs, feedback = self.run_code('robot.hold(1)')
        self.assertFalse(feedback['ok'])
        self.assertIn('attempt has ended', feedback['error'])
        self.assertEqual(self.env.outcomes, [False])

    def test_reset_scene_counts_abandoned_attempts_and_respects_the_budget(self):
        obs, *_ = self.env.step({'name': 'reset_scene', 'arguments': '{}'})
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((self.env.attempts, self.env.outcomes, feedback['attempts_left']), (2, [False], 0))
        obs, *_ = self.env.step({'name': 'reset_scene', 'arguments': '{}'})
        feedback = json.loads(obs['feedback'])
        self.assertFalse(feedback['ok'])
        self.assertIn('No attempts left', feedback['error'])


class CompileTest(unittest.TestCase):
    def compile(self, reply_text):
        handler = lambda request: httpx.Response(200, json={
            'usage': {'total_tokens': 7, 'prompt_tokens': 5, 'completion_tokens': 2},
            'choices': [{'message': {'role': 'assistant', 'content': reply_text}}]})
        env_vars = {'CLEANRUA_API_KEY': 'k', 'CLEANRUA_BASE_URL': 'http://bridge.invalid/v1',
                    'CLEANRUA_MODEL_NAME': 'session'}
        with mock.patch.dict(os.environ, env_vars), mock.patch.object(
                httpx, 'HTTPTransport', return_value=httpx.MockTransport(handler)):
            agent = rax.RUAgent(rax.Args(), [])
            try:
                observation, _ = rax.DexJoCoWrapper(CameraDexJoCo()).reset()
                agent.reset('Task: reach the bowl.', 100)
                return agent.compile(['Task: reach the bowl.', 'This episode: nothing.'], observation), agent
            finally:
                agent.close()

    def test_compile_extracts_one_program_and_counts_its_usage(self):
        source, agent = self.compile('Useful:\n```python\ndef main(robot):\n    robot.hold(1)\n```')
        self.assertEqual(source, 'def main(robot):\n    robot.hold(1)\n')
        self.assertEqual((agent.usage['compile_requests'], agent.usage['total_tokens']), (1, 7))

    def test_compile_rejects_replies_without_a_program(self):
        for text in ('no code here', '```python\ndef helper():\n    pass\n```',
                     '```python\ndef main(robot)\n    pass\n```'):
            with self.subTest(text=text):
                with self.assertRaises((ValueError, SyntaxError)):
                    self.compile(text)


class SchemasTest(unittest.TestCase):
    def test_learning_tools_and_no_action_model(self):
        env = rax.DexJoCoWrapper(CameraDexJoCo())
        schemas = {t['function']['name']: t['function'] for t in env.schemas()}
        self.assertEqual(set(schemas), {'run_code', 'reset_scene', 'finish'})
        self.assertNotIn('$ref', json.dumps(schemas))
        self.assertNotIn('vla', json.dumps(schemas).lower())


if __name__ == '__main__':
    unittest.main()
