"""CPU tests for the RoboDojo CaP-RAX agent: programs read cameras and the official success check, attempts restart
the scene, and the frozen program runs through the same run_code tool. No simulator, no network."""
import json
import unittest

import numpy as np

from cleanrua.experimental import cap_rax_robodojo as rax
from test_direct_robodojo import FakeRoboDojo


class SucceedingFakeRoboDojo(FakeRoboDojo):
    """Reports success once the left gripper closes, like RoboDojo's per-step `info['success']`."""

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        return observation, reward, terminated, truncated, {'success': float(action['grippers']['left']) == 0.}


class RunCodeTest(unittest.TestCase):
    def setUp(self):
        self.env = rax.RoboDojoWrapper(SucceedingFakeRoboDojo(step_limit=20), attempts=2)
        self.env.reset(seed=0)

    def run_code(self, program):
        obs, *_ = self.env.step({'name': 'run_code', 'arguments': json.dumps({'code': program})})
        return obs, json.loads(obs['feedback'])

    def test_programs_move_read_cameras_and_see_the_official_success(self):
        obs, feedback = self.run_code(
            "pose = robot.state()['left']['pose']\n"
            "print(robot.camera('head')['rgb'].shape, robot.camera('head')['intrinsic_K'][0, 0])\n"
            "print(robot.move([{'arm': 'left', 'pose': list(pose), 'gripper': 0.}], profile='precision')['stop_reason'])")
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual(feedback['output'], '(4, 4, 3) 1.0\ntargets_reached\n')
        self.assertEqual((feedback['task_success'], feedback['attempt_over'], feedback['attempts_left']),
                         (True, False, 1))
        self.assertEqual(self.env.success, True)

    def test_native_end_closes_the_attempt_and_reset_scene_restarts_it(self):
        obs, feedback = self.run_code('robot.hold(20)')
        self.assertEqual((feedback['steps'], feedback['attempt_over'], feedback['task_success']), (20, True, False))
        self.assertEqual(self.env.outcomes, [False])
        self.assertFalse(self.env.episode_done)  # An attempt remains.
        obs, feedback = self.run_code('robot.hold(1)')
        self.assertIn('attempt has ended', feedback['error'])
        obs, *_ = self.env.step({'name': 'reset_scene', 'arguments': '{}'})
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((obs['native_steps'], feedback['attempts_left'], self.env.attempts), (0, 0, 2))
        obs, feedback = self.run_code('robot.hold(20)')
        self.assertEqual((self.env.outcomes, self.env.episode_done), ([False, False], True))

    def test_testing_wrapper_allows_no_restart(self):
        env = rax.RoboDojoWrapper(SucceedingFakeRoboDojo())
        env.reset()
        obs, *_ = env.step({'name': 'reset_scene', 'arguments': '{}'})
        self.assertIn('No attempts left', json.loads(obs['feedback'])['error'])
        schemas = {t['function']['name'] for t in env.schemas()}
        self.assertEqual(schemas, {'run_code', 'reset_scene', 'finish'})


if __name__ == '__main__':
    unittest.main()
