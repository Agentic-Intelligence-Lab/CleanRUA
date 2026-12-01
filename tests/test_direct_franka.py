"""CPU tests for the Franka workstation environment and direct_franka, with fake drivers."""
import json
import unittest

import numpy as np

from cleanrua import direct_franka
from cleanrua_utils.franka_env import FrankaEnv


class FakeArm:
    """Moves exactly to each target, or refuses one when `refuse` is set, as a planner would."""
    log = []

    def __init__(self, x=.4):
        self.pose, self.opening, self.refuse = np.array([x, 0., .3, np.pi, 0., 0.]), 1., False

    def state(self):
        return {'pose': self.pose.copy(), 'joints': np.zeros(7), 'gripper': self.opening}

    def move_pose(self, pose):
        if self.refuse:
            raise ValueError('no collision-free path')
        self.pose = np.array(pose)
        FakeArm.log.append(('move', pose))

    def set_gripper(self, opening):
        self.opening = opening
        FakeArm.log.append(('gripper', opening))

    def stop(self):
        FakeArm.log.append(('stop',))


class FakeCamera:
    def read(self):
        return np.zeros((48, 64, 3), np.uint8)

    def close(self):
        pass


ARMS = {}


def make_arm(**args):
    ARMS['arm'] = FakeArm(**args)
    return ARMS['arm']


CONFIG = {'arms': {'right': {'driver': f'{__name__}:make_arm', 'workspace_m': [[.2, -.3, .05], [.7, .3, .6]],
                             'max_translation_m': .1, 'max_rotation_rad': .5}},
          'cameras': {'front': {'driver': f'{__name__}:FakeCamera'}},
          'camera_calibration': {'front': {'intrinsic_K': np.eye(3).tolist()}}}


class FrankaEnvTest(unittest.TestCase):
    def setUp(self):
        FakeArm.log.clear()
        self.env = FrankaEnv(CONFIG, enable_motion=True, step_limit=20)
        self.observation, _ = self.env.reset()

    def target(self, *xyz, gripper=None):
        return {'arms': {'right': {'pose': [*xyz, np.pi, 0., 0.], 'gripper': gripper}}}

    def test_observation(self):
        self.assertEqual(self.observation['arms']['right']['pose'].shape, (6,))
        self.assertEqual(self.observation['cameras']['front']['intrinsic_K'].shape, (3, 3))
        self.assertTrue(self.env.observation_space.contains(self.observation))

    def test_motion_then_gripper(self):
        observation, *_ = self.env.step(self.target(.45, 0., .3, gripper=0.))
        self.assertEqual([entry[0] for entry in FakeArm.log], ['move', 'gripper'])
        self.assertAlmostEqual(observation['arms']['right']['pose'][0], .45)
        self.assertEqual(observation['native_steps'], 1)

    def test_limits_refuse_before_motion(self):
        for target in (self.target(.6, 0., .3), self.target(.4, 0., .01)):  # Too far; outside the workspace.
            with self.assertRaises(ValueError):
                self.env.step(target)
        self.assertEqual(FakeArm.log, [])

    def test_driver_refusal_is_not_a_fault(self):
        ARMS['arm'].refuse = True
        with self.assertRaises(ValueError):
            self.env.step(self.target(.45, 0., .3))
        self.assertTrue(self.env.motion_enabled)

    def test_missed_arrival_halts(self):
        ARMS['arm'].move_pose = lambda pose: None  # The arm does not move.
        with self.assertRaises(RuntimeError):
            self.env.step(self.target(.45, 0., .3))
        self.assertIn(('stop',), FakeArm.log)
        self.assertFalse(self.env.motion_enabled)

    def test_station_frame(self):
        config = {**CONFIG, 'arms': {'right': {**CONFIG['arms']['right'], 'station_T_base': [1., 0., 0., 0., 0., np.pi]}}}
        env = FrankaEnv(config, enable_motion=True)
        observation, _ = env.reset()
        self.assertAlmostEqual(observation['arms']['right']['pose'][0], .6)  # 1 - 0.4, base rotated by pi.

    def test_wrapper_splits_long_motions(self):
        env = direct_franka.FrankaWrapper(self.env)
        env.reset()
        observation, *_ = env.step({'name': 'move', 'arguments': json.dumps(
            {'targets': [{'arm': 'right', 'pose': [.65, 0., .3, np.pi, 0., 0.], 'gripper': 0.}]})})
        feedback = json.loads(observation['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual(feedback['steps'], 3)  # 0.25 m in three motions of at most 0.1 m.
        self.assertEqual([entry[0] for entry in FakeArm.log], ['move', 'move', 'move', 'gripper'])
        self.assertLess(feedback['errors']['right'][0], 1e-6)
        observation, *_ = env.step({'name': 'move', 'arguments': json.dumps(
            {'targets': [{'arm': 'right', 'pose': [.65, 0., .01, np.pi, 0., 0.]}]})})
        self.assertFalse(json.loads(observation['feedback'])['ok'])


if __name__ == '__main__':
    unittest.main()
