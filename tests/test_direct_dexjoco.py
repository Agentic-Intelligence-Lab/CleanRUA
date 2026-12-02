"""CPU tests for the DexJoCo direct wrapper: arm poses and finger joint targets, no action model."""
import json
import unittest

import numpy as np

from cleanrua import direct_dexjoco as direct
from test_delegate_dexjoco import OPEN_HAND, FakeDexJoCo, call


class MoveTest(unittest.TestCase):
    def setUp(self):
        self.env = direct.DexJoCoWrapper(FakeDexJoCo())
        self.obs, _ = self.env.reset()

    def test_tools_have_no_action_model(self):
        names = {tool['function']['name'] for tool in self.env.schemas()}
        self.assertEqual(names, {'move', 'hold', 'capture_scene', 'finish'})

    def test_fingers_move_at_most_a_tenth_of_a_radian_per_step_within_limits(self):
        goal = (self.obs['arms']['right']['pose'] + [0, 0, -.05, 0, 0, 0]).tolist()
        hand = [.3] * 12 + [5., .3, .3, .3]
        obs, feedback = call(self.env, 'move', targets=[{'arm': 'right', 'pose': goal, 'hand': hand}])
        # The pose arrives after 5 steps; the thumb's first joint travels 1.133 rad, 0.263 -> 1.396 (its limit).
        self.assertEqual((feedback['ok'], feedback['steps'], feedback['stop_reason']), (True, 12, 'targets_reached'))
        np.testing.assert_allclose(obs['arms']['right']['pose'], goal, atol=1e-9)
        np.testing.assert_allclose(obs['arms']['right']['hand'], [.3] * 12 + [1.396, .3, .3, .3])

    def test_omitted_hand_keeps_the_last_command(self):
        goal = (self.obs['arms']['right']['pose'] + [0, 0, .02, 0, 0, 0]).tolist()
        obs, feedback = call(self.env, 'move', targets=[{'arm': 'right', 'pose': goal}])
        self.assertEqual((feedback['steps'], feedback['stop_reason']), (2, 'targets_reached'))
        np.testing.assert_allclose(obs['arms']['right']['hand'], OPEN_HAND)

    def test_invalid_hands_and_missing_arms_are_feedback(self):
        pose = self.obs['arms']['right']['pose'].tolist()
        for target in ({'arm': 'right', 'pose': pose, 'hand': [0.] * 15}, {'arm': 'right', 'pose': pose, 'hand': 'open'},
                       {'arm': 'left', 'pose': pose}):
            obs, feedback = call(self.env, 'move', targets=[target])
            self.assertEqual((feedback['ok'], feedback['steps']), (False, 0), target)
        self.assertIn('no left arm', feedback['error'])


if __name__ == '__main__':
    unittest.main()
