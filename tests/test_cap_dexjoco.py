"""CPU tests for the DexJoCo cap wrapper: programs that shape the fingers themselves, no action model."""
import json
import unittest

import numpy as np

from cleanrua import cap_dexjoco as cap
from test_delegate_dexjoco import FakeDexJoCo


class RunCodeTest(unittest.TestCase):
    def setUp(self):
        self.env = cap.DexJoCoWrapper(FakeDexJoCo(('right', 'left')))
        self.env.reset()

    def run_code(self, code):
        obs, *_ = self.env.step({'name': 'run_code', 'arguments': json.dumps({'code': code})})
        return obs, json.loads(obs['feedback'])

    def test_program_moves_both_arms_and_closes_a_hand_within_limits(self):
        obs, feedback = self.run_code(
            "state = robot.state()\n"
            "lift = lambda arm: (state[arm]['pose'] + [0, 0, .03, 0, 0, 0]).tolist()\n"
            "print(robot.move([{'arm': 'right', 'pose': lift('right'), 'hand': [.3] * 12 + [5., .3, .3, .3]},\n"
            "                  {'arm': 'left', 'pose': lift('left')}])['stop_reason'])")
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((feedback['output'], feedback['steps']), ('targets_reached\n', 12))
        np.testing.assert_allclose(obs['arms']['right']['hand'], [.3] * 12 + [1.396, .3, .3, .3])
        np.testing.assert_allclose(obs['arms']['left']['pose'][:3], [-.4, .4, 1.53])

    def test_errors_reach_the_program_and_the_namespace_persists(self):
        obs, feedback = self.run_code(
            "try:\n    robot.move([{'arm': 'right', 'pose': [0.] * 6, 'hand': [0.] * 3}])\n"
            "except ValueError:\n    print('caught')\nkept = 3")
        self.assertEqual((feedback['ok'], feedback['output'], feedback['steps']), (True, 'caught\n', 0))
        obs, feedback = self.run_code('robot.hold(kept)\nprint(1 / 0)')
        self.assertEqual(feedback['steps'], 3)
        self.assertEqual(feedback['error'], 'ZeroDivisionError at line 2: division by zero')

    def test_the_action_model_is_gone(self):
        obs, feedback = self.run_code("robot.vla('grasp')")
        self.assertIn('AttributeError', feedback['error'])
        self.assertEqual({tool['function']['name'] for tool in self.env.schemas()}, {'run_code', 'finish'})


if __name__ == '__main__':
    unittest.main()
