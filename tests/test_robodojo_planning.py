"""Planner selection, action-prefix cancellation and observation ablations without a GPU/model."""
import json
import os
from types import SimpleNamespace
import unittest
from unittest import mock

import httpx
import numpy as np

from cleanrua import direct_robodojo, cap_robodojo, direct_depth_robodojo, cap_depth_robodojo
from cleanrua_utils.robodojo_env import RoboDojoEnv
from test_depth_robodojo import DepthEnvironment, call

MODULES = (direct_robodojo, cap_robodojo, direct_depth_robodojo, cap_depth_robodojo)


class PlannedEnvironment(DepthEnvironment):
    def __init__(self, fail_arm=None):
        super().__init__()
        self.plans, self.actions, self.fail_arm = [], [], fail_arm

    def plan_joint_path(self, arm, position, quaternion):
        self.plans.append(arm)
        if arm == self.fail_arm:
            raise ValueError('planner failed')
        self.pending[arm] = np.r_[position, quaternion]
        return self.arms[arm]['joints'] + np.linspace(.01, .04, 4)[:, None] * np.ones((1, 6))

    def step(self, action):
        self.actions.append({k: {a: np.array(v).copy() for a, v in values.items()} for k, values in action.items()})
        return super().step(action)


class PlanningTest(unittest.TestCase):
    def move(self, module, env, targets):
        if 'cap' in module.__name__:
            return call(env, 'run_code', code=f'print(robot.move({targets!r}, max_steps=24))\nprint("AFTER_MOVE")')
        return call(env, 'move', targets=targets, max_steps=24)

    def test_all_four_entry_points_use_planner_and_delay_gripper(self):
        outputs = []
        for module in MODULES:
            with self.subTest(module=module.__name__):
                native = PlannedEnvironment()
                env = module.RoboDojoWrapper(native, motion_planner='curobo')
                observation, _ = env.reset()
                target = {'arm': 'left', 'pose': observation['arms']['left']['pose'].tolist(), 'gripper': 0.}
                target['pose'][2] += .03
                feedback = self.move(module, env, [target])
                self.assertTrue(feedback['ok'], feedback)
                self.assertEqual(native.plans, ['left'])
                self.assertEqual(native.ik_calls, 0)
                self.assertEqual(feedback['steps'], 10)  # Four path steps, six gripper dwell steps.
                self.assertEqual([float(a['grippers']['left']) for a in native.actions], [1.] * 4 + [0.] * 6)
                self.assertTrue(feedback['motion']['targets_reached'])
                outputs.append(np.stack([a['joints']['left'] for a in native.actions]))
        for output in outputs[1:]:
            np.testing.assert_array_equal(output, outputs[0])

    def test_prefix_discards_gripper_suffix_and_cap_program_statements(self):
        for module in MODULES:
            native = PlannedEnvironment()
            env = module.RoboDojoWrapper(native, motion_planner='curobo', control_cap=3)
            observation, _ = env.reset()
            target = {'arm': 'left', 'pose': observation['arms']['left']['pose'].tolist(), 'gripper': 0.}
            feedback = self.move(module, env, [target])
            self.assertTrue(feedback['control_cap_reached'])
            self.assertEqual(feedback['steps'], 3)
            self.assertNotIn('AFTER_MOVE', feedback.get('output', ''))
            self.assertEqual(float(env.observation['arms']['left']['gripper_command']), 1.)
            # A following hold must not resume the discarded plan or change the gripper command.
            if 'cap' in module.__name__:
                feedback = call(env, 'run_code', code='robot.hold()')
            else:
                feedback = call(env, 'hold')
            self.assertTrue(feedback['ok'])
            self.assertEqual(float(env.observation['arms']['left']['gripper_command']), 1.)

    def test_failed_second_arm_plan_executes_neither_arm(self):
        for module in MODULES:
            native = PlannedEnvironment(fail_arm='right')
            env = module.RoboDojoWrapper(native, motion_planner='curobo')
            observation, _ = env.reset()
            targets = [{'arm': a, 'pose': observation['arms'][a]['pose'].tolist()} for a in ('left', 'right')]
            feedback = self.move(module, env, targets)
            self.assertFalse(feedback['ok'])
            self.assertEqual(feedback['steps'], 0)
            self.assertEqual(native.actions, [])

    def test_cap_limit_covers_multiple_robot_calls_with_ik_too(self):
        for module in (cap_robodojo, cap_depth_robodojo):
            env = module.RoboDojoWrapper(PlannedEnvironment(), control_cap=3)
            env.reset()
            feedback = call(env, 'run_code', code='robot.hold(2)\nrobot.hold(2)\nprint("AFTER_MOVE")')
            self.assertEqual(feedback['steps'], 3)
            self.assertNotIn('AFTER_MOVE', feedback['output'])

    def test_retiming_preserves_detours_and_velocity_bounds(self):
        env = RoboDojoEnv.__new__(RoboDojoEnv)
        robot = SimpleNamespace(robot_name='arm', entity_origin_pose=[0.] * 7, arm_joint_indices=list(range(6)))
        path = np.array([[0.] * 6, [.3] * 6, [-.1] * 6])
        planner = mock.Mock()
        planner.plan_path.return_value = {'status': 'Success', 'position': path}
        limits = mock.MagicMock()
        limits.__getitem__.return_value.detach.return_value.cpu.return_value.numpy.return_value = np.ones(6)
        manager = SimpleNamespace(get_robot_by_arm_name=lambda _: robot, planner={'arm': planner},
            get_joint=lambda *a, **kw: {0: np.zeros(6)}, robot_list=[robot],
            robot_key=[SimpleNamespace(data=SimpleNamespace(joint_vel_limits=limits))])
        env.sim = SimpleNamespace(robot_manager=manager, obs_manager=SimpleNamespace(collect_freq=25))
        retimed = env.plan_joint_path('left', [0., 0., 1.], [1., 0., 0., 0.])
        self.assertEqual(len(retimed), 18)
        self.assertGreater(retimed[:, 0].max(), .26)
        self.assertLessEqual(np.abs(np.diff(np.vstack([np.zeros(6), retimed]), axis=0)).max(), .04 + 1e-10)
        np.testing.assert_allclose(retimed[-1], -.1)


class ObservationAblationTest(unittest.TestCase):
    def test_three_conditions_reach_transport_without_hidden_depth_queries(self):
        for module in (direct_depth_robodojo, cap_depth_robodojo):
            for images, queries in ((False, False), (True, False), (True, True)):
                with self.subTest(module=module.__name__, images=images, queries=queries):
                    native = DepthEnvironment()
                    env = module.RoboDojoWrapper(native, depth_queries=queries)
                    observation, _ = env.reset()
                    if images:
                        observation['depth_images'], observation['depth_errors'] = env.depth_images()
                    requests = []

                    def respond(request):
                        requests.append(json.loads(request.content))
                        return httpx.Response(200, json={'choices': [{'message': {'tool_calls': [{
                            'id': 't', 'type': 'function', 'function': {'name': 'finish',
                            'arguments': '{"status":"success","summary":"test"}'}}]}}]})

                    with mock.patch.dict(os.environ, {'CLEANRUA_MODEL_NAME': 'test',
                            'CLEANRUA_BASE_URL': 'http://test.invalid', 'CLEANRUA_API_KEY': 'test'}), mock.patch.object(
                            httpx, 'HTTPTransport', return_value=httpx.MockTransport(respond)):
                        agent = module.RUAgent(module.Args(depth_images=images, depth_queries=queries), env.schemas())
                        try:
                            agent.reset('task', 100)
                            agent.get_action(observation)
                        finally:
                            agent.close()
                    request = requests[0]
                    parts = request['messages'][-1]['content']
                    self.assertEqual(sum(p['type'] == 'image_url' for p in parts), 2 if images else 1)
                    self.assertEqual('depth_points' in json.dumps(request['tools']), queries)
                    self.assertEqual('depth_points' in request['messages'][0]['content'], queries)
                    if not queries:
                        reads = native.reads
                        with self.assertRaisesRegex(ValueError, 'disabled'):
                            env._depth_points('head', [[1, 1]])
                        self.assertEqual(native.reads, reads)
                    if not images and not queries:
                        self.assertEqual(native.reads, 0)


if __name__ == '__main__':
    unittest.main()
