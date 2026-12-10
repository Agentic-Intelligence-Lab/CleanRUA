"""CPU tests for Direct-SOLVE on RoboDojo: sparse ordered keyposes, arrive-then-actuate, cross-view point queries."""
import json
import unittest
import warnings

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env
from scipy.spatial.transform import Rotation

from cleanrua.experimental import direct_solve_robodojo as solve
from test_direct_robodojo import FakeRoboDojo


class RecordingFakeRoboDojo(FakeRoboDojo):
    """Records every joint-level action step and lets the fingers stop on a grasped object."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_log = []
        self.object_width = .2  # 0.2 = empty closed; 0.42 = a grasped block holds the fingers at 0.42.

    def reset(self, *, seed=None, options=None):
        self.action_log.clear()
        return super().reset(seed=seed, options=options)

    def step(self, action):
        self.action_log.append({'joints': {a: action['joints'][a].copy() for a in ('left', 'right')},
                                'grippers': {a: float(action['grippers'][a]) for a in ('left', 'right')}})
        assert self.action_space.contains(action), 'wrapper must emit joint-level actions'
        for a in ('left', 'right'):
            command = np.array(action['grippers'][a], np.float64)
            self.arms[a].update(joints=action['joints'][a].copy(),
                                gripper=np.clip(command, self.object_width, 1.), gripper_command=command)
            if a in self.pending and not self.stuck:
                self.arms[a]['ee_pose'] = self.pending.pop(a)
        self.steps += 1
        return self._obs(), 0., False, False, {'success': False}


class StereoFakeRoboDojo(FakeRoboDojo):
    """Synthetic calibrated two-camera scene with a textured horizontal patch at world [0.02, -0.12, 0.86]."""

    def __init__(self):
        box = lambda shape, low=-np.inf, high=np.inf, dtype=np.float64: gym.spaces.Box(low, high, shape, dtype)
        arm = gym.spaces.Dict({'joints': box((6,)), 'ee_pose': box((7,)), 'gripper': box((), 0, 1),
                               'gripper_command': box((), 0, 1)})
        self.action_space = gym.spaces.Dict({'joints': gym.spaces.Dict({a: box((6,)) for a in ('left', 'right')}),
                                             'grippers': gym.spaces.Dict({a: box((), 0, 1) for a in ('left', 'right')})})
        cam_space = gym.spaces.Dict({'rgb': box((96, 96, 3), 0, 255, np.uint8),
                                     'intrinsic_K': box((3, 3)), 'T_world_from_optical': box((4, 4))})
        self.observation_space = gym.spaces.Dict({
            'arms': gym.spaces.Dict({a: arm for a in ('left', 'right')}),
            'cameras': gym.spaces.Dict({'head': cam_space, 'left_wrist': cam_space}),
            'native_steps': gym.spaces.Discrete(801)})
        self.ik_fails_after, self.ik_calls, self.stuck = None, 0, False

    @staticmethod
    def _render_view(k_mat: np.ndarray, t_world_from_opt: np.ndarray) -> np.ndarray:
        h, w = 96, 96
        us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        rays_opt = np.linalg.inv(k_mat) @ np.vstack([us.ravel(), vs.ravel(), np.ones(h * w)])
        rays_w = t_world_from_opt[:3, :3] @ rays_opt
        origin = t_world_from_opt[:3, 3]
        img = np.full((h * w, 3), 180, dtype=np.uint8)  # Uniform untextured gray table background.
        t_obj = (.86 - origin[2]) / rays_w[2]
        xw = origin[0] + t_obj * rays_w[0]
        yw = origin[1] + t_obj * rays_w[1]
        hit = (t_obj > .05) & (xw >= -.04) & (xw <= .08) & (yw >= -.18) & (yw <= -.06)
        r = np.clip(128 + 90 * np.sin((xw[hit] - .02) * 95.) + 30 * np.cos((yw[hit] + .12) * 70.), 0, 255)
        g = np.clip(120 + 85 * np.cos((yw[hit] + .12) * 110.), 0, 255)
        b = np.clip(110 + 95 * np.sin((xw[hit] + yw[hit]) * 85.), 0, 255)
        img[hit] = np.stack([r, g, b], axis=-1).astype(np.uint8)
        return img.reshape(h, w, 3)

    def _obs(self):
        k_mat = np.array([[90., 0., 47.5], [0., 90., 47.5], [0., 0., 1.]])
        t_head = np.eye(4)
        t_head[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., 0.]).as_matrix()  # Looking straight -Z.
        t_head[:3, 3] = [0., -.12, 1.30]
        t_wrist = np.eye(4)
        t_wrist[:3, :3] = Rotation.from_euler('xyz', [np.pi, -.32, 0.]).as_matrix()  # Angled inward from x=-0.15.
        t_wrist[:3, 3] = [-.15, -.12, 1.25]
        cameras = {
            'head': {'rgb': self._render_view(k_mat, t_head), 'intrinsic_K': k_mat.copy(),
                     'T_world_from_optical': t_head},
            'left_wrist': {'rgb': self._render_view(k_mat, t_wrist), 'intrinsic_K': k_mat.copy(),
                           'T_world_from_optical': t_wrist},
        }
        return {'arms': {a: {k: np.array(v) for k, v in arm.items()} for a, arm in self.arms.items()},
                'cameras': cameras, 'native_steps': self.steps}


def call(name, **arguments):
    return {'name': name, 'arguments': json.dumps(arguments)}


class SolveWrapperTest(unittest.TestCase):
    def setUp(self):
        self.raw = RecordingFakeRoboDojo()
        self.env = solve.RoboDojoWrapper(self.raw)
        self.env.reset(seed=0)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, json.loads(obs['feedback']), terminated

    def test_gymnasium_api_and_schemas(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            check_env(solve.RoboDojoWrapper(FakeRoboDojo()), skip_render_check=True)
        schemas = {t['function']['name']: t['function'] for t in self.env.schemas()}
        self.assertEqual(set(schemas), {'query_points', 'move_eef', 'hold', 'capture_scene', 'finish'})
        self.assertNotIn('$ref', json.dumps(schemas))
        self.assertTrue(all(schema['description'] for schema in schemas.values()))
        keypose = schemas['move_eef']['parameters']['properties']['keyposes']
        self.assertEqual((keypose['minItems'], keypose['maxItems']), (1, 5))

    def test_arrive_then_actuate_and_partial_dimension_inheritance(self):
        self.raw.object_width = .42  # Simulate grasping a block that holds the fingers at 0.42.
        start = self.env.observation['arms']['left']['pose'].copy()
        grasp = (start[:3] + [0., 0., -.06]).tolist()
        lift = (start[:3] + [0., .04, .03]).tolist()
        obs, feedback, _ = self.step(call('move_eef', note='Descend, grasp block, then lift.', keyposes=[
            {'left': {'position': grasp, 'gripper': 0.}},
            {'left': {'position': lift}},  # Orientation and gripper stay at their previous commands.
        ]))
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((feedback['total_keyposes'], feedback['completed_keyposes'], feedback['stop_reason']),
                         (2, 2, 'completed'))
        np.testing.assert_allclose(obs['arms']['left']['pose'][:3], lift, atol=.01)
        np.testing.assert_allclose(obs['arms']['left']['pose'][3:], start[3:], atol=1e-6)
        self.assertEqual(float(obs['arms']['left']['gripper_command']), 0.)
        # The gripper closes only after the arm has arrived: the descent takes >=2 steps with the gripper open.
        trace = [entry['grippers']['left'] for entry in self.raw.action_log]
        first_close = trace.index(0.)
        self.assertGreaterEqual(first_close, 2)
        self.assertTrue(all(g == 1. for g in trace[:first_close]))

    def test_bimanual_keypose_and_null_fields_hold(self):
        arms = self.env.observation['arms']
        obs, feedback, _ = self.step(call('move_eef', keyposes=[{
            'left': {'position': (arms['left']['pose'][:3] + [0., .03, 0.]).tolist(), 'orientation': None,
                     'gripper': None},
            'right': {'position': (arms['right']['pose'][:3] + [0., .03, 0.]).tolist(), 'orientation': None},
        }]))
        self.assertEqual((feedback['ok'], feedback['completed_keyposes'], feedback['stop_reason']),
                         (True, 1, 'completed'))
        self.assertEqual(set(feedback['errors']), {'left', 'right'})

    def test_ik_failure_reports_the_exact_failed_keypose(self):
        env = solve.RoboDojoWrapper(RecordingFakeRoboDojo(ik_fails_after=2))
        obs, _ = env.reset()
        p0 = (obs['arms']['left']['pose'][:3] + [0., 0., .03]).tolist()
        p1 = (obs['arms']['left']['pose'][:3] + [0., 0., .15]).tolist()
        obs, *_ = env.step(call('move_eef', keyposes=[{'left': {'position': p0}}, {'left': {'position': p1}}]))
        feedback = json.loads(obs['feedback'])
        self.assertEqual((feedback['ok'], feedback['completed_keyposes'], feedback['failed_keypose'],
                          feedback['stop_reason']), (False, 1, 1, 'ik_failed'))
        self.assertIn('inverse-kinematics', feedback['error'])

    def test_query_points_triangulate_across_views_and_hold_physics(self):
        env = solve.RoboDojoWrapper(StereoFakeRoboDojo())
        obs, _ = env.reset()
        head = obs['cameras']['head']
        p_opt = np.linalg.inv(head['T_world_from_optical'])[:3] @ np.array([.02, -.12, .86, 1.])
        uv = head['intrinsic_K'] @ (p_opt / p_opt[2])
        u, v = int(round(uv[0])), int(round(uv[1]))
        obs, *_ = env.step(call('query_points', points=[{'camera': 'head', 'u': u, 'v': v, 'label': 'obj_top'}]))
        feedback = json.loads(obs['feedback'])
        self.assertEqual((feedback['ok'], feedback['steps'], obs['native_steps']), (True, 0, 0))
        top = feedback['points'][0]
        self.assertEqual((top['label'], top['source'], top['matched_camera']), ('obj_top', 'triangulated', 'left_wrist'))
        self.assertGreater(top['confidence'], .9)
        np.testing.assert_allclose(top['xyz'], [.02, -.12, .86], atol=.004)
        self.assertEqual(env.point_queries, 1)

    def test_query_points_fallback_height_and_no_match(self):
        env = solve.RoboDojoWrapper(StereoFakeRoboDojo())
        obs, _ = env.reset()
        obs, *_ = env.step(call('query_points', points=[
            {'camera': 'head', 'u': 8, 'v': 8, 'label': 'table', 'fallback_z': .765},
            {'camera': 'head', 'u': 90, 'v': 8, 'label': 'corner'}]))
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        table, corner = feedback['points']
        self.assertEqual((table['source'], table['confidence']), ('fallback_z', 0.))
        self.assertAlmostEqual(table['xyz'][2], .765, places=4)
        self.assertEqual((corner['source'], corner['xyz']), ('no_match', None))

    def test_point_query_budget_becomes_feedback(self):
        env = solve.RoboDojoWrapper(StereoFakeRoboDojo(), max_point_queries=2)
        env.reset()
        obs, *_ = env.step(call('query_points', points=[{'camera': 'head', 'u': 8, 'v': 8, 'fallback_z': .765}] * 3))
        feedback = json.loads(obs['feedback'])
        self.assertFalse(feedback['ok'])
        self.assertIn('budget exhausted', feedback['error'])
        self.assertEqual((feedback['steps'], env.point_queries), (0, 0))

    def test_invalid_calls_become_feedback_without_motion(self):
        for action in [call('fly'), {'name': 'hold', 'arguments': '{bad'}, call('move_eef', keyposes=[]),
                       call('move_eef', keyposes=[{}]), call('move_eef', keyposes=[{'left': {}}]),
                       call('move_eef', keyposes=[{'left': {'position': [0., 0., .9]}}] * 6),
                       call('query_points', points=[]), call('query_points', points=[{'camera': 'head', 'u': 99, 'v': 0}]),
                       call('finish', status='success', summary='')]:
            obs, feedback, terminated = self.step(action)
            self.assertFalse(feedback['ok'], action)
            self.assertEqual((feedback['steps'], obs['native_steps'], terminated), (0, 0, False))


if __name__ == '__main__':
    unittest.main()
