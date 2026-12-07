"""CPU tests for Direct-SOLVE on RoboDojo: keypose sequences, arrive-then-actuate, slip, 3D queries, and visual history."""
import json
import os
import unittest
import warnings
from unittest import mock

import gymnasium as gym
import httpx
import numpy as np
from gymnasium.utils.env_checker import check_env
from scipy.spatial.transform import Rotation

from cleanrua import direct_solve_robodojo as solve
from test_direct_robodojo import FakeRoboDojo


class RecordingFakeRoboDojo(FakeRoboDojo):
    """Records every joint-level action step and supports configurable gripper contact / slip."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_log = []
        self.object_width = {'left': .2, 'right': .2}  # 0.2 = empty closed; >0.25 = holding object.
        self.slip_at_step: int | None = None

    def reset(self, *, seed=None, options=None):
        self.action_log.clear()
        return super().reset(seed=seed, options=options)

    def plan_joint_path(self, arm, position, quaternion):
        self.pending[arm] = np.concatenate([position, quaternion])
        return np.tile(self.arms[arm]['joints'] + .02, (2, 1))

    def step(self, action):
        self.action_log.append({
            'joints': {a: action['joints'][a].copy() for a in ('left', 'right')},
            'grippers': {a: float(action['grippers'][a]) for a in ('left', 'right')},
        })
        if self.slip_at_step is not None and self.steps + 1 >= self.slip_at_step:
            self.object_width['left'] = .2
        assert self.action_space.contains(action), 'wrapper must emit joint-level actions'
        for a in ('left', 'right'):
            command = np.array(action['grippers'][a], np.float64)
            floor = self.object_width[a]
            self.arms[a].update(joints=action['joints'][a].copy(),
                                gripper=np.clip(command, floor, 1.), gripper_command=command)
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
        # Render a distinctive textured object top face at z = 0.86 over x in [-0.04, 0.08], y in [-0.18, -0.06].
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

    def plan_joint_path(self, arm, position, quaternion):
        self.pending[arm] = np.concatenate([position, quaternion])
        return np.tile(self.arms[arm]['joints'] + .02, (2, 1))

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, json.loads(obs['feedback']), terminated

    def test_gymnasium_api_and_schemas(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            check_env(solve.RoboDojoWrapper(FakeRoboDojo()), skip_render_check=True)
        schemas = {t['function']['name']: t['function'] for t in self.env.schemas()}
        self.assertEqual(set(schemas), {'query_points', 'move_eef', 'hold', 'finish'})
        self.assertNotIn('$ref', json.dumps(schemas))
        self.assertTrue(all(schema['description'] for schema in schemas.values()))

    def test_arrive_then_actuate_and_partial_dimension_inheritance(self):
        self.raw.object_width['left'] = .42  # Simulate grasping a block of width 0.42.
        start = self.env.observation['arms']['left']['pose'].copy()
        grasp_pos = (start[:3] + [0., 0., -.06]).tolist()
        lift_pos = (start[:3] + [0., .04, .03]).tolist()
        obs, feedback, _ = self.step(call('move_eef', note='Descend, grasp block, then lift.', keyposes=[
            {'left': {'position': grasp_pos, 'gripper': 0., 'ramp': 0}},
            {'left': {'position': lift_pos, 'ramp': 0}},  # Orientation & gripper=0 inherited automatically.
        ]))
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((feedback['completed_keyposes'], feedback['stop_reason']), (2, 'completed'))
        self.assertEqual(feedback['grippers']['left']['status'], 'holding_object')
        np.testing.assert_allclose(obs['arms']['left']['pose'][:3], lift_pos, atol=.01)
        np.testing.assert_allclose(obs['arms']['left']['pose'][3:], start[3:], atol=1e-6)
        self.assertEqual(obs['arms']['left']['gripper_command'], 0.)

        # Verify arrive-then-actuate: during the pose descent steps, gripper stayed at 1.0 before switching to 0.0.
        gripper_trace = [entry['grippers']['left'] for entry in self.raw.action_log]
        first_close = gripper_trace.index(0.)
        self.assertGreaterEqual(first_close, 2)  # 6 cm at <=4.5 cm/step takes >=2 pose steps before closing.
        self.assertTrue(all(g == 1. for g in gripper_trace[:first_close]))
        self.assertTrue(all(g == 0. for g in gripper_trace[first_close:]))

    def test_bimanual_keypose_and_explicit_nulls(self):
        arms = self.env.observation['arms']
        obs, feedback, _ = self.step(call('move_eef', keyposes=[{
            'left': {'position': (arms['left']['pose'][:3] + [0., .03, 0.]).tolist(), 'orientation': None, 'gripper': None},
            'right': {'position': (arms['right']['pose'][:3] + [0., .03, 0.]).tolist(), 'orientation': None},
        }]))
        self.assertEqual((feedback['ok'], feedback['completed_keyposes'], feedback['stop_reason']), (True, 1, 'completed'))
        self.assertEqual(set(feedback['errors']), {'left', 'right'})

    def test_slip_detection_aborts_remaining_keyposes(self):
        self.raw.object_width['left'] = .5
        start = self.env.observation['arms']['left']['pose'][:3]
        # Keypose 0 closes on object (0.5); Keypose 1 lifts 12 cm, object slips out on step 5; Keypose 2 should be skipped.
        self.raw.slip_at_step = 5
        obs, feedback, _ = self.step(call('move_eef', keyposes=[
            {'left': {'gripper': 0.}},
            {'left': {'position': (start + [0., 0., .12]).tolist(), 'ramp': 0}},
            {'left': {'position': (start + [.15, 0., .12]).tolist(), 'ramp': 0}},
        ]))
        self.assertEqual((feedback['ok'], feedback['stop_reason'], feedback['slipped_arm']), (True, 'slip', 'left'))
        self.assertEqual((feedback['completed_keyposes'], feedback['failed_keypose']), (1, 1))
        self.assertEqual(feedback['grippers']['left']['status'], 'closed_empty')

    def test_ik_failure_reports_exact_failed_keypose(self):
        env = solve.RoboDojoWrapper(RecordingFakeRoboDojo(ik_fails_after=2))
        obs, _ = env.reset()
        p0 = (obs['arms']['left']['pose'][:3] + [0., 0., .03]).tolist()
        p1 = (obs['arms']['left']['pose'][:3] + [0., 0., .15]).tolist()
        obs, *_ = env.step(call('move_eef', keyposes=[
            {'left': {'position': p0, 'ramp': 0}},
            {'left': {'position': p1, 'ramp': 0}},
        ]))
        feedback = json.loads(obs['feedback'])
        self.assertEqual((feedback['ok'], feedback['completed_keyposes'], feedback['failed_keypose'],
                          feedback['stop_reason']), (False, 1, 1, 'ik_failed'))
        self.assertIn('Keypose 1', feedback['error'])

    def test_query_points_rgb_triangulation_and_table_fallback(self):
        env = solve.RoboDojoWrapper(StereoFakeRoboDojo())
        obs, _ = env.reset()
        # Project world point [0.02, -0.12, 0.86] into `head` camera:
        head = obs['cameras']['head']
        p_opt = np.linalg.inv(head['T_world_from_optical'])[:3] @ np.array([.02, -.12, .86, 1.])
        uv = head['intrinsic_K'] @ (p_opt / p_opt[2])
        u, v = int(round(uv[0])), int(round(uv[1]))

        obs, *_ = env.step(call('query_points', note='Measure object top and background table.', points=[
            {'camera': 'head', 'u': u, 'v': v, 'label': 'obj_top'},
            {'camera': 'head', 'u': 12, 'v': 12, 'label': 'table_bg'},
        ]))
        feedback = json.loads(obs['feedback'])
        self.assertEqual((feedback['ok'], feedback['steps'], obs['native_steps']), (True, 0, 0))
        top, bg = feedback['points']
        self.assertEqual((top['label'], top['source'], top['matched_camera']), ('obj_top', 'triangulated', 'left_wrist'))
        self.assertGreater(top['confidence'], .9)
        np.testing.assert_allclose(top['xyz'], [.02, -.12, .86], atol=.004)
        self.assertEqual((bg['label'], bg['source']), ('table_bg', 'table_plane'))
        self.assertAlmostEqual(bg['xyz'][2], .765, places=4)

    def test_control_cap_and_curobo_planner(self):
        capped = solve.RoboDojoWrapper(RecordingFakeRoboDojo(), solve.Args(control_cap=2))
        obs, _ = capped.reset()
        goal = (obs['arms']['left']['pose'][:3] + [0., 0., .15]).tolist()
        obs, *_ = capped.step(call('move_eef', keyposes=[{'left': {'position': goal, 'ramp': 0}}]))
        feedback = json.loads(obs['feedback'])
        self.assertEqual((feedback['steps'], feedback['control_cap_reached'], feedback['stop_reason']),
                         (2, True, 'control_cap'))

        planned = solve.RoboDojoWrapper(RecordingFakeRoboDojo(), solve.Args(motion_planner='curobo'))
        obs, _ = planned.reset()
        p0 = (obs['arms']['left']['pose'][:3] + [0., 0., .04]).tolist()
        obs, *_ = planned.step(call('move_eef', keyposes=[{'left': {'position': p0, 'gripper': 0.}}]))
        feedback = json.loads(obs['feedback'])
        self.assertEqual((feedback['ok'], feedback['completed_keyposes'], feedback['stop_reason']),
                         (True, 1, 'completed'))

    def test_invalid_calls_become_feedback_without_motion(self):
        for action in [call('fly'), {'name': 'hold', 'arguments': '{bad'}, call('move_eef', keyposes=[]),
                       call('move_eef', keyposes=[{}]), call('move_eef', keyposes=[{'left': {}}]),
                       call('query_points', points=[]), call('query_points', points=[{'camera': 'head', 'u': 99, 'v': 0}]),
                       call('finish', status='success', summary='')]:
            obs, feedback, terminated = self.step(action)
            self.assertFalse(feedback['ok'], action)
            self.assertEqual((feedback['steps'], obs['native_steps'], terminated), (0, 0, False))


class SolveAgentTest(unittest.TestCase):
    def test_two_frame_visual_history_and_session_bridge_transport(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            n = len(requests)
            return httpx.Response(200, json={'usage': {'total_tokens': 10}, 'choices': [{'message': {
                'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'call-{n}', 'type': 'function',
                    'function': {'name': 'hold', 'arguments': '{"steps": 1, "note": "wait"}'}}]}}]})

        env_vars = {'CLEANRUA_API_KEY': 'k', 'CLEANRUA_BASE_URL': 'http://bridge.invalid/v1',
                    'CLEANRUA_MODEL_NAME': 'session'}
        env = solve.RoboDojoWrapper(FakeRoboDojo())
        obs, _ = env.reset()
        with mock.patch.dict(os.environ, env_vars), mock.patch.object(
                httpx, 'HTTPTransport', return_value=httpx.MockTransport(handler)):
            agent = solve.RUAgent(solve.Args(image_history=2), env.schemas())
            try:
                agent.reset('Task: test.', step_limit=800)
                for _ in range(3):
                    action = agent.get_action(obs)
                    obs, *_ = env.step(action)
            finally:
                agent.close()

        count_imgs = lambda req: sum(
            part.get('type') == 'image_url'
            for msg in req['messages'] if isinstance(msg['content'], list)
            for part in msg['content'])
        # FakeRoboDojo has 1 camera ('head'): turn 1 sends 1 image, turn 2 sends 2, turn 3 still sends 2 (turn 1 evicted).
        self.assertEqual([count_imgs(r) for r in requests], [1, 2, 2])
        # Turn 3's oldest turn keeps compact text without images.
        self.assertTrue(isinstance(requests[2]['messages'][2]['content'], str))
        self.assertTrue(requests[2]['messages'][2]['content'].startswith('Past observation: '))


if __name__ == '__main__':
    unittest.main()
