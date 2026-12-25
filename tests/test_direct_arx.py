"""CPU-only tests for ARX X5 and the shared Franka workstation contract."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from cleanrua import direct_arx, direct_franka
from cleanrua_utils.arx_env import ARXEnv
from cleanrua_utils.franka_env import FrankaEnv


class Arm:
    def __init__(self, joints=6):
        self.pose = np.array([.4, 0., .3, 0., 0., 0.])
        self.joints = np.zeros(joints)
        self.opening = 1.
        self.stop = Mock()
        self.close = Mock()

    def state(self):
        return {'pose': self.pose.copy(), 'joints': self.joints.copy(), 'gripper': self.opening}

    def move_pose(self, pose):
        self.pose = np.array(pose)

    def set_gripper(self, opening):
        self.opening = opening


class Camera:
    def read(self):
        return np.zeros((48, 64, 3), np.uint8)

    def close(self):
        pass


class Coordinator:
    def __init__(self, arms):
        self.arms = arms
        self.stop = Mock()

    def move_poses(self, poses):
        for name, pose in poses.items():
            self.arms[name].move_pose(pose)


def config():
    return {'arms': {'right': {'driver': f'{__name__}:Arm', 'workspace_m': [[.2, -.3, .05], [.7, .3, .6]],
                               'max_translation_m': .1, 'max_rotation_rad': .5}},
            'cameras': {'front': {'driver': f'{__name__}:Camera'}},
            'camera_calibration': {'front': {'intrinsic_K': np.eye(3).tolist()}}}


def target(x=.45, opening=None):
    return {'pose': [x, 0., .3, 0., 0., 0.], 'gripper': opening}


class ARXTests(unittest.TestCase):
    def make_env(self, cfg=None, **kwargs):
        env = ARXEnv(cfg or config(), enable_motion=True, **kwargs)
        self.addCleanup(env.close)
        env.reset()
        return env

    def test_read_only_and_camera_calibration(self):
        with ARXEnv(config(), render_mode='rgb_array') as env:
            obs, info = env.reset()
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(obs['arms']['right']['joints'].shape, (6,))
            np.testing.assert_array_equal(obs['cameras']['front']['intrinsic_K'], np.eye(3))
            self.assertEqual(env.render().shape, (48, 64, 3))
            self.assertEqual(info['step_limit'], 100)
            self.assertEqual(env.evaluate(), {'success': None, 'score': None})
            with self.assertRaises(RuntimeError):
                env.step({'arms': {'right': target()}})
        env.arms['right'].driver.close.assert_called_once()

    def test_wrong_joint_count_rejected(self):
        for cls, count in [(ARXEnv, 7), (FrankaEnv, 6)]:
            cfg = config()
            cfg['arms']['right']['args'] = {'joints': count}
            with self.assertRaisesRegex(ValueError, 'joints'):
                cls(cfg)

    def test_station_frame_and_separate_tool(self):
        cfg = config()
        cfg['arms']['right'].update(station_T_base=[1., 0., 0., 0., 0., 0.], tool={'driver': f'{__name__}:Arm'})
        env = self.make_env(cfg, step_limit=1)
        obs, reward, done, truncated, info = env.step({'arms': {'right': target(1.45, .25)}})
        self.assertAlmostEqual(env.arms['right'].driver.pose[0], .45)
        self.assertAlmostEqual(obs['arms']['right']['pose'][0], 1.45)
        self.assertEqual(obs['arms']['right']['gripper'], .25)
        self.assertEqual(env.arms['right'].driver.opening, 1.)
        self.assertEqual((obs['native_steps'], reward, done, truncated, info), (1, 0., False, True, {}))

    def test_dual_arm(self):
        cfg = config()
        cfg['arms']['left'] = cfg['arms']['right'].copy()
        cfg['cameras']['side'] = cfg['cameras']['front'].copy()
        pair = {'arms': {'left': target(.42), 'right': target(.46)}}
        single = {'arms': {'left': {'pose': np.array(target(.43)['pose'])}}}
        env = self.make_env(cfg)
        with self.assertRaisesRegex(ValueError, 'coordinator'):
            env.step(pair)
        self.assertTrue(env.action_space.contains(single))
        self.assertFalse(env.action_space.contains({'arms': {}}))
        self.assertFalse(env.action_space.contains({'arms': {'left': {}}}))
        self.assertFalse(env.action_space.contains({'arms': {'unknown': target()}}))
        obs = env.step(single)[0]
        self.assertEqual(obs['arms']['right']['pose'][0], .4)
        self.assertEqual(obs['arms']['left']['pose'][0], .43)
        cfg['coordinator'] = {'driver': f'{__name__}:Coordinator'}
        env = self.make_env(cfg)
        obs = env.step(pair)[0]
        self.assertEqual(set(obs['cameras']), {'front', 'side'})
        for name in pair['arms']:
            np.testing.assert_allclose(obs['arms'][name]['pose'], pair['arms'][name]['pose'])

    def test_refusal_and_limits_do_not_move(self):
        env = self.make_env()
        arm = env.arms['right'].driver
        arm.move_pose = Mock(side_effect=ValueError('refused'))
        for x in (.8, .6, np.nan, .45):
            with self.assertRaises(ValueError):
                env.step({'arms': {'right': target(x)}})
        arm.move_pose.assert_called_once()
        arm.stop.assert_not_called()
        self.assertTrue(env.motion_enabled)

    def test_uncertain_execution_stops(self):
        for error in ('arrival', 'gripper', 'observation'):
            env = self.make_env()
            arm = env.arms['right'].driver
            if error == 'arrival':
                arm.move_pose = Mock()
            elif error == 'gripper':
                arm.set_gripper = Mock(side_effect=RuntimeError('opening not confirmed'))
            else:
                env.cameras['front'].read = Mock(side_effect=ValueError('bad frame'))
            with self.assertRaises(RuntimeError):
                env.step({'arms': {'right': target(.45, .5)}})
            arm.stop.assert_called_once()
            self.assertFalse(env.motion_enabled)

    def test_direct_segmentation_matches_franka(self):
        schemas, feedback = [], []
        for cls, count in [(ARXEnv, 6), (FrankaEnv, 7)]:
            cfg = config()
            cfg['arms']['right']['args'] = {'joints': count}
            with direct_franka.FrankaWrapper(cls(cfg, enable_motion=True)) as wrapper:
                wrapper.reset()
                arm = wrapper.unwrapped.arms['right'].driver
                arm.set_gripper = Mock(wraps=arm.set_gripper)
                obs = wrapper.step({'name': 'move', 'arguments': json.dumps(
                    {'targets': [{'arm': 'right', **target(.65, .2)}]})})[0]
                arm.set_gripper.assert_called_once_with(.2)
                schemas.append(wrapper.schemas())
                feedback.append(json.loads(obs['feedback']))
        self.assertEqual(schemas[0], schemas[1])
        self.assertEqual(feedback[0], feedback[1])
        self.assertEqual(feedback[0]['steps'], 3)

    def test_read_only_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / 'station.json'
            profile.write_text(json.dumps(config()))
            paths = [str(Path(__file__).resolve().parent), os.environ.get('PYTHONPATH', '')]
            result = subprocess.run([sys.executable, '-m', 'cleanrua_utils.arx_env', str(profile), '--out', folder],
                                    env={**os.environ, 'PYTHONPATH': os.pathsep.join(paths)},
                                    capture_output=True, text=True, check=True)
            self.assertEqual(len(json.loads(result.stdout)['arms']['right']['joints']), 6)
            self.assertTrue((root / 'front.png').is_file())

    def test_direct_entry_point(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / 'station.json'
            profile.write_text(json.dumps(config()))
            args = direct_arx.Args(config=profile, output_dir=root, capture_video=False, ask_outcome=False)
            reply = Mock()
            finish = {'name': 'finish', 'arguments': json.dumps({'status': 'success', 'summary': 'test'})}
            reply.json.return_value = {'choices': [{'message': {'role': 'assistant',
                                        'tool_calls': [{'type': 'function', 'id': '1', 'function': finish}]}}]}
            with (patch.dict(os.environ, CLEANRUA_MODEL_NAME='mock', CLEANRUA_API_KEY='offline',
                             CLEANRUA_BASE_URL='https://offline.invalid/v1'),
                  patch('httpx.Client.post', return_value=reply) as send):
                direct_arx.run(args)
            self.assertIn('ARX X5', send.call_args.kwargs['json']['messages'][0]['content'])
            result = json.loads(next(root.glob('*/result.json')).read_text())
            self.assertEqual((result['algorithm'], result['stop_reason'], result['success']), ('direct_arx', 'finish', None))


if __name__ == '__main__':
    unittest.main()
