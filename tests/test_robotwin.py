"""CPU contract tests for native RoboTwin adaptation and the four self-contained agents. No network/GPU."""
import copy
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import yaml

from cleanrua.experimental import direct_robotwin as direct, cap_robotwin as cap
from cleanrua.experimental import delegate_robotwin as delegate, monitor_robotwin as monitor
from cleanrua.experimental.robotwin_env import RoboTwinEnv, ARMS, CAMERAS
from cleanrua.experimental.robotwin_policy import encode_observation, RoboTwinPi05, send_message, receive_message


class NativeTask:
    """Native-shaped backend: records ee commands, can stall, and latches success during a trajectory."""
    def __init__(self):
        self.resets, self.actions, self.closes = [], [], 0
        self.stuck, self.success_after = False, None
        self.plan_success = True

    def setup_demo(self, **kwargs):
        self.resets.append(kwargs)
        self.take_action_cnt, self.eval_success = 0, False
        self.poses = {a: np.array([x, 0., .9, 1., 0., 0., 0.]) for a, x in zip(ARMS, (-.3, .3))}
        self.grippers = dict.fromkeys(ARMS, 1.)
        self.joints = {a: np.zeros(6) for a in ARMS}
        self.step_lim = 8

    def play_once(self):
        self.eval_success = self.plan_success
        return {'info': {'object': 'block'}}

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        extrinsic = np.eye(4)
        extrinsic[:3, 3] = [1., 2., 3.]
        return {'observation': {n: {'rgb': np.zeros((4, 6, 3), np.uint8), 'intrinsic_cv': np.eye(3),
                                    'extrinsic_cv': extrinsic[:3], 'cam2world_gl': np.eye(4)} for n in CAMERAS.values()},
                'joint_action': {f'{a}_arm': self.joints[a].copy() for a in ARMS},
                'endpose': {k: v for a in ARMS for k, v in ((f'{a}_endpose', self.poses[a].copy()),
                                                           (f'{a}_gripper', self.grippers[a]))}}

    def take_action(self, action, action_type):
        assert (action_type == 'ee' and action.shape == (16,)) or (action_type == 'qpos' and action.shape == (14,))
        self.actions.append(action.copy())
        self.take_action_cnt += 1
        for i, arm in enumerate(ARMS):
            if not self.stuck:
                if action_type == 'ee':
                    self.poses[arm] = action[8*i:8*i+7].copy()
                else:
                    self.joints[arm] = action[7*i:7*i+6].copy()
            self.grippers[arm] = action[(8*i+7) if action_type == 'ee' else (7*i+6)]
        self.eval_success = self.success_after is not None and self.take_action_cnt >= self.success_after

    def check_success(self):
        return self.eval_success

    def close_env(self):
        self.closes += 1


def policy_observation(native, instruction=None, task_env=None):
    # Same boundary as the official converter; actual native conversion is checked separately with upstream source.
    return {'instruction': instruction, 'vision': native['observation'], 'state': {**native['endpose'],
        **{f'{a}_arm_joint_state': native['joint_action'][f'{a}_arm'] for a in ARMS}}}


class NativeFixture:
    def __init__(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / 'scripts').mkdir()
        (self.root / 'scripts/eval_policy_xpolicylab.py').touch()
        config = self.root / 'env_cfg/task_config'
        config.mkdir(parents=True)
        (config / '_camera_config.yml').write_text(yaml.safe_dump({'D435': {'h': 4, 'w': 6}}))
        (config / '_eval_step_limit.yml').write_text('stack_blocks_two: 8\n')
        self.native = NativeTask()
        self.config = {'camera': {'head_camera_type': 'D435', 'wrist_camera_type': 'D435'}, 'data_type': {},
                       'eval_instruction': 'seen', **{f'{a}_embodiment_config': {'arm_joints_name': [list(range(6))]*2}
                                                     for a in ARMS}}
        self.helper = SimpleNamespace(
            load_task_args=lambda _: (copy.deepcopy(self.config), 'aloha-agilex'),
            build_instruction=lambda *args: 'Stack the green block on the red block at the center.',
            robotwin_obs_to_xpolicylab=policy_observation,
            normalize_action_chunk=lambda actions: actions.get('actions', []) if isinstance(actions, dict) else actions)
        self.patch = patch.dict(sys.modules, {'eval_policy_xpolicylab': self.helper,
                                              'envs.stack_blocks_two': SimpleNamespace(stack_blocks_two=lambda: self.native)})
        self.path = sys.path.copy()
        self.patch.start()

    def env(self, **kwargs):
        return RoboTwinEnv(self.root, **kwargs)

    def close(self):
        self.patch.stop()
        sys.path[:] = self.path
        self.directory.cleanup()


class FakePolicy:
    def __init__(self, **kwargs):
        self.calls, self.bad = [], False

    def call(self, name, obs=None):
        self.calls.append((name, obs))
        if name == 'update_obs':
            self.obs = obs
        if name == 'get_action':
            if self.bad:
                return [{'left_arm_joint_state': [0.]*6}]
            return [{k: v for a in ARMS for k, v in (
                (f'{a}_ee_pose', np.asarray(self.obs['state'][f'{a}_endpose']) + [0, 0, .01*(i+1), 0, 0, 0, 0]),
                (f'{a}_ee_joint_state', [1.]))} for i in range(3)]

    def close(self):
        pass


class JointPolicy(FakePolicy):
    def call(self, name, obs=None):
        if name != 'get_action':
            return super().call(name, obs)
        actions = [{'action_type': 'joint', **{k: v for a in ARMS for k, v in (
            (f'{a}_arm_joint_state', self.obs['state'][f'{a}_arm_joint_state'] + .01*(i+1)),
            (f'{a}_ee_joint_state', [-.1 if a == 'left' else 1.1]))}} for i in range(3)]
        if self.bad:
            actions[1]['right_arm_joint_state'] = [float('nan')]*6
        return actions


def call(env, name, **arguments):
    result = env.step({'name': name, 'arguments': json.dumps(arguments)})
    return result, json.loads(result[0]['feedback'])


class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.fixture = NativeFixture()
        self.env = self.fixture.env()

    def tearDown(self):
        self.env.close()
        self.fixture.close()

    def test_reset_expert_isolated_exact_seed_and_optical_calibration(self):
        cwd = Path.cwd()
        obs, info = self.env.reset(seed=12345)
        self.assertEqual([r['seed'] for r in self.fixture.native.resets], [12345, 12345])
        self.assertEqual(info['seed'], 12345)
        self.assertFalse(self.env.evaluate()['success'])  # Expert success must never leak into the episode.
        self.assertEqual(obs['native_steps'], 0)
        self.assertTrue(self.env.observation_space.contains(obs))
        np.testing.assert_allclose(obs['cameras']['head']['T_world_from_optical'][:3, 3], [-1, -2, -3])
        self.assertEqual(Path.cwd(), cwd)

    def test_rejected_seed_is_not_silently_replaced_and_cwd_restored(self):
        self.fixture.native.plan_success = False
        cwd = Path.cwd()
        with self.assertRaisesRegex(ValueError, 'rejected seed 77'):
            self.env.reset(seed=77)
        self.assertEqual(len(self.fixture.native.resets), 1)
        self.assertEqual(Path.cwd(), cwd)
        self.assertFalse(self.env._started)

    def test_native_action_order_normalization_success_and_terminal_guard(self):
        obs, _ = self.env.reset(seed=100000)
        self.fixture.native.success_after = 1
        poses = {a: obs['arms'][a]['ee_pose'] * [1,1,1,2,2,2,2] for a in ARMS}
        result = self.env.step({'poses': poses, 'grippers': {'left': .2, 'right': .8}})
        np.testing.assert_allclose(self.fixture.native.actions[-1], [-.3,0,.9,1,0,0,0,.2,.3,0,.9,1,0,0,0,.8])
        self.assertEqual(result[1:4], (1., True, False))
        with self.assertRaises(RuntimeError):
            self.env.step({})
        self.assertTrue(self.env.evaluate()['success'])

    def test_invalid_action_cannot_partially_move_and_budget_truncates(self):
        obs, _ = self.env.reset()
        motion = {'poses': {a: obs['arms'][a]['ee_pose'] for a in ARMS}, 'grippers': dict.fromkeys(ARMS, 1.)}
        broken = copy.deepcopy(motion)
        broken['poses']['right'][3:] = 0
        with self.assertRaises(ValueError):
            self.env.step(broken)
        self.assertEqual(self.fixture.native.actions, [])
        for _ in range(8):
            result = self.env.step(motion)
        self.assertEqual(result[1:4], (0., False, True))
        self.assertFalse(self.env.evaluate()['success'])

    def test_no_expert_requires_real_instruction_and_does_not_run_expert(self):
        with self.assertRaises(ValueError):
            self.fixture.env(expert_check=False)
        env = self.fixture.env(expert_check=False, instruction='Move the block.')
        _, info = env.reset(seed=5)
        self.assertEqual(info['instruction'], 'Move the block.')
        self.assertEqual(len(self.fixture.native.resets), 1)
        env.close()

    def test_joint_actions_have_native_order_and_reject_mixed_or_partial_targets(self):
        self.env.reset()
        action = {'joints': {'left': np.arange(6, dtype=float), 'right': np.arange(6, dtype=float)+10},
                  'grippers': {'left': np.array(.2), 'right': np.array(.8)}}
        self.assertTrue(self.env.action_space.contains(action))
        for broken in ({**action, 'poses': {}}, {**action, 'joints': {**action['joints'], 'right': [0]*7}},
                       {**action, 'joints': {**action['joints'], 'right': [float('nan')]*6}}):
            with self.assertRaises(ValueError):
                self.env.step(broken)
        self.assertEqual(self.fixture.native.actions, [])
        observation, *_ = self.env.step(action)
        np.testing.assert_allclose(self.fixture.native.actions[-1], [0,1,2,3,4,5,.2,10,11,12,13,14,15,.8])
        np.testing.assert_array_equal(observation['arms']['right']['joints'], np.arange(6)+10)


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.fixture = NativeFixture()
        self.envs = []

    def tearDown(self):
        for env in self.envs:
            env.close()
        self.fixture.close()

    def wrapper(self, module, **kwargs):
        policy = FakePolicy()
        env = module.RoboTwinWrapper(self.fixture.env(), policy, policy_action_type='ee', **kwargs) if module in (delegate, monitor) else module.RoboTwinWrapper(self.fixture.env())
        self.envs.append(env)
        env.reset(seed=5)
        return env, policy

    def test_tool_contracts_and_no_cross_agent_imports(self):
        expected = {direct: {'move', 'hold', 'capture_scene', 'finish'}, cap: {'run_code', 'finish'},
                    delegate: {'move', 'hold', 'capture_scene', 'finish', 'actor_act'},
                    monitor: {'move', 'hold', 'capture_scene', 'finish', 'run_policy'}}
        for module, names in expected.items():
            env, _ = self.wrapper(module)
            self.assertEqual(set(env.tools), names)
            self.assertNotIn('$ref', json.dumps(env.schemas()))
            self.assertNotIn('from cleanrua.experimental import', Path(module.__file__).read_text())

    def test_move_frame_arrival_hold_and_preserve_other_arm(self):
        for module in (direct, delegate, monitor):
            env, _ = self.wrapper(module)
            pose = env.observation['arms']['left']['pose'].copy()
            np.testing.assert_allclose(pose, [-.3,0,.9,0,0,0])  # No RoboDojo grasp offset.
            pose[2] += .05
            result, feedback = call(env, 'move', targets=[{'arm': 'left', 'pose': pose.tolist(), 'gripper': .4}], profile='precision')
            self.assertEqual(feedback['stop_reason'], 'targets_reached')
            self.assertEqual(feedback['steps'], 5)
            np.testing.assert_allclose(result[0]['arms']['right']['ee_pose'], [.3,0,.9,1,0,0,0])
            _, feedback = call(env, 'hold', steps=1)
            self.assertEqual(feedback['steps'], 1)
            self.assertEqual(env.observation['arms']['left']['gripper_command'], .4)

    def test_stalled_and_bad_targets_are_feedback(self):
        env, _ = self.wrapper(direct)
        self.fixture.native.stuck = True
        target = {'arm': 'left', 'pose': [-.3,0,1.1,0,0,0]}
        _, feedback = call(env, 'move', targets=[target])
        self.assertEqual((feedback['stop_reason'], feedback['steps']), ('stalled', 4))
        for targets in ([target, target], [{**target, 'pose': [float('nan')]*6}], [{**target, 'arm': 'middle'}]):
            _, feedback = call(env, 'move', targets=targets)
            self.assertEqual((feedback['ok'], feedback['steps']), (False, 0))

    def test_bimanual_orientation_and_grippers_follow_native_frames(self):
        env, _ = self.wrapper(direct)
        result, feedback = call(env, 'move', targets=[
            {'arm': 'left', 'pose': [-.3, 0, .9, 0, 0, .4], 'gripper': .2},
            {'arm': 'right', 'pose': [.3, 0, .9, 0, 0, -.4], 'gripper': .8}], profile='precision')
        self.assertEqual(feedback['stop_reason'], 'targets_reached')
        self.assertEqual(feedback['steps'], 2)
        for arm, yaw, opening in [('left', .4, .2), ('right', -.4, .8)]:
            state = result[0]['arms'][arm]
            self.assertAlmostEqual(state['pose'][-1], yaw)
            np.testing.assert_allclose(state['ee_pose'][3:], [np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
            self.assertEqual(state['gripper_command'], opening)
        # Early native termination during move still reports move's stop_reason and errors.
        env, _ = self.wrapper(direct)
        self.fixture.native.success_after = 1
        result, feedback = call(env, 'move', targets=[{'arm': 'left', 'pose': [-.3, 0, .93, 0, 0, 0], 'gripper': None}], profile='precision')
        self.assertTrue(result[2])
        self.assertEqual((feedback['ok'], feedback['steps'], feedback['targets_reached'], feedback['stop_reason']),
                         (True, 1, False, 'max_steps'))
        self.assertIn('left', feedback['errors'])

    def test_finish_does_not_override_verdict_and_capture_costs_no_actions(self):
        for module in (direct, cap, delegate, monitor):
            env, _ = self.wrapper(module)
            if module is not cap:
                _, feedback = call(env, 'capture_scene')
                self.assertEqual(feedback['steps'], 0)
            result, _ = call(env, 'finish', status='success', summary='test claim')
            self.assertTrue(result[2])
            self.assertFalse(env.unwrapped.evaluate()['success'])
            with self.assertRaises(RuntimeError):
                call(env, 'finish', status='success', summary='again')

    def test_cap_namespace_motion_feedback_error_and_reset(self):
        env, _ = self.wrapper(cap)
        _, feedback = call(env, 'run_code', code="p=robot.state()['left']['pose']; p[2]+=.03\nprint(robot.move([{'arm':'left','pose':p.tolist()}], profile='precision'))\nx=7")
        self.assertIn('targets_reached', feedback['output'])
        self.assertEqual(feedback['steps'], 3)
        _, feedback = call(env, 'run_code', code="print(x); robot.hold(); raise ValueError('after motion')")
        self.assertEqual(feedback['steps'], 1)
        self.assertIn('after motion', feedback['error'])
        env.reset(seed=5)
        _, feedback = call(env, 'run_code', code='print(x)')
        self.assertIn('NameError', feedback['error'])

    def test_native_end_stops_cap_program_before_next_statement(self):
        env, _ = self.wrapper(cap)
        self.fixture.native.success_after = 1
        result, feedback = call(env, 'run_code', code="robot.hold(10)\nprint('should not run')")
        self.assertTrue(result[2])
        self.assertEqual(feedback['steps'], 1)
        self.assertNotIn('should not run', feedback['output'])

    def test_cap_unresponsive_program_ends_episode_before_namespace_can_be_reused(self):
        env, _ = self.wrapper(cap)
        gate, exited = threading.Event(), threading.Event()
        env.namespace.update(gate=gate, exited=exited)
        env.program_timeout = .01
        try:
            with self.assertRaisesRegex(RuntimeError, 'did not stop after cancellation'):
                call(env, 'run_code', code='gate.wait()\ntry:\n    robot.hold(3)\nfinally:\n    exited.set()')
            self.assertTrue(env.episode_done)
            with self.assertRaisesRegex(RuntimeError, 'finished episode'):
                call(env, 'run_code', code='robot.hold(1)')
            self.assertEqual(self.fixture.native.actions, [])
        finally:
            gate.set()
            self.assertTrue(exited.wait(2), 'Cancelled worker must consume its stop reply and exit')
        env.reset(seed=5)
        result, feedback = call(env, 'run_code', code='robot.hold(1)')
        self.assertTrue(feedback['ok'])
        self.assertEqual(result[0]['native_steps'], 1)

    def test_delegate_mask_replans_and_monitor_uses_fixed_task(self):
        env, policy = self.wrapper(delegate)
        result, feedback = call(env, 'actor_act', instruction='Lift the red block.', active_groups=['left'], actions_per_chunk=2, max_chunks=2)
        self.assertEqual(feedback['steps'], 4)
        np.testing.assert_allclose(result[0]['arms']['right']['ee_pose'], [.3,0,.9,1,0,0,0])
        updates = [obs for name, obs in policy.calls if name == 'update_obs']
        self.assertEqual([obs['instruction'] for obs in updates], ['Lift the red block.']*2)
        self.assertGreater(updates[1]['state']['left_endpose'][2], updates[0]['state']['left_endpose'][2])
        env, policy = self.wrapper(monitor, actions_per_chunk=2)
        result, feedback = call(env, 'run_policy', chunks=2)
        self.assertEqual(feedback['steps'], 4)
        updates = [obs for name, obs in policy.calls if name == 'update_obs']
        self.assertTrue(all(obs['instruction'] == env.instruction for obs in updates))
        self.assertGreater(result[0]['arms']['right']['ee_pose'][2], .9)

    def test_bad_policy_output_never_becomes_motion_and_native_end_interrupts_chunks(self):
        for module in (delegate, monitor):
            env, policy = self.wrapper(module)
            name, arguments = ('actor_act', {'instruction':'Lift.', 'active_groups':['left']}) if module is delegate else ('run_policy', {})
            policy.bad = True
            _, feedback = call(env, name, **arguments)
            self.assertEqual((feedback['ok'], feedback['steps']), (False, 0))
            policy.bad = False
            self.fixture.native.success_after = 1
            result, feedback = call(env, name, **arguments)
            self.assertEqual(feedback['steps'], 1)
            self.assertTrue(result[2])

    def test_joint_delegate_mask_reobserves_and_monitor_keeps_instruction(self):
        for module in (delegate, monitor):
            policy = JointPolicy()
            env = module.RoboTwinWrapper(self.fixture.env(), policy, policy_action_type='joint')
            self.envs.append(env)
            env.reset(seed=5)
            name, arguments = ('actor_act', dict(instruction='Lift the red block.', active_groups=['left'],
                actions_per_chunk=2, max_chunks=2)) if module is delegate else ('run_policy', dict(chunks=2))
            if module is monitor:
                env.actions_per_chunk = 2
            policy.bad = True
            _, feedback = call(env, name, **arguments)
            self.assertEqual((feedback['ok'], feedback['steps']), (False, 0))
            self.assertEqual(self.fixture.native.take_action_cnt, 0)
            policy.bad = False
            result, feedback = call(env, name, **arguments)
            self.assertEqual(feedback['steps'], 4)
            np.testing.assert_allclose(result[0]['arms']['left']['joints'], .04)
            np.testing.assert_allclose(result[0]['arms']['right']['joints'], 0. if module is delegate else .04)
            self.assertEqual(float(result[0]['arms']['left']['gripper_command']), 0.)
            updates = [obs for method, obs in policy.calls if method == 'update_obs']
            self.assertTrue(all(obs['instruction'] == ('Lift the red block.' if module is delegate else env.instruction)
                                for obs in updates))
            self.fixture.native.success_after = 5
            result, feedback = call(env, name, **arguments)
            self.assertEqual(feedback['steps'], 1)
            self.assertTrue(result[2])


class LocalPolicyTest(unittest.TestCase):
    def test_local_transport_roundtrip_preserves_large_rgb_arrays(self):
        parent, child = socket.socketpair()
        array = np.arange(3*240*320, dtype=np.uint8).reshape(240,320,3)
        payload = {'images': [array.copy() for _ in range(3)], 'prompt': 'Move the red block.'}
        deadline = time.monotonic() + 3
        def echo():
            try:
                send_message(child, receive_message(child, deadline), deadline)
            finally:
                child.close()
        thread = threading.Thread(target=echo)
        thread.start()
        try:
            send_message(parent, payload, deadline)
            actual = receive_message(parent, deadline)
            self.assertEqual(actual['prompt'], payload['prompt'])
            for rgb in actual['images']:
                np.testing.assert_array_equal(rgb, array)
        finally:
            parent.close()
            thread.join(3)
        self.assertFalse(thread.is_alive())

    def observation(self):
        return {'instruction': 'Click the bell.',
                'state': {k: v for a, offset in [('left', 0), ('right', 10)] for k, v in (
                    (f'{a}_arm_joint_state', np.arange(6)+offset), (f'{a}_ee_joint_state', [offset/10]))},
                'vision': {name: {'color': np.broadcast_to(np.array([1, 17, 233], np.uint8), (4, 6, 3))}
                           for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')}}

    def test_exact_joint_gripper_order_and_rgb_camera_mapping(self):
        result = encode_observation(self.observation())
        np.testing.assert_array_equal(result['state'], [0,1,2,3,4,5,0,10,11,12,13,14,15,1])
        self.assertEqual(result['prompt'], 'Click the bell.')
        self.assertEqual(set(result['images']), {'cam_high', 'cam_left_wrist', 'cam_right_wrist'})
        for image in result['images'].values():
            self.assertEqual(image.shape, (3,4,6))
            np.testing.assert_array_equal(image[:,0,0], [1,17,233])
        for bad in (np.zeros(7), np.full(6, np.nan)):
            observation = self.observation()
            observation['state']['left_arm_joint_state'] = bad
            with self.assertRaises(ValueError):
                encode_observation(observation)

    def test_local_action_validation_and_reset_clear_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'params').mkdir()
            (root / 'src/openpi').mkdir(parents=True)
            policy = RoboTwinPi05(root, sys.executable, root, root/'policy.log')
            with self.assertRaises(ValueError):
                policy.call('get_action')
            policy.call('update_obs', self.observation())
            chunk = np.arange(42).reshape(3,14)
            with patch.object(policy, '_request', return_value=chunk):
                actions = policy.call('get_action')
            np.testing.assert_array_equal(actions[1]['right_arm_joint_state'], chunk[1,7:13])
            for bad in (np.zeros(14), np.zeros((1,16)), np.zeros((0,14)), np.full((2,14), np.inf)):
                with patch.object(policy, '_request', return_value=bad), self.assertRaises(ValueError):
                    policy.call('get_action')
            policy.call('reset')
            with self.assertRaises(ValueError):
                policy.call('get_action')
            self.assertIsNone(policy.process)  # No model process is needed during expert verification.
            policy.close()

    def test_worker_timeout_and_launch_failure_release_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'params').mkdir()
            (root / 'src/openpi').mkdir(parents=True)
            policy = RoboTwinPi05(root, '/missing/python', root, root/'policy.log')
            with self.assertRaisesRegex(RuntimeError, 'Cannot launch'):
                policy._request({})
            self.assertIsNone(policy.connection)
            self.assertIsNone(policy.log)
            policy = RoboTwinPi05(root, sys.executable, root, root/'policy.log', timeout=.01)
            policy.connection, child = socket.socketpair()
            process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
            policy.process = process
            try:
                with self.assertRaisesRegex(RuntimeError, 'timed out'):
                    # Larger than the socket buffer: a stalled model load must time out during send, too.
                    policy._request({'images': bytes(4 * 1024 * 1024)})
                self.assertIsNotNone(process.poll())
                self.assertIsNone(policy.connection)
                with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                    policy._request({})
            finally:
                child.close()
                policy.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    unittest.main()
