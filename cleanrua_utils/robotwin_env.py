"""A RoboTwin 2.0 task, as a Gymnasium environment.

A thin layer over RoboTwin's own task environments, so scene setup, native planning, gripper
interpolation, step budgets and success checks are the official ones. Nothing here knows about
tools or language models. Run one environment per process: RoboTwin imports global modules and
uses relative asset paths.

Action, one native `take_action` (planned trajectory of variable duration, NOT a fixed tick):
    {'poses':  {arm: (7,) target end-effector [x, y, z, qw, qx, qy, qz]}, 'grippers': {arm: opening}}
    or {'joints': {arm: joint targets}, 'grippers': {arm: opening}}
Observation:
    {'arms':    {arm: {'joints', 'ee_pose' (7,) native end-effector [x, y, z, qw, qx, qy, qz],
                       'gripper' interpolated control value, 'gripper_command' last command}},
     'cameras': {name: {'rgb' (H, W, 3), 'intrinsic_K' (3, 3), 'T_world_from_optical' (4, 4)}},
     'native_steps': native actions taken}
Poses are in the world frame, in metres (0.12 m behind the TCP along local +X); camera optical
frames are x right, y down, z forward. Reward is 1 on task success.
"""
import importlib
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

ARMS = ('left', 'right')
CAMERAS = {'head': 'head_camera', 'left_wrist': 'left_camera', 'right_wrist': 'right_camera'}


class RoboTwinActionSpace(spaces.Space):
    """Either complete native pose targets or complete joint targets, never a mixture."""

    def __init__(self, pose_space, joint_space):
        super().__init__()
        self.pose_space, self.joint_space = pose_space, joint_space

    def sample(self, mask=None):
        return self.joint_space.sample()

    def contains(self, action):
        return self.pose_space.contains(action) or self.joint_space.contains(action)


class RoboTwinEnv(gym.Env):
    # Video playback rate only: native action durations vary with the planned path.
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, native_root: Path, task: str = 'stack_blocks_two', task_config: str = 'demo_clean',
                 cameras=tuple(CAMERAS), instruction: str | None = None, expert_check: bool = True,
                 render_mode: str | None = None):
        self.root = Path(native_root).expanduser().resolve()
        self.task, self.task_config, self.cameras = task, task_config, tuple(cameras)
        self.instruction_override, self.expert_check, self.render_mode = instruction, expert_check, render_mode
        self._started, self._done, self._native = False, False, None
        if not self.cameras or set(self.cameras) - CAMERAS.keys():
            raise ValueError(f'Choose cameras from {tuple(CAMERAS)}')
        if not expert_check and not instruction:
            raise ValueError('--no-expert-check requires --instruction (scene-dependent templates need expert metadata)')
        if not (self.root / 'scripts/eval_policy_xpolicylab.py').is_file():
            raise FileNotFoundError(f'{self.root} is not a RoboTwin 2.0 checkout with XPolicyLab evaluation')
        sys.path[:0] = [str(self.root), str(self.root / 'scripts'), str(self.root / 'description/utils'),
                        str(self.root / 'XPolicyLab')]
        with self._directory():
            # Official configuration and instruction generation; no HTTP/model calls in these helpers.
            self.evaluation = importlib.import_module('eval_policy_xpolicylab')
            self.config, self.embodiment = self.evaluation.load_task_args({
                'task_name': task, 'task_config': task_config, 'policy_name': 'cleanrua'})
            self.config.update(eval_mode=True, render_freq=0, save_data=False, collect_data=False,
                               eval_video_log=False, eval_video_save_dir=None)
            self.config['data_type'].update(rgb=True, endpose=True, qpos=True, depth=False, pointcloud=False,
                                            mesh_segmentation=False, actor_segmentation=False)
            self.config['camera'].update(collect_head_camera=True, collect_wrist_camera=True)
            self.sim = getattr(importlib.import_module(f'envs.{task}'), task)()

        box = lambda shape, low=-np.inf, high=np.inf, dtype=np.float64: spaces.Box(low, high, shape, dtype)
        arms = {arm: spaces.Dict({
            'joints': box((len(self.config[f'{arm}_embodiment_config']['arm_joints_name'][i]),)),
            'ee_pose': box((7,)), 'gripper': box((), 0, 1), 'gripper_command': box((), 0, 1)})
            for i, arm in enumerate(ARMS)}
        grippers = spaces.Dict({arm: box((), 0, 1) for arm in ARMS})
        self.action_space = RoboTwinActionSpace(
            spaces.Dict({'poses': spaces.Dict({arm: box((7,)) for arm in ARMS}), 'grippers': grippers}),
            spaces.Dict({'joints': spaces.Dict({arm: box(arms[arm]['joints'].shape) for arm in ARMS}),
                         'grippers': grippers}))
        camera_config = yaml.safe_load((self.root / 'env_cfg/task_config/_camera_config.yml').read_text())
        cameras_space = {name: spaces.Dict({
            'rgb': box((spec['h'], spec['w'], 3), 0, 255, np.uint8),
            'intrinsic_K': box((3, 3)), 'T_world_from_optical': box((4, 4))})
            for name in self.cameras
            for spec in [camera_config[self.config['camera']['head_camera_type' if name == 'head' else 'wrist_camera_type']]]}
        limits = yaml.safe_load((self.root / 'env_cfg/task_config/_eval_step_limit.yml').read_text())
        self.step_limit = int(limits.get(task, 1000))
        self.observation_space = spaces.Dict({'arms': spaces.Dict(arms), 'cameras': spaces.Dict(cameras_space),
                                              'native_steps': spaces.Discrete(self.step_limit + 1)})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seed = int(seed if seed is not None else getattr(self, 'seed', 100000))
        self.close()
        episode_info = {'info': {}}

        def setup():
            random.seed(self.seed)
            self._started = True
            self.sim.setup_demo(now_ep_num=0, seed=self.seed, is_test=True, **self.config)

        with self._directory():
            try:
                if self.expert_check:
                    setup()
                    episode_info = self.sim.play_once()
                    accepted = self.sim.plan_success and self.sim.check_success()
                    self.close()
                    if not accepted:
                        raise ValueError(f'RoboTwin expert rejected seed {self.seed}; choose another seed explicitly')
                setup()
                self.instruction = self.instruction_override or self.evaluation.build_instruction(
                    self.config, episode_info, self.config['eval_instruction'], 1, self.seed)
                if self.instruction == self.task and self.instruction_override is None:
                    raise ValueError('Native instruction generation failed; supply --instruction explicitly')
                self.sim.set_instruction(instruction=self.instruction)
                self._done = False
                native = self.sim.get_obs()
                self._gripper_command = {arm: float(native['endpose'][f'{arm}_gripper']) for arm in ARMS}
                observation = self._observe(native)
            except BaseException:
                self.close()
                raise
        return observation, {'instruction': self.instruction, 'step_limit': self.step_limit, 'seed': self.seed,
                             'task_config': self.task_config, 'embodiment': self.embodiment,
                             'expert_checked': self.expert_check}

    def step(self, action):
        if not self._started or self._done:
            raise RuntimeError('Reset the environment before stepping a new episode')
        if ('poses' in action) == ('joints' in action):
            raise ValueError('Supply exactly one of poses or joints')
        joint_mode = 'joints' in action
        values, commands = [], {}
        for arm in ARMS:
            target = np.asarray(action['joints' if joint_mode else 'poses'][arm], np.float64)
            opening = float(action['grippers'][arm])
            if joint_mode:
                expected = self.observation_space['arms'][arm]['joints'].shape
                if target.shape != expected or not np.isfinite(target).all():
                    raise ValueError(f'{arm} joints must be finite with shape {expected}')
            else:
                if target.shape != (7,) or not np.isfinite(target).all() or np.linalg.norm(target[3:]) < 1e-8:
                    raise ValueError(f'{arm} pose must be finite xyz + nonzero wxyz quaternion')
                target = np.r_[target[:3], target[3:] / np.linalg.norm(target[3:])]
            if not np.isfinite(opening) or not 0 <= opening <= 1:
                raise ValueError(f'{arm} gripper must be in [0, 1]')
            values.extend([*target, opening])
            commands[arm] = opening
        with self._directory():
            self.sim.take_action(np.array(values), action_type='qpos' if joint_mode else 'ee')
            self._gripper_command = commands
            success = bool(self.sim.eval_success)
            truncated = not success and self.sim.take_action_cnt >= self.step_limit
            self._done = success or truncated
            observation = self._observe(self.sim.get_obs())
        return observation, float(success), success, truncated, {'success': success}

    def native_observation(self):
        """Latest raw RoboTwin observation; native policy adapters consume this format."""
        return self._native

    def evaluate(self):
        with self._directory():
            success = bool(self.sim.eval_success or self.sim.check_success())
        return {'success': success, 'score': 100. if success else 0.}

    def render(self):
        if self.render_mode == 'rgb_array' and self._native is not None:
            # Cameras may have different sizes; pad for a horizontal video strip.
            frames = [self._native['observation'][CAMERAS[n]]['rgb'][..., :3] for n in self.cameras]
            height = max(frame.shape[0] for frame in frames)
            return np.concatenate([np.pad(f, ((0, height - f.shape[0]), (0, 0), (0, 0))) for f in frames], axis=1)

    def close(self):
        if self._started:
            with self._directory():
                self.sim.close_env()
            self._started = False

    @contextmanager
    def _directory(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            yield
        finally:
            os.chdir(previous)

    def _observe(self, native):
        self._native = native
        arms = {arm: {
            'joints': np.asarray(native['joint_action'][f'{arm}_arm'], np.float64),
            'ee_pose': np.asarray(native['endpose'][f'{arm}_endpose'], np.float64),
            # RoboTwin reports its interpolated gripper control value, not contact/finger sensing.
            'gripper': np.array(native['endpose'][f'{arm}_gripper'], np.float64),
            'gripper_command': np.array(self._gripper_command[arm], np.float64)} for arm in ARMS}
        cameras = {}
        for name in self.cameras:
            camera = native['observation'][CAMERAS[name]]
            extrinsic = np.eye(4)
            extrinsic[:3, :] = np.asarray(camera['extrinsic_cv'])[:3, :]
            cameras[name] = {'rgb': np.asarray(camera['rgb'], np.uint8)[..., :3],
                             'intrinsic_K': np.asarray(camera['intrinsic_cv'], np.float64),
                             'T_world_from_optical': np.linalg.inv(extrinsic)}
        return {'arms': arms, 'cameras': cameras, 'native_steps': int(self.sim.take_action_cnt)}
