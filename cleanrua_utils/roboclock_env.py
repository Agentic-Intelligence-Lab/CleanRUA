"""RoboClock's native Gym environment, with CleanRUA observations and joint actions.

Only simulation and robot kinematics live here. Task state, events and scoring are
available through evaluate(), never through the agent observation. Images remain lazy
until the caller reads cameras, so executing a motion does not render every control tick.
"""
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation


class RoboClockEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, native_root: Path, domain='lab', task='A1', difficulty='easy',
                 cameras=('head', 'left_wrist', 'right_wrist'), render_mode=None):
        root = Path(native_root).resolve()
        if not (root / 'src/roboclock').is_dir():
            raise ValueError(f'Not a RoboClock checkout: {root}')
        sys.path.insert(0, str(root / 'src'))
        from roboclock.envs.registry import create_env
        from roboclock.policies.x5_kinematics import X5Kinematics

        self.cameras, self.render_mode = tuple(cameras), render_mode
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError('Choose at least one distinct camera')
        self.camera_keys = {'head': 'rgb', 'left_wrist': 'left_wrist_rgb', 'right_wrist': 'right_wrist_rgb'}
        if set(self.cameras) - self.camera_keys.keys():
            raise ValueError('Cameras must be head, left_wrist or right_wrist')
        # Load robot assets before launching Kit, so a missing download fails quickly.
        self.kinematics = X5Kinematics()
        self.native = create_env(domain, task, difficulty, headless=True, depth=False, oracle=False)
        local_assets = os.environ.get('ISAAC_ASSET_ROOT') or (
            str(root / '.isaac_assets')
            if (root / '.isaac_assets/Isaac/Environments/Grid/default_environment.usd').is_file()
            else None
        )
        if local_assets:
            import carb
            carb.settings.get_settings().set('/persistent/isaac/asset_root/default', local_assets.rstrip('/'))
        self.control_dt = float(self.native.config['sim']['physics_dt'] *
                                self.native.config['sim']['control_decimation'])
        self.metadata = {**type(self).metadata, 'render_fps': round(1 / self.control_dt)}
        self.action_space = self.native.action_space
        box = lambda shape: gym.spaces.Box(-np.inf, np.inf, shape, np.float64)
        arm = gym.spaces.Dict({'joints': box((6,)), 'ee_pose': box((7,)), 'pose': box((6,)),
                              'gripper': box(()), 'gripper_command': box(())})
        self.observation_space = gym.spaces.Dict({
            'arms': gym.spaces.Dict({name: arm for name in ('left', 'right')}),
            'cameras': gym.spaces.Dict({name: gym.spaces.Dict({
                'rgb': self.native.observation_space[self.camera_keys[name]]}) for name in self.cameras}),
            'sim_time': box(()), 'native_steps': gym.spaces.Discrete(2**31),
        })

    @property
    def done(self):
        return self.native.done

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        raw, _ = self.native.reset(seed=seed, options=options)
        self.native_steps = 0
        self.command = np.clip(raw['joint_positions'], self.action_space.low, self.action_space.high).copy()
        self.open_width = min(float(self.action_space.high[6:8].sum()),
                              float(self.native.observation_space['gripper_width'].high[0]))
        self.solvers = {}
        for i, name in enumerate(('left', 'right')):
            q, pose = raw['joint_positions'][8*i:8*i+6], raw['ee_pose'][7*i:7*i+7]
            self.solvers[name] = self.kinematics.calibrated(q, pose[:3], pose[3:])
        self.observation = self._observe(raw)
        return self.observation, {'instruction': raw['instruction'], 'control_dt': self.control_dt,
                                  'open_width_m': self.open_width}

    def _observe(self, raw):
        from roboclock.envs.observation import Observation
        arms = {}
        for i, name in enumerate(('left', 'right')):
            pose = np.asarray(raw['ee_pose'][7*i:7*i+7], dtype=float)
            arms[name] = {'joints': np.asarray(raw['joint_positions'][8*i:8*i+6], dtype=float).copy(),
                          'ee_pose': pose.copy(),
                          'pose': np.r_[pose[:3], Rotation.from_quat(pose[3:], scalar_first=True).as_euler('xyz')],
                          'gripper': np.array(raw['gripper_width'][i] / self.open_width),
                          'gripper_command': np.array(self.command[8*i+6:8*i+8].sum() / self.open_width)}
        state = {'arms': arms, 'sim_time': np.array(float(raw['sim_time'][0])), 'native_steps': self.native_steps}
        return Observation(state, ('cameras',), lambda: {'cameras': {
            name: {'rgb': raw[self.camera_keys[name]]} for name in self.cameras}}, lambda: self.native.task.time)

    def solve_ik(self, arm, pose, seed):
        """Observation-calibrated URDF IK, with position AND orientation residual checks."""
        target = np.eye(4)
        target[:3, :3] = Rotation.from_euler('xyz', pose[3:]).as_matrix()
        target[:3, 3] = pose[:3]
        solver = self.solvers[arm]
        joints, error = solver.solve(target, seed, iterations=160)
        angle = Rotation.from_matrix(target[:3, :3] @ solver.tool_pose(joints)[:3, :3].T).magnitude()
        if error > .005 or angle > .05:
            raise ValueError(f'{arm} IK failed: position error={error:.4f} m, angle error={angle:.4f} rad')
        return joints

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError('Expected 16 finite joint targets within native limits')
        raw, reward, terminated, truncated, _ = self.native.step(action)
        self.command = action.copy()
        self.native_steps += 1
        self.observation = self._observe(raw)
        return self.observation, reward, terminated, truncated, {}

    def advance_latency(self, seconds):
        """Replay time under PREVIOUS motor targets, including physics-tick rounding."""
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError('Latency must be finite and nonnegative')
        before = self.native.task.time
        if seconds and not self.done:
            self.native.advance_latency(seconds)
        # No cameras are read during replay. The old observation remains the action's input.
        if self.done:
            self.observation = self._observe(self.native.get_obs())
        return float(self.native.task.time - before)

    def evaluate(self):
        """Native physical/temporal/joint verdict and stage score; runner use only."""
        from roboclock.evaluation.score import score_fields
        row = dict(self.native.task.metrics())
        row.update(self.native.episode_metadata())
        row['events'] = list(self.native.task.event_log)
        row.update(environment=self.native.environment_id, **score_fields(self.native.environment_id, row))
        row['success'] = bool(row['joint_success'])
        return row

    def render(self):
        if self.render_mode == 'rgb_array':
            return np.concatenate([c['rgb'] for c in self.observation['cameras'].values()], axis=1)

    def close(self):
        self.native.close()
