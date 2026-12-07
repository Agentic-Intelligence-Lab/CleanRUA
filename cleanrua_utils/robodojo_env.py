"""A RoboDojo task with two ARX X5 arms, as a Gymnasium environment.

A thin layer over RoboDojo's own evaluator, so control, scene setup and success checks are
the official ones. Nothing here knows about tools or language models.

Action, one 25 Hz control step (10 physics ticks, interpolated natively):
    {'joints': {arm: (6,) joint targets}, 'grippers': {arm: opening, 0 closed .. 1 open}}
Observation:
    {'arms':    {arm: {'joints' (6,), 'ee_pose' (7,) link6 [x, y, z, qw, qx, qy, qz],
                       'gripper' measured opening, 'gripper_command' last commanded opening}},
     'cameras': {name: {'rgb' (H, W, 3), 'intrinsic_K' (3, 3), 'T_world_from_optical' (4, 4)}},
     'native_steps': control steps taken}
Poses are in the environment-local world frame, in metres; camera optical frames are x right,
y down, z forward. Reward is 1 on task success.
"""
import atexit
from copy import deepcopy
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

ARMS = ('left', 'right')
# Per-task clarifications of the native instruction, from uni-robot-agent's instruction supplements.
REQUIREMENTS = json.loads(Path(__file__).with_name('robodojo_task_requirements.json').read_text())['tasks']


class RoboDojoEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 25}

    def __init__(self, native_root: Path, task: str = 'stack_bowls', cameras=('head', 'left_wrist', 'right_wrist'),
                 layout: Path | None = None, render_mode: str | None = None, render_calibration: bool = False):
        self.render_mode, self.task, self.cameras, root = render_mode, task, tuple(cameras), Path(native_root).resolve()
        self.render_calibration = render_calibration
        sys.path[:0] = [str(root), str(root / 'XPolicyLab')]  # RoboDojo's `utils` must win over XPolicyLab's.
        from isaaclab.app import AppLauncher
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
        self.app = AppLauncher(headless=True, enable_cameras=True, kit_args=zero_delay_kit_args()).app
        atexit.register(self.app.close)  # Closing Isaac Sim ends the process, so it runs after everything else.
        from omegaconf import OmegaConf
        from src.eval_client import eval_env
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        evaluation = load_yaml(str(root / 'env_cfg/arx_x5.yml'))
        evaluation.update(task_name=task, policy_name='cleanrua', num_envs=1, seed=0, eval_num=1)
        config = OmegaConf.create({
            **{key: load_yaml(str(root / 'env_cfg' / key / f'{name}.yml')) for key, name in evaluation['config'].items()},
            'task_env': load_yaml(str(root / f'task/RoboDojo/config/{task}.yml')),
            'eval_cfg': evaluation, 'deploy_cfg': {'port': 0}})
        config, _ = process_config(process_randomization(config), task_name=task)
        config.sim.scene.num_envs, config.sim.seed, config.camera.default_frequency = 1, [0], 25
        # The evaluator normally queries a remote policy; here actions arrive through step().
        eval_env.WsModelClient = lambda **_: SimpleNamespace(call=lambda **_: None)
        self.sim = eval_env.create_eval_env(config, self.app)
        self._videos = tempfile.TemporaryDirectory()  # Native per-episode recordings, which we do not keep.
        self.sim._stream_dir = self._videos.name
        seeds = self.sim.seed_manager
        layout = layout or seeds.seed_info[seeds.seed_list[0]]['scene_layout']  # Official layout of seed 0.
        seeds.seed_info, self._started = {0: {'scene_layout': str(layout)}}, False

        observation, _ = self.reset()  # Robots and cameras exist only once a scene is loaded.
        box = lambda shape, low=-np.inf, high=np.inf, dtype=np.float64: spaces.Box(low, high, shape, dtype)
        arm = spaces.Dict({'joints': box((6,)), 'ee_pose': box((7,)), 'gripper': box((), 0, 1),
                           'gripper_command': box((), 0, 1)})
        self.action_space = spaces.Dict({'joints': spaces.Dict({name: box((6,)) for name in ARMS}),
                                         'grippers': spaces.Dict({name: box((), 0, 1) for name in ARMS})})
        self.observation_space = spaces.Dict({
            'arms': spaces.Dict(dict.fromkeys(ARMS, arm)),
            'cameras': spaces.Dict({name: spaces.Dict({
                'rgb': box(camera['rgb'].shape, 0, 255, np.uint8), 'intrinsic_K': box((3, 3)),
                'T_world_from_optical': box((4, 4))}) for name, camera in observation['cameras'].items()}),
            'native_steps': spaces.Discrete(self.sim.step_lim + 1)})

    def reset(self, *, seed=None, options=None):
        if seed not in (None, 0):
            raise ValueError('Only seed 0, the official evaluation layout, is supported')
        super().reset(seed=seed)
        if self._started:
            self.sim.close()  # As in native evaluation: tear the scene down between episodes.
        self._sensor_products = set()  # Native scene reload creates new camera products.
        self.sim.reset(seed=[0])  # Loads the layout, lets objects settle and records the arms' start poses.
        self.sim.run_reward()  # Register the task's success checks ...
        if hasattr(self.sim, 'get_score'):
            self.sim.get_score()  # ... and its partial-credit score, which not every task has.
        self._started, self._gripper_command = True, dict.fromkeys(ARMS, 1.)  # Native reset opens both grippers.
        observation = self._observe()
        return observation, {'instruction': self.sim.obs_manager.instruction[0], 'step_limit': int(self.sim.step_lim),
                             'requirements': REQUIREMENTS.get(self.task, [])}

    def step(self, action):
        self.sim.take_action({  # Interpolates natively, advances physics and checks success and failure.
            **{f'{arm}_arm_joint_state': np.asarray(action['joints'][arm]).tolist() for arm in ARMS},
            **{f'{arm}_ee_joint_state': [float(action['grippers'][arm])] for arm in ARMS}})
        # Keep the commanded opening: native state reports a ramped value while fingers move slowly.
        self._gripper_command = {arm: float(action['grippers'][arm]) for arm in ARMS}
        success = bool(self.sim.end_flag[0] and self.sim.success[0])
        truncated = not success and self.sim.take_action_cnt[0] >= self.sim.step_lim
        terminated = bool(self.sim.end_flag[0]) and not truncated
        return self._observe(), float(success), terminated, truncated, {'success': success}

    def solve_ik(self, arm: str, position, quaternion) -> np.ndarray | None:
        """Native inverse kinematics: joints placing `arm`'s link6 at a pose (wxyz quaternion), or None."""
        robot = self.sim.robot_manager.get_robot_by_arm_name(f'{arm}_arm')
        result = self.sim.robot_manager.solve_ik([*position, *quaternion], 0, robot, trans='world')
        return np.asarray(result['joint_value'], np.float64) if result['status'] == 'Success' else None

    def plan_joint_path(self, arm: str, position, quaternion) -> np.ndarray:
        """Native CuRobo path to a world-frame link6 pose, sampled at the environment control rate.

        Uses the native scene model (table and self-collision), not an inferred object collision map.
        Retimes along the planned polyline using measured joint velocity limits. No IK fallback.
        Returns future joint targets only; planning advances no physics and never actuates a gripper.
        """
        manager = self.sim.robot_manager
        robot = manager.get_robot_by_arm_name(f'{arm}_arm')
        planner = manager.planner.get(robot.robot_name)
        if planner is None:
            raise ValueError(f'Native CuRobo planner unavailable for {arm}')
        current = np.asarray(manager.get_joint(robot, env_idx_list=[0])[0], np.float64)
        result = planner.plan_path(current, [*position, *quaternion],
                                   real_robot_pose=deepcopy(robot.entity_origin_pose))
        if result.get('status') != 'Success':
            raise ValueError(f'CuRobo planning failed for {arm}: {result.get("status", "unknown")}')
        path = np.asarray(result.get('position'), np.float64)
        if path.ndim != 2 or path.shape[1:] != (6,) or not len(path) or not np.isfinite(path).all():
            raise ValueError('CuRobo returned an invalid joint path')
        asset = manager.robot_key[next(i for i, entry in enumerate(manager.robot_list) if entry is robot)]
        limits = asset.data.joint_vel_limits[0, robot.arm_joint_indices].detach().cpu().numpy()
        rate = float(self.sim.obs_manager.collect_freq)
        if rate <= 0 or not np.isfinite(rate) or not np.isfinite(limits).all() or (limits <= 0).any():
            raise ValueError('CuRobo retiming requires finite positive control rate and joint velocity limits')
        # Parameterize by per-segment travel in control-step units; this preserves detours and reversals.
        path = np.vstack([current, path])
        travel = np.max(np.abs(np.diff(path, axis=0)) / (limits / rate), axis=1)
        keep = np.r_[True, travel > 1e-10]
        times, path = np.r_[0., np.cumsum(travel)][keep], path[keep]
        steps = max(1, int(np.ceil(times[-1])))
        if steps > int(10 * rate):
            raise ValueError('CuRobo path exceeds 10 seconds at joint velocity limits; split the target')
        return np.stack([np.interp(np.linspace(0., times[-1], steps + 1)[1:], times, path[:, j])
                         for j in range(6)], axis=1)

    def native_observation(self) -> dict:
        """The latest observation in RoboDojo's own format, as consumed by policies trained on RoboDojo data."""
        return self._native

    def depth(self, camera: str) -> np.ndarray:
        """RGB-aligned optical-axis depth in metres, (H, W) float32, from the current physics state.

        As in OpenRUA, attach depth to a separate Isaac Camera product: running tiled products cannot
        reliably add render variables. Rendering here advances no physics. Only sim-depth users call this.
        """
        if camera not in self.cameras:
            raise ValueError(f'Unknown camera {camera!r}; choose from {self.cameras}')
        sensor = None
        try:
            sensor = self._open_sensor(camera)
            sensor.add_distance_to_image_plane_to_frame()
            for _ in range(8):
                self.sim.obs_manager.render_for_capture()
                value = sensor.get_depth()
                if value is None:
                    continue
                value = value.numpy() if hasattr(value, 'numpy') else value
                depth = np.asarray(value, np.float32)
                shape = self._native['vision'][f'cam_{camera}']['color'].shape[:2]
                if depth.shape == (*shape, 1):
                    depth = depth[..., 0]
                if depth.shape == shape and (np.isfinite(depth) & (depth > 0)).any():
                    return depth.copy()
            raise ValueError(f'Depth camera {camera!r} did not produce an RGB-aligned metric frame after 8 renders')
        except RuntimeError:
            raise ValueError(f'Isaac depth capture failed for camera {camera!r}; check the simulator renderer') from None
        finally:
            if sensor is not None:
                try:
                    sensor.remove_distance_to_image_plane_from_frame()
                finally:
                    sensor.pause()

    def evaluate(self) -> dict:
        """Official verdict for the current state, including end-of-episode checks. As in native evaluation,
        success scores 100; otherwise tasks with partial credit report it and the others score 0."""
        rewards = self.sim.reward_manager
        reward = rewards.get_reward(final_check=True)[0]
        success = bool(reward > 1 - 1e-3)
        partial = float(rewards.get_score(reward_lst=[reward])[0]) if hasattr(self.sim, 'get_score') else 0.
        return {'success': success, 'score': 100. if success else partial}

    def render(self):
        if self.render_mode == 'rgb_array':
            return np.concatenate([camera['rgb'] for camera in self._observe()['cameras'].values()], axis=1)

    def close(self):
        if self._started:
            self.sim.close()
            self._videos.cleanup()
            self._started = False

    def _camera(self, name: str):
        manager = self.sim.camera_manager
        return manager.cameras[0][manager.camera_names[0].index(f'cam_{name}')]

    def _open_sensor(self, name: str):
        sensor = self._camera(name)
        initialized = getattr(self, '_sensor_products', set())
        if name in initialized:
            sensor.resume()
        else:
            sensor.initialize()
            initialized.add(name)
            self._sensor_products = initialized
        return sensor

    @staticmethod
    def _render_intrinsics(parameters: dict, shape: tuple) -> np.ndarray:
        """USD row-vector render projection to integer-pixel-center optical K, following OpenRUA."""
        height, width = shape[:2]
        projection = np.asarray(parameters.get('cameraProjection', []), float)
        if (parameters.get('cameraModel') != 'pinhole' or projection.size != 16
                or not np.isfinite(projection).all()
                or tuple(parameters.get('renderProductResolution', ())) != (width, height)):
            raise ValueError('CameraParams is not ready for this RGB grid and pinhole camera')
        projection = projection.reshape(4, 4)
        zeros = projection[[0, 0, 0, 1, 1, 1, 3, 3, 3], [1, 2, 3, 0, 2, 3, 0, 1, 3]]
        if (not np.allclose(zeros, 0, atol=1e-9) or not np.isclose(projection[2, 3], -1, atol=1e-9)
                or min(projection[0, 0], projection[1, 1]) <= 0):
            raise ValueError('Unsupported CameraParams projection convention')
        return np.array([[width * projection[0, 0] / 2, 0, width * (1 - projection[2, 0]) / 2 - .5],
                         [0, height * projection[1, 1] / 2, height * (1 + projection[2, 1]) / 2 - .5],
                         [0, 0, 1.]])

    def _calibrated_rgb(self) -> dict:
        """Capture RGB and its rendered projection together, without requesting any depth or moving physics.

        Isaac's aperture-based get_intrinsics_matrix need not match the rendered projection. Like OpenRUA,
        use CameraParams on the same separate Camera product that supplies calibrated RGB and sim depth.
        """
        import omni.replicator.core as rep
        sensors, parameters = {}, {}
        try:
            for name in self.cameras:
                sensors[name] = sensor = self._open_sensor(name)
                parameters[name] = rep.annotators.get('CameraParams')
                parameters[name].attach(sensor.get_render_product_path())
            captures = {}
            for _ in range(8):
                self.sim.obs_manager.render_for_capture()
                for name, sensor in sensors.items():
                    rgb = sensor.get_rgb()
                    if rgb is None:
                        continue
                    rgb = np.asarray(rgb, np.uint8)[..., :3]
                    if not rgb.size:
                        continue
                    try:
                        intrinsic = self._render_intrinsics(parameters[name].get_data(), rgb.shape)
                    except ValueError:
                        continue  # A newly attached annotator may need another render delivery.
                    captures[name] = {'rgb': rgb.copy(), 'intrinsic_K': intrinsic}
                if len(captures) == len(sensors):
                    return captures
            raise ValueError('Calibrated RGB/CameraParams did not become ready after 8 renders')
        except RuntimeError:
            raise ValueError('Isaac calibrated RGB capture failed; check the simulator renderer') from None
        finally:
            for name, sensor in sensors.items():
                try:
                    if name in parameters:
                        parameters[name].detach()
                finally:
                    sensor.pause()

    def _observe(self) -> dict:
        self.sim.obs_manager.render_for_capture()
        native = self._native = self.sim.obs_manager.get_obs(env_idx_list=[0])[0]
        state, rm, arms = native['state'], self.sim.robot_manager, {}
        for arm in ARMS:
            robot = rm.get_robot_by_arm_name(f'{arm}_arm')
            (low, high), finger = robot.gripper_scale, rm.get_end_effector_real_val(robot, [0])[0][0]
            opening = (finger - low) / (high - low)  # Native normalization, as for gripper_command.
            arms[arm] = {'joints': np.asarray(state[f'{arm}_arm_joint_state'], np.float64),
                         'ee_pose': np.asarray(state[f'{arm}_ee_pose'], np.float64),
                         'gripper': np.array(np.clip(opening if robot.gripper_move['sign'] == 1 else 1 - opening, 0, 1)),
                         'gripper_command': np.array(self._gripper_command[arm])}
        calibrated = self._calibrated_rgb() if self.render_calibration else {}
        cameras = {}
        for name in self.cameras:  # Calibration from the rendering cameras themselves.
            camera = self._camera(name)
            position, quaternion = camera.get_world_pose(camera_axes='ros')
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = Rotation.from_quat(quaternion, scalar_first=True).as_matrix(), position
            frame = calibrated.get(name)
            cameras[name] = {'rgb': frame['rgb'] if frame else np.asarray(native['vision'][f'cam_{name}']['color'], np.uint8),
                             'intrinsic_K': frame['intrinsic_K'] if frame else np.asarray(camera.get_intrinsics_matrix(), np.float64),
                             'T_world_from_optical': pose}
        return {'arms': arms, 'cameras': cameras, 'native_steps': int(self.sim.take_action_cnt[0])}
