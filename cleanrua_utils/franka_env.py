"""A real Franka workstation, as a Gymnasium environment.

Nothing here knows about tools or language models. Site drivers talk to the hardware; this layer checks every
target against the station's limits before anything moves, and stops every device on a fault.

Configuration, a JSON file (see docs/installation/franka.md):
    {'arms': {arm: {'driver': 'module:Class', 'args': {...}, 'tool': optional gripper driver spec,
                    'station_T_base': [x, y, z, roll, pitch, yaw] of the arm base in the station frame (default zeros),
                    'workspace_m': [[xmin, ymin, zmin], [xmax, ymax, zmax]] for the TCP, in the arm's base frame,
                    'max_translation_m', 'max_rotation_rad': the largest single motion,
                    'arrival_translation_m', 'arrival_rotation_rad': how close a motion must end to its target}},
     'cameras': {name: {'driver': 'module:Class', 'args': {...}}, or an OpenCV device index or path},
     'camera_calibration': {name: {'intrinsic_K': (3, 3), 'T_station_from_optical': (4, 4)}},
     'coordinator': optional driver spec that moves two arms together}
Drivers:
    arm          state() -> {'pose': base-frame TCP [x, y, z, roll, pitch, yaw], 'joints': (7,), 'gripper': 0..1},
                 move_pose(pose) and set_gripper(opening), both blocking, and stop()
    tool         state() -> {'gripper': 0..1}, set_gripper(opening) and stop(), for a gripper with its own driver
    camera       read() -> (H, W, 3) uint8 RGB, and close()
    coordinator  move_poses({arm: base-frame pose}), blocking, and stop(); constructed with arms={arm: arm driver}
A driver raises ValueError only when it refuses a command before sending anything to the hardware, for example
when its planner finds no collision-free path: the robot has not moved, and the agent may try another target. Any
other exception is a fault: every device is stopped, motion is disabled and the error propagates.

Action, one blocking motion:
    {'arms': {arm: {'pose': (6,) station-frame TCP target, 'gripper': opening, or None to keep it}}}
Arms left out hold still. The gripper command is applied after the arm has arrived.
Observation:
    {'arms':    {arm: {'pose': (6,) measured station-frame TCP, 'joints': (7,), 'gripper': measured opening}},
     'cameras': {name: {'rgb': (H, W, 3), plus 'intrinsic_K' and 'T_station_from_optical' when calibrated}},
     'native_steps': motions executed}
Poses are metres and fixed-axis XYZ radians; gripper openings run from 0 (closed) to 1 (open). There is no
automatic reset, reward or success check: the operator prepares the scene before reset and judges the outcome.

Read-only check, which saves each camera image and prints the measured state and the station limits:
    python -m cleanrua_utils.franka_env station.json
"""
import json
from importlib import import_module
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image
from scipy.spatial.transform import Rotation

LIMITS = {'max_translation_m': None, 'max_rotation_rad': None, 'arrival_translation_m': .005,
          'arrival_rotation_rad': .05}


def _array(value, shape: tuple, what: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{what}: expected finite numbers of shape {shape}')
    return array


def _driver(spec: dict, methods: tuple, **bindings):
    module, name = spec['driver'].split(':')
    device = getattr(import_module(module), name)(**spec.get('args', {}), **bindings)
    for method in methods:
        if not callable(getattr(device, method, None)):
            raise ValueError(f'{spec["driver"]} must implement {method}()')
    return device


class _OpenCVCamera:
    def __init__(self, device: int | str):
        import cv2
        self.cv2, self.stream = cv2, cv2.VideoCapture(device)
        if not self.stream.isOpened():
            raise ValueError(f'Cannot open camera {device!r}')

    def read(self) -> np.ndarray:
        ok, bgr = self.stream.read()
        if not ok:
            raise RuntimeError('The camera returned no frame')
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.stream.release()


class _Arm:
    """One arm: its drivers, its base in the station frame and its limits."""

    def __init__(self, name: str, profile: dict, enable_motion: bool, devices: list, joint_count: int):
        self.joint_count = joint_count
        base = _array(profile.get('station_T_base', [0.] * 6), (6,), f'{name} station_T_base')
        self.offset, self.rotation = base[:3], Rotation.from_euler('xyz', base[3:])
        self.workspace = (_array(profile['workspace_m'], (2, 3), f'{name} workspace_m')
                          if 'workspace_m' in profile else None)
        if self.workspace is not None and np.any(self.workspace[0] >= self.workspace[1]):
            raise ValueError(f'{name} workspace_m must increase on every axis')
        self.limits = {key: profile.get(key, default) for key, default in LIMITS.items()}
        if enable_motion and (self.workspace is None or None in self.limits.values()):
            raise ValueError(f'Set workspace_m, max_translation_m and max_rotation_rad of {name} before enabling motion')
        if any(value is not None and not value > 0 for value in self.limits.values()):
            raise ValueError(f'The limits of {name} must be positive')
        motion = ('move_pose', 'stop') if enable_motion else ()
        self.driver = _driver(profile, ('state', *motion))
        devices.append(self.driver)
        if 'tool' in profile:
            self.gripper = _driver(profile['tool'], ('state', 'set_gripper', 'stop') if enable_motion else ('state',))
            devices.append(self.gripper)
        else:
            self.gripper = self.driver
            if enable_motion and not callable(getattr(self.driver, 'set_gripper', None)):
                raise ValueError(f'{profile["driver"]} must implement set_gripper(), or configure a separate tool')

    def to_station(self, pose: np.ndarray) -> np.ndarray:
        return np.r_[self.offset + self.rotation.apply(pose[:3]),
                     (self.rotation * Rotation.from_euler('xyz', pose[3:])).as_euler('xyz')]

    def to_base(self, pose: np.ndarray) -> np.ndarray:
        inverse = self.rotation.inv()
        return np.r_[inverse.apply(pose[:3] - self.offset),
                     (inverse * Rotation.from_euler('xyz', pose[3:])).as_euler('xyz')]

    def state(self) -> dict:
        """Measured TCP pose in the arm's base frame, joints and gripper opening."""
        raw = self.driver.state()
        opening = float(_array((raw if self.gripper is self.driver else self.gripper.state())['gripper'], (),
                               'measured gripper opening'))
        if not 0 <= opening <= 1:
            raise RuntimeError(f'Measured gripper opening {opening} is outside [0, 1]')
        return {'pose': _array(raw['pose'], (6,), 'measured pose'),
                'joints': _array(raw['joints'], (self.joint_count,), 'joints'),
                'gripper': np.float64(opening)}


def _distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation and rotation between two [x, y, z, roll, pitch, yaw] poses."""
    turn = Rotation.from_euler('xyz', a[3:]).inv() * Rotation.from_euler('xyz', b[3:])
    return float(np.linalg.norm(b[:3] - a[:3])), float(turn.magnitude())


class _MotionSpace(spaces.Dict):
    """A command can omit stationary arms and unchanged grippers."""

    def contains(self, action):
        if not isinstance(action, dict) or action.keys() != {'arms'}:
            return False
        targets = action['arms']
        if not isinstance(targets, dict) or not targets or not targets.keys() <= self['arms'].spaces.keys():
            return False
        for name, target in targets.items():
            if not isinstance(target, dict) or target.keys() - {'pose', 'gripper'}:
                return False
            space = self['arms'][name]
            if 'pose' not in target or not space['pose'].contains(target['pose']):
                return False
            if target.get('gripper') is not None and not space['gripper'].contains(target['gripper']):
                return False
        return True


class FrankaEnv(gym.Env):
    joint_count = 7
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 2}

    def __init__(self, config: Path | dict, enable_motion: bool = False, step_limit: int = 100,
                 render_mode: str | None = None):
        config = config if isinstance(config, dict) else json.loads(Path(config).read_text())
        self.render_mode, self.step_limit, self.motion_enabled = render_mode, step_limit, enable_motion
        self.calibration = config.get('camera_calibration', {})
        if not config.get('arms') or not config.get('cameras'):
            raise ValueError('Configure at least one arm and one camera')
        if not self.calibration.keys() <= config['cameras'].keys():
            raise ValueError('camera_calibration must use configured camera names')
        self.devices, self.cameras, self.coordinator = [], {}, None
        try:
            self.arms = {name: _Arm(name, profile, enable_motion, self.devices, self.joint_count)
                         for name, profile in config['arms'].items()}
            if enable_motion and 'coordinator' in config:
                self.coordinator = _driver(config['coordinator'], ('move_poses', 'stop'),
                                           arms={name: arm.driver for name, arm in self.arms.items()})
                self.devices.append(self.coordinator)
            for name, spec in config['cameras'].items():
                self.cameras[name] = (_driver(spec, ('read', 'close')) if isinstance(spec, dict)
                                      else _OpenCVCamera(spec))
            observation = self._observe()
        except BaseException:
            self.close()
            raise

        box = lambda shape, low=-np.inf, high=np.inf, dtype=np.float64: spaces.Box(low, high, shape, dtype)
        self.action_space = _MotionSpace({'arms': spaces.Dict({name: spaces.Dict(
            {'pose': box((6,)), 'gripper': box((), 0., 1.)}) for name in self.arms})})
        self.observation_space = spaces.Dict({
            'arms': spaces.Dict({name: spaces.Dict({
                'pose': box((6,)), 'joints': box((self.joint_count,)), 'gripper': box((), 0., 1.)})
                for name in self.arms}),
            'cameras': spaces.Dict({name: spaces.Dict({
                'rgb': box(camera['rgb'].shape, 0, 255, np.uint8),
                **{key: box(np.shape(value)) for key, value in camera.items() if key != 'rgb'}})
                for name, camera in observation['cameras'].items()}),
            'native_steps': spaces.Discrete(step_limit + 1)})

    def limits(self) -> dict:
        """Each arm's base in the station frame, its TCP workspace in that base frame and its motion limits."""
        return {name: {'station_T_base': np.r_[arm.offset, arm.rotation.as_euler('xyz')].round(4).tolist(),
                       'workspace_m': None if arm.workspace is None else arm.workspace.tolist(), **arm.limits}
                for name, arm in self.arms.items()}

    def reset(self, *, seed=None, options=None):
        """Nothing moves: the operator prepares the scene before calling reset."""
        super().reset(seed=seed)
        self.steps = 0
        return self._observe(), {'step_limit': self.step_limit}

    def step(self, action):
        if not self.motion_enabled:
            raise RuntimeError('Motion is disabled')
        goals = {}
        for name, target in action['arms'].items():
            if name not in self.arms:
                raise ValueError(f'Unknown arm {name!r}; configured: {", ".join(self.arms)}')
            goals[name] = self._check(name, target)
        if len(goals) > 1 and self.coordinator is None:
            raise ValueError('Moving two arms in one motion needs a coordinator in the station configuration')
        moving = {name: pose for name, (pose, _, current) in goals.items() if not np.allclose(pose, current, atol=1e-6)}
        try:
            if len(moving) > 1:
                self.coordinator.move_poses({name: pose.tolist() for name, pose in moving.items()})
            elif moving:
                (name, pose), = moving.items()
                self.arms[name].driver.move_pose(pose.tolist())
        except ValueError:
            raise  # Refused before dispatch, by the driver's contract: nothing moved.
        except BaseException as exc:
            self._halt()
            raise RuntimeError(f'Robot fault during motion: {exc}') from exc
        try:
            for name, pose in moving.items():
                translation, rotation = _distance(pose, self.arms[name].state()['pose'])
                limits = self.arms[name].limits
                if translation > limits['arrival_translation_m'] or rotation > limits['arrival_rotation_rad']:
                    raise RuntimeError(f'{name} stopped {translation:.4f} m and {rotation:.3f} rad from its target')
            for name, (_, opening, _) in goals.items():
                if opening is not None:
                    self.arms[name].gripper.set_gripper(opening)
            # A failed read after dispatch must never become a retryable pre-motion refusal.
            self.steps += 1
            observation = self._observe()
        except BaseException as exc:
            self._halt()
            raise RuntimeError(f'Robot fault after motion: {exc}') from exc
        return observation, 0., False, self.steps >= self.step_limit, {}

    def evaluate(self) -> dict:
        """There is no automatic success check on a real workstation; the operator judges the outcome."""
        return {'success': None, 'score': None}

    def render(self):
        if self.render_mode == 'rgb_array':
            images = [Image.fromarray(camera['rgb']) for camera in self._last['cameras'].values()]
            height = min(image.height for image in images)
            return np.concatenate([np.asarray(image.resize((round(image.width * height / image.height), height)))
                                   for image in images], axis=1)

    def close(self):
        self.motion_enabled = False
        for device in [*self.cameras.values(), *self.devices]:
            if callable(getattr(device, 'close', None)):
                device.close()

    def _check(self, name: str, target: dict) -> tuple:
        """The base-frame goal and gripper opening of one target, after checking it against the station limits."""
        arm = self.arms[name]
        goal = arm.to_base(_array(target['pose'], (6,), f'{name} pose'))
        opening = target.get('gripper')
        if opening is not None and not 0 <= float(opening) <= 1:
            raise ValueError(f'{name} gripper opening must be in [0, 1]')
        low, high = arm.workspace
        if np.any(goal[:3] < low) or np.any(goal[:3] > high):
            raise ValueError(f'{name} target {np.round(goal[:3], 3).tolist()} (base frame) is outside its workspace '
                             f'{arm.workspace.tolist()}')
        current = arm.state()['pose']
        translation, rotation = _distance(current, goal)
        if translation > arm.limits['max_translation_m'] or rotation > arm.limits['max_rotation_rad']:
            raise ValueError(f'{name} target is {translation:.3f} m and {rotation:.3f} rad away; one motion may move '
                             f'at most {arm.limits["max_translation_m"]} m and {arm.limits["max_rotation_rad"]} rad')
        return goal, opening, current

    def _halt(self) -> None:
        self.motion_enabled = False
        for device in self.devices:
            if callable(getattr(device, 'stop', None)):
                try:
                    device.stop()
                except Exception as exc:  # Keep stopping the other devices.
                    print(f'Stopping {type(device).__name__} failed: {exc}', flush=True)

    def _observe(self) -> dict:
        arms = {}
        for name, arm in self.arms.items():
            state = arm.state()
            arms[name] = {**state, 'pose': arm.to_station(state['pose'])}
        cameras = {}
        for name, camera in self.cameras.items():
            rgb = np.asarray(camera.read())
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise RuntimeError(f'Camera {name} returned {rgb.dtype} {rgb.shape}, not (H, W, 3) uint8 RGB')
            calibration = self.calibration.get(name, {})
            cameras[name] = {'rgb': rgb, **{key: np.asarray(value, np.float64) for key, value in calibration.items()}}
        self._last = {'arms': arms, 'cameras': cameras, 'native_steps': getattr(self, 'steps', 0)}
        return self._last


def check_station(env_cls, default_out: Path):
    import argparse
    parser = argparse.ArgumentParser(description='Read-only check: save each camera image, then print the measured '
                                                 'state and the station limits.')
    parser.add_argument('config', type=Path)
    parser.add_argument('--out', type=Path, default=default_out)
    cli = parser.parse_args()
    env = env_cls(cli.config)
    try:
        observation, _ = env.reset()
        cli.out.mkdir(parents=True, exist_ok=True)
        for name, camera in observation['cameras'].items():
            Image.fromarray(camera['rgb']).save(cli.out / f'{name}.png')
        print(json.dumps({'arms': observation['arms'], 'limits': env.limits(), 'images': str(cli.out)},
                         default=lambda x: np.round(x, 4).tolist(), indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    check_station(FrankaEnv, Path('runs/franka_check'))
