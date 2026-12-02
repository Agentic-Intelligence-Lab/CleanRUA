"""Local OpenPI adapter for the official RoboTwin Pi_05 joint checkpoint.

The simulator and OpenPI may use different Python environments. A private inherited
socket pair isolates those dependencies without a listening socket or a model API.
Algorithm decisions belong in the independent Delegate/Monitor scripts.
"""
import os
from pathlib import Path
import pickle
import socket
import struct
import subprocess
import sys
import time
import traceback

import numpy as np


def send_message(connection, message, deadline=None):
    # Pickle is confined to our own inherited child connection, never an external endpoint.
    payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    connection.settimeout(None if deadline is None else max(0., deadline - time.monotonic()))
    connection.sendall(struct.pack('!Q', len(payload)) + payload)


def receive_message(connection, deadline=None):
    def read(count):
        parts = []
        while count:
            connection.settimeout(None if deadline is None else max(0., deadline - time.monotonic()))
            part = connection.recv(count)
            if not part:
                raise EOFError('Local model connection closed')
            parts.append(part)
            count -= len(part)
        return b''.join(parts)
    return pickle.loads(read(struct.unpack('!Q', read(8))[0]))


def encode_observation(observation):
    """XPolicyLab RGB/state -> the official Pi_05 Aloha input, without frame/sign changes."""
    state = observation['state']
    parts = []
    for arm in ('left', 'right'):
        joints = np.asarray(state[f'{arm}_arm_joint_state'], np.float32)
        gripper = np.asarray(state[f'{arm}_ee_joint_state'], np.float32)
        if joints.shape != (6,) or gripper.shape != (1,):
            raise ValueError('Pi_05 requires Aloha AgileX: six joints and one gripper per arm')
        parts.extend((joints, gripper))
    packed = np.concatenate(parts)
    if not np.isfinite(packed).all():
        raise ValueError('Non-finite Pi_05 state')
    images = {}
    for destination, source in (('cam_high', 'cam_head'), ('cam_left_wrist', 'cam_left_wrist'),
                                ('cam_right_wrist', 'cam_right_wrist')):
        rgb = np.asarray(observation['vision'][source]['color'])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f'{source} must be HWC uint8 RGB')
        images[destination] = np.transpose(rgb, (2, 0, 1))
    prompt = observation['instruction']
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Pi_05 requires a nonempty instruction')
    return {'state': packed, 'images': images, 'prompt': prompt}


class RoboTwinPi05:
    """Lazy, persistent local model process; compatible with the existing policy call boundary."""

    def __init__(self, checkpoint: Path, python: str, openpi_root: Path, log_path: Path,
                 device: str = 'cuda', seed: int = 0, timeout: float = 600.):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.openpi_root = Path(openpi_root).expanduser().resolve()
        if not (self.checkpoint / 'params').is_dir():
            raise ValueError('policy_checkpoint must be the extracted step directory containing params/ and assets/')
        if not (self.openpi_root / 'src/openpi').is_dir():
            raise ValueError('openpi_root must contain src/openpi')
        if device not in ('cuda', 'cpu') or timeout <= 0:
            raise ValueError('Choose cuda or cpu and a positive policy timeout')
        self.python, self.log_path, self.device = python, Path(log_path), device
        self.seed, self.timeout = seed, timeout
        self.process = self.connection = self.log = None
        self.observation = None
        self.failed = False

    def _request(self, request):
        deadline = time.monotonic() + self.timeout
        if self.failed:
            raise RuntimeError(f'Pi_05 worker failed; see {self.log_path}')
        if self.process is None:
            self.connection, child = socket.socketpair()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log = self.log_path.open('a')
            environment = dict(os.environ, JAX_PLATFORMS='cuda' if self.device == 'cuda' else 'cpu',
                               XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_ALLOCATOR='platform',
                               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            environment['PYTHONPATH'] = os.pathsep.join((str(self.openpi_root / 'src'),
                str(self.openpi_root / 'packages/openpi-client/src'), environment.get('PYTHONPATH', '')))
            try:
                self.process = subprocess.Popen([self.python, str(Path(__file__).resolve()), str(child.fileno()),
                    str(self.checkpoint), str(self.seed)], pass_fds=(child.fileno(),), env=environment,
                    stdout=self.log, stderr=subprocess.STDOUT)
            except OSError as exc:
                self.failed = True
                self.close()
                raise RuntimeError(f'Cannot launch local Pi_05 with {self.python}: {exc}') from exc
            finally:
                child.close()
        try:
            # Bound writes too: the first RGB payload can exceed the socket buffer while weights load.
            send_message(self.connection, request, deadline)
            response = receive_message(self.connection, deadline)
            if 'error' in response:
                raise RuntimeError(response['error'])
            return response['result']
        except (OSError, EOFError, TimeoutError, RuntimeError) as exc:
            self.failed = True
            self.close()
            raise RuntimeError(f'Local Pi_05 failed; see {self.log_path}: {exc}') from exc

    def call(self, name, obs=None):
        if name == 'reset':
            self.observation = None
            if self.process is not None:
                self._request({'reset': True})
        elif name == 'update_obs':
            self.observation = encode_observation(obs)
        elif name == 'get_action':
            if self.observation is None:
                raise ValueError('update_obs must precede get_action')
            actions = np.asarray(self._request({'observation': self.observation}))
            if actions.ndim != 2 or actions.shape[1] != 14 or not 1 <= len(actions) <= 50 or not np.isfinite(actions).all():
                raise ValueError('Pi_05 must return a finite (1..50, 14) absolute joint action chunk')
            return [{'action_type': 'joint', 'left_arm_joint_state': row[:6], 'left_ee_joint_state': row[6:7],
                     'right_arm_joint_state': row[7:13], 'right_ee_joint_state': row[13:14]} for row in actions]
        else:
            raise ValueError(f'Unknown Pi_05 operation: {name}')

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None


def worker(connection, checkpoint, seed):
    """Restore weights and all preprocessing with upstream OpenPI. No trained model substitutions."""
    import jax
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.shared.normalize import load
    from openpi.shared.download import get_cache_dir
    from openpi.training.config import TrainConfig, LeRobotAlohaDataConfig

    if not (get_cache_dir() / 'big_vision/paligemma_tokenizer.model').is_file():
        raise FileNotFoundError('Cache the OpenPI PaliGemma tokenizer before running local inference')
    stats_files = list(checkpoint.glob('assets/*/norm_stats.json'))
    if len(stats_files) != 1:
        raise ValueError('Expected exactly one checkpoint-owned assets/*/norm_stats.json')
    stats = load(stats_files[0].parent)
    if any(np.asarray(stats[key].mean).shape != (14,) for key in ('state', 'actions')):
        raise ValueError('Checkpoint statistics must describe 14-dimensional Aloha joint actions')
    config = TrainConfig(name='robotwin_pi05', model=Pi0Config(pi05=True),
                        data=LeRobotAlohaDataConfig(adapt_to_pi=False, use_delta_joint_actions=True))
    print(f'Loading {checkpoint}; norm stats: {stats_files[0]}; device: {jax.devices()}', flush=True)
    policy = create_trained_policy(config, checkpoint, norm_stats=stats)
    policy._rng = jax.random.key(seed)
    while True:
        try:
            request = receive_message(connection)
        except EOFError:
            return
        if request.get('reset'):
            policy._rng = jax.random.key(seed)
            result = None
        else:
            start = time.monotonic()
            result = policy.infer(request['observation'])['actions']
            print(f"infer prompt={request['observation']['prompt']!r} actions={result.shape} "
                  f"seconds={time.monotonic()-start:.3f}", flush=True)
        send_message(connection, {'result': result})


if __name__ == '__main__':
    pipe = socket.socket(fileno=int(sys.argv[1]))
    try:
        worker(pipe, Path(sys.argv[2]), int(sys.argv[3]))
    except Exception:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        send_message(pipe, {'error': error})
    finally:
        pipe.close()
