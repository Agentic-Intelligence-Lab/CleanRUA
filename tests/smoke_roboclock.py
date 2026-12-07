"""Real RoboClock control smoke: no model/API, native cameras, clocks, IK and both paradigms.

python -m tests.smoke_roboclock is not needed; run `python tests/smoke_roboclock.py` from repo root.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from cleanrua import direct_roboclock as direct, cap_roboclock as cap
from cleanrua_utils.roboclock_env import RoboClockEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native-root', type=Path, default=Path('references/roboclock'))
    parser.add_argument('--domain', default='lab')
    parser.add_argument('--task', default='B1')
    parser.add_argument('--output', type=Path, default=Path('runs/roboclock_smoke'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    native = RoboClockEnv(args.native_root, args.domain, args.task)
    results = []
    try:
        for module in (direct, cap):
            env = module.RoboClockWrapper(native, control_delay=.004)
            obs, info = env.reset(seed=0)
            assert len(obs['cameras']) == 3
            for name, camera in obs['cameras'].items():
                assert camera['rgb'].std() > 1, f'{name}: blank image'
                Image.fromarray(camera['rgb']).save(args.output / f'{module.__name__}_{name}.png')
            start = float(obs['sim_time'])
            action = {'name': 'hold', 'arguments': json.dumps({'seconds': .1})} if module is direct else {
                'name': 'run_code', 'arguments': json.dumps({'code': 'robot.hold(.1)\nprint(robot.time())'})}
            obs, _, terminated, truncated, _ = env.step(action, inference_seconds=.036)
            feedback = json.loads(obs['feedback'])
            assert feedback['ok'], feedback
            assert abs(float(obs['sim_time']) - start - .14) < .005
            assert not (terminated or truncated)
            pose = obs['arms']['left']['pose'].copy()
            pose[2] += .01
            targets = [{'arm': 'left', 'pose': pose.tolist()}]
            action = {'name': 'move', 'arguments': json.dumps({'targets': targets})} if module is direct else {
                'name': 'run_code', 'arguments': json.dumps({'code': f'print(robot.move({targets!r}))'})}
            obs, *_ = env.step(action)
            feedback = json.loads(obs['feedback'])
            assert feedback['ok'] and feedback['motion']['targets_reached'], feedback
            assert np.linalg.norm(obs['arms']['left']['pose'][:3] - pose[:3]) < .01
            results.append({'variant': module.__name__, 'info': info, 'feedback': feedback,
                            'sim_time_s': float(obs['sim_time']), 'native_steps': obs['native_steps'],
                            'verdict_snapshot': native.evaluate()})
            print(json.dumps(results[-1]), flush=True)
        (args.output / 'result.json').write_text(json.dumps(results, indent=2))
        print('PASS: both paradigms, three cameras, latency replay and Cartesian lift', flush=True)
    except BaseException:
        traceback.print_exc()
        native.native.runtime.exit_code = 1
        raise
    finally:
        native.close()


if __name__ == '__main__':
    main()
