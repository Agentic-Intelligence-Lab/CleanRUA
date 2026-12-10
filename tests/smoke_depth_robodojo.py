"""Native RGB/depth and CuRobo control smoke test. No model, credentials or task-success claims.

python tests/smoke_depth_robodojo.py --native-root ../RoboDojo --task insert_tubes --output runs/smoke.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrua import direct_robodojo, cap_robodojo
from cleanrua.experimental import cap_depth_robodojo, direct_depth_robodojo
from cleanrua_utils.robodojo_env import RoboDojoEnv


def call(env, name, arguments):
    observation, _, terminated, truncated, _ = env.step({'name': name, 'arguments': json.dumps(arguments)})
    feedback = json.loads(observation['feedback'])
    assert feedback['ok'], feedback
    assert feedback['steps'] <= 20, feedback
    assert not terminated and not truncated, feedback
    return observation, feedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--task', default='stack_blocks')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    native = RoboDojoEnv(args.native_root, args.task, render_calibration=True)
    report = {'kind': 'scripted-native-smoke', 'model_calls': 0, 'task': args.task, 'cases': []}
    try:
        for module in (direct_robodojo, cap_robodojo, direct_depth_robodojo, cap_depth_robodojo):
            env = module.RoboDojoWrapper(native, motion_planner='curobo', control_cap=20) \
                if module is cap_depth_robodojo else module.RoboDojoWrapper(native)
            observation, info = env.reset()
            case = {'module': module.__name__, 'control_cap': 20, 'planner': 'curobo', 'motions': []}
            print('CASE', module.__name__, flush=True)
            if 'depth' in module.__name__:
                before = observation['native_steps']
                images, errors = env.depth_images()
                assert not errors and set(images) == set(observation['cameras']), errors
                case['depth'] = {}
                for camera, frame in observation['cameras'].items():
                    height, width = frame['rgb'].shape[:2]
                    pixels = [[int(u), int(v)] for v in np.linspace(0, height - 1, 8)
                              for u in np.linspace(0, width - 1, 8)]
                    points = env._depth_points(camera, pixels)
                    case['depth'][camera] = {'valid_points': sum(points['valid']), 'image_size': points['image_size']}
                    assert images[camera].shape == frame['rgb'].shape
                    assert env.observation['native_steps'] == before
            home = observation['arms']['left']['pose'].tolist()
            raised = [*home[:2], home[2] + .01, *home[3:]]
            for pose in (raised, home):
                targets = [{'arm': 'left', 'pose': pose}]
                # A prefix can end before arrival. Each retry plans afresh from the measured state.
                for attempt in range(5):
                    if 'cap' in module.__name__:
                        observation, feedback = call(env, 'run_code', {
                            'code': f'print(robot.move({targets!r}, profile="precision", max_steps=24))'})
                    else:
                        observation, feedback = call(env, 'move', {
                            'targets': targets, 'profile': 'precision', 'max_steps': 24})
                    case['motions'].append(feedback)
                    print(json.dumps(feedback), flush=True)
                    if feedback.get('motion', {}).get('targets_reached'):
                        break
                else:
                    raise AssertionError(f'No measured arrival after five fresh plans: {feedback}')
                assert np.linalg.norm(observation['arms']['left']['pose'][:3] - np.asarray(pose[:3])) <= .005
            case['native_steps'] = observation['native_steps']
            report['cases'].append(case)
        report['passed'] = True
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        native.close()


if __name__ == '__main__':
    main()
