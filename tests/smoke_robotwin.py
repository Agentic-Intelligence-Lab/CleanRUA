"""Short real RoboTwin control check, no MLLM or VLA. Run from the CleanRUA checkout."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from cleanrua.experimental.direct_robotwin import RoboTwinWrapper
from cleanrua.experimental.robotwin_env import RoboTwinEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--task', default='stack_blocks_two')
    parser.add_argument('--task-config', default='demo_clean')
    parser.add_argument('--seed', type=int, default=100000)
    parser.add_argument('--output', type=Path, default=Path('runs/robotwin-smoke'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = RoboTwinWrapper(RoboTwinEnv(args.native_root, args.task, args.task_config))
    try:
        obs, info = env.reset(seed=args.seed)
        for name, camera in obs['cameras'].items():
            Image.fromarray(camera['rgb']).save(args.output / f'before_{name}.png')
        pose = obs['arms']['left']['pose'].copy()
        pose[2] += .02
        obs, _, terminated, truncated, _ = env.step({'name': 'move', 'arguments': json.dumps({
            'targets': [{'arm': 'left', 'pose': pose.tolist()}], 'profile': 'precision', 'max_steps': 4})})
        feedback = json.loads(obs['feedback'])
        for name, camera in obs['cameras'].items():
            Image.fromarray(camera['rgb']).save(args.output / f'after_{name}.png')
        result = {'info': info, 'feedback': feedback, 'terminated': terminated, 'truncated': truncated,
                  'verdict': env.unwrapped.evaluate(), 'native_steps': obs['native_steps']}
        (args.output / 'smoke.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        if not feedback['ok'] or feedback.get('stop_reason') != 'targets_reached':
            raise RuntimeError('Native motion did not reach its target; inspect smoke.json and camera images')
    finally:
        env.close()


if __name__ == '__main__':
    main()
