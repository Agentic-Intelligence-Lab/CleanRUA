"""GPU-server-only initial-scene geometry measurements; no LLM calls or robot motions.

Object state is read ONLY in this offline diagnostic, never passed into an agent or its tools.
Measures the exact requested surface-point-to-object-origin error. That error includes the distance from the
visible surface to the hidden object origin; it is not purely sensor/calibration error, even with perfect depth.
"""
import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


def as_array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def surface_reference(env, benchmark, origin, direction):
    """Independent simulator ray intersection, for diagnosis only; collision/render meshes may differ."""
    if benchmark == 'dexjoco':
        import mujoco
        native = env.native.unwrapped
        geom = np.array([-1], np.int32)
        distance = mujoco.mj_ray(native.model, native.data, origin, direction, None, 1, -1, geom)
        if distance < 0:
            raise ValueError('Reference ray did not hit any MuJoCo geometry')
        return origin + distance * direction, {'geom_id': int(geom[0]), 'type': 'MuJoCo ray intersection'}
    from omni.physx import get_physx_scene_query_interface
    hit = get_physx_scene_query_interface().raycast_closest(tuple(origin), tuple(direction), 10.)
    if not hit['hit']:
        raise ValueError('Reference ray did not hit any PhysX collider')
    return np.asarray(hit['position'], float), {'type': 'PhysX collision surface; may differ from render mesh',
                                              'rigid_body': str(hit.get('rigidBody', 'unknown'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=('robodojo', 'dexjoco'), required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--depth-url', default='http://127.0.0.1:6010/predict')
    parser.add_argument('--table-height', type=float)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.benchmark == 'robodojo':
        from cleanrua.experimental import direct_geometry_robodojo as algorithm
        from cleanrua_utils.robodojo_env import RoboDojoEnv
        env = RoboDojoEnv(args.native_root, 'stack_blocks', render_calibration=True)
    else:
        from cleanrua.experimental import cap_delegate_geometry_dexjoco as algorithm
        from cleanrua_utils.dexjoco_env import DexJoCoEnv
        env = DexJoCoEnv(args.native_root, 'pick_bucket', args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        observation, _ = env.reset(seed=args.seed)
        if args.benchmark == 'robodojo':
            layout = env.sim.scene_manager.layout_manager
            targets = {label: as_array(layout.get_instance_pose(0, label=label)[0]).reshape(3)
                       for label in ('block_0', 'block_1', 'block_2')}
        else:
            targets = {'bucket': np.array(env.native.unwrapped.data.body('bucket').xpos)}
        records = []
        geometries = {}
        for source in ('none', 'sim', 'predicted'):
            options = {'depth_source': source, 'depth_url': args.depth_url}
            if args.table_height is not None:
                options['table_height'] = args.table_height
            geometries[source] = algorithm.Geometry(SimpleNamespace(observation=observation, unwrapped=env),
                                                     algorithm.Args(**options))
        for camera, calibration in observation['cameras'].items():
            Image.fromarray(calibration['rgb']).save(args.output_dir / f'{camera}.png')
            height, width = calibration['rgb'].shape[:2]
            for label, center in targets.items():
                optical = np.linalg.inv(calibration['T_world_from_optical']) @ np.r_[center, 1.]
                pixel = calibration['intrinsic_K'] @ optical[:3]
                u, v = pixel[:2] / pixel[2] if pixel[2] else (float('nan'), float('nan'))
                visible = optical[2] > 0 and np.isfinite([u, v]).all() and 0 <= u <= width - 1 and 0 <= v <= height - 1
                reference, reference_error, metadata = None, None, None
                if visible:
                    origin, direction = geometries['none'].ray(camera, float(u), float(v))
                    try:
                        reference, metadata = surface_reference(env, args.benchmark, origin, direction)
                    except (ValueError, RuntimeError) as exc:
                        reference_error = str(exc)
                for source, geometry in geometries.items():
                    record = {'target': label, 'camera': camera, 'source': source,
                              'pixel': [float(u), float(v)] if np.isfinite([u, v]).all() else None,
                              'true_object_origin': center.tolist()}
                    if not visible:
                        record['error'] = 'Projected object origin is outside this view'
                    else:
                        try:
                            point = geometry.point(camera, float(u), float(v))
                            record.update(point=point.tolist(), object_origin_error_m=float(np.linalg.norm(point - center)),
                                          xy_error_m=float(np.linalg.norm(point[:2] - center[:2])),
                                          z_error_m=float(abs(point[2] - center[2])))
                            if reference is not None:
                                record.update(reference_surface=reference.tolist(), reference_metadata=metadata,
                                              surface_error_m=float(np.linalg.norm(point - reference)))
                            else:
                                record['reference_error'] = reference_error
                        except ValueError as exc:
                            record['error'] = str(exc)
                    records.append(record)
        commit = subprocess.run(['git', 'describe', '--always', '--dirty'], capture_output=True, text=True, check=True).stdout.strip()
        report = {'benchmark': args.benchmark, 'seed': args.seed, 'commit': commit,
                  'metric': 'Visible-surface point versus projected object body origin; includes surface-to-origin offset and occlusion.',
                  'records': records}
        (args.output_dir / 'accuracy.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report, indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == '__main__':
    main()
