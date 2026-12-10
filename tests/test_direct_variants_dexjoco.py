"""CPU tests for the DexJoCo Direct variants: depth as an observation increment, and SOLVE keyposes with point
queries. No simulator, no network."""
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cleanrua.experimental import direct_depth_dexjoco as depth, direct_solve_dexjoco as solve
from test_delegate_dexjoco import FakeDexJoCo


class CameraDexJoCo(FakeDexJoCo):
    """One camera 1.5 m above the origin looking down at a flat surface 0.5 m below it."""

    def _observe(self):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = np.diag([1., -1., -1.]), [0., 0., 1.5]
        camera = {'rgb': np.zeros((4, 4, 3), np.uint8), 'intrinsic_K': np.array([[2., 0, 2], [0, 2., 2], [0, 0, 1]]),
                  'T_world_from_optical': pose}
        return {**super()._observe(), 'cameras': {'front': camera}}

    def depth(self, camera):
        return np.full((4, 4), .5, np.float32)


class StereoDexJoCo(FakeDexJoCo):
    """Two calibrated cameras seeing a textured patch at world [0.02, -0.12, 0.86] over a plain background."""

    @staticmethod
    def _render(k_mat, t_world_from_opt):
        h = w = 96
        us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        rays = t_world_from_opt[:3, :3] @ (np.linalg.inv(k_mat) @ np.vstack([us.ravel(), vs.ravel(), np.ones(h * w)]))
        origin = t_world_from_opt[:3, 3]
        img = np.full((h * w, 3), 180, dtype=np.uint8)
        t = (.86 - origin[2]) / rays[2]
        xw, yw = origin[0] + t * rays[0], origin[1] + t * rays[1]
        hit = (t > .05) & (xw >= -.04) & (xw <= .08) & (yw >= -.18) & (yw <= -.06)
        img[hit] = np.stack([np.clip(128 + 90 * np.sin((xw[hit] - .02) * 95.), 0, 255),
                             np.clip(120 + 85 * np.cos((yw[hit] + .12) * 110.), 0, 255),
                             np.clip(110 + 95 * np.sin((xw[hit] + yw[hit]) * 85.), 0, 255)], axis=-1).astype(np.uint8)
        return img.reshape(h, w, 3)

    def _observe(self):
        k_mat = np.array([[90., 0., 47.5], [0., 90., 47.5], [0., 0., 1.]])
        head, wrist = np.eye(4), np.eye(4)
        head[:3, :3], head[:3, 3] = Rotation.from_euler('xyz', [np.pi, 0., 0.]).as_matrix(), [0., -.12, 1.30]
        wrist[:3, :3], wrist[:3, 3] = Rotation.from_euler('xyz', [np.pi, -.32, 0.]).as_matrix(), [-.15, -.12, 1.25]
        cameras = {name: {'rgb': self._render(k_mat, pose), 'intrinsic_K': k_mat.copy(), 'T_world_from_optical': pose}
                   for name, pose in (('head', head), ('wrist', wrist))}
        return {**super()._observe(), 'cameras': cameras}


def call(name, **arguments):
    return {'name': name, 'arguments': json.dumps(arguments)}


class DepthTest(unittest.TestCase):
    def test_depth_points_back_project_without_moving_and_can_be_disabled(self):
        env = depth.DexJoCoWrapper(CameraDexJoCo())
        obs, _ = env.reset()
        obs, *_ = env.step(call('depth_points', camera='front', pixels=[[2, 2], [3, 2]]))
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((feedback['steps'], obs['native_steps'], env.depth_queries), (0, 0, 1))
        np.testing.assert_allclose(feedback['points']['points_xyz'], [[0., 0., 1.], [.25, 0., 1.]], atol=1e-6)
        images, errors = env.depth_images()
        self.assertEqual((set(images), errors, images['front'].shape), ({'front'}, {}, (4, 4, 3)))
        rgb_only = depth.DexJoCoWrapper(CameraDexJoCo(), depth_queries=False)
        self.assertEqual({t['function']['name'] for t in rgb_only.schemas()}, {'move', 'hold', 'capture_scene', 'finish'})


class SolveTest(unittest.TestCase):
    def test_keyposes_arrive_then_shape_the_hand(self):
        env = solve.DexJoCoWrapper(CameraDexJoCo(('right',)))
        obs, _ = env.reset()
        start = obs['arms']['right']['pose']
        closed = [.3] * 12 + [1., .3, .3, .3]
        obs, *_ = env.step(call('move_eef', keyposes=[
            {'right': {'pose': (start + [0., 0., -.03, 0., 0., 0.]).tolist(), 'hand': closed}},
            {'right': {'pose': (start + [0., 0., .03, 0., 0., 0.]).tolist()}}]))
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        self.assertEqual((feedback['completed_keyposes'], feedback['stop_reason']), (2, 'completed'))
        np.testing.assert_allclose(obs['arms']['right']['pose'][:3], start[:3] + [0., 0., .03], atol=1e-6)
        np.testing.assert_allclose(obs['arms']['right']['hand'], closed)
        # 3 cm at 1 cm per step: the fingers did not start before the third step.
        self.assertGreater(feedback['steps'], 3 + 3)

    def test_query_points_triangulate_across_views(self):
        env = solve.DexJoCoWrapper(StereoDexJoCo())
        obs, _ = env.reset()
        head = obs['cameras']['head']
        p_opt = np.linalg.inv(head['T_world_from_optical'])[:3] @ np.array([.02, -.12, .86, 1.])
        uv = head['intrinsic_K'] @ (p_opt / p_opt[2])
        obs, *_ = env.step(call('query_points', points=[
            {'camera': 'head', 'u': int(round(uv[0])), 'v': int(round(uv[1]))},
            {'camera': 'head', 'u': 90, 'v': 8, 'fallback_z': .765}]))
        feedback = json.loads(obs['feedback'])
        self.assertTrue(feedback['ok'], feedback)
        top, table = feedback['points']
        self.assertEqual((top['source'], top['matched_camera'], table['source']), ('triangulated', 'wrist', 'fallback_z'))
        np.testing.assert_allclose(top['xyz'], [.02, -.12, .86], atol=.004)
        self.assertEqual((feedback['steps'], env.point_queries), (0, 2))


if __name__ == '__main__':
    unittest.main()
