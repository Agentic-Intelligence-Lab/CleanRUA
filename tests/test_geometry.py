"""CPU geometry and tool-boundary checks; no simulator, model weights, LLM, or remote service."""
import base64
import io
import json
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import httpx
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from cleanrua.experimental import cap_delegate_geometry_dexjoco as dex
from cleanrua.experimental import cap_geometry_robodojo as cap
from cleanrua.experimental import direct_geometry_robodojo as direct
from cleanrua_utils.robodojo_env import RoboDojoEnv
from test_delegate_dexjoco import FakeDexJoCo, FakePolicy
from test_direct_robodojo import FakeRoboDojo

MODULES = (direct, cap, dex)
K = np.array([[8., 0., 3.5], [0., 8., 3.5], [0., 0., 1.]])
POSE = np.eye(4)
POSE[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., .25]).as_matrix()
POSE[:3, 3] = [.4, -.2, 1.7]


def cameras():
    side = POSE.copy()
    side[0, 3] += .3
    return {name: {'rgb': np.zeros((8, 8, 3), np.uint8), 'intrinsic_K': K.copy(),
                   'T_world_from_optical': pose.copy()} for name, pose in [('head', POSE), ('side', side)]}


def add_spaces(env):
    box = lambda shape: gym.spaces.Box(-np.inf, np.inf, shape, np.float64)
    env.observation_space['cameras'] = gym.spaces.Dict({name: gym.spaces.Dict({
        'rgb': gym.spaces.Box(0, 255, (8, 8, 3), np.uint8), 'intrinsic_K': box((3, 3)),
        'T_world_from_optical': box((4, 4))}) for name in cameras()})
    env.depth_calls = 0
    env.owner = threading.get_ident()


def sensor_depth(env, camera):
    # A graphics/depth call must be serviced by the simulator thread, including from a CaP program.
    assert threading.get_ident() == env.owner
    env.depth_calls += 1
    return np.full((8, 8), 1.2, np.float32)


class GeometryRoboDojo(FakeRoboDojo):
    def __init__(self):
        super().__init__()
        add_spaces(self)

    def _obs(self):
        return {**super()._obs(), 'cameras': cameras()}

    def depth(self, camera):
        return sensor_depth(self, camera)


class GeometryDexJoCo(FakeDexJoCo):
    def __init__(self):
        super().__init__()
        add_spaces(self)

    def _observe(self):
        return {**super()._observe(), 'cameras': cameras()}

    def depth(self, camera):
        return sensor_depth(self, camera)


def wrapper(module, **kwargs):
    args = module.Args(**{'table_height': .5, **kwargs})
    env = (module.DexJoCoWrapper(GeometryDexJoCo(), FakePolicy(), args) if module is dex
           else module.RoboDojoWrapper(GeometryRoboDojo(), args))
    env.reset()
    return env


def call(env, name, **arguments):
    obs, *_ = env.step({'name': name, 'arguments': json.dumps(arguments)})
    return json.loads(obs['feedback'])


def point_call(module, env):
    return call(env, 'point', camera='head', u=4., v=2.) if module is direct else call(
        env, 'run_code', code="print(robot.point('head', 4., 2.).tolist())")


class GeometryTest(unittest.TestCase):
    def test_metric_depth_uses_optical_z_and_full_extrinsics_below_one_mm(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                env = wrapper(module, depth_source='sim')
                expected = POSE[:3, 3] + POSE[:3, :3] @ np.array([.075, -.225, 1.2])
                actual = env.geometry.point('head', 4., 2.)
                self.assertLess(np.linalg.norm(actual - expected), .001)
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                self.assertTrue(point_call(module, env)['ok'])
                self.assertEqual(env.unwrapped.depth_calls, 1)
                self.assertEqual(env.observation['native_steps'], 0)

    def test_none_intersects_the_table_without_reading_a_depth_sensor(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                env = wrapper(module)
                expected = POSE[:3, 3] + POSE[:3, :3] @ np.array([.075, -.225, 1.2])
                np.testing.assert_allclose(env.geometry.point('head', 4., 2.), expected, atol=1e-9)
                box = env.geometry.measure('head', [2., 2., 6., 6.])
                self.assertAlmostEqual(box['size'][2], 0)
                self.assertIn('height is unknown', box['note'])
                self.assertEqual(env.unwrapped.depth_calls, 0)

    def test_cache_is_invalidated_by_motion_and_episode_reset(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                env = wrapper(module, depth_source='sim')
                point_call(module, env)
                point_call(module, env)
                self.assertEqual(env.unwrapped.depth_calls, 1)
                if module is direct:
                    call(env, 'hold')
                else:
                    call(env, 'run_code', code='robot.hold()')
                point_call(module, env)
                self.assertEqual(env.unwrapped.depth_calls, 2)
                env.reset()
                point_call(module, env)
                self.assertEqual(env.unwrapped.depth_calls, 3)
                self.assertEqual(env.geometry.calls['point'], 1)

    def test_predicted_request_contains_only_current_rgb_and_intrinsics(self):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                env = wrapper(module, depth_source='predicted', depth_url='http://depth.test/predict')
                response = httpx.Response(200, request=httpx.Request('POST', 'http://depth.test/predict'),
                                          json={'depth_m': np.full((8, 8), 1.2).tolist()})
                with mock.patch.object(module.httpx, 'post', return_value=response) as post:
                    self.assertTrue(point_call(module, env)['ok'])
                    self.assertTrue(point_call(module, env)['ok'])
                self.assertEqual(post.call_count, 1)
                data = post.call_args.kwargs['json']
                self.assertEqual(set(data), {'rgb_png_base64', 'intrinsic_K'})
                rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(data['rgb_png_base64']))))
                np.testing.assert_array_equal(rgb, cameras()['head']['rgb'])
                np.testing.assert_allclose(data['intrinsic_K'], K)
                self.assertEqual(env.unwrapped.depth_calls, 0)

    def test_predicted_errors_are_recoverable_tool_errors_without_leaking_body(self):
        failures = [httpx.ConnectError('private endpoint details'), httpx.ReadTimeout('private endpoint details')]
        responses = [httpx.Response(503, request=httpx.Request('POST', 'http://depth.test'), text='private body'),
                     httpx.Response(200, request=httpx.Request('POST', 'http://depth.test'), text='not JSON'),
                     httpx.Response(200, request=httpx.Request('POST', 'http://depth.test'), json={}),
                     httpx.Response(200, request=httpx.Request('POST', 'http://depth.test'), json={'depth_m': [[1.]]}),
                     httpx.Response(200, request=httpx.Request('POST', 'http://depth.test'),
                                    json={'depth_m': np.zeros((8, 8)).tolist()})]
        for module in MODULES:
            for failure in [*failures, *responses]:
                with self.subTest(module=module.__name__, failure=type(failure).__name__):
                    env = wrapper(module, depth_source='predicted', depth_url='http://depth.test')
                    kwargs = {'side_effect': failure} if isinstance(failure, Exception) else {'return_value': failure}
                    with mock.patch.object(module.httpx, 'post', **kwargs):
                        result = point_call(module, env)
                    self.assertFalse(result['ok'])
                    self.assertIn('depth', result['error'])
                    self.assertNotIn('private', result['error'])
                    self.assertEqual(result['geometry_errors'], {'point': 1})
                    self.assertEqual(result['steps'], 0)
                    self.assertTrue(call(env, 'capture_scene')['ok'] if module is direct else call(
                        env, 'run_code', code='robot.hold()')['ok'])

    def test_program_can_catch_depth_error_and_continue(self):
        for module in (cap, dex):
            env = wrapper(module, depth_source='predicted', depth_url='http://depth.test')
            with mock.patch.object(module.httpx, 'post', side_effect=httpx.ConnectError('unavailable')):
                result = call(env, 'run_code', code="try:\n robot.point('head', 4, 2)\nexcept ValueError:\n print('caught')\nrobot.hold()")
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['output'], 'caught\n')
            self.assertEqual(result['steps'], 1)
            self.assertEqual(result['geometry_errors'], {'point': 1})

    def test_box_depth_reports_visible_bounds_and_invalid_pixels_are_excluded(self):
        for module in MODULES:
            env = wrapper(module, depth_source='sim')
            depth = np.full((8, 8), 1., np.float32)
            depth[1, 1], depth[2, 2] = np.nan, 0
            with mock.patch.object(env.unwrapped, 'depth', return_value=depth):
                result = env.geometry.measure('head', [1., 1., 7., 7.])
            self.assertEqual(result['samples'], 34)
            self.assertGreater(result['size'][0], .1)
            self.assertAlmostEqual(result['center'][2], .7)
            self.assertIn('occlusion', result['note'])
            with self.assertRaisesRegex(ValueError, 'no finite positive depth'):
                env.geometry.point('head', 1., 1.)

    def test_bad_pixels_boxes_and_parallel_or_behind_rays_raise_value_error(self):
        for module in MODULES:
            env = wrapper(module)
            for u, v in [(-1, 2), (8, 2), (2, 8), (np.nan, 2), (2, np.inf)]:
                with self.assertRaises(ValueError):
                    env.geometry.point('head', u, v)
            with self.assertRaisesRegex(ValueError, 'Unknown camera'):
                env.geometry.point('missing', 1, 1)
            for box in [[], [1, 2, 3], [3, 2, 1, 3], [0, 0, 9, 5], [0, 0, np.nan, 3]]:
                with self.assertRaises(ValueError):
                    env.geometry.measure('head', box)
            with self.assertRaisesRegex(ValueError, 'in front'):
                env.geometry.point_at_height('head', 3, 3, 2.)
            with self.assertRaisesRegex(ValueError, 'parallel'):
                env.geometry.triangulate({'head': [3, 3], 'side': [3, 3]})

    def test_two_view_triangulation_recovers_the_same_point(self):
        point = np.array([.4, -.2, .7])
        for module in MODULES:
            env = wrapper(module)
            pixels = {}
            for name, camera in cameras().items():
                optical = np.linalg.inv(camera['T_world_from_optical']) @ np.r_[point, 1]
                uv = K @ optical[:3]
                pixels[name] = (uv[:2] / uv[2]).tolist()
            result = env.geometry.triangulate(pixels)
            np.testing.assert_allclose(result['point'], point, atol=1e-9)
            self.assertLess(result['ray_error_m'], 1e-9)
            self.assertEqual(env.unwrapped.depth_calls, 0)

    def test_optional_images_are_off_by_default_and_have_fixed_metric_colors(self):
        for module in MODULES:
            env = wrapper(module, depth_source='sim')
            self.assertEqual(env.geometry.images(), {})
            self.assertEqual(env.unwrapped.depth_calls, 0)
            env.geometry.args.depth_image_cameras = ('head',)
            rgb = env.geometry.images()['head']
            self.assertEqual(rgb.shape, (8, 8, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(env.unwrapped.depth_calls, 1)
            env.geometry.point('head', 3, 3)
            self.assertEqual(env.unwrapped.depth_calls, 1)

    def test_config_rejects_missing_service_and_incompatible_depth_images(self):
        for module in MODULES:
            for args in [dict(depth_source='predicted'), dict(depth_image_cameras=('head',)),
                         dict(depth_timeout=0), dict(depth_timeout=60), dict(table_height=np.inf),
                         dict(depth_source='predicted', depth_url='http://[invalid'),
                         dict(depth_source='predicted', depth_url='http://user:password@depth.test'),
                         dict(depth_source='predicted', depth_url='http://exa mple.test'),
                         dict(depth_source='predicted', depth_url='http://depth.test?token=private'),
                         dict(depth_source='predicted', depth_url='http://depth.test#fragment')]:
                with self.assertRaises(ValueError):
                    wrapper(module, **args)

    def test_cap_geometry_can_be_mixed_with_motion_and_camera_arrays_are_copies(self):
        for module in (cap, dex):
            env = wrapper(module, depth_source='sim')
            result = call(env, 'run_code', code="c = robot.camera('head')\nc['rgb'][:] = 255\n"
                          "print(robot.measure('head', [1, 1, 7, 7])['source'])\n"
                          "robot.point_at_height('head', 4, 2, .5)\nrobot.ray('head', 4, 2)\nrobot.hold()")
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['output'], 'sim\n')
            self.assertEqual(result['steps'], 1)
            self.assertEqual(result['geometry_calls'], {'camera': 1, 'measure': 1, 'point_at_height': 1, 'ray': 1})
            self.assertFalse(env.observation['cameras']['head']['rgb'].any())


class NativeDepthTest(unittest.TestCase):
    def test_render_projection_recovers_off_center_integer_pixel_intrinsics(self):
        parameters = {'cameraModel': 'pinhole', 'renderProductResolution': [640, 480],
                      'cameraProjection': [[2.5, 0., 0., 0.], [0., 3.375, 0., 0.],
                                           [.05, -.025, -1.02, -1.], [0., 0., -.2, 0.]]}
        intrinsic = RoboDojoEnv._render_intrinsics(parameters, (480, 640, 3))
        np.testing.assert_allclose(intrinsic, [[800., 0., 303.5], [0., 810., 233.5], [0., 0., 1.]], atol=1e-12)
        # Optical +X is right, +Y is down; pixel centers use the half-pixel offset.
        np.testing.assert_allclose(intrinsic @ [.1, -.2, 1.], [383.5, 71.5, 1.], atol=1e-12)

    def test_render_projection_rejects_grid_mismatch_and_unsupported_conventions(self):
        projection = np.array([[2., 0., 0., 0.], [0., 2., 0., 0.],
                               [0., 0., -1.02, -1.], [0., 0., -.2, 0.]])
        parameters = {'cameraModel': 'pinhole', 'renderProductResolution': [640, 480],
                      'cameraProjection': projection}
        invalid = [dict(cameraModel='fisheye'), dict(renderProductResolution=[480, 640]),
                   dict(cameraProjection=projection.T), dict(cameraProjection=np.full((4, 4), np.nan))]
        for replacement in invalid:
            with self.subTest(replacement=next(iter(replacement))):
                with self.assertRaises(ValueError):
                    RoboDojoEnv._render_intrinsics({**parameters, **replacement}, (480, 640, 3))

    def test_robodojo_depth_waits_for_frame_copies_buffer_and_does_not_step_physics(self):
        env = object.__new__(RoboDojoEnv)
        sensor = mock.Mock()
        buffer = np.full((3, 4), 1.23, np.float32)
        sensor.get_depth.side_effect = [None, buffer, buffer]
        env.cameras = ('head',)
        env._native = {'vision': {'cam_head': {'color': np.zeros((3, 4, 3), np.uint8)}}}
        env.sim = SimpleNamespace(camera_manager=SimpleNamespace(cameras=[[sensor]], camera_names=[['cam_head']]),
                                  obs_manager=mock.Mock())
        result = env.depth('head')
        self.assertEqual(result.shape, (3, 4))
        self.assertEqual(result.dtype, np.float32)
        self.assertFalse(np.shares_memory(result, buffer))
        self.assertEqual(env.sim.obs_manager.render_for_capture.call_count, 2)
        env.depth('head')
        sensor.initialize.assert_called_once()
        sensor.resume.assert_called_once()
        self.assertEqual(sensor.pause.call_count, 2)
        self.assertEqual(sensor.remove_distance_to_image_plane_from_frame.call_count, 2)
        with self.assertRaisesRegex(ValueError, 'Unknown camera'):
            env.depth('missing')

    def test_robodojo_depth_failure_detaches_and_pauses(self):
        env = object.__new__(RoboDojoEnv)
        sensor = mock.Mock()
        sensor.get_depth.return_value = None
        env.cameras = ('head',)
        env.sim = SimpleNamespace(camera_manager=SimpleNamespace(cameras=[[sensor]], camera_names=[['cam_head']]),
                                  obs_manager=mock.Mock())
        with self.assertRaisesRegex(ValueError, 'after 8 renders'):
            env.depth('head')
        sensor.remove_distance_to_image_plane_from_frame.assert_called_once()
        sensor.pause.assert_called_once()


if __name__ == '__main__':
    unittest.main()
