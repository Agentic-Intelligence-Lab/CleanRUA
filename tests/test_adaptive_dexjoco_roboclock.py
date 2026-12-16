"""Unit tests for B-DPC adaptive reasoning control on DexJoCo & RoboClock (Direct & CaP)."""
import inspect
import json
import os
import unittest
from unittest.mock import patch

import httpx
import numpy as np

os.environ.setdefault('CLEANRUA_MODEL_NAME', 'test-model')
os.environ.setdefault('CLEANRUA_BASE_URL', 'http://localhost:9999/v1')
os.environ.setdefault('CLEANRUA_API_KEY', 'test-key')

from cleanrua import (
    cap_adaptive_dexjoco,
    cap_adaptive_roboclock,
    cap_dexjoco,
    cap_roboclock,
    direct_adaptive_dexjoco,
    direct_adaptive_roboclock,
    direct_dexjoco,
    direct_roboclock,
)
from scripts import codex_api_server


def make_dexjoco_obs(right_pose, right_hand=None, right_hc=None, *, feedback='', native_steps=0):
    hand = np.zeros(16) if right_hand is None else np.asarray(right_hand, dtype=float)
    hc = hand.copy() if right_hc is None else np.asarray(right_hc, dtype=float)
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    return {
        'arms': {
            'right': {'pose': np.asarray(right_pose, dtype=float), 'hand': hand, 'hand_command': hc},
        },
        'cameras': {'ego_right': {'rgb': rgb, 'intrinsic_K': np.eye(3), 'T_world_from_optical': np.eye(4)}},
        'native_steps': native_steps,
        'feedback': feedback,
    }


def make_roboclock_obs(right_pose, right_g=1.0, right_gc=1.0, *, feedback='', native_steps=0, sim_time=0.0):
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    return {
        'arms': {
            'left': {'pose': np.array([-0.2, 0.2, 0.9, 0.0, 0.0, 0.0]), 'joints': np.zeros(6),
                     'gripper': np.array(1.0), 'gripper_command': np.array(1.0)},
            'right': {'pose': np.asarray(right_pose, dtype=float), 'joints': np.zeros(6),
                      'gripper': np.array(right_g), 'gripper_command': np.array(right_gc)},
        },
        'cameras': {'head': {'rgb': rgb}},
        'sim_time': np.array(sim_time),
        'native_steps': native_steps,
        'feedback': feedback,
    }


def mock_completion(tool_name, tool_args, *, reasoning_tokens=0, total_tokens=1000):
    payload = {
        'choices': [{
            'index': 0,
            'finish_reason': 'tool_calls',
            'message': {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {'name': tool_name, 'arguments': json.dumps(tool_args)},
                }],
            },
        }],
        'usage': {
            'prompt_tokens': total_tokens - 100,
            'completion_tokens': 100 + reasoning_tokens,
            'total_tokens': total_tokens + reasoning_tokens,
            'prompt_tokens_details': {'cached_tokens': 0},
            'completion_tokens_details': {'reasoning_tokens': reasoning_tokens},
        },
    }
    req = httpx.Request('POST', 'http://localhost:9999/v1/chat/completions')
    return httpx.Response(200, json=payload, request=req)


class DexJoCoRoboClockInvariantTest(unittest.TestCase):
    def test_wrappers_identical_to_base_paradigms(self):
        self.assertEqual(
            inspect.getsource(direct_dexjoco.DexJoCoWrapper),
            inspect.getsource(direct_adaptive_dexjoco.DexJoCoWrapper),
        )
        self.assertEqual(
            inspect.getsource(cap_dexjoco.DexJoCoWrapper),
            inspect.getsource(cap_adaptive_dexjoco.DexJoCoWrapper),
        )
        self.assertEqual(
            inspect.getsource(direct_roboclock.RoboClockWrapper),
            inspect.getsource(direct_adaptive_roboclock.RoboClockWrapper),
        )
        self.assertEqual(
            inspect.getsource(cap_roboclock.RoboClockWrapper),
            inspect.getsource(cap_adaptive_roboclock.RoboClockWrapper),
        )

    def test_base_prompt_preserved_as_prefix(self):
        self.assertTrue(direct_adaptive_dexjoco.RUAgent.system_prompt.startswith(direct_dexjoco.RUAgent.system_prompt))
        self.assertTrue(cap_adaptive_dexjoco.RUAgent.system_prompt.startswith(cap_dexjoco.RUAgent.system_prompt))
        self.assertTrue(direct_adaptive_roboclock.RUAgent.system_prompt.startswith(direct_roboclock.RUAgent.system_prompt))
        self.assertTrue(cap_adaptive_roboclock.RUAgent.system_prompt.startswith(cap_roboclock.RUAgent.system_prompt))


class DexJoCoAdaptiveSignalsTest(unittest.TestCase):
    def _make_direct(self, **kwargs):
        args = direct_adaptive_dexjoco.Args(**kwargs)
        tools = [
            {'type': 'function', 'function': {'name': 'move', 'description': 'm', 'parameters': {'type': 'object', 'properties': {'targets': {'type': 'array'}}}}},
            {'type': 'function', 'function': {'name': 'hold', 'description': 'h', 'parameters': {'type': 'object', 'properties': {'steps': {'type': 'integer'}}}}},
            {'type': 'function', 'function': {'name': 'finish', 'description': 'f', 'parameters': {'type': 'object', 'properties': {'status': {'type': 'string'}, 'summary': {'type': 'string'}}}}},
        ]
        agent = direct_adaptive_dexjoco.RUAgent(args, tools)
        agent.reset('Move mouse and click.', step_limit=1170)
        return agent

    def _make_cap(self, **kwargs):
        args = cap_adaptive_dexjoco.Args(**kwargs)
        tools = [
            {'type': 'function', 'function': {'name': 'run_code', 'description': 'r', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}}}},
            {'type': 'function', 'function': {'name': 'finish', 'description': 'f', 'parameters': {'type': 'object', 'properties': {'status': {'type': 'string'}, 'summary': {'type': 'string'}}}}},
        ]
        agent = cap_adaptive_dexjoco.RUAgent(args, tools)
        agent.reset('Grasp camera and press shutter.', step_limit=1000)
        return agent

    def test_allegro_hand_grasp_settling_slip_and_contact(self):
        agent = self._make_direct()
        open_h = np.full(16, 0.1)
        obs0 = make_dexjoco_obs([-0.3, 0.2, 1.2, -3.14, 0, 0], right_hand=open_h, right_hc=open_h)
        agent.prev_arms = agent._arm_snapshot(obs0['arms'])
        agent.last_tool_name = 'move'

        # 1. Close fingers onto object (command flexed to 0.9, measured blocked at 0.55)
        cmd_closed = np.full(16, 0.9)
        meas_holding = np.full(16, 0.55)
        obs1 = make_dexjoco_obs([-0.3, 0.2, 1.2, -3.14, 0, 0], right_hand=meas_holding, right_hc=cmd_closed,
                                feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 15, 'targets_reached': True}))
        s_close = agent._compute_surprise(obs1, agent._arm_snapshot(obs1['arms']))
        self.assertAlmostEqual(s_close['e_cnt'], 0.60, places=2)
        self.assertIn('right', agent.just_closed_arms)

        # 2. Slight settling right after close (blocked gap 1.40 -> 1.00, still well above 0.15): NOT slip!
        agent.prev_arms = agent._arm_snapshot(obs1['arms'])
        obs2 = make_dexjoco_obs([-0.3, 0.2, 1.25, -3.14, 0, 0], right_hand=np.full(16, 0.65), right_hc=cmd_closed,
                                feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 10, 'targets_reached': True}))
        s_settle = agent._compute_surprise(obs2, agent._arm_snapshot(obs2['arms']))
        self.assertEqual(s_settle['e_cnt'], 0.0)

        # 3. Mid-transport drop: object falls out, fingers snap closed to command (0.65 -> 0.89)!
        agent.prev_arms = agent._arm_snapshot(obs2['arms'])
        obs3 = make_dexjoco_obs([-0.3, 0.2, 1.35, -3.14, 0, 0], right_hand=np.full(16, 0.89), right_hc=cmd_closed,
                                feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 10, 'targets_reached': True}))
        s_drop = agent._compute_surprise(obs3, agent._arm_snapshot(obs3['arms']))
        self.assertGreater(s_drop['e_cnt'], 0.95)
        agent.close()

    def test_dexjoco_cap_hold_not_flagged_as_noop(self):
        agent = self._make_cap()
        obs0 = make_dexjoco_obs([-0.3, 0.2, 1.2, -3.14, 0, 0])
        agent.prev_arms = agent._arm_snapshot(obs0['arms'])
        agent.last_tool_name = 'run_code'
        agent.last_code = 'robot.hold(steps=10)'
        obs1 = make_dexjoco_obs([-0.3, 0.2, 1.2, -3.14, 0, 0],
                                feedback=json.dumps({'tool': 'run_code', 'ok': True, 'steps': 10, 'output': ''}))
        s_hold = agent._compute_surprise(obs1, agent._arm_snapshot(obs1['arms']))
        self.assertEqual(s_hold['e_kin'], 0.0)

        # Pure print with 0 steps IS flagged as negligible motion
        agent.last_code = 'print(robot.state())'
        obs2 = make_dexjoco_obs([-0.3, 0.2, 1.2, -3.14, 0, 0],
                                feedback=json.dumps({'tool': 'run_code', 'ok': True, 'steps': 0, 'output': 'ok'}))
        s_noop = agent._compute_surprise(obs2, agent._arm_snapshot(obs2['arms']))
        self.assertAlmostEqual(s_noop['e_kin'], 0.85, places=2)
        agent.close()


class RoboClockAdaptiveSignalsTest(unittest.TestCase):
    def _make_direct(self, **kwargs):
        args = direct_adaptive_roboclock.Args(**kwargs)
        tools = [
            {'type': 'function', 'function': {'name': 'move', 'description': 'm', 'parameters': {'type': 'object', 'properties': {'targets': {'type': 'array'}}}}},
            {'type': 'function', 'function': {'name': 'hold', 'description': 'h', 'parameters': {'type': 'object', 'properties': {'seconds': {'type': 'number'}}}}},
            {'type': 'function', 'function': {'name': 'give_up', 'description': 'g', 'parameters': {'type': 'object', 'properties': {'reason': {'type': 'string'}}}}},
        ]
        agent = direct_adaptive_roboclock.RUAgent(args, tools)
        agent.reset('Wait for red display then lift beaker.')
        return agent

    def _make_cap(self, **kwargs):
        args = cap_adaptive_roboclock.Args(**kwargs)
        tools = [
            {'type': 'function', 'function': {'name': 'run_code', 'description': 'r', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}}}},
            {'type': 'function', 'function': {'name': 'give_up', 'description': 'g', 'parameters': {'type': 'object', 'properties': {'reason': {'type': 'string'}}}}},
        ]
        agent = cap_adaptive_roboclock.RUAgent(args, tools)
        agent.reset('Wait for red display then lift beaker.')
        return agent

    def test_roboclock_nested_motion_ik_and_give_up_verification(self):
        agent = self._make_direct(init_belief=0.05)
        calls = []

        def fake_post(url, json=None):
            calls.append(json)
            if len(calls) == 1:
                return mock_completion('give_up', {'reason': 'beaker looks stuck'}, reasoning_tokens=15)
            return mock_completion('hold', {'seconds': 0.4, 'plan': 'Wait for red flash', 'horizon': 4}, reasoning_tokens=300)

        with patch.object(agent.client, 'post', side_effect=fake_post):
            act = agent.get_action(make_roboclock_obs([0.2, -0.2, 0.9, 0, 1.57, 0]))
            self.assertEqual(calls[0]['reasoning_effort'], 'low')
            self.assertEqual(calls[1]['reasoning_effort'], 'high')
            self.assertEqual(act['name'], 'hold')
            self.assertNotIn('plan', json.loads(act['arguments']))
            self.assertEqual(agent.usage['terminal_checks'], 1)
            self.assertGreater(agent.last_decision_s, 0.0)

        # Nested motion targets_reached=False + IK failure handling
        obs_ik = make_roboclock_obs([0.2, -0.2, 0.9, 0, 1.57, 0],
                                    feedback=json.dumps({'tool': 'move', 'ok': False, 'steps': 0,
                                                         'error': 'right IK failed: position error=0.04 m'}))
        s_ik = agent._compute_surprise(obs_ik, agent._arm_snapshot(obs_ik['arms']))
        self.assertEqual(s_ik['e_kin'], 1.0)
        agent.close()

    def test_roboclock_cap_wait_hold_and_codex_schema(self):
        agent = self._make_cap()
        obs0 = make_roboclock_obs([0.2, -0.2, 0.9, 0, 1.57, 0])
        agent.prev_arms = agent._arm_snapshot(obs0['arms'])
        agent.last_tool_name = 'run_code'
        agent.last_code = 'robot.hold(seconds=0.5)'

        # Waiting for alarm via robot.hold has steps > 0 and no `motion` dict -> e_kin == 0.0!
        obs_wait = make_roboclock_obs([0.2, -0.2, 0.9, 0, 1.57, 0],
                                      feedback=json.dumps({'tool': 'run_code', 'ok': True, 'steps': 25,
                                                           'latency_sim_s': 0.0, 'output': ''}))
        s_wait = agent._compute_surprise(obs_wait, agent._arm_snapshot(obs_wait['arms']))
        self.assertEqual(s_wait['e_kin'], 0.0)

        # Failed move reported in nested `motion` dict -> e_kin == 0.55
        agent.last_code = 'robot.move([{"arm": "right", "pose": [0.2, -0.2, 0.85, 0, 1.57, 0]}])'
        obs_part = make_roboclock_obs([0.2, -0.2, 0.87, 0, 1.57, 0],
                                      feedback=json.dumps({'tool': 'run_code', 'ok': True, 'steps': 20, 'output': '',
                                                           'motion': {'targets_reached': False, 'stop_reason': 'max_seconds'}}))
        s_part = agent._compute_surprise(obs_part, agent._arm_snapshot(obs_part['arms']))
        self.assertAlmostEqual(s_part['e_kin'], 0.55, places=2)

        # Codex bridge CaP schema supports RoboClock (`run_code`, `give_up`, `deliberate`, `plan`, `horizon`)
        sc_fast = codex_api_server.make_cap_schema(['run_code', 'give_up', 'deliberate'])
        self.assertEqual(set(sc_fast['properties']['name']['enum']), {'run_code', 'give_up', 'deliberate'})
        self.assertIn('reason', sc_fast['properties'])
        sc_slow = codex_api_server.make_cap_schema(['run_code', 'give_up'], has_plan=True, has_horizon=True)
        self.assertIn('plan', sc_slow['properties'])
        self.assertIn('horizon', sc_slow['properties'])
        agent.close()


if __name__ == '__main__':
    unittest.main()
