"""Unit tests for B-DPC adaptive thinking on RoboDojo (Direct & CaP) and adaptive API bridge helpers."""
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

from cleanrua import cap_adaptive_robodojo, cap_robodojo, direct_adaptive_robodojo, direct_robodojo
from scripts import agy_api_server, codex_api_server


def make_obs(left_pose, right_pose=None, left_g=1.0, left_gc=1.0, right_g=1.0, right_gc=1.0, feedback='', native_steps=0):
    right_pose = right_pose if right_pose is not None else [0.3, -0.2, 0.9, 0.0, 0.0, 1.57]
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    return {
        'arms': {
            'left': {'pose': np.array(left_pose, dtype=float), 'joints': np.zeros(6), 'gripper': np.array(left_g), 'gripper_command': np.array(left_gc)},
            'right': {'pose': np.array(right_pose, dtype=float), 'joints': np.zeros(6), 'gripper': np.array(right_g), 'gripper_command': np.array(right_gc)},
        },
        'cameras': {'head': {'rgb': rgb, 'intrinsic_K': np.eye(3), 'T_world_from_optical': np.eye(4)}},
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


class AdaptiveLayoutInvariantTest(unittest.TestCase):
    def test_wrappers_identical_to_base_paradigms(self):
        self.assertEqual(
            inspect.getsource(direct_robodojo.RoboDojoWrapper),
            inspect.getsource(direct_adaptive_robodojo.RoboDojoWrapper),
        )
        self.assertEqual(
            inspect.getsource(cap_robodojo.RoboDojoWrapper),
            inspect.getsource(cap_adaptive_robodojo.RoboDojoWrapper),
        )

    def test_base_prompt_preserved_as_prefix(self):
        self.assertTrue(direct_adaptive_robodojo.RUAgent.system_prompt.startswith(direct_robodojo.RUAgent.system_prompt))
        self.assertTrue(cap_adaptive_robodojo.RUAgent.system_prompt.startswith(cap_robodojo.RUAgent.system_prompt))


class BDPCMechanismTest(unittest.TestCase):
    def _make_direct_agent(self, **kwargs):
        args = direct_adaptive_robodojo.Args(**kwargs)
        tools = [
            {'type': 'function', 'function': {'name': 'move', 'description': 'm', 'parameters': {'type': 'object', 'properties': {'targets': {'type': 'array'}}}}},
            {'type': 'function', 'function': {'name': 'hold', 'description': 'h', 'parameters': {'type': 'object', 'properties': {'steps': {'type': 'integer'}}}}},
            {'type': 'function', 'function': {'name': 'finish', 'description': 'f', 'parameters': {'type': 'object', 'properties': {'status': {'type': 'string'}, 'summary': {'type': 'string'}}}}},
        ]
        agent = direct_adaptive_robodojo.RUAgent(args, tools)
        agent.reset('Stack the bowls.', step_limit=400)
        return agent

    def _make_cap_agent(self, **kwargs):
        args = cap_adaptive_robodojo.Args(**kwargs)
        tools = [
            {'type': 'function', 'function': {'name': 'run_code', 'description': 'r', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}}}},
            {'type': 'function', 'function': {'name': 'finish', 'description': 'f', 'parameters': {'type': 'object', 'properties': {'status': {'type': 'string'}, 'summary': {'type': 'string'}}}}},
        ]
        agent = cap_adaptive_robodojo.RUAgent(args, tools)
        agent.reset('Stack the bowls.', step_limit=400)
        return agent

    def test_direct_plan_handoff_belief_drop_and_fault_recovery(self):
        agent = self._make_direct_agent()
        calls = []

        def fake_post(url, json=None):
            calls.append(json)
            if len(calls) == 1:
                return mock_completion(
                    'move',
                    {
                        'targets': [{'arm': 'left', 'pose': [-0.2, 0.0, 0.85, 0.0, 1.57, 1.57]}],
                        'plan': '1. Move above left bowl; 2. Descend to z=0.80; 3. Close gripper.',
                        'horizon': 3,
                    },
                    reasoning_tokens=400,
                )
            if len(calls) == 2:
                return mock_completion(
                    'move',
                    {'targets': [{'arm': 'left', 'pose': [-0.2, 0.0, 0.80, 0.0, 1.57, 1.57]}]},
                    reasoning_tokens=40,
                )
            return mock_completion(
                'move',
                {
                    'targets': [{'arm': 'left', 'pose': [-0.22, 0.0, 0.82, 0.0, 1.57, 1.57]}],
                    'plan': 'Adjusted pose after IK error.',
                    'horizon': 2,
                },
                reasoning_tokens=380,
            )

        with patch.object(agent.client, 'post', side_effect=fake_post):
            # Step 1: high initial belief (0.90) -> starts cleanly at high, extracts & strips plan/horizon
            act1 = agent.get_action(make_obs([-0.3, -0.2, 0.9, 0.0, 0.0, 1.57]))
            self.assertEqual(calls[0]['reasoning_effort'], 'high')
            self.assertNotIn('plan', json.loads(act1['arguments']))
            self.assertNotIn('horizon', json.loads(act1['arguments']))
            self.assertEqual(agent.horizon, 3)
            self.assertIn('left bowl', agent.plan)

            # Step 2: clean execution (reached target) -> belief collapses -> fast (low), pinned plan in prompt
            fb1 = json.dumps({'tool': 'move', 'ok': True, 'steps': 10, 'targets_reached': True, 'stop_reason': 'targets_reached'})
            act2 = agent.get_action(make_obs([-0.2, 0.0, 0.85, 0.0, 1.57, 1.57], feedback=fb1, native_steps=10))
            self.assertEqual(calls[1]['reasoning_effort'], 'low')
            self.assertIn('Active working plan (step 1/3', calls[1]['messages'][1]['content'])
            self.assertEqual(act2['name'], 'move')

            # Step 3: IK error -> surprise = 1.0 -> belief snaps high -> escalates back to high/xhigh
            fb2 = json.dumps({'tool': 'move', 'ok': False, 'steps': 0, 'stop_reason': 'ik_failed', 'error': 'No IK'})
            agent.get_action(make_obs([-0.2, 0.0, 0.85, 0.0, 1.57, 1.57], feedback=fb2, native_steps=10))
            self.assertIn(calls[2]['reasoning_effort'], ('high', 'xhigh'))
            self.assertGreater(agent.last_usage['belief'], 0.9)
            self.assertEqual(agent.last_usage['e_kin'], 1.0)
        agent.close()

    def test_empirical_bayes_cost_shrinkage_and_asymmetric_adaptation(self):
        agent = self._make_direct_agent()
        # Before low is observed, costs stay at prior even if high ran once
        agent._update_cost_estimate('high', 70.0, 14000)
        self.assertEqual(agent._relative_costs(), agent._prior_costs)

        # Even if medium/high return 0 reasoning tokens and ~10.5s latency (gpt-6.3-astra), routine belief stays on `low`!
        agent.reset('t', 400)
        for _ in range(10):
            agent._update_cost_estimate('low', 10.0, 0)
            agent._update_cost_estimate('medium', 10.5, 0)
            agent._update_cost_estimate('high', 11.0, 0)
        eff_smooth, costs_smooth = agent._select_effort(0.10)
        self.assertEqual(eff_smooth, 'low')
        self.assertGreaterEqual(costs_smooth[1], 1.5)
        self.assertGreaterEqual(costs_smooth[2], 2.5)

        # Simulate Hydrogen-like steep high cost: 1 single high sample (70s, 14k rea) immediately adapts!
        # Medium handles nominal horizon replans (b=0.55), while high is reserved for genuine faults (b=0.96).
        agent.reset('t', 400)
        agent._update_cost_estimate('low', 18.0, 500)
        agent._update_cost_estimate('medium', 29.0, 3000)
        agent._update_cost_estimate('high', 68.0, 13500)
        eff_h_replan, costs_h = agent._select_effort(0.55)
        eff_h_fault, _ = agent._select_effort(0.96)
        self.assertGreater(costs_h[2], 4.5)
        self.assertEqual(eff_h_replan, 'medium')
        self.assertEqual(eff_h_fault, 'high')

        # 4-tier ladder with ratio propagation: when high spikes on Hydrogen, unmeasured xhigh scales up too!
        agent4 = self._make_direct_agent(efforts=('low', 'medium', 'high', 'xhigh'), cost_lambda=0.55)
        agent4._update_cost_estimate('low', 18.0, 500)
        agent4._update_cost_estimate('high', 70.0, 13700)
        eff4, costs4 = agent4._select_effort(0.96)
        self.assertGreater(costs4[3], 12.0)  # Unmeasured xhigh scaled via prior ratio, not frozen at 9.0!
        self.assertEqual(eff4, 'high')
        agent4.close()
        agent.close()

    def test_running_median_outlier_immunity_and_non_starvation_theorem(self):
        agent = self._make_cap_agent()
        # 1. Running Median 50% breakdown point: 2 extreme 350s API latency stalls cannot poison cost calibration!
        for _ in range(5):
            agent._update_cost_estimate('low', 12.0, 0)
            agent._update_cost_estimate('medium', 20.0, 120)
            agent._update_cost_estimate('high', 38.0, 300)
        costs_before = agent._relative_costs()
        agent._update_cost_estimate('high', 350.3, 790)
        agent._update_cost_estimate('medium', 338.0, 373)
        costs_after = agent._relative_costs()
        self.assertAlmostEqual(costs_after[1], costs_before[1], delta=0.2)
        self.assertAlmostEqual(costs_after[2], costs_before[2], delta=0.2)
        self.assertLess(costs_after[2], 4.0)

        # 2. Global Non-Starvation Theorem: even on steep Hydrogen cost ratio (c_high = 9.6x!),
        # nominal horizon replan (b=0.55) stays on medium while real faults/deliberate (b>=0.90) STILL reach high!
        agent.reset('t', 400)
        for _ in range(3):
            agent._update_cost_estimate('low', 23.0, 580)
            agent._update_cost_estimate('medium', 36.0, 4000)
            agent._update_cost_estimate('high', 110.0, 22000)
        eff_replan, costs_steep = agent._select_effort(0.55)
        eff_delib, _ = agent._select_effort(0.90)
        eff_fault, _ = agent._select_effort(0.96)
        self.assertGreater(costs_steep[2], 7.0)
        self.assertEqual(eff_replan, 'medium')
        self.assertEqual(eff_delib, 'high')
        self.assertEqual(eff_fault, 'high')
        agent.close()

    def test_syntax_validation_error_vs_physical_ik_fault(self):
        agent = self._make_cap_agent()
        obs0 = make_obs([-0.2, 0.0, 0.80, 0, 1.57, 1.57])
        agent.prev_arms = agent._arm_snapshot(obs0['arms'])
        agent.last_tool_name = 'run_code'
        # Pure ValidationError (0 steps, not IK) -> moderate surprise 0.65 (not 1.0)
        obs_val = make_obs([-0.2, 0.0, 0.80, 0, 1.57, 1.57],
                           feedback=json.dumps({'tool': 'run_code', 'ok': False, 'steps': 0,
                                                'error': 'ValidationError: max_steps <= 24'}))
        s_val = agent._compute_surprise(obs_val, agent._arm_snapshot(obs_val['arms']))
        self.assertAlmostEqual(s_val['e_kin'], 0.65, places=2)
        # IK error -> full surprise 1.0
        obs_ik = make_obs([-0.2, 0.0, 0.80, 0, 1.57, 1.57],
                          feedback=json.dumps({'tool': 'run_code', 'ok': False, 'steps': 0,
                                               'error': 'ValueError: No left inverse-kinematics solution'}))
        s_ik = agent._compute_surprise(obs_ik, agent._arm_snapshot(obs_ik['arms']))
        self.assertEqual(s_ik['e_kin'], 1.0)
        agent.close()

    def test_grasp_settling_not_mistaken_for_mid_transport_slip(self):
        agent = self._make_direct_agent()
        # Step A: open -> close onto bowl rim (stops at 0.35)
        obs_open = make_obs([-0.2, 0.0, 0.80, 0, 1.57, 1.57], left_g=1.0, left_gc=1.0)
        agent.prev_arms = agent._arm_snapshot(obs_open['arms'])
        agent.last_tool_name = 'move'
        obs_close = make_obs([-0.2, 0.0, 0.80, 0, 1.57, 1.57], left_g=0.35, left_gc=0.0,
                             feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 6, 'targets_reached': True}))
        s_close = agent._compute_surprise(obs_close, agent._arm_snapshot(obs_close['arms']))
        self.assertAlmostEqual(s_close['e_cnt'], 0.60, places=2)
        self.assertIn('left', agent.just_closed_arms)

        # Step B: immediately lifting settles rim tighter (0.35 -> 0.213): NOT a slip!
        agent.prev_arms = agent._arm_snapshot(obs_close['arms'])
        obs_settle = make_obs([-0.2, 0.0, 0.90, 0, 1.57, 1.57], left_g=0.213, left_gc=0.0,
                              feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 8, 'targets_reached': True}))
        s_settle = agent._compute_surprise(obs_settle, agent._arm_snapshot(obs_settle['arms']))
        self.assertEqual(s_settle['e_cnt'], 0.0)
        agent.close()

    def test_speculative_gates_deliberate_finish_and_repeat_fault(self):
        agent = self._make_direct_agent(init_belief=0.05)
        calls = []

        def fake_post(url, json=None):
            calls.append(json)
            if len(calls) == 1:
                return mock_completion('deliberate', {'reason': 'bowl shifted out of view'}, reasoning_tokens=20)
            if len(calls) == 2:
                return mock_completion('move', {'targets': [{'arm': 'left', 'pose': [-0.2, 0.0, 0.85, 0, 0, 1.57]}]}, reasoning_tokens=300)
            if len(calls) == 3:
                return mock_completion('finish', {'status': 'success', 'summary': 'looks done'}, reasoning_tokens=15)
            return mock_completion('move', {'targets': [{'arm': 'left', 'pose': [-0.3, -0.2, 0.92, 0, 0, 1.57]}]}, reasoning_tokens=320)

        with patch.object(agent.client, 'post', side_effect=fake_post):
            # Fast deliberate escalates to slow and passes reason
            act1 = agent.get_action(make_obs([-0.3, -0.2, 0.9, 0, 0, 1.57]))
            self.assertEqual(calls[0]['reasoning_effort'], 'low')
            self.assertIn(calls[1]['reasoning_effort'], ('high', 'xhigh'))
            self.assertIn('bowl shifted out of view', calls[1]['messages'][-1]['content'])
            self.assertEqual(act1['name'], 'move')
            self.assertEqual(agent.usage['deliberate_calls'], 1)

            # Fast finish escalates to slow verification
            fb1 = json.dumps({'tool': 'move', 'ok': True, 'steps': 8, 'targets_reached': True, 'stop_reason': 'targets_reached'})
            act2 = agent.get_action(make_obs([-0.2, 0.0, 0.85, 0, 0, 1.57], feedback=fb1))
            self.assertEqual(calls[2]['reasoning_effort'], 'low')
            self.assertIn(calls[3]['reasoning_effort'], ('high', 'xhigh'))
            self.assertEqual(act2['name'], 'move')  # Slow caught premature finish!
            self.assertEqual(agent.usage['terminal_checks'], 1)
        agent.close()

    def test_cap_contact_slip_oscillation_and_stdout_fault(self):
        agent = self._make_cap_agent()
        # Simulate prior step holding cube (g=0.50, gc=0.0)
        obs0 = make_obs([-0.2, 0.0, 0.80, 0, 1.57, 1.57], left_g=0.50, left_gc=0.0)
        agent.prev_arms = agent._arm_snapshot(obs0['arms'])
        agent.last_tool_name = 'run_code'

        # Cube slips out while lifting (g drops 0.50 -> 0.185 while gc stays 0.0)
        obs1 = make_obs([-0.2, 0.0, 0.90, 0, 1.57, 1.57], left_g=0.185, left_gc=0.0,
                        feedback=json.dumps({'tool': 'run_code', 'ok': True, 'steps': 10, 'output': 'lifted'}))
        s_slip = agent._compute_surprise(obs1, agent._arm_snapshot(obs1['arms']))
        self.assertEqual(s_slip['e_cnt'], 1.0)
        self.assertEqual(s_slip['surprise'], 1.0)

        # CaP stdout stall detection
        obs2 = make_obs([-0.1, 0.0, 0.90, 0, 1.57, 1.57], left_g=0.50, left_gc=0.0,
                        feedback=json.dumps({'tool': 'run_code', 'ok': True, 'steps': 6,
                                             'output': "{'targets_reached': False, 'stop_reason': 'stalled'}"}))
        s_stall = agent._compute_surprise(obs2, agent._arm_snapshot(obs2['arms']))
        self.assertEqual(s_stall['e_kin'], 1.0)
        agent.close()

    def test_path_tortuosity_ignores_90deg_turn_catches_180deg_oscillation(self):
        agent = self._make_direct_agent()
        agent.last_tool_name = 'move'
        # 90-degree L-turn: (0,0,0.8) -> (0,0,0.9) -> (0.1,0,0.9)
        agent.prev2_arms = agent._arm_snapshot(make_obs([0.0, 0.0, 0.8, 0, 0, 0])['arms'])
        agent.prev_arms = agent._arm_snapshot(make_obs([0.0, 0.0, 0.9, 0, 0, 0])['arms'])
        obs_l = make_obs([0.1, 0.0, 0.9, 0, 0, 0], feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 5, 'targets_reached': True}))
        s_l = agent._compute_surprise(obs_l, agent._arm_snapshot(obs_l['arms']))
        self.assertLess(s_l['e_path'], 0.12)  # 90 deg turn has low e_path (~0.086)

        # 180-degree reversal: (0,0,0.8) -> (0,0,0.9) -> (0,0,0.8)
        obs_rev = make_obs([0.0, 0.0, 0.8, 0, 0, 0], feedback=json.dumps({'tool': 'move', 'ok': True, 'steps': 5, 'targets_reached': True}))
        s_rev = agent._compute_surprise(obs_rev, agent._arm_snapshot(obs_rev['arms']))
        self.assertGreater(s_rev['e_path'], 0.95)
        agent.close()


class BridgeAdaptiveHelperTest(unittest.TestCase):
    def test_agy_resolve_model_effort(self):
        self.assertEqual(agy_api_server.resolve_agy_model('gemini-4-hydrogen-high', None), 'gemini-4-hydrogen-high')
        self.assertEqual(agy_api_server.resolve_agy_model('gemini-4-hydrogen-high', 'low'), 'gemini-4-hydrogen-low')
        self.assertEqual(agy_api_server.resolve_agy_model('gemini-4-hydrogen-high', 'medium'), 'gemini-4-hydrogen-medium')
        self.assertEqual(agy_api_server.resolve_agy_model('gemini-4-hydrogen-high', 'xhigh'), 'gemini-4-hydrogen-xhigh')
        self.assertEqual(agy_api_server.resolve_agy_model('claude-opus-5-5-high', 'xhigh'), 'claude-opus-5-5-high')

    def test_cap_schemas_support_deliberate_plan_and_horizon(self):
        for mod in (codex_api_server, agy_api_server):
            sc_fast = mod.make_cap_schema(['run_code', 'finish', 'deliberate'])
            self.assertEqual(set(sc_fast['properties']['name']['enum']), {'run_code', 'finish', 'deliberate'})
            self.assertIn('reason', sc_fast['properties'])
            sc_slow = mod.make_cap_schema(['run_code', 'finish'], has_plan=True, has_horizon=True)
            self.assertIn('plan', sc_slow['properties'])
            self.assertIn('horizon', sc_slow['properties'])
        # Ensure agy_api_server puts run_code first and unwraps fenced JSON/python from coerced finish
        sc_agy = agy_api_server.make_cap_schema(['run_code', 'finish', 'deliberate'])
        self.assertEqual(sc_agy['properties']['name']['enum'][0], 'run_code')
        name, args = agy_api_server._unwrap_embedded_tool_json(
            'finish', {'summary': '```python\nrobot.hold(steps=2)\n```'}, {'run_code', 'finish'}, is_cap_finish=True
        )
        self.assertEqual(name, 'run_code')
        self.assertIn('robot.hold', args['code'])


if __name__ == '__main__':
    unittest.main()
