"""CPU tests for direct_aimd and cap_aimd: a failure raises the effort to the top, each run of steps that work lowers it."""
import json
import os
import unittest
from unittest import mock

import httpx

from cleanrua.experimental import cap_aimd_robodojo as cap
from cleanrua.experimental import direct_aimd_robodojo as direct
from test_direct_robodojo import FakeRoboDojo


class AimdTest(unittest.TestCase):
    def agent(self, module, names, **args):
        """An agent whose model replies with the tool calls `names`."""
        self.requests = []

        def handler(request):
            self.requests.append(json.loads(request.content))
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'call-{len(self.requests)}',
                       'type': 'function', 'function': {'name': names[len(self.requests) - 1], 'arguments': '{}'}}]}
            return httpx.Response(200, json={'usage': {'total_tokens': 10}, 'choices': [{'message': message}]})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        with mock.patch.dict(os.environ, variables):
            agent = module.RUAgent(module.Args(**args), tools=[])
        agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(handler))
        agent.reset('Task: stack the bowls.', step_limit=800)
        self.obs, _ = module.RoboDojoWrapper(FakeRoboDojo()).reset()
        return agent

    def decide(self, agent, **feedback):
        return agent.get_action({**self.obs, 'feedback': json.dumps({'ok': True, **feedback})})['name']

    def test_failures_raise_the_effort_and_runs_of_working_steps_lower_it(self):
        agent = self.agent(direct, ['move'] * 9, efforts=('low', 'high', 'xhigh'), patience=2)
        agent.get_action(self.obs)                        # first: xhigh
        for _ in range(5):                                # xhigh, high, high, low, low
            self.decide(agent)
        self.decide(agent, stop_reason='stalled')         # xhigh
        self.decide(agent)                                # xhigh
        self.decide(agent)                                # high
        self.assertEqual([r['reasoning_effort'] for r in self.requests],
                         ['xhigh', 'xhigh', 'high', 'high', 'low', 'low', 'xhigh', 'xhigh', 'high'])
        self.assertEqual((agent.usage['effort_low'], agent.last_usage['effort']), (2, 'high'))

    def test_a_cap_traceback_counts_as_a_failure_and_a_cheap_finish_is_confirmed(self):
        agent = self.agent(cap, ['run_code', 'run_code', 'finish', 'finish'], efforts=('low', 'xhigh'), patience=1)
        agent.get_action(self.obs)                        # first: xhigh
        self.decide(agent, output='Traceback (most recent call last): ...')  # xhigh again
        self.assertEqual(self.decide(agent), 'finish')    # low, then confirmed at xhigh
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['xhigh', 'xhigh', 'low', 'xhigh'])


if __name__ == '__main__':
    unittest.main()
