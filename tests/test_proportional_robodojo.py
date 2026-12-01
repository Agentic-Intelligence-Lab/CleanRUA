"""CPU tests for direct_proportional and cap_proportional: reasoning effort in proportion to the rated difficulty."""
import json
import os
import unittest
from unittest import mock

import httpx

from cleanrua.experimental import cap_proportional_robodojo as cap
from cleanrua.experimental import direct_proportional_robodojo as direct
from test_direct_robodojo import FakeRoboDojo


class ProportionalTest(unittest.TestCase):
    def agent(self, module, calls, **args):
        """An agent whose model replies with the tool calls `calls`, (name, next_difficulty), using 100 reasoning tokens."""
        self.requests = []

        def handler(request):
            self.requests.append(json.loads(request.content))
            name, difficulty = calls[len(self.requests) - 1]
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'call-{len(self.requests)}', 'type': 'function',
                       'function': {'name': name, 'arguments': json.dumps({'steps': 2, 'next_difficulty': difficulty})}}]}
            return httpx.Response(200, json={'usage': {'total_tokens': 1000, 'prompt_tokens': 800, 'completion_tokens': 200,
                                                       'completion_tokens_details': {'reasoning_tokens': 100}},
                                             'choices': [{'message': message}]})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        with mock.patch.dict(os.environ, variables):
            agent = module.RUAgent(module.Args(**args), tools=[{'type': 'function', 'function': {
                'name': 'hold', 'parameters': {'type': 'object', 'properties': {'steps': {'type': 'integer'}}}}}])
        agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(handler))
        agent.reset('Task: stack the bowls.', step_limit=800)
        self.obs, _ = module.RoboDojoWrapper(FakeRoboDojo()).reset()
        return agent

    def decide(self, agent, **feedback):
        return agent.get_action({**self.obs, 'feedback': json.dumps({'ok': True, **feedback})})

    def test_effort_follows_the_rated_difficulty_against_the_episode_mean(self):
        agent = self.agent(direct, [('hold', 0.1), ('hold', 0.9), ('hold', 0.2), ('hold', 0.)],
                           effort_tokens=(100., 300., 1000.), efforts=('low', 'high', 'xhigh'), budget=300.)
        self.assertNotIn('next_difficulty', json.loads(agent.get_action(self.obs)['arguments']))  # u 1, target 300
        self.decide(agent)                                # u 0.1 against a mean of 0.55: target 55
        self.decide(agent)                                # u 0.9 against a mean of 0.67: target 405
        self.decide(agent, stop_reason='stalled')         # a stall: u 1 against 0.75, target 400
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['high', 'low', 'high', 'high'])
        self.assertIn('next_difficulty', agent.tools[0]['function']['parameters']['required'])
        self.assertEqual((agent.last_usage['difficulty'], agent.usage['effort_high']), (1., 3))
        self.assertEqual(agent.spent['high'], [4, 600.])  # The prior counts as one decision.

    def test_a_cheap_finish_is_confirmed_and_a_fixed_effort_only_records(self):
        agent = self.agent(cap, [('finish', 0.), ('finish', 0.)], efforts=('low', 'xhigh'), effort_tokens=(80., 500.))
        self.assertEqual(agent.get_action(self.obs)['name'], 'finish')
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['low', 'xhigh'])
        agent = self.agent(cap, [('hold', 0.3), ('hold', 0.)], fixed_effort='medium')
        agent.get_action(self.obs)
        self.decide(agent, ok=False)
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['medium', 'medium'])
        self.assertEqual(agent.last_usage['difficulty'], 1.)


if __name__ == '__main__':
    unittest.main()
