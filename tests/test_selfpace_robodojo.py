"""CPU tests for direct_selfpace and cap_selfpace: each tool call sets the reasoning effort of the next decision."""
import json
import os
import unittest
from unittest import mock

import httpx

from cleanrua.experimental import cap_selfpace_robodojo as cap
from cleanrua.experimental import direct_selfpace_robodojo as direct
from test_direct_robodojo import FakeRoboDojo


class SelfpaceTest(unittest.TestCase):
    def agent(self, module, calls):
        """An agent whose model replies with the tool calls `calls`, (name, next_effort or None)."""
        self.requests = []

        def handler(request):
            self.requests.append(json.loads(request.content))
            name, effort = calls[len(self.requests) - 1]
            arguments = {'steps': 2, **({'next_effort': effort} if effort else {})}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'call-{len(self.requests)}',
                       'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
            return httpx.Response(200, json={'usage': {'total_tokens': 10}, 'choices': [{'message': message}]})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        with mock.patch.dict(os.environ, variables):
            agent = module.RUAgent(module.Args(), tools=[{'type': 'function', 'function': {
                'name': 'hold', 'parameters': {'type': 'object', 'properties': {'steps': {'type': 'integer'}}}}}])
        agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(handler))
        agent.reset('Task: stack the bowls.', step_limit=800)
        self.obs, _ = module.RoboDojoWrapper(FakeRoboDojo()).reset()
        return agent

    def decide(self, agent):
        return agent.get_action({**self.obs, 'feedback': json.dumps({'ok': True})})

    def test_the_model_sets_the_next_effort_and_the_choice_is_not_passed_to_the_tool(self):
        agent = self.agent(direct, [('hold', 'fast'), ('hold', 'slow'), ('hold', None), ('hold', 'fast')])
        self.assertEqual(json.loads(agent.get_action(self.obs)['arguments']), {'steps': 2})  # first: slow
        self.decide(agent)                                # fast, as asked
        self.decide(agent)                                # slow, as asked
        self.decide(agent)                                # slow: no choice was made
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['xhigh', 'low', 'xhigh', 'xhigh'])
        self.assertIn('next_effort', agent.tools[0]['function']['parameters']['required'])
        self.assertEqual((agent.usage['chose_fast'], agent.usage['chose_None'], agent.usage['slow_decisions']), (2, 1, 3))

    def test_a_fast_finish_is_confirmed_slowly(self):
        agent = self.agent(cap, [('hold', 'fast'), ('finish', 'fast'), ('finish', 'fast')])
        agent.get_action(self.obs)
        self.assertEqual(self.decide(agent)['name'], 'finish')
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['xhigh', 'low', 'xhigh'])
        self.assertEqual(agent.last_usage['effort'], 'slow')


if __name__ == '__main__':
    unittest.main()
