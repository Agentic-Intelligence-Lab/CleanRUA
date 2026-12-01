"""CPU tests for direct_jevgate and cap_jevgate: Jev's multiple-choice answer sets the next decision's effort."""
import json
import os
import unittest
from unittest import mock

import httpx

from cleanrua.experimental import cap_jevgate_robodojo as cap
from cleanrua.experimental import direct_jevgate_robodojo as direct
from test_direct_robodojo import FakeRoboDojo


class JevGateTest(unittest.TestCase):
    def agent(self, module, names, careful):
        """An agent whose model replies with the tool calls `names` and whose Jev answers `careful` in turn (None fails)."""
        self.requests, self.jev_requests = [], []

        def model(request):
            self.requests.append(json.loads(request.content))
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'call-{len(self.requests)}',
                       'type': 'function', 'function': {'name': names[len(self.requests) - 1], 'arguments': '{}'}}]}
            return httpx.Response(200, json={'usage': {'total_tokens': 10}, 'choices': [{'message': message}]})

        def jev(request):
            self.jev_requests.append((json.loads(request.content), request.headers))
            p = careful[len(self.jev_requests) - 1]
            if p is None:
                return httpx.Response(503)
            return httpx.Response(200, json={'answers': {'effort': {
                'choice': 'careful' if p >= .5 else 'routine', 'probabilities': {'careful': p, 'routine': 1 - p}}}})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model', 'TYPESAFE_API_KEY': 'jev-key'}
        with mock.patch.dict(os.environ, variables):
            agent = module.RUAgent(module.Args(), tools=[])
        agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(model))
        agent.jev = httpx.Client(headers=agent.jev.headers, transport=httpx.MockTransport(jev))
        agent.reset('Task: stack the bowls.', step_limit=800)
        self.obs, _ = module.RoboDojoWrapper(FakeRoboDojo()).reset()
        return agent

    def decide(self, agent):
        return agent.get_action({**self.obs, 'feedback': json.dumps({'ok': True})})['name']

    def test_jev_sets_the_effort_and_sees_the_cameras(self):
        agent = self.agent(direct, ['move'] * 4, [0.3, 0.9, None])
        agent.get_action(self.obs)                        # first: slow, Jev not asked
        self.decide(agent)                                # 0.3 < tau: fast
        self.decide(agent)                                # 0.9: slow
        self.decide(agent)                                # Jev failed: slow
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['xhigh', 'low', 'xhigh', 'xhigh'])
        body, headers = self.jev_requests[0]
        self.assertEqual(headers['TypeSafe-Danger-Zone-Images'], 'true')
        self.assertEqual({body['state'][f'camera_{name}'] for name in self.obs['cameras']}, set(body['assets']))
        self.assertEqual(body['questions']['effort']['type'], 'choice')
        self.assertEqual((agent.usage['jev_errors'], agent.usage['fast_decisions'], agent.last_usage['careful']), (1, 1, 1.))

    def test_a_fast_finish_is_confirmed_slowly(self):
        agent = self.agent(cap, ['run_code', 'finish', 'finish'], [0.1])
        agent.get_action(self.obs)
        self.assertEqual(self.decide(agent), 'finish')
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['xhigh', 'low', 'xhigh'])


if __name__ == '__main__':
    unittest.main()
