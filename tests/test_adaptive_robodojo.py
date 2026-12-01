"""CPU tests for adaptive thinking in direct_adaptive and cap_adaptive: which decisions reason fast or slow."""
import json
import os
import unittest
from unittest import mock

import httpx

from cleanrua.experimental import cap_adaptive_robodojo as cap
from cleanrua.experimental import direct_adaptive_robodojo as direct
from test_direct_robodojo import FakeRoboDojo


class AdaptiveTest(unittest.TestCase):
    def agent(self, module, *names, **args):
        """An agent whose model replies with the tool calls `names`, in order, recording every request."""
        self.requests = []

        def handler(request):
            self.requests.append(json.loads(request.content))
            name = names[len(self.requests) - 1]
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': f'call-{len(self.requests)}', 'type': 'function', 'function': {'name': name, 'arguments': '{}'}}]}
            return httpx.Response(200, json={'usage': {'total_tokens': 10, 'prompt_tokens': 8, 'completion_tokens': 2},
                                             'choices': [{'message': message}]})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        with mock.patch.dict(os.environ, variables):
            agent = module.RUAgent(module.Args(**args), tools=[])
        agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(handler))
        agent.reset('Task: stack the bowls.', step_limit=800)
        self.obs, _ = module.RoboDojoWrapper(FakeRoboDojo()).reset()
        return agent

    def decide(self, agent, feedback):
        return agent.get_action({**self.obs, 'feedback': json.dumps(feedback)})['name']

    def efforts(self):
        return [(r['reasoning_effort'], [t['function']['name'] for t in r['tools']]) for r in self.requests]

    def test_direct_thinks_slowly_first_after_a_stall_and_when_asked(self):
        agent = self.agent(direct, 'move', 'move', 'deliberate', 'move', 'move')
        self.assertEqual(agent.get_action(self.obs)['name'], 'move')  # The first decision.
        self.assertEqual(self.decide(agent, {'ok': True, 'stop_reason': 'targets_reached'}), 'move')
        self.assertEqual(self.decide(agent, {'ok': True, 'stop_reason': 'targets_reached'}), 'move')  # Asked.
        self.assertEqual(self.decide(agent, {'ok': True, 'stop_reason': 'stalled'}), 'move')
        self.assertEqual(self.efforts(), [('xhigh', []), ('low', ['deliberate']), ('low', ['deliberate']),
                                          ('xhigh', []), ('xhigh', [])])
        self.assertEqual({k: agent.usage[k] for k in ('fast_decisions', 'slow_decisions', 'escalations', 'requests')},
                         {'fast_decisions': 1, 'slow_decisions': 3, 'escalations': 1, 'requests': 5})
        self.assertEqual((agent.last_usage['effort'], agent.last_usage['total_tokens']), ('slow', 10))
        self.assertEqual(len(agent.history), 3)  # The discarded deliberate call is not kept.

    def test_cap_checks_a_fast_finish_slowly_and_thinks_slowly_after_an_error(self):
        agent = self.agent(cap, 'run_code', 'finish', 'run_code', 'run_code')
        agent.get_action(self.obs)
        self.assertEqual(self.decide(agent, {'ok': True}), 'run_code')  # The fast finish was made again.
        self.assertEqual(self.decide(agent, {'ok': False, 'error': 'ValueError at line 1'}), 'run_code')
        self.assertEqual([effort for effort, _ in self.efforts()], ['xhigh', 'low', 'xhigh', 'xhigh'])

    def test_without_a_slow_start_the_first_decision_is_fast(self):
        agent = self.agent(direct, 'move', slow_start=False)
        agent.get_action(self.obs)
        self.assertEqual(self.efforts(), [('low', ['deliberate'])])


if __name__ == '__main__':
    unittest.main()
