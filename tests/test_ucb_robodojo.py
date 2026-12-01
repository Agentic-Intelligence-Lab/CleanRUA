"""CPU tests for direct_ucb and cap_ucb: the UCB1 bandit that picks a reasoning effort for each decision."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from cleanrua.experimental import cap_ucb_robodojo as cap
from cleanrua.experimental import direct_ucb_robodojo as direct
from test_direct_robodojo import FakeRoboDojo


class UcbTest(unittest.TestCase):
    def agent(self, module, names, **args):
        """An agent whose model replies with the tool calls `names`, using 1,000 completion tokens each."""
        self.requests = []

        def handler(request):
            self.requests.append(json.loads(request.content))
            name = names[len(self.requests) - 1]
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': f'call-{len(self.requests)}', 'type': 'function', 'function': {'name': name, 'arguments': '{}'}}]}
            return httpx.Response(200, json={'usage': {'total_tokens': 1010, 'prompt_tokens': 10,
                                                       'completion_tokens': 1000}, 'choices': [{'message': message}]})

        variables = {'CLEANRUA_API_KEY': 'test-key', 'CLEANRUA_BASE_URL': 'https://model.invalid/v1',
                     'CLEANRUA_MODEL_NAME': 'test-model'}
        with mock.patch.dict(os.environ, variables):
            agent = module.RUAgent(module.Args(memory_dir=self.memory, **args), tools=[])
        agent.client = httpx.Client(base_url=agent.client.base_url, transport=httpx.MockTransport(handler))
        agent.reset('Task: stack the bowls.', step_limit=800)
        self.obs, _ = module.RoboDojoWrapper(FakeRoboDojo()).reset()
        return agent

    def setUp(self):
        self.memory = Path(tempfile.mkdtemp())

    def decide(self, agent, **feedback):
        return agent.get_action({**self.obs, 'feedback': json.dumps({'ok': True, **feedback})})['name']

    def test_untried_efforts_come_first_and_the_episode_score_rewards_every_choice(self):
        (self.memory / 'ucb.json').write_text(json.dumps({'worked': {'xhigh': [1, 0.8]}, 'failed': {'xhigh': [1, 0.8]}}))
        agent = self.agent(direct, ['move'] * 4, efforts=('low', 'xhigh'), token_cost=0.25)
        agent.get_action(self.obs)                       # first: xhigh, untried
        self.decide(agent)                               # worked: low, untried
        self.decide(agent, stop_reason='stalled')        # failed: low, untried
        self.decide(agent)                               # worked: still low, since nothing is learned mid-episode
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['xhigh', 'low', 'low', 'low'])
        agent.learn(0.75)
        stats = json.loads((self.memory / 'ucb.json').read_text())
        self.assertEqual(stats['first'], {'xhigh': [1, 0.5]})  # Score 0.75, minus 0.25 for 1,000 tokens.
        self.assertEqual(stats['worked'], {'xhigh': [1, 0.8], 'low': [2, 1.]})
        self.assertEqual(stats['failed'], {'xhigh': [1, 0.8], 'low': [1, 0.5]})
        self.assertEqual((agent.last_usage['context'], agent.usage['effort_low']), ('worked', 3))

    def test_a_cheap_finish_is_confirmed_and_frozen_statistics_are_used_greedily(self):
        (self.memory / 'ucb.json').write_text(json.dumps({'first': {'low': [4, 3.], 'xhigh': [4, 2.]}}))
        agent = self.agent(cap, ['finish', 'finish'], learn=False)
        self.assertEqual(agent.get_action(self.obs)['name'], 'finish')
        self.assertEqual([r['reasoning_effort'] for r in self.requests], ['low', 'xhigh'])
        self.assertEqual(agent.last_usage['effort'], 'xhigh')


if __name__ == '__main__':
    unittest.main()
