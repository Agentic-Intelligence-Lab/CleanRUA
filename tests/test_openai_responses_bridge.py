import unittest

import httpx

from scripts.openai_responses_bridge import (
    OpenAIResponsesTransport,
    chat_to_responses_body,
    responses_to_chat_reply,
)


class DummyInnerTransport(httpx.BaseTransport):
    def __init__(self, reply_data: dict, status_code: int = 200):
        self.reply_data = reply_data
        self.status_code = status_code
        self.last_request: httpx.Request | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.last_request = request
        return httpx.Response(self.status_code, json=self.reply_data, request=request)


class OpenAIResponsesBridgeTest(unittest.TestCase):
    def test_translates_multiturn_chat_to_responses_and_back(self):
        chat_body = {
            'model': 'gpt-6-astra',
            'max_tokens': 4096,
            'parallel_tool_calls': False,
            'tool_choice': 'required',
            'messages': [
                {'role': 'system', 'content': 'System instructions'},
                {'role': 'user', 'content': 'Task: stack bowls'},
                {
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [{
                        'id': 'call_1',
                        'type': 'function',
                        'function': {'name': 'run_code', 'arguments': '{"code": "robot.hold(1)"}'},
                    }],
                },
                {'role': 'tool', 'tool_call_id': 'call_1', 'content': '{"ok": true}'},
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': 'Current observation'},
                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
                    ],
                },
            ],
            'tools': [{
                'type': 'function',
                'function': {
                    'name': 'run_code',
                    'description': 'Run python',
                    'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}},
                },
            }],
        }
        translated = chat_to_responses_body(chat_body)
        self.assertEqual(translated['instructions'], 'System instructions')
        self.assertEqual(translated['max_output_tokens'], 4096)
        self.assertEqual(translated['tools'][0]['name'], 'run_code')
        self.assertEqual(translated['input'][1]['type'], 'function_call')
        self.assertEqual(translated['input'][2]['type'], 'function_call_output')
        self.assertEqual(translated['input'][3]['content'][1],
                         {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'})

        inner = DummyInnerTransport({
            'id': 'resp_1',
            'model': 'gpt-6-astra',
            'status': 'completed',
            'output': [
                {'type': 'reasoning', 'summary': [{'text': '**Stage 1**'}, {'text': '**Stage 2**'}]},
                {'type': 'function_call', 'call_id': 'call_2', 'name': 'run_code', 'arguments': '{"code": "print(1)"}'},
            ],
            'usage': {
                'input_tokens': 1000,
                'output_tokens': 250,
                'total_tokens': 1250,
                'input_tokens_details': {'cached_tokens': 600},
                'output_tokens_details': {'reasoning_tokens': 180},
            },
        })
        client = httpx.Client(base_url='https://api.openai.com/v1/', transport=OpenAIResponsesTransport(inner))
        resp = client.post('chat/completions', json=chat_body)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(inner.last_request.url.path, '/v1/responses')
        out = resp.json()
        msg = out['choices'][0]['message']
        self.assertEqual(msg['reasoning_content'], '**Stage 1**\n\n**Stage 2**')
        self.assertEqual(msg['tool_calls'][0]['function']['name'], 'run_code')
        self.assertEqual(out['usage']['prompt_tokens_details']['cached_tokens'], 600)
        self.assertEqual(out['usage']['completion_tokens_details']['reasoning_tokens'], 180)

    def test_incomplete_max_output_tokens_maps_to_length(self):
        out = responses_to_chat_reply({
            'status': 'incomplete',
            'incomplete_details': {'reason': 'max_output_tokens'},
            'output': [{'type': 'reasoning', 'summary': [{'text': '**Thinking**'}]}],
            'usage': {'input_tokens': 10, 'output_tokens': 100, 'total_tokens': 110},
        })
        self.assertEqual(out['choices'][0]['finish_reason'], 'length')


if __name__ == '__main__':
    unittest.main()
