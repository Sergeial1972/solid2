import asyncio
import sys
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

from agent_loop import agent_loop


@asynccontextmanager
async def connection():
    yield


class FakeLLM:
    def __init__(self, replies, captured):
        self.openai_client = connection()
        self.replies = iter(replies)
        self.captured = captured

    async def response(self, messages):
        self.captured.append([m.copy() for m in messages])
        await asyncio.sleep(0)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=next(self.replies)),
        )])


class FakeMCP:
    def __init__(self):
        self.client = connection()

    async def create_tools_prompt(self):
        return 'Available tools'

    async def handle_calls(self, text):
        return '12:00'


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_context_isolated_and_clients_per_run(self):
        captured = []
        with patch.dict(sys.modules, {
            'llm_handler': SimpleNamespace(LlmHandler=lambda: FakeLLM(['done [END]'], captured)),
            'mcp_handler': SimpleNamespace(McpHandler=FakeMCP),
        }):
            await asyncio.gather(agent_loop('first'), agent_loop('second'))
        self.assertCountEqual([c[-1]['content'] for c in captured], ['first', 'second'])
        self.assertTrue(all(len(c) == 3 for c in captured))

    async def test_three_steps_and_text_tool_protocol(self):
        captured = []
        with patch.dict(sys.modules, {
            'llm_handler': SimpleNamespace(LlmHandler=lambda: FakeLLM([
                '[TOOL]{}[/TOOL]', '[TOOL]{}[/TOOL]', 'done [END]',
            ], captured)),
            'mcp_handler': SimpleNamespace(McpHandler=FakeMCP),
        }):
            result = await agent_loop('time')
        self.assertEqual(len(captured), 3)
        self.assertEqual(result.choices[0].message.content, 'done [END]')
        self.assertEqual(captured[1][-1]['role'], 'user')
        self.assertIn('12:00', captured[1][-1]['content'])

    async def test_exhaustion_is_explicit(self):
        captured = []
        with patch.dict(sys.modules, {
            'llm_handler': SimpleNamespace(LlmHandler=lambda: FakeLLM(['not finished'] * 3, captured)),
            'mcp_handler': SimpleNamespace(McpHandler=FakeMCP),
        }):
            with self.assertRaisesRegex(RuntimeError, 'within 3 steps'):
                await agent_loop('time')
        self.assertEqual(len(captured), 3)

    async def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            await agent_loop('time', max_steps=0)
