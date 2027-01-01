"""A scripted Claude API for tests: the real SDK client over a fake HTTP transport.

No request leaves the process, and no credentials are needed.
"""

import json
from typing import Any

import httpx2
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from rag_engine.generation.providers.anthropic import AnthropicProvider

# Text for a complete answer, a full message body, an HTTP error status, or a
# transport error such as httpx2.ReadTimeout.
Reply = str | dict[str, Any] | int | Exception

TEST_API_KEY = "sk-ant-test-not-a-real-key"


def message(
    text: str | None = "Answer.",
    *,
    stop_reason: str = "end_turn",
    content: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a Messages API response body."""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content if content is not None else [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


class FakeClaude:
    """Answer each Messages API request with the next scripted reply."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)

        if not self.replies:
            raise AssertionError("Claude was called more often than the test expected")

        reply = self.replies.pop(0)
        headers = {"request-id": "req_test_123"}

        if isinstance(reply, Exception):
            raise reply

        if isinstance(reply, int):
            error = {"type": "error", "error": {"type": "api_error", "message": "scripted"}}
            return httpx2.Response(reply, json=error, headers=headers)

        body = message(reply) if isinstance(reply, str) else reply
        return httpx2.Response(200, json=body, headers=headers)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def client(self) -> AsyncAnthropic:
        return AsyncAnthropic(
            api_key=TEST_API_KEY,
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self.handle)),
        )

    def provider(self) -> AnthropicProvider:
        return AnthropicProvider(client=self.client())
