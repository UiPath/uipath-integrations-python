"""Tests for UiPath gateway chat client transports and helpers."""

import importlib.util
import json
from unittest.mock import patch

import httpx
import pytest

from uipath_agent_framework.chat.anthropic import (
    _AsyncUrlRewriteTransport as AnthropicTransport,
)
from uipath_agent_framework.chat.anthropic import _check_anthropic_dependency
from uipath_agent_framework.chat.openai import (
    UiPathOpenAIChatClient,
)
from uipath_agent_framework.chat.openai import (
    _AsyncUrlRewriteTransport as OpenAITransport,
)

_real_find_spec = importlib.util.find_spec

GATEWAY = "https://cloud.uipath.com/org/tenant/llmgateway/openai/chat/completions"


async def _capture(transport, request):
    """Invoke handle_async_request with the parent send mocked out."""
    captured = {}

    async def fake_super(self, req):
        captured["request"] = req
        return httpx.Response(200)

    with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", fake_super):
        await transport.handle_async_request(request)
    return captured["request"]


async def test_openai_transport_rewrites_chat_completions_url():
    transport = OpenAITransport(GATEWAY)
    request = httpx.Request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        content=b'{"model":"gpt-4"}',
    )
    out = await _capture(transport, request)
    assert str(out.url) == GATEWAY
    assert out.headers["host"] == "cloud.uipath.com"


async def test_openai_transport_sets_streaming_header_when_streaming():
    transport = OpenAITransport(GATEWAY)
    request = httpx.Request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        content=b'{"stream": true}',
    )
    out = await _capture(transport, request)
    assert out.headers["X-UiPath-Streaming-Enabled"] == "true"


async def test_openai_transport_passes_through_other_urls():
    transport = OpenAITransport(GATEWAY)
    request = httpx.Request("GET", "https://api.openai.com/v1/models")
    out = await _capture(transport, request)
    assert str(out.url) == "https://api.openai.com/v1/models"


async def test_anthropic_transport_converts_body_to_bedrock_invoke_format():
    transport = AnthropicTransport(GATEWAY)
    request = httpx.Request(
        "POST",
        "https://api.anthropic.com/v1/messages",
        content=json.dumps({"model": "claude", "stream": True}).encode(),
    )
    out = await _capture(transport, request)
    body = json.loads(out.content)
    assert "model" not in body
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert out.headers["X-UiPath-Streaming-Enabled"] == "true"


def test_check_anthropic_dependency_raises_when_missing(monkeypatch):
    # Force the "not installed" path so the check is deterministic regardless
    # of whether the anthropic extra happens to be present in the environment.
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: None if name == "anthropic" else _real_find_spec(name),
    )
    with pytest.raises(ImportError, match="anthropic"):
        _check_anthropic_dependency()


LICENSING_CONTEXT = (
    "v1;transactionId=a916a2d7-394f-4f86-a7a5-2cde7a347bd9;transactionType=Vertical"
)


@pytest.fixture
def licensed_job(tmp_path, monkeypatch):
    from uipath.platform.common import UiPathConfig

    config = tmp_path / "uipath.json"
    config.write_text(
        json.dumps(
            {"runtime": {"internalArguments": {"licensingContext": LICENSING_CONTEXT}}}
        )
    )
    monkeypatch.setenv("UIPATH_CONFIG_PATH", str(config))
    UiPathConfig.reset()
    yield
    UiPathConfig.reset()


def test_openai_client_sends_auth_and_licensing_headers_in_a_licensed_job(
    monkeypatch, licensed_job
):
    monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.com/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "tok")
    openai_client = UiPathOpenAIChatClient(model="gpt-4.1-mini").client
    assert openai_client is not None
    http_client = openai_client._client
    assert http_client.headers["Authorization"] == "Bearer tok"
    assert http_client.headers["X-UiPath-Licensing-Context"] == LICENSING_CONTEXT


def test_openai_client_normalizes_plain_callable_tools(monkeypatch):
    monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.com/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "tok")
    client = UiPathOpenAIChatClient(model="gpt-4.1-mini")

    def my_tool(x: str) -> str:
        """Echo a value."""
        return x

    captured = {}

    def fake_base(self, tools):
        captured["tools"] = tools
        return {}

    with patch.object(
        UiPathOpenAIChatClient.__bases__[0],
        "_prepare_tools_for_openai",
        fake_base,
    ):
        client._prepare_tools_for_openai([my_tool])

    # The plain function was wrapped as a FunctionTool before delegation.
    from agent_framework import FunctionTool

    assert isinstance(captured["tools"][0], FunctionTool)
