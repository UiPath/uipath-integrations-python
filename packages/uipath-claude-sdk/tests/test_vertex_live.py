"""Opt-in live coverage for Claude models the gateway serves from Vertex AI."""

from __future__ import annotations

import asyncio
import os

import httpx
import pytest

from uipath_claude_sdk import UiPathModel
from uipath_claude_sdk.runtime.gateway import GatewayCallRecord, GatewayShim

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("UIPATH_CLAUDE_LIVE_TEST") != "1",
        reason="set UIPATH_CLAUDE_LIVE_TEST=1 to call the live UiPath LLM Gateway",
    ),
]

VERTEX_MODEL = os.environ.get("UIPATH_CLAUDE_LIVE_VERTEX_MODEL", "claude-opus-5")
LONG_STREAM_BYTES = 50_000
"""Well past the ~12 KB after which a gateway once cut a Vertex stream short."""


async def test_long_vertex_stream_reaches_the_client_whole() -> None:
    """A long streamed answer must arrive in full, ending with message_stop."""
    records: list[GatewayCallRecord] = []
    events: list[str] = []
    received = 0

    async with GatewayShim(UiPathModel(VERTEX_MODEL), on_call=records.append) as shim:
        assert shim.resolved_models.primary.vendor_type == "vertexai"
        async with httpx.AsyncClient(
            base_url=shim.base_url,
            headers={"x-api-key": shim.api_key, "anthropic-version": "2023-06-01"},
            timeout=httpx.Timeout(600.0, connect=30.0),
        ) as client:
            async with asyncio.timeout(540):
                async with client.stream(
                    "POST",
                    "/v1/messages",
                    json={
                        "model": VERTEX_MODEL,
                        "stream": True,
                        "max_tokens": 4000,
                        "messages": [
                            {
                                "role": "user",
                                "content": "Write a 2000-word history of the "
                                "printing press. Do not stop early.",
                            }
                        ],
                    },
                ) as response:
                    assert response.status_code == 200
                    async for line in response.aiter_lines():
                        received += len(line) + 1
                        if line.startswith("event: "):
                            events.append(line.removeprefix("event: "))

    assert events[0] == "message_start"
    assert events[-1] == "message_stop"
    assert received > LONG_STREAM_BYTES
    assert (records[-1].vendor_type, records[-1].status) == ("vertexai", 200)
