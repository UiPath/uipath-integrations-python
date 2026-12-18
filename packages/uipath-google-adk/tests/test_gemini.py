"""Tests for chat/gemini.py — URL rewriting transports and api_client."""

import json

import httpx
import pytest
from google.genai import Client

from uipath_google_adk.chat.gemini import (
    UiPathGemini,
    _rewrite_request_for_gateway,
)


class TestRewriteRequestForGateway:
    def test_generate_content_url_rewritten_to_gateway(self):
        gateway = "https://cloud.uipath.com/gw/generateContent"
        original = httpx.Request(
            "POST",
            "https://generativelanguage.googleapis.com/v1/models/x:generateContent",
            content=b"{}",
        )
        rewritten = _rewrite_request_for_gateway(original, gateway)
        assert rewritten.url.host == "cloud.uipath.com"
        assert str(rewritten.url).startswith(gateway)

    def test_streaming_sets_streaming_header_and_preserves_params(self):
        gateway = "https://cloud.uipath.com/gw/stream"
        original = httpx.Request(
            "POST",
            "https://generativelanguage.googleapis.com/v1/x:streamGenerateContent?alt=sse",
            content=b"{}",
        )
        rewritten = _rewrite_request_for_gateway(original, gateway)
        assert rewritten.headers["X-UiPath-Streaming-Enabled"] == "true"
        assert "alt=sse" in str(rewritten.url)

    def test_unrelated_request_passed_through_unchanged(self):
        original = httpx.Request("GET", "https://example.com/other")
        assert _rewrite_request_for_gateway(original, "https://gw") is original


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


class TestApiClient:
    def test_builds_gateway_client(self, monkeypatch):
        monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.com/org")
        monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "tok")
        gemini = UiPathGemini(model="gemini-2.5-flash")
        client = gemini.api_client
        assert isinstance(client, Client)

    def test_sends_auth_and_licensing_headers_in_a_licensed_job(
        self, monkeypatch, licensed_job
    ):
        monkeypatch.setenv("UIPATH_URL", "https://cloud.uipath.com/org")
        monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "tok")
        api_client = UiPathGemini(model="gemini-2.5-flash").api_client._api_client
        for http_client in (api_client._httpx_client, api_client._async_httpx_client):
            assert http_client.headers["Authorization"] == "Bearer tok"
            assert (
                http_client.headers["X-UiPath-Licensing-Context"] == LICENSING_CONTEXT
            )
