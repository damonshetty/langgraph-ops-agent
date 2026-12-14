import json

import httpx
import pytest

from app.knowledge import KB, retrieve
from app.providers import (ChatCompletionsProvider, LocalProvider, ProviderError, ProviderNotConfigured,
                           make_provider)


@pytest.mark.parametrize("text,top", [
    ("I need a refund for my order", "POL-REF-001"),
    ("what are your support hours", "POL-GEN-001"),
    ("my parcel hasn't arrived", "POL-SHP-001"),
    ("please delete my personal data", "POL-GDPR-001"),
])
def test_retrieval_finds_expected_snippet(text, top):
    assert top in [s["id"] for s in retrieve(text, "unknown")]


@pytest.mark.parametrize("text", ["best pizza topping", "CEO salary", "ISO 27001"])
def test_retrieval_returns_nothing_without_evidence(text):
    assert retrieve(text, "unknown") == []


def test_category_boost_cannot_create_evidence():
    assert retrieve("zzz qqq", "refund_request") == []


def test_kb_ids_unique():
    assert len({s.id for s in KB}) == len(KB)


@pytest.mark.parametrize("text,cat", [
    ("Please reset my password", "password_reset"), ("refund £10 please", "refund_request"),
    ("our site is down", "outage"), ("my parcel hasn't arrived", "shipping_delay"),
    ("delete my personal data", "data_deletion"), ("what are your support hours", "general_question"),
    ("tell me a joke", "unknown")])
def test_local_classifier(text, cat):
    assert LocalProvider().classify(text).category == cat


def test_local_flaky_first_draft_then_strict_fix():
    p = LocalProvider()
    snips = retrieve("our site is down", "outage")
    first = p.draft(text="site down", category="outage", snippets=snips, strict=False, attempt=1)
    second = p.draft(text="site down", category="outage", snippets=snips, strict=True, attempt=2)
    assert any(s.kind == "claim" and not s.cites for s in first.sentences)
    assert all(s.cites for s in second.sentences if s.kind == "claim")


def test_make_provider_default_is_local(monkeypatch):
    monkeypatch.delenv("PROVIDER", raising=False)
    assert make_provider().name == "local-deterministic"


def test_hosted_providers_fail_closed_without_keys(monkeypatch):
    for k in ("OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"):
        monkeypatch.delenv(k, raising=False)
    for name in ("openai", "azure_openai", "nonsense"):
        with pytest.raises(ProviderNotConfigured):
            make_provider(name)


def _mock_client(payload, status=200):
    seen = {}

    def handler(request: httpx.Request):
        seen["url"], seen["headers"], seen["body"] = str(request.url), dict(request.headers), json.loads(request.content)
        return httpx.Response(status, json={"choices": [{"message": {"content": payload}}]})
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_chat_provider_classify_via_mock_transport_no_network():
    client, seen = _mock_client(json.dumps({"category": "outage", "confidence": 0.9}))
    p = ChatCompletionsProvider(api_key="k", client=client)
    assert p.classify("site down").category == "outage"
    assert seen["url"].endswith("/chat/completions") and seen["headers"]["authorization"] == "Bearer k"
    assert "<ticket>" in seen["body"]["messages"][1]["content"]   # ticket is delimited as untrusted data


def test_azure_provider_uses_deployment_url_and_api_key_header():
    client, seen = _mock_client(json.dumps({"category": "outage", "confidence": 0.9}))
    p = ChatCompletionsProvider(api_key="az", azure_endpoint="https://x.openai.azure.com", azure_deployment="dep", client=client)
    p.classify("x")
    assert "/openai/deployments/dep/chat/completions" in seen["url"] and seen["headers"]["api-key"] == "az"


def test_chat_provider_malformed_output_is_provider_error():
    client, _ = _mock_client("not json")
    with pytest.raises(ProviderError):
        ChatCompletionsProvider(api_key="k", client=client).classify("x")
    client, _ = _mock_client("x", status=500)
    with pytest.raises(ProviderError):
        ChatCompletionsProvider(api_key="k", client=client).classify("x")


def test_chat_provider_draft_validates_schema():
    good = json.dumps({"sentences": [{"text": "hi", "kind": "boilerplate", "cites": []}], "action": None})
    client, _ = _mock_client(good)
    d = ChatCompletionsProvider(api_key="k", client=client).draft(text="x", category="outage", snippets=[], strict=False, attempt=1)
    assert d.reply() == "hi"
