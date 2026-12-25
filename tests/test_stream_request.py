"""Compare private mlld request planning with the legacy wire contract, using local providers only."""
import copy

import pytest

from fake_providers import FakeAnthropic, FakeChat, text, thinking, tool_use
from fakes import FakeResponses, call, make_session, say
from firmhand.host.history import History, HistoryError
from firmhand.host.stream import StreamingClient
from firmhand.runtime.calltrace import mark_cache_points


def responses(tmp_path, url):
    root = make_session(tmp_path, url, auth="none", model="gw-test", accounts={"gw-": "team-a"},
                        reasoning_summary="auto", service_tier="priority", max_output_tokens="600",
                        stream=False, parallel_tool_calls=False)
    client = StreamingClient(root)
    client.start()
    client.before_submit()
    client.items = [
        {"type": "reasoning", "id": "unfinished", "summary": []},
        {"type": "reasoning", "id": "finished", "summary": [], "encrypted_content": "opaque"},
        dict(say("hello"), vendor={"extension": True}),
        call("mlld", 1, source='show "ok"'),
        {"type": "function_call_output", "call_id": "call_mlld_1", "output": "ok"},
    ]
    return client


@pytest.mark.parametrize("plan", [False, True])
def test_responses_request_matches_stateless_replay_without_mutation(tmp_path, plan):
    client = responses(tmp_path, "https://example.invalid")
    client.cfg.update(prompt_cache_key=not plan, reasoning_effort=None)
    before = copy.deepcopy(client.items)
    expected = client.provider.body(client, plan)
    request, _ = client.provider_request("chatgpt" if plan else "none")
    assert request == expected
    assert request["model"] == "gw/test@team-a"
    assert request["stream"] is plan
    assert len(request["input"]) == 4 and not any("id" in it for it in request["input"])
    assert client.items == before


def test_streaming_http_uses_mlld_for_the_traced_request(tmp_path, monkeypatch):
    srv = FakeResponses([[say("done")]])
    try:
        client = responses(tmp_path, srv.url)
        expected = client.provider.body(client, False)
        monkeypatch.setattr(client.provider, "body", lambda *_: pytest.fail("legacy request builder"))
        traced = []
        monkeypatch.setattr(client, "sending", lambda body, key: traced.append((body, key)))
        assert client.run_turn() == ("replied", "done")
        assert traced == [(expected, "input")]
        assert srv.requests == [expected]
        assert type(srv.requests[0]["max_output_tokens"]) is int
    finally:
        srv.close()


def test_mismatched_request_route_stops_before_send(tmp_path, monkeypatch):
    client = responses(tmp_path, "https://example.invalid")
    monkeypatch.setattr(History, "pure", lambda *args, **kwargs: {"model": "gw/test@team-b"})
    with pytest.raises(HistoryError, match="destination"):
        client.provider_request("none")


@pytest.mark.parametrize("hostname,model,reasoning", [
    ("example.invalid", None, "auto"),
    ("example.invalid", "local", "off"),
    ("example.invalid", "gw-gpt-6", "auto"),
    ("api.deepseek.com", "deepseek-v4", "auto"),
    ("openrouter.ai", "anthropic/claude-opus-5", "auto"),
    ("api.mistral.ai", "mistral-large-4", "auto"),
    ("generativelanguage.googleapis.com", "gemini-3", "on"),
])
def test_chat_request_preserves_native_parts_and_provider_fields(tmp_path, hostname, model, reasoning):
    root = make_session(tmp_path, f"https://{hostname}", provider="openai-chat", auth="none", model=model,
                        send_reasoning=reasoning, reasoning_effort="high", accounts={"gw-": "team-a"},
                        max_output_tokens=123, request_extra={"temperature": 0.2, "nested": {"empty": []}})
    client = StreamingClient(root)
    client.start()
    ids = ["call_123456789-1", "call_123456789-2"]
    calls = [{"id": name, "type": "function", "function": {"name": "mlld", "arguments": "{}"},
              "extra_content": {"google": {"thought_signature": "opaque"}}} for name in ids]
    client.items = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": None, "reasoning_details": [{"index": 0, "signature": "signed"}]},
        {"role": "assistant", "content": None, "tool_calls": calls, "reasoning": "earlier"},
        *({"role": "tool", "tool_call_id": name, "content": [{"type": "output_text", "text": name}]} for name in ids),
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "input_text", "text": "inspect"},
                                     {"type": "image_url", "image_url": {"image_url": "data:image/png;base64,YQ==",
                                                                         "detail": "low"}},
                                     {"type": "image", "source": {"type": "url", "url": "https://example.invalid/i"}},
                                     {"type": "image_url"}]},
    ]
    before = copy.deepcopy(client.items)
    assert client.provider_request("none") == (client.provider.body(client), None)
    assert client.items == before


def test_chat_rebuilds_in_mlld_after_gateway_rejects_options(tmp_path, monkeypatch):
    srv = FakeChat([("error", 400, {"error": {"message": "unsupported stream_options"}}),
                    ("json", {"content": "done"})])
    try:
        root = make_session(tmp_path, srv.url, provider="openai-chat", auth="none", model="gpt-6",
                            request_extra={"temperature": 0.25}, max_output_tokens=400)
        client = StreamingClient(root)
        client.start()
        monkeypatch.setattr(client.provider, "body", lambda *_: pytest.fail("legacy Chat builder"))
        assert client.submit("hello") == ("replied", "done")
        first, retry = srv.requests
        assert first == dict(retry, stream_options={"include_usage": True})
        assert "stream_options" not in retry and retry["temperature"] == 0.25
        assert type(retry["max_completion_tokens"]) is int
    finally:
        srv.close()


def anthropic_history(client):
    result = client.provider.tool_result
    client.items = [
        {"role": "user", "content": [text("intro")]},
        {"role": "system", "content": "note"},
        {"role": "assistant", "content": [thinking("unsigned", ""), text(""), {"type": "redacted_thinking"}]},
        {"role": "assistant", "content": [thinking("signed", "opaque")]},
        {"role": "assistant", "content": [tool_use("mlld", 1), tool_use("mlld", 2)]},
        result("toolu_mlld_1", "one"), result("toolu_mlld_2", "two"),
        {"role": "system", "content": "must demote"},
        {"role": "user", "content": [text("tail")]},
    ]
    client.request_ends = [3, 4, 7]


@pytest.mark.parametrize("model,effort", [("claude-3", "low"), ("gw-claude-opus-5", "high"), ("claude-opus-6", "off")])
@pytest.mark.parametrize("marked", [False, True])
def test_anthropic_native_history_and_cache_points(tmp_path, model, effort, marked):
    root = make_session(tmp_path, "https://example.invalid", provider="anthropic", auth="none", model=model,
                        accounts={"gw-": "team-a"}, reasoning_summary=True, reasoning_effort=effort,
                        parallel_tool_calls=False)
    client = StreamingClient(root)
    client.start()
    anthropic_history(client)
    if marked:
        client.items[0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    before = copy.deepcopy(client.items)
    expected = client.provider.params(client)
    points = client.provider.cache_points(client.request_ends, expected["messages"])
    assert client.provider_request("none") == (expected, points)
    assert client.items == before


def test_anthropic_traced_breakpoints_match_wire(tmp_path, monkeypatch):
    srv = FakeAnthropic([[text("done")]])
    try:
        monkeypatch.setenv("FH_ANTHROPIC_KEY", "fake")
        root = make_session(tmp_path, srv.url, provider="anthropic", api_key_env="FH_ANTHROPIC_KEY",
                            model="claude-opus-5", max_output_tokens=700)
        client = StreamingClient(root)
        client.start()
        client.before_submit()
        anthropic_history(client)
        expected = client.provider.params(client)
        points = client.provider.cache_points(client.request_ends, expected["messages"])
        for name in ["params", "cache_points"]:
            monkeypatch.setattr(client.provider, name, lambda *_: pytest.fail("legacy Anthropic builder"))
        traced = []
        monkeypatch.setattr(client, "sending", lambda *args: traced.append(args))
        assert client.run_turn() == ("replied", "done")
        assert traced == [(expected, "messages", points)] and points == [0, 3, 4]
        wire = dict(expected, messages=mark_cache_points(expected["messages"], points), stream=True)
        assert srv.requests == [wire]
        assert type(srv.requests[0]["max_tokens"]) is int
    finally:
        srv.close()


def test_deepseek_retains_empty_reasoning_on_edited_tool_call(tmp_path):
    root = make_session(tmp_path, "https://api.deepseek.com", provider="openai-chat", model="deepseek-v4", auth="none")
    client = StreamingClient(root)
    client.start()
    tool = {"id": "one", "type": "function", "function": {"name": "mlld", "arguments": "{}"}}
    client.items = [{"role": "assistant", "content": None, "tool_calls": [tool]}]
    request, _ = client.provider_request("none")
    assert request["messages"][1]["reasoning_content"] == ""
    assert "reasoning_content" not in client.items[0]
