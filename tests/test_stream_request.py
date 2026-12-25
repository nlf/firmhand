"""Compare private mlld request planning with the legacy wire contract, using local providers only."""
import copy

import pytest

from fakes import FakeResponses, call, make_session, say
from firmhand.host.history import History, HistoryError
from firmhand.host.stream import StreamingClient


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
    request = client.provider_request("chatgpt" if plan else "none")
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
