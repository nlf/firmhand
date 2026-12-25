"""Mid-turn steering over the Responses API's WebSocket mode, against a scripted fake service."""
from __future__ import annotations

import json
import threading

import pytest

import fake_ws
from fake_ws import FakeResponsesWS
from fakes import call, load_runtime, make_session, meta, say, transcript
from firmhand.host.stream import StreamingClient
from firmhand.runtime.agent import Cancelled


def steerable_agent(tmp_path, url, **config):
    h = make_session(tmp_path, url, mid_turn_steering=True, **config)
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.steerable = True
    return h, agent


def run_and_steer(agent, srv, text, message):
    def steer():
        srv.holding.wait(10)
        agent.queue_message(message)
    threading.Thread(target=steer, daemon=True).start()
    return agent.submit(text)


def test_a_message_sent_while_the_model_writes_steers_the_running_response(tmp_path):
    srv = FakeResponsesWS([{"output": [say("Half a poem.")], "hold": True, "continue": [say("Steered.")]}])
    try:
        h, agent = steerable_agent(tmp_path, srv.url)
        status, reply = run_and_steer(agent, srv, "write a poem", "stop, say steered")
    finally:
        srv.close()
    assert status == "replied" and reply.endswith("Steered.")
    assert len(srv.creates) == 1 and srv.steers[0]["previous_response_id"] == "resp1"
    assert srv.steers[0]["input"] == "stop, say steered" and "stream" not in srv.creates[0]
    kinds = [(i.get("type"), i.get("role")) for i in transcript(h)
             if i.get("type") == "message" and i.get("role") != "developer"]
    assert kinds[-3:] == [("message", "assistant"), ("message", "user"), ("message", "assistant")]
    assert agent.take_inbox() == [] and agent.meta["model_calls"] == 2
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "user" and e.get("steered") and e["text"] == "stop, say steered" for e in journal)


def test_a_message_steered_at_a_tool_call_waits_for_the_next_call(tmp_path):
    srv = FakeResponsesWS([{"output": [call("mlld", 1, source="run cmd { echo hi }")], "hold": True, "continue": None},
                           [say("Done, and noted.")]])
    try:
        h, agent = steerable_agent(tmp_path, srv.url)
        status, reply = run_and_steer(agent, srv, "run it", "also note this")
    finally:
        srv.close()
    assert status == "replied" and reply == "Done, and noted."
    second = json.dumps(srv.creates[1]["input"])
    assert "also note this" in second and second.index("function_call_output") < second.index("also note this")
    assert agent.take_inbox() == []


def test_a_service_without_websocket_mode_is_used_over_http(tmp_path):
    srv = FakeResponsesWS([[say("Over HTTP.")], [say("Still HTTP.")]], refuse=404)
    try:
        h, agent = steerable_agent(tmp_path, srv.url)
        assert agent.submit("hi") == ("replied", "Over HTTP.")
        assert agent.submit("again") == ("replied", "Still HTTP.")
    finally:
        srv.close()
    assert len(srv.http) == 2 and agent._ws_off


def test_steering_is_on_by_default_only_for_gpt_6_at_openai_and_an_interface(tmp_path):
    from firmhand.runtime import providers
    h = make_session(tmp_path, "https://api.openai.com/v1", model="gpt-6.1-sol")
    agent = load_runtime(h).Agent(h)
    agent.start()
    r = providers.Responses()
    assert not r.steerable(agent)                                   # headless and benchmark runs: plain HTTP
    agent.steerable = True
    assert r.steerable(agent)
    agent.cfg["model"] = "gpt-5.6"
    assert not r.steerable(agent)                                   # the API steers the GPT-6 family only
    agent.cfg.update(model="gpt-6.1-sol", api_base="http://localhost:4000/v1")
    assert not r.steerable(agent)                                   # a gateway: unless mid_turn_steering is true
    agent.cfg["mid_turn_steering"] = True
    assert r.steerable(agent)


def test_image_messages_wait_whole_and_later_text_does_not_overtake_them(tmp_path):
    from firmhand.runtime.agent import image_part

    h = make_session(tmp_path, "http://unused.invalid/v1")
    agent = load_runtime(h).Agent(h)
    agent.start()
    sent = []
    agent._steer = sent.append
    image = image_part(b"\x89PNG\r\n\x1a\nqueued")
    agent.queue_message("same")
    agent.queue_message("same", [image])
    agent.steered(["same"])
    agent.queue_message("after the screenshot")
    assert sent == ["same"]
    assert agent.take_pending() == [("same", [image]), ("after the screenshot", [])]
    agent.queue_message("withdraw", [image])
    assert agent.unqueue("withdraw")  # an image was never handed to the live transport
    assert agent.take_pending() == []


def streaming_client(tmp_path, srv, **opts):
    root = make_session(tmp_path, srv.url, auth="none", mid_turn_steering=True, **opts)
    client = StreamingClient(root)
    client.start()
    client.steerable = True
    return root, client


def test_stream_checkpoints_each_steered_response_before_reading_the_next(tmp_path, monkeypatch):
    srv = FakeResponsesWS([{"output": [say("First")], "hold": True, "continue": [say("Second")]}])
    try:
        root, client = streaming_client(tmp_path, srv)
        monkeypatch.setattr(client.provider, "body", lambda *_: pytest.fail("legacy WebSocket body"))
        monkeypatch.setattr(client, "account", lambda *_: pytest.fail("Python billed a response"))
        checkpoints = []

        def observe(kind, data):
            if kind == "model_call" and data["turn"] == 2:
                checkpoints.append((meta(root), transcript(root)))

        client.observer = observe
        assert run_and_steer(client, srv, "start", "change course") == ("replied", "Second")
    finally:
        srv.close()
    (saved, history), = checkpoints
    assert saved["turn"] == saved["model_calls"] == 1 and saved["input_tokens"] == 100
    assert saved["cost_usd"] == pytest.approx(0.00125)
    assert "First" in str(history) and "change course" in str(history) and "Second" not in str(history)
    assert len(srv.creates) == len(srv.steers) == 1 and not srv.http
    assert meta(root)["turn"] == meta(root)["model_calls"] == 2 and meta(root)["input_tokens"] == 220
    assert client.take_inbox() == [] and client._resp is client._steer is None
    entries = [json.loads(row) for row in (root / "log" / "journal.jsonl").read_text().splitlines()]
    assert [(e["turn"], e["text"]) for e in entries if e["kind"] == "assistant" or e.get("steered")] == [
        (1, "First"), (1, "change course"), (2, "Second")]


@pytest.mark.parametrize("first", [[], [say("First")]])
def test_dropped_steered_continuation_retries_from_checkpoint(tmp_path, first):
    srv = FakeResponsesWS([{"output": first, "hold": True, "disconnect": True}, [say("Recovered")]])
    try:
        root, client = streaming_client(tmp_path, srv, stream_max_retries=0)
        assert run_and_steer(client, srv, "start", "change course") == ("replied", "Recovered")
    finally:
        srv.close()
    assert len(srv.creates) == len(srv.http) == len(srv.steers) == 1
    for history in (srv.http[0]["input"], transcript(root)):
        text = str(history)
        assert text.count("change course") == 1
        if first:
            assert text.count("First") == 1 and text.index("First") < text.index("change course")
    assert meta(root)["turn"] == meta(root)["model_calls"] == 2 and meta(root)["input_tokens"] == 110
    assert meta(root)["cost_usd"] == pytest.approx(0.0014)
    assert not client.take_inbox() and client._ws_off


@pytest.mark.parametrize("options,stop", [({"max_turns": 1}, "stopped_max_turns"),
                                          ({"max_cost_usd": 0.001}, "stopped_max_cost")])
def test_stream_checks_limits_between_steered_responses(tmp_path, options, stop):
    srv = FakeResponsesWS([{"output": [say("First")], "hold": True, "continue": [call("unknown", 1)]}])
    try:
        root, client = streaming_client(tmp_path, srv, **options)
        assert run_and_steer(client, srv, "start", "change course")[0] == stop
    finally:
        srv.close()
    assert meta(root)["turn"] == meta(root)["model_calls"] == 1 and meta(root)["tool_calls"] == 0
    assert "First" in str(transcript(root)) and "change course" in str(transcript(root))
    assert not client.take_inbox() and client._resp is client._steer is client._abort is None
    assert len(srv.creates) == 1 and not srv.http


def test_stream_steering_at_a_tool_waits_until_after_the_result(tmp_path):
    srv = FakeResponsesWS([{"output": [call("unknown", 1)], "hold": True}, [say("Done")]])
    try:
        root, client = streaming_client(tmp_path, srv)
        assert run_and_steer(client, srv, "start", "change course") == ("replied", "Done")
    finally:
        srv.close()
    second = str(srv.creates[1]["input"])
    assert second.count("change course") == 1 and second.index("function_call_output") < second.index("change course")
    assert meta(root)["tool_calls"] == 1 and meta(root)["turn"] == 2 and not client.take_inbox()


def test_steered_service_error_retries_only_the_continuation(tmp_path, monkeypatch):
    events = fake_ws.stream_events

    def fail_second(response):
        for event in events(response):
            if response["id"] == "resp2" and event["type"] == "response.completed":
                yield {"type": "response.failed", "response": {"error": {"code": "server_error"}}}
            else:
                yield event

    monkeypatch.setattr(fake_ws, "stream_events", fail_second)
    srv = FakeResponsesWS([{"output": [say("First")], "hold": True, "continue": [call("unknown", 1)]},
                           [say("Recovered")]])
    try:
        root, client = streaming_client(tmp_path, srv, stream_max_retries=1)
        assert run_and_steer(client, srv, "start", "change course") == ("replied", "Recovered")
    finally:
        srv.close()
    assert len(srv.creates) == 2 and not srv.http
    second = str(srv.creates[1]["input"])
    assert second.count("change course") == second.count("First") == 1 and "function_call" not in second
    assert meta(root)["turn"] == meta(root)["model_calls"] == 2 and meta(root)["tool_calls"] == 0


def test_interrupting_a_continuation_keeps_the_checkpoint(tmp_path):
    srv = FakeResponsesWS([{"output": [say("First")], "hold": True, "continue": [say("Second")]}])
    try:
        root, client = streaming_client(tmp_path, srv)

        def cancel(kind, data):
            if kind == "stream" and data["data"].get("delta") == "Second":
                client.cancel()

        client.observer = cancel
        with pytest.raises(Cancelled):
            run_and_steer(client, srv, "start", "change course")
    finally:
        srv.close()
    assert len(srv.creates) == 1 and not srv.http
    saved = str(transcript(root))
    assert saved.count("First") == saved.count("change course") == 1 and "Second" not in saved
    assert meta(root)["turn"] == meta(root)["model_calls"] == 1
    assert client._resp is client._steer is client._abort is None and not client.take_inbox()
