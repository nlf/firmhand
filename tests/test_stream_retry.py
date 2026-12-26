"""Live streaming planner with scripted transport attempts, no external connections or real sleeps."""
import json
import ssl
from unittest.mock import Mock

import pytest

import fakes
from fakes import make_session, say
from firmhand.host import stream
from firmhand.runtime import agent, auth, providers


@pytest.fixture
def client(tmp_path, monkeypatch):
    host = stream.StreamingClient(make_session(tmp_path, "https://example.invalid/v1", auth="none"))
    host.log_to_stderr = False
    host.start()
    host.waits, host.actions, host.events, host.sends = [], [], [], []
    host._sleep = host.waits.append
    host.observer = lambda event, data: host.events.append((event, data))
    apply = stream.StreamTurn.apply

    def record(self, action):
        result = apply(self, action)
        host.actions.append((action, result))
        return result

    def send(client, token, kind):
        host.sends.append(list(client.items))
        result = host.script.pop(0)
        if callable(result):
            result = result(client)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, dict):
            return result
        return {"status": "completed", "output": [say(result)]}

    monkeypatch.setattr(stream.StreamTurn, "apply", record)
    monkeypatch.setattr(host.provider, "send", send)
    return host


def test_request_retries_reset_after_stream_failure_without_spending_turns(client):
    client.cfg.update(max_turns=1, request_max_retries=1, stream_max_retries=1)
    busy = providers.HTTPStatusError(503, "local diagnostic", 0.25)
    client.script = [busy, providers.StreamInterrupted("cut"), busy, "done"]
    assert client.run_turn() == ("replied", "done")
    assert len(client.sends) == 4 and all(items == client.sends[0] for items in client.sends)
    assert client.waits == pytest.approx([0.25, 0.2, 0.25], abs=0.021)
    assert client.meta["throttle_waits"] == 2 and client.meta["turn"] == 1
    assert [(a["layer"], a["attempt"]) for a, _ in client.actions if a["op"] == "retry"] == [
        ("request", 1), ("stream", 1), ("request", 1)]
    assert "local diagnostic" not in str(client.actions)


@pytest.mark.parametrize("rates", [None, {
    "input": 0.001, "cached_input": 0.0001, "output": 0.003, "long_above": 1000,
    "long": {"input": 0.002, "cached_input": 0.0003, "cache_write": 0.005, "output": 0.006},
}])
def test_stream_bills_responses_in_live_loop(client, tmp_path, monkeypatch, rates):
    client.cfg.update(pricing_per_token=rates)
    reference = agent.Agent(tmp_path / "reference")
    reference.cfg.update(client.cfg)
    usage = dict(input_tokens=1000, output_tokens=100, cost_usd=0.1234567, private="private-extra",
                 input_tokens_details=dict(cached_tokens=800, cache_write_tokens=10),
                 output_tokens_details=dict(reasoning_tokens=35))
    replies = [dict(status="completed", usage=usage, output=[fakes.call("unknown", 1)]),
               dict(status="completed", usage=dict(usage, input_tokens=1001), output=[]),
               dict(status="completed", output=[say("done")])]
    for reply in replies:
        reference.account(reply)
    monkeypatch.setattr(client, "account", lambda *_: pytest.fail("Python billed a response"))
    client.script = list(replies)
    assert client.run_turn() == ("replied", "done")
    assert "private-extra" not in str(client.actions)
    for key in ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens",
                "last_context_tokens", "model_calls", "cost_usd", "cost_known"):
        assert client.meta[key] == reference.meta[key], key
    assert type(client.meta["input_tokens"]) is int

    def charges(h):
        rows = [json.loads(line) for line in (h.log_dir / "journal.jsonl").read_text().splitlines()]
        return [{k: v for k, v in row.items() if k not in ("ts", "latency_s", "turn")} for row in rows
                if row["kind"] == "model_call"]

    assert charges(client) == charges(reference)


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.COPILOT, providers.ANTHROPIC])
@pytest.mark.parametrize("keep", [False, True])
def test_stream_native_digest_keeps_provider_history_private(client, monkeypatch, provider, keep):
    args = {"source": "show 1", "timeout_s": 12}
    call = fakes.call("mlld", 1, **args)
    key = call["call_id"]
    if provider == providers.RESPONSES:
        output = [{"type": "reasoning", "encrypted_content": "opaque", "summary": [], "extra": True},
                  {"type": "reasoning", "summary": []}, {"type": "message", "role": "user", "content": "steer"},
                  dict(say("private answer"), vendor="ignored"), dict(call, status="completed", vendor="ignored")]
    elif provider == providers.ANTHROPIC:
        output = [{"type": "thinking", "thinking": "private thought", "signature": "opaque"},
                  {"type": "redacted_thinking", "data": "opaque"},
                  {"type": "text", "text": "private answer", "citations": None},
                  {"type": "tool_use", "id": key, "name": "mlld", "input": args}]
    else:
        tool = {"id": key, "function": {"name": "mlld", "arguments": call["arguments"]},
                "extra_content": {"google": {"thought_signature": "required"}}}
        output = {"role": "assistant", "content": [{"type": "text", "text": "private answer"}],
                  "reasoning_content": "opaque", "reasoning_details": [{"index": 0}], "reasoning": "opaque",
                  "tool_calls": [tool]}
    reply = dict(status="completed", output=output)
    send = client.provider.send
    adapter = client.provider = providers.PROVIDERS[provider]()
    if provider == providers.COPILOT:
        adapter.bridge = Mock()
        adapter.bridge.request.return_value = {"authenticated": True, "login": "fixture-user"}
    client.cfg.update(provider=provider, max_turns=1, keep_reasoning_items=keep)
    expected, _, text = adapter.digest(reply, keep)
    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(adapter, "digest", lambda *_: pytest.fail("legacy reply digestion"))
    ran = []
    client.execute_script = lambda data, k, *a, **kw: ran.append((data["source"], kw["seconds"])) or "ok"
    client.script = [reply]
    assert client.run_turn()[0] == "stopped_max_turns"
    assert ran == [("show 1", 12)]
    saved = fakes.transcript(client.h)
    assert saved[:len(expected)] == expected
    assert saved[len(expected)] == adapter.tool_result(key, "ok")
    assert ("opaque" in str(saved)) is keep
    assert text not in str(client.actions) and "opaque" not in str(client.actions)
    assert text in (client.log_dir / "journal.jsonl").read_text()


def test_stream_bills_refusal_without_copying_output(client, monkeypatch):
    pure = stream.History.pure

    def check(self, module, function, **args):
        assert "discarded" not in str(args)
        return pure(self, module, function, **args)

    monkeypatch.setattr(stream.History, "pure", check)
    client.cfg.update(pricing_per_token=None)
    client.script = [dict(status="completed", usage=dict(cost_usd=0.625), refusal={"category": "test"},
                          output=[say("discarded text"), fakes.call("mlld", 1, source="discarded source")])]
    monkeypatch.setattr(client, "account", lambda *_: pytest.fail("Python billed a refusal"))
    assert client.run_turn()[0] == "stopped_refusal"
    assert client.meta["model_calls"] == 1 and client.meta["cost_usd"] == 0.625
    assert "discarded" not in str(client.actions) and "discarded" not in str(client.items)
    assert json.loads((client.state_dir / "meta.json").read_text())["cost_usd"] == 0.625


def test_stream_billing_keeps_intermediate_charges(client):
    client.cfg.update(max_cost_usd=0.5, pricing_per_token=None)

    def chain(host):
        host.account(dict(usage=dict(input_tokens=120, cost_usd=0.25)))
        return dict(status="completed", usage=dict(input_tokens=20, cost_usd=0.25),
                    output=[fakes.call("unknown", 1)])

    client.script = [chain, "unexpected"]
    assert client.run_turn()[0] == "stopped_max_cost"
    assert client.meta["cost_usd"] == 0.5 and client.meta["input_tokens"] == 140
    assert client.meta["model_calls"] == 2 and client.meta["turn"] == 1


@pytest.mark.parametrize("field", ["turn", "totals", "balance"])
def test_stream_invalid_charge_stops_before_tool(client, monkeypatch, field):
    apply = stream.StreamTurn.apply

    def corrupt(self, action):
        if action["op"] == "accept":
            action = {**action, field: None}
        return apply(self, action)

    monkeypatch.setattr(stream.StreamTurn, "apply", corrupt)
    client.script = [dict(status="completed", output=[fakes.call("mlld", 1, source="show 1")])]
    with pytest.raises(stream.HistoryError, match="Invalid streaming charge"):
        client.run_turn()
    assert client.meta["turn"] == client.meta["model_calls"] == client.meta["tool_calls"] == 0


def test_refresh_is_once_and_transient_auth_failure_keeps_force_refresh(client):
    refreshes = []

    def credentials(force):
        refreshes.append(force)
        if len(refreshes) == 2:
            raise auth.AuthError("temporary outage")
        return None, "chatgpt"

    client.credentials = credentials
    client.script = [providers.HTTPStatusError(401, "expired")] * 2
    assert client.run_turn()[0] == "error"
    assert refreshes == [False, True, True] and len(client.waits) == 1
    assert [a["layer"] for a, _ in client.actions if a["op"] == "retry"] == ["refresh", "stream"]


@pytest.mark.parametrize("failure", [providers.HTTPStatusError(503, json.dumps(dict(code="quota_exceeded")), 1),
                                     providers.StreamFailure("server_overloaded", "{}"),
                                     ssl.SSLCertVerificationError("bad certificate")])
def test_permanent_error_never_waits(client, failure):
    client.script = [failure]
    assert client.run_turn()[0] == "error"
    assert len(client.sends) == 1 and not client.waits


def test_combined_wait_budget_respects_retry_after(client):
    client.cfg.update(request_max_retries=1, retry_budget_s=3)
    client.script = [providers.HTTPStatusError(503, "busy", 1), providers.HTTPStatusError(429, "limited", 3)]
    assert client.run_turn()[0] == "error"
    assert client.waits == [1] and len(client.sends) == 2


def test_retry_after_exhausting_request_budget(client):
    client.cfg.update(request_max_retries=0, stream_max_retries=1)
    client.script = [providers.HTTPStatusError(503, "busy", 0), "done"]
    assert client.run_turn()[0] == "replied" and client.waits == [0]
    assert [e["layer"] for k, e in client.events if k == "retry"] == ["stream"]


def test_reconnect_delay_caps_and_timeout_is_bounded(client):
    client.cfg.update(request_max_retries=0, stream_max_retries=0)
    client.script = [ConnectionError("offline")] * 6 + [TimeoutError("slow")]
    assert client.run_turn()[0] == "error"
    assert client.waits == [5, 10, 20, 40, 60, 60]
    assert all(e["waiting_for_network"] and e["max_retries"] is None for k, e in client.events if k == "retry")


def test_websocket_falls_back_once_after_stream_retries(client):
    def cut(host):
        host._last_transport = "http" if host._ws_off else "websocket"
        host._response_started = True
        return ConnectionResetError("cut")

    client.cfg.update(stream_max_retries=1)
    client.script = [cut] * 4
    assert client.run_turn()[0] == "error"
    assert client._ws_off and len(client.sends) == 4
    assert [e["layer"] for k, e in client.events if k == "retry"] == ["stream", "stream"]
    assert sum(k == "transport_fallback" for k, e in client.events) == 1


def test_retry_cancel_never_sends_again(client):
    def cancel(seconds):
        client.cancel()

    client._sleep = cancel
    client.script = [providers.StreamInterrupted("cut")]
    with pytest.raises(agent.Cancelled):
        client.run_turn()
    assert len(client.sends) == 1


def test_mismatched_attempt_cannot_retry(client, monkeypatch):
    apply = stream.StreamTurn.apply

    def corrupt(self, action):
        if action["op"] == "retry":
            action = {**action, "serial": -1}
        return apply(self, action)

    monkeypatch.setattr(stream.StreamTurn, "apply", corrupt)
    client.script = [providers.HTTPStatusError(503, json.dumps({"error": "busy"})), "unexpected"]
    with pytest.raises(stream.HistoryError):
        client.run_turn()
    assert len(client.sends) == 1 and not client.waits


def test_local_refusal_stops_after_two_retries(client):
    client.cfg.update(api_base="http://127.0.0.1:5500")
    client.script = [ConnectionRefusedError("offline")] * 3
    status, message = client.run_turn()
    assert status == "error" and "nothing is listening" in message
    assert [e["max_retries"] for k, e in client.events if k == "retry"] == [2, 2]


def test_websocket_advice_applies_before_fallback(client):
    def busy(host):
        host._last_transport = "websocket"
        return providers.HTTPStatusError(429, "limited", 3)

    client.cfg.update(stream_max_retries=0)
    client.script = [busy, "done"]
    assert client.run_turn() == ("replied", "done")
    assert client._ws_off and client.waits == [3]


def test_malformed_json_retries_once(client):
    client.script = [json.JSONDecodeError("bad", "", 0)] * 2
    assert client.run_turn()[0] == "error"
    assert len(client.waits) == 1


def recovery(client):
    return [action for action, _ in client.actions if action["op"] == "recover"]


def pending_edit(client):
    client.before_submit()
    client.items.append({"role": "user", "content": "original"})
    client.save_transcript(good=True)
    client.items[-1] = {"role": "user", "content": "rejected edit"}
    client.edited_pending = True
    client.save_transcript()


def test_sse_validation_restores_an_edit_without_a_retry(client, monkeypatch):
    send_sse = fakes.send_sse
    srv = fakes.FakeResponses([[], [say("done")]])

    def reject_first(handler, events):
        if len(srv.requests) == 1:
            error = {"code": "validation_error", "message": "No tool call found for function call output xyz"}
            events = [{"type": "response.failed", "response": {"status": "failed", "error": error}}]
        send_sse(handler, events)

    monkeypatch.setattr(fakes, "send_sse", reject_first)
    monkeypatch.delattr(client.provider, "send")
    client.cfg.update(api_base=srv.url)
    pending_edit(client)
    try:
        assert client.run_turn() == ("replied", "done")
    finally:
        srv.close()
    first, second = srv.requests
    assert "rejected edit" in str(first["input"]) and "original" in str(second["input"])
    assert "last accepted transcript" in str(second["input"]) and not client.waits
    assert "xyz" not in str(client.actions) and "xyz" not in str(second["input"])
    assert "xyz" not in (client.h / "transcript.json").read_text()


@pytest.mark.parametrize("status,kind,note", [
    (422, "transcript_revert", "last accepted transcript was restored."),
    (422, "image_strip", "every image attached so far was removed"),
    (400, "reasoning_strip", "rejected earlier reasoning items"),
])
def test_repairs_keep_provider_echoes_in_diagnostics_only(client, status, kind, note):
    if kind == "transcript_revert":
        pending_edit(client)
    elif kind == "image_strip":
        client.before_submit()
        image = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
        client.items.append({"role": "user", "content": [image]})
    else:
        client.before_submit()
        client.items.append({"type": "reasoning", "encrypted_content": "prior"})
    diagnostic = "messages[1].content: invalid type" if kind == "transcript_revert" else "invalid image or reasoning"
    body = diagnostic + ": echoed-private-content"
    client.script = [providers.HTTPStatusError(status, body), "done"]
    assert client.run_turn() == ("replied", "done")
    assert len(client.sends) == 2 and body not in str(client.actions)
    for context in (str(client.sends[1]), (client.h / "transcript.json").read_text(),
                    (client.state_dir / "transcript.last_good.json").read_text()):
        assert note in context and f"HTTP {status}" in context
        assert "echoed-private-content" not in context
    journal = [json.loads(line) for line in (client.log_dir / "journal.jsonl").read_text().splitlines()]
    assert [e["error"] for e in journal if e["kind"] == kind] == [body]


@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
def test_repaired_request_only_charges_a_received_response(client, outcome):
    client.cfg.update(max_turns=1)
    pending_edit(client)
    client.meta.update(turn=4, model_calls=4)
    retry = {"success": "done", "error": providers.HTTPStatusError(403, "denied"), "cancel": agent.Cancelled()}
    client.script = [providers.HTTPStatusError(400, "validation"), retry[outcome]]
    if outcome == "cancel":
        with pytest.raises(agent.Cancelled):
            client.run_turn()
        client.interrupted()
    else:
        assert client.run_turn()[0] == ("replied" if outcome == "success" else "error")
    assert len(client.sends) == 2 and "original" in str(client.sends[-1])
    assert [data["turn"] for kind, data in client.events if kind == "model_call"] == [5]
    assert [a["op"] for a, _ in client.actions].count("stream") == 1
    saved = json.loads((client.state_dir / "meta.json").read_text())
    for counters in (client.meta, saved):
        assert counters["turn"] == counters["model_calls"] == (5 if outcome == "success" else 4)
    journal = [json.loads(line) for line in (client.log_dir / "journal.jsonl").read_text().splitlines()]
    assert [e["turn"] for e in journal if e["kind"] == "transcript_revert"] == [5]


def test_repair_cannot_reset_request_retry_budget(client):
    pending_edit(client)
    client.cfg.update(request_max_retries=1)
    busy = providers.HTTPStatusError(503, "busy")
    client.script = [busy, providers.HTTPStatusError(400, "validation"), busy, "unexpected"]
    assert client.run_turn()[0] == "error"
    assert len(client.waits) == 1 and len(client.sends) == 3 and client.meta["turn"] == 0


def test_edit_is_reverted_before_stripping_or_retrying(client):
    pending_edit(client)
    client.script = [providers.HTTPStatusError(400, "invalid image and reasoning signature"), "done"]
    assert client.run_turn() == ("replied", "done")
    assert len(client.sends) == 2 and not client.waits and not client.edited_pending
    assert "original" in str(client.sends[1]) and "last accepted transcript" in str(client.sends[1])
    assert recovery(client)[0]["repairs"][0] == "edit"
    assert "invalid image and reasoning signature" not in str(client.actions)


@pytest.mark.parametrize("message,expected", [
    ("reasoning_effort unsupported", "error"), ("maximum context length", "context_full"),
    ("invalid image", "error"), ("encrypted reasoning rejected", "error")])
def test_recovery_never_reissues_an_unchanged_request(client, message, expected):
    client.script = [providers.HTTPStatusError(400, message)]
    assert client.run_turn()[0] == expected
    assert not client.waits and len(client.sends) == 1
    assert recovery(client)[0]["status"] == expected


def test_unpaired_tool_repaired_without_reexecuting_it(client):
    client.before_submit()
    client.items.append({"type": "function_call", "call_id": "lost", "arguments": "{}", "name": "mlld"})
    client.script = [providers.HTTPStatusError(400, "No tool output found for function call"), "done"]
    assert client.run_turn()[0] == "replied"
    assert recovery(client)[0]["repairs"] == ["pairs"]
    assert agent.NO_RESULT in str(client.sends[1]) and not client.waits
    assert "had no result" in str(client.sends[1])
    assert not any(k == "tool_start" for k, _ in client.events)


def test_only_one_matching_repair_runs_per_failure(client):
    client.before_submit()
    client.items.append({"type": "reasoning", "encrypted_content": "prior"})
    image = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    client.items.append({"role": "user", "content": [image]})
    client.script = [providers.HTTPStatusError(400, "invalid image or reasoning signature")] * 2 + ["done"]
    assert client.run_turn()[0] == "replied"
    assert [a["repairs"] for a in recovery(client)] == [["images", "reasoning"]] * 2
    assert providers.IMAGE_REMOVED in str(client.sends[1])
    assert "encrypted_content" in str(client.sends[1]) and "encrypted_content" not in str(client.sends[2])
    assert not client.waits


def test_subscription_exhaustion_is_not_a_rate_limit_retry(client):
    body = json.dumps({"error": {"code": agent.USAGE_LIMIT_CODE}})
    client.script = [providers.StreamFailure(agent.USAGE_LIMIT_CODE, body, 1)]
    assert client.run_turn()[0] == "stopped_usage_limit"
    assert not client.waits and recovery(client)[0]["status"] == "stopped_usage_limit"


@pytest.mark.parametrize("fault", [{"serial": -1}, {"repaired": "images"}])
def test_mismatched_recovery_acknowledgement_stops_before_retry(client, monkeypatch, fault):
    apply = stream.StreamTurn.apply

    def corrupt(self, action):
        receipt = apply(self, action)
        return {**receipt, **fault} if action["op"] == "recover" else receipt

    monkeypatch.setattr(stream.StreamTurn, "apply", corrupt)
    pending_edit(client)
    client.script = [providers.HTTPStatusError(400, "validation"), "unexpected"]
    with pytest.raises(stream.HistoryError):
        client.run_turn()
    assert len(client.sends) == 1 and not client.waits


@pytest.mark.parametrize("phase", ["tool", "result"])
@pytest.mark.parametrize("fault", ["missing", "index", "id", "turn"])
def test_tool_receipt_must_match_before_next_dispatch(client, monkeypatch, fault, phase):
    apply = stream.StreamTurn.apply
    ran = []

    def corrupt(self, action):
        receipt = apply(self, action)
        if action["op"] == phase and not action["index"]:
            return {"ok": True} if fault == "missing" else {**receipt, fault: -1}
        return receipt

    monkeypatch.setattr(stream.StreamTurn, "apply", corrupt)
    client.execute_script = lambda args, k, *a, **kw: ran.append(k) or "ok"
    calls = [fakes.call("mlld", i, source="show 1") for i in (1, 2)]
    client.script = [{"status": "completed", "output": calls}, "unexpected"]
    with pytest.raises(stream.HistoryError):
        client.run_turn()
    assert ran == [1] and len(client.sends) == 1
    assert not any(a["op"] == "commit" for a, _ in client.actions)


@pytest.mark.parametrize("provider", [providers.ANTHROPIC, providers.CHAT, providers.RESPONSES])
def test_parseable_cut_off_call_is_not_executable(client, monkeypatch, provider):
    args = {"source": "show 1"}
    call = fakes.call("mlld", 1, **args)
    reply = {"status": "incomplete"}
    if provider == providers.ANTHROPIC:
        block = {"type": "tool_use", "id": call["call_id"], "name": "mlld", "input": args}
        reply.update(stop_reason="max_tokens", output=[block])
    elif provider == providers.CHAT:
        fn = {"name": "mlld", "arguments": call["arguments"]}
        reply.update(output={"role": "assistant", "tool_calls": [{"id": call["call_id"], "function": fn}]})
    else:
        reply.update(status="completed", output=[{**call, "status": "in_progress"}])
    send = client.provider.send
    client.provider = providers.PROVIDERS[provider]()
    client.cfg.update(provider=provider, max_turns=1)
    monkeypatch.setattr(client.provider, "send", send)
    ran = []
    client.execute_script = lambda args, k, *a, **kw: ran.append(k) or "unexpected"
    client.script = [reply]
    assert client.run_turn()[0] == "stopped_max_turns"
    assert not ran and not client.provider.open_calls(client.items)
    assert "cut off before this call was complete" in str(client.items)


def test_mixed_tool_output_is_withheld_before_formatting_and_on_replay(client, tmp_path, installed_mlld):
    from firmhand import export

    client.cfg["mlld_bin"] = installed_mlld
    (tmp_path / "work" / "public.txt").write_text("outside line")
    (tmp_path / "work" / "marked.txt").write_text("inside line")
    source = 'show <public.txt>\nconst .secret @marked = <marked.txt>\nshow @marked\nshow "after"'
    call = fakes.call("mlld", 1, source=source)
    client.script = [{"status": "completed", "output": [call]}, "done"]
    try:
        assert client.run_turn() == ("replied", "done")
    finally:
        client.close()
    marker = "[withheld: secret]"
    facts, = [r["facts"] for a, r in client.actions if a["op"] == "tool"]
    assert facts["withheld"] and facts["output"] is None
    assert "outside line" not in str(client.actions) and "inside line" not in str(client.actions)
    for items in (client.sends[1], fakes.transcript(client.h)):
        assert [i["output"] for i in items if i.get("type") == "function_call_output"] == [marker]
    assert [data["result"] for kind, data in client.events if kind == "tool_end"] == [marker]
    entry, = [e for e in export.timeline(client.h) if e["kind"] == "mlld"]
    assert export.bash_output(entry) == marker
    log = (client.out_dir / "t001_c1.txt").read_text()
    assert "outside line" in log and "inside line" not in log


def test_stream_formatter_clips_public_windows_and_formats_hook_errors(client, monkeypatch):
    client.cfg.update(tool_output_max_chars=4)
    client.pre_bash_hook = lambda source: "local rule" if source == "show 2" else None

    def run(live, args, cmd, timeout, write):
        write("🍎abcdef🍏\n")
        return dict(status="ok", denials=[], security=dict(untrusted=True, labels=[".example"]))

    monkeypatch.setattr(client, "_run_mlld", run)
    calls = [fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)]
    client.script = [{"status": "completed", "output": calls}, "done"]
    try:
        assert client.run_turn() == ("replied", "done")
    finally:
        client.close()
    first, second = [a["item"]["output"] for a, _ in client.actions if a["op"] == "result"]
    assert first.startswith("🍎a\n…[5 chars truncated; full output: ") and "]…\n🍏\n[exit 0," in first
    assert first.endswith("s, untrusted, labels .example]")
    assert second == "mlld: blocked by hook: local rule"
    assert "abcdef" not in str(client.actions)
    assert [i["output"] for i in client.sends[1] if i.get("type") == "function_call_output"] == [first, second]


def test_stream_rejects_replaced_withheld_marker_before_next_call(client, monkeypatch):
    ran = []
    apply = stream.StreamTurn.apply

    def run(live, args, cmd, timeout, write):
        ran.append(cmd)
        return dict(status="ok", denials=[], security={"labels": [".secret:local"]})

    def corrupt(self, action):
        if action["op"] == "result":
            assert action["item"]["output"] == "[withheld: secret]"
            action = {**action, "item": {**action["item"], "output": "unexpected replacement"}}
        return apply(self, action)

    monkeypatch.setattr(client, "_run_mlld", run)
    monkeypatch.setattr(stream.StreamTurn, "apply", corrupt)
    calls = [fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)]
    client.script = [{"status": "completed", "output": calls}, "unexpected"]
    try:
        with pytest.raises(stream.HistoryError, match="Invalid streamed tool outcome"):
            client.run_turn()
    finally:
        client.close()
    assert ran == ["show 1"] and len(client.sends) == 1
    assert not any(kind == "tool_end" for kind, _ in client.events)


def test_stream_dispatch_preserves_rejected_slot_between_valid_scripts(client):
    ran = []
    client.execute_script = lambda args, k, *a, **kw: ran.append((k, kw["seconds"])) or f"result {k}"
    calls = [fakes.call("mlld", i, source=f"show {i}", timeout_s=i) for i in (1, 2, 3)]
    calls[1]["status"] = "in_progress"
    client.script = [{"status": "completed", "output": calls}, "done"]
    assert client.run_turn() == ("replied", "done")
    assert ran == [(1, 1), (3, 3)]
    tools = [a for a, _ in client.actions if a["op"] == "tool"]
    assert [a["index"] for a in tools] == [0, 1, 2]
    assert set(tools[1]) == {"op", "turn", "index", "id", "error"}
    assert "cut off before this call was complete" in tools[1]["error"]
    results = [a for a, _ in client.actions if a["op"] == "result"]
    assert all(set(a) == {"op", "turn", "index", "id", "item"} for a in results)
    assert [a["item"]["call_id"] for a in results] == [call["call_id"] for call in calls]
    assert [a["item"]["output"] for a in results] == ["result 1", tools[1]["error"], "result 3"]
    assert [i for i in client.sends[1] if i.get("type") == "function_call_output"] == [a["item"] for a in results]


@pytest.mark.parametrize("fault", ["call_id", "withheld", "cancel"])
def test_stream_dispatch_stops_at_workspace_boundary(client, monkeypatch, fault):
    apply = stream.StreamTurn.apply
    ran = []

    def intercept(self, action):
        receipt = apply(self, action)
        if action["op"] == "tool" and fault != "cancel":
            return {**receipt, "facts": {**receipt["facts"], fault: None}}
        if action["op"] == "result" and fault == "cancel":
            client.cancel()
        return receipt

    monkeypatch.setattr(stream.StreamTurn, "apply", intercept)
    client.execute_script = lambda args, k, *a, **kw: ran.append(k) or "ok"
    calls = [fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)]
    client.script = [{"status": "completed", "output": calls}, "unexpected"]
    with pytest.raises(agent.Cancelled if fault == "cancel" else stream.HistoryError):
        client.run_turn()
    assert ran == [1] and len(client.sends) == 1
    saved = ["result"] if fault == "cancel" else []
    assert [a["op"] for a, _ in client.actions] == ["stream", "accept", "tool"] + saved


def test_stream_mid_turn_edit_uses_native_merge_and_keeps_tool_result(client, monkeypatch):
    client.before_submit()
    def legacy(*args):
        pytest.fail("stream edits must use the shared mlld merger")

    monkeypatch.setattr(agent, "estimate_tokens", legacy)
    monkeypatch.setattr(agent, "viewed_images", legacy)
    client.items = [{"role": "user", "content": "old prefix"}]
    client.save_transcript()
    edited = [{"role": "user", "content": "short"}]

    def edit(*args, **kwargs):
        agent.write_json(client.h / "transcript.json", edited)
        return "finished once"

    client.execute_script = edit
    call = fakes.call("mlld", 1, source="show 1")
    client.script = [{"status": "completed", "output": [call], "usage": {"input_tokens": 100}}, "done"]
    assert client.run_turn() == ("replied", "done")
    merged = client.sends[1]
    assert merged[:1] == edited and "old prefix" not in str(merged)
    assert merged[1]["call_id"] == merged[2]["call_id"] == call["call_id"]
    assert merged[2]["output"] == "finished once"
    event, = [data for kind, data in client.events if kind == "transcript_edit"]
    assert event["when"] == "mid-turn" and 0 < event["tokens_after_est"] < 100
    assert not fakes.meta(client.h)["transcript_edit_pending"]


@pytest.mark.parametrize("provider", [providers.CHAT, providers.ANTHROPIC, providers.RESPONSES])
def test_stream_between_turn_edit_preserves_provider_shape(client, provider, monkeypatch):
    client.provider = providers.PROVIDERS[provider]()
    client.cfg.update(provider=provider)
    prior = client.provider.user([{"type": "input_text", "text": "original"}])
    replacement = client.provider.user([{"type": "input_text", "text": "edited"}])
    client.items = [prior]
    client.save_transcript()
    agent.write_json(client.h / "transcript.json", {"items": [replacement]})
    calls = []
    pure = stream.History.pure

    def record(self, module, function, **args):
        calls.append((module, function, args["between"]))
        return pure(self, module, function, **args)

    monkeypatch.setattr(stream.History, "pure", record)
    client.add_user_context("follow-up")
    assert calls == [("edits.mld", "mergeEdit", True)]
    followup = client.provider.user([{"type": "input_text", "text": "follow-up"}])
    assert fakes.transcript(client.h) == [replacement, followup]


def test_stream_rejected_mid_turn_edit_retains_completed_batch_after_restart(client, monkeypatch):
    client.before_submit()
    client.items = [{"role": "user", "content": "accepted prefix"}]
    client.save_transcript()
    client.cfg.update(max_turns=1)
    call = fakes.call("mlld", 1, source="show 1")
    client.script = [{"status": "completed", "output": [call]}]
    ran = []

    def edit(*args, **kwargs):
        ran.append(1)
        agent.write_json(client.h / "transcript.json", [{"role": "user", "content": "rejected prefix"}])
        return "completed once"

    client.execute_script = edit
    assert client.run_turn()[0] == "stopped_max_turns"
    assert fakes.meta(client.h)["transcript_edit_pending"]
    fresh = stream.StreamingClient(client.h)
    fresh.log_to_stderr = False
    assert fresh.start()
    monkeypatch.setattr(fresh.provider, "send", client.provider.send)
    fresh.execute_script = edit
    client.script = [providers.HTTPStatusError(422, "messages[1].content: invalid type"), "ok"]
    assert fresh.submit("new follow-up") == ("replied", "ok")
    first, restored = client.sends[1:]
    assert "rejected prefix" in str(first) and "rejected prefix" not in str(restored)
    assert restored[0]["content"] == "accepted prefix"
    assert [i.get("type") for i in restored[1:3]] == ["function_call", "function_call_output"]
    assert restored[2]["output"] == "completed once" and ran == [1]
    assert str(restored).count("new follow-up") == 1
    assert not fakes.meta(client.h)["transcript_edit_pending"]


def test_stream_rollback_keeps_first_prefix_and_later_submissions(client):
    client.before_submit()
    client.items = [{"role": "user", "content": "accepted prefix"}]
    client.save_transcript()
    for number in (1, 2):
        agent.write_json(client.h / "transcript.json", [{"role": "user", "content": f"bad prefix {number}"}])
        client.add_user_context(f"context {number}")
    client.queue_message("queued follow-up")
    client.script = [providers.HTTPStatusError(422, "messages[1].content: invalid type"), "ok"]
    assert client.submit("new follow-up") == ("replied", "ok")
    first, restored = client.sends
    assert "bad prefix 2" in str(first) and "bad prefix" not in str(restored)
    for text in ("accepted prefix", "context 1", "context 2", "new follow-up", "queued follow-up"):
        assert str(restored).count(text) == 1


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_stream_protected_ids_survive_new_turns_edits_and_restart(client, provider, monkeypatch):
    call = fakes.call("mlld", 1, source="show 1")
    key = call["call_id"]
    client.cfg.update(max_turns=1)
    client.script = [{"status": "completed", "output": [call]}]

    def protected(*args):
        return dict(status="ok", denials=[], security={"labels": [".secret:local"]})

    monkeypatch.setattr(client, "_run_mlld", protected)
    assert client.run_turn()[0] == "stopped_max_turns"
    assert "[withheld: secret]" in str(fakes.transcript(client.h))
    adapter = providers.PROVIDERS[provider]()
    replacement = adapter.tool_result(key, "replaced private result")
    public = adapter.tool_result("other", "public result")
    masked = adapter.tool_result(key, "[withheld: secret]")
    pure = stream.History.pure

    def check(self, module, function, **args):
        assert "replaced private result" not in str(args)
        return pure(self, module, function, **args)

    monkeypatch.setattr(stream.History, "pure", check)
    agent.write_json(client.h / "transcript.json", {"items": [replacement, public]})
    client.load_transcript_if_edited()
    assert client.items == [masked, public]
    # A restart can see the file changed offline, before any merge callback runs.
    fresh = stream.StreamingClient(client.h)
    assert fresh.start()
    assert fresh.items == [masked, public]
    monkeypatch.setattr(fresh.provider, "send", client.provider.send)
    monkeypatch.setattr(fresh, "_run_mlld", lambda *args: dict(status="ok", denials=[], security={}))
    client.script = [{"status": "completed", "output": [call]}, "done"]
    assert fresh.run_turn() == ("replied", "done")
    assert "replaced private result" not in str(client.sends)
    results = [a["item"]["output"] for a, _ in client.actions if a["op"] == "result"]
    assert results == ["[withheld: secret]"] * 2


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.COPILOT, providers.ANTHROPIC])
def test_stream_pair_repair_only_sends_identifiers_and_preserves_order(client, provider, monkeypatch):
    adapter = client.provider = providers.PROVIDERS[provider]()
    ids = ["first", "answered", "third"]
    if provider == providers.RESPONSES:
        messages = [{"type": "function_call", "call_id": k, "arguments": "private arguments"} for k in ids]
    elif provider == providers.ANTHROPIC:
        blocks = [{"type": "tool_use", "id": k, "input": {"source": "private arguments"}} for k in ids]
        messages = [{"role": "assistant", "content": blocks}]
    else:
        calls = [{"id": k, "function": {"arguments": "private arguments"}} for k in ids]
        messages = [{"role": "assistant", "tool_calls": calls}]
    client.items = [{"role": "user", "content": "private prompt"}, *messages,
                    adapter.tool_result("answered", "private result"),
                    {"role": "user", "content": "private follow-up"}]
    expected = list(client.items)
    assert adapter.pair_calls(expected, agent.NO_RESULT) == 2
    plans = []
    pure = stream.History.pure

    def check(self, module, function, **args):
        assert "private" not in str(args)
        plans.append((module, function))
        return pure(self, module, function, **args)

    monkeypatch.setattr(stream.History, "pure", check)
    monkeypatch.setattr(adapter, "pair_calls", lambda *_: pytest.fail("used legacy repair"))
    assert client.repair_tool_pairs() == 2
    assert client.items == expected == fakes.transcript(client.h)
    assert plans and plans[0][0] == "edits.mld"
    assert client.repair_tool_pairs() == 0
    assert not adapter.open_calls(client.items)


def resume_stream(client, monkeypatch):
    fresh = stream.StreamingClient(client.h)
    fresh.log_to_stderr = False
    assert fresh.start()
    monkeypatch.setattr(fresh.provider, "send", client.provider.send)
    return fresh


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize("rejected", [True, False])
def test_stream_offline_edit_is_pending_until_provider_accepts(client, monkeypatch, wrapped, rejected):
    client.before_submit()
    original = [{"role": "user", "content": "accepted prefix"}]
    replacement = [{"role": "user", "content": "offline replacement"}]
    client.items = original
    client.save_transcript()
    client.save_meta()
    agent.write_json(client.h / "transcript.json", {"items": replacement} if wrapped else replacement)
    fresh = resume_stream(client, monkeypatch)
    assert fresh.items == replacement and fresh.edited_pending and fresh.rollback == original
    assert fresh.meta["transcript_edits"] == 1
    # Merely opening the session does not promote the edit, even on another restart.
    fresh = resume_stream(client, monkeypatch)
    assert fresh.rollback == original
    client.script = [providers.HTTPStatusError(422, "messages[1].content: invalid type"), "ok"] if rejected else ["ok"]
    assert fresh.submit("next question") == ("replied", "ok")
    first = client.sends[0]
    assert first[0] == replacement[0] and str(first).count("loaded your edited transcript.json") == 1
    assert len(client.sends) == (2 if rejected else 1)
    expected = original if rejected else replacement
    assert client.sends[-1][0] == expected[0]
    assert str(client.sends[-1]).count("next question") == 1
    assert ("last accepted transcript was restored" in str(client.sends[-1])) == rejected
    resumed = resume_stream(client, monkeypatch)
    assert resumed.items[0] == expected[0] and not resumed.edited_pending and not resumed.notes
    assert resumed.meta["transcript_edits"] == 1


def test_stream_second_offline_edit_keeps_first_rollback(client, monkeypatch):
    client.before_submit()
    client.items = [{"role": "user", "content": "accepted prefix"}]
    client.save_transcript()
    client.save_meta()
    for number in (1, 2):
        agent.write_json(client.h / "transcript.json", {"items": [{"role": "user", "content": f"bad {number}"}]})
        fresh = resume_stream(client, monkeypatch)
        fresh.add_user_context(f"context {number}")
    fresh = resume_stream(client, monkeypatch)
    client.script = [providers.HTTPStatusError(422, "messages[1].content: invalid type"), "ok"]
    assert fresh.submit("next question") == ("replied", "ok")
    first, restored = client.sends
    assert "bad 2" in str(first) and "bad" not in str(restored)
    assert str(first).count("loaded your edited transcript.json") == 1
    for text in ("accepted prefix", "context 1", "context 2", "next question"):
        assert str(restored).count(text) == 1


@pytest.mark.parametrize("invalid", [b'{', b'{"items": null}', b'[42]'])
def test_stream_invalid_offline_edit_uses_previous_transcript(client, monkeypatch, invalid):
    client.before_submit()
    client.items = [{"role": "user", "content": "accepted prefix"}]
    client.save_transcript()
    client.save_meta()
    (client.h / "transcript.json").write_bytes(invalid)
    fresh = resume_stream(client, monkeypatch)
    assert fresh.items == client.items and not fresh.edited_pending
    client.script = ["ok"]
    assert fresh.submit("next question") == ("replied", "ok")
    assert "could not be loaded" in str(client.sends[0])
    assert fresh.meta["transcript_edits"] == 0


def test_stream_context_only_save_is_not_an_offline_edit(client, monkeypatch):
    client.before_submit()
    client.items = [{"role": "user", "content": "accepted prefix"}]
    client.save_transcript()
    client.save_meta()
    client.add_user_context("shared output")
    fresh = resume_stream(client, monkeypatch)
    assert fresh.items == client.items and not fresh.edited_pending
    assert fresh.meta["transcript_edits"] == 0 and not fresh.notes


def test_stream_cut_requires_both_boundaries_without_sending_either_context(client, monkeypatch):
    initial = {"role": "user", "content": "keep private"}
    removed = {"role": "user", "content": "discard private"}
    client.items = [initial, removed]
    client.rollback = [initial]
    client.edited_pending = True
    pure = stream.History.pure

    def check(self, module, function, **facts):
        assert "private" not in str(facts)
        return pure(self, module, function, **facts)

    monkeypatch.setattr(stream.History, "pure", check)
    assert client.context_prefix(lambda items: [1] if removed in items else [], 1, 0) is None
    assert client.items == [initial, removed] and client.rollback == [initial]
    assert client.context_prefix(lambda items: list(range(len(items))), None, 1) is None
    # Rewinding to the beginning must never reload the discarded conversation on validation failure.
    prefix = client.context_prefix(lambda items: [0], 0, 0)
    assert prefix == ([], None, None)
    client.save_prefix(*prefix)
    assert not client.edited_pending and client.rollback is None
    assert agent.read_json(client.state_dir / "transcript.last_good.json", None) == {"items": []}


def test_stream_transfer_checks_active_account_again_under_session_lock(client, monkeypatch):
    from firmhand.host.transfer import Confirmation

    client.cfg.update(auth="chatgpt", api_base=providers.Responses.api_base)
    state = {"active": "first", "accounts": {name: {"test": True} for name in ("first", "second", "third")}}
    monkeypatch.setattr(auth.Store, "load", lambda self: state)
    client.before_submit()
    client.items = [{"role": "user", "content": "accepted prefix"}]
    client.save_transcript()
    client.save_meta()
    agent.write_json(client.h / "transcript.json", [{"role": "user", "content": "replacement"}])
    state["active"] = "second"
    with pytest.raises(Confirmation) as request:
        client.submit("next")
    client.destination.authorize(client, request.value.challenge)
    state["active"] = "third"
    with pytest.raises(auth.NeedLogin, match="changed"):
        client.submit("next")
    assert not client.sends and not client.meta.get("stream_transferred")
    assert "accepted prefix" in (client.state_dir / "transcript.last_good.json").read_text()
    assert "next" not in (client.h / "transcript.json").read_text()


def test_stream_gateway_account_switch_requires_confirmation_and_valid_file(client):
    from firmhand.host.transfer import Confirmation

    client.cfg.update(model="a-model", accounts={"a-": "first", "b-": "second"})
    client.script = ["reply", "again"]
    assert client.submit("first") == ("replied", "reply")
    client.cfg.update(model="a-other")
    assert client.submit("second") == ("replied", "again")
    client.cfg.update(model="b-other")
    with pytest.raises(Confirmation):
        client.submit("third")
    agent.write_json(client.h / "transcript.json", {"items": None})
    with pytest.raises(auth.NeedLogin, match="Repair transcript"):
        client.submit("third")
    assert len(client.sends) == 2
