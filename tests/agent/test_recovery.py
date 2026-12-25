import json
import secrets
import time
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import chat, history_events, replay_screen, terminal_client


def test_empty_retries_preserve_history_and_reset_after_tool(launch, tmp_path, monkeypatch):
    server, _ = launch
    tool = Mock(return_value="finished")
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    sleeps = []
    real_sleep = time.sleep

    def sleep(seconds):
        if seconds == 0.2:
            sleeps.append(seconds)
        real_sleep(seconds)

    monkeypatch.setattr(run.time, "sleep", sleep)
    server.script = [[], [fakes.say("  ")], [fakes.call("mlld", 1, source="show 1")], [], [], [fakes.say("Done.")]]
    assert run.main() == 0
    tool.assert_called_once()
    assert len(server.requests) == 6
    assert len(sleeps) == 4
    for offset in (0, 3):
        first, second, third = server.requests[offset:offset + 3]
        assert first == second == third
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["model_calls"] == 6 and meta["output_tokens"] == 300
    items = fakes.transcript(directory)
    assert [i["id"] for i in items if i["type"] == "reasoning"] == ["rs2", "rs5"]
    assert len(fakes.developer_texts(items)) == 2
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    assert [row["text"] for row in rows if row["kind"] == "assistant"] == ["Done."]


def test_three_empty_replies_stop_and_keep_new_user_message(launch, tmp_path):
    server, _ = launch
    extra = {"role": "user", "type": "message", "content": [{"type": "input_text", "text": "Another note."}]}
    server.script = [[extra], [], [], [fakes.say("Not reached.")]]
    assert run.main() == 1
    assert len(server.requests) == 3
    assert server.requests[1]["input"] == server.requests[0]["input"] + [extra]
    assert server.requests[2] == server.requests[1]
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.transcript(directory) == server.requests[1]["input"]
    assert "3 consecutive responses" in fakes.meta(directory)["finish_summary"]


def test_http_latency_measured_locally(launch, tmp_path, monkeypatch):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        frames = list(events)
        frames[-1]["response"]["_latency_s"] = 9999
        time.sleep(0.15)
        original(handler, frames)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("Ready.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    latency = fakes.meta(directory)["model_latency_s"]
    assert 0.1 <= latency < 9999
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    assert [row["latency_s"] for row in rows if row["kind"] == "model_call"] == [latency]


@pytest.mark.parametrize("kind, expected", [
    ("http", "subscription usage limit"),
    ("failed", "context window"),
    ("error", "rate limit"),
    ("unknown", "HTTP 503"),
    ("spoofed", "provider reported a failed response"),
    ("known", "invalid_prompt"),
    ("unrecognized", "provider reported a failed response"),
])
def test_provider_errors_are_sanitized(launch, tmp_path, monkeypatch, capsys, kind, expected):
    server, _ = launch
    original = fakes.send_sse
    marker = "untrusted provider detail"

    def send(handler, events):
        if kind == "http":
            error = {"type": run.agent.USAGE_LIMIT_CODE, "message": marker}
            return fakes.send_json(handler, 429, {"error": error})
        if kind == "unknown":
            return fakes.send_json(handler, 503, {"error": {"code": marker}}, {"Retry-After": "0"})
        if kind == "spoofed":
            return fakes.send_json(handler, 200, {"status": "http_error", "http": marker, "code": marker})
        frames = list(events)
        if kind in ("failed", "known", "unrecognized"):
            code = {"failed": "context_length_exceeded", "known": "invalid_prompt"}.get(kind, marker)
            error = {"code": code, "message": marker}
            frames[-1] = {"type": "response.failed", "response": {"error": error}}
        else:
            frames[-1] = {"type": "error", "code": "rate_limit_exceeded", "message": marker, "retry_after_ms": 0}
        original(handler, frames)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    execute = Mock(side_effect=AssertionError("ran a tool from a failed response"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    assert run.main() == 1
    execute.assert_not_called()
    assert len(server.requests) == {"unknown": 5, "error": 6}.get(kind, 1)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert expected in fakes.meta(directory)["finish_summary"]
    out, err = capsys.readouterr()
    assert marker not in out + err
    assert all(marker.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())


def reject_request(server, monkeypatch, at, status, error):
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) != at:
            return original(handler, events)
        if status == "response.failed":
            return original(handler, [{"type": status, "response": {"error": error}}])
        if status == "error":
            return original(handler, [{"type": status, **error}])
        return fakes.send_json(handler, status, {"error": error})

    monkeypatch.setattr(fakes, "send_sse", send)


@pytest.mark.parametrize("status", [400, 422, "response.failed", "error"])
def test_rejected_edit_restores_completed_tool_batch(launch, tmp_path, monkeypatch, status):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]
    pure = run.History.pure
    plans = []

    def record(self, module, function, **args):
        plans.append(function)
        return pure(self, module, function, **args)

    monkeypatch.setattr(run.History, "pure", record)
    marker = "never echo diagnostics"
    detail = ("messages[3].content: unknown variant" if status == 422 else
              "No tool call found for function call output with call_id orphan.")
    reject_request(server, monkeypatch, 2, status, {"code": "validation_error", "message": detail + " " + marker})
    calls = []

    def edit(self, args, number):
        calls.append(number)
        orphan = {"type": "function_call_output", "call_id": "orphan", "output": "bad edit"}
        (self.host.h / "transcript.json").write_text(json.dumps([orphan]))
        return "tool ran once"

    monkeypatch.setattr(run.Driver, "tool_mlld", edit)
    assert run.main() == 0
    first, bad, fixed = [request["input"] for request in server.requests]
    assert plans.count("mergeEdit") == plans.count("repairPlan") == 1
    assert "editTransition" not in plans
    assert bad[0]["call_id"] == "orphan"
    assert fixed[0] == first[0] and "orphan" not in json.dumps(fixed)
    assert calls == [1] and json.dumps(fixed).count("tool ran once") == 1
    assert "last accepted transcript was restored" in json.dumps(fixed)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["model_calls"] == 2 and fakes.meta(directory)["input_tokens"] == 2002
    assert not fakes.meta(directory)["transcript_edit_pending"]
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert "orphan" not in json.dumps(fakes.transcript(directory))
    assert all(marker.encode() not in p.read_bytes() for p in directory.rglob("*") if p.is_file())


@pytest.mark.parametrize("status", [400, 422, "response.failed", "error"])
def test_rejected_image_retry_preserves_text_and_tape(launch, tmp_path, monkeypatch, status):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]
    reject_request(server, monkeypatch, 2, status, {"code": "unknown_error",
                                                   "message": "input_image image_url normalization error"})

    def edit(self, args, number):
        items = fakes.transcript(self.host.h)
        items[0]["content"].append(run.agent.image_part(b"GIF89areject"))
        (self.host.h / "transcript.json").write_text(json.dumps(items))
        return "done"

    monkeypatch.setattr(run.Driver, "tool_mlld", edit)
    assert run.main() == 0
    first, bad, fixed = [request["input"] for request in server.requests]
    assert "input_image" in json.dumps(bad) and "image_url" not in json.dumps(fixed)
    assert fixed[0]["content"][0] == first[0]["content"][0]
    if status == 400:
        assert "last accepted transcript was restored" in json.dumps(fixed)
    else:
        assert fixed[0]["content"][1]["text"] == run.providers.IMAGE_REMOVED
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert "input_image" not in json.dumps(fakes.transcript(directory))


@pytest.mark.parametrize("transfer", [False, True, "gateway"])
@pytest.mark.parametrize("edit_again", [False, True])
def test_pending_rollback_survives_restart_but_not_transfer(launch, tmp_path, monkeypatch, transfer, edit_again):
    server, store = launch
    monkeypatch.setitem(run.agent.DEFAULT_CONFIG, "max_turns", 1)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]

    def configure_gateway(team):
        home = tmp_path / ".firmhand"
        home.mkdir(exist_ok=True)
        gateway = dict(api_base=server.url + "/v1", api_key_env="FIXTURE_KEY", accounts={"gw-": team})
        (home / "config.json").write_text(json.dumps(dict(gateway=gateway, model="gw-test")))

    if transfer == "gateway":
        monkeypatch.setenv("FIXTURE_KEY", secrets.token_urlsafe())
        configure_gateway("old")

    def edit(self, args, number):
        self.tool_security = {"secret": True}
        (self.host.h / "transcript.json").write_text('[{"role":"user","content":"replacement"}]')
        return "secret marker"

    monkeypatch.setattr(run.Driver, "tool_mlld", edit)
    assert run.main() == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert len(server.requests) == 1
    assert "secret marker" not in json.dumps(history_events(directory))
    if edit_again:
        # A second edit must not replace the original fallback with the first unconfirmed edit.
        (directory / "transcript.json").write_text('[{"role":"user","content":"second replacement"}]')
    else:
        (directory / "transcript.json").unlink()
    (directory / ".state" / "transcript.last_good.json").unlink(missing_ok=True)
    reject_request(server, monkeypatch, 2, 400, {"message": "bad history"})
    if transfer == "gateway":
        configure_gateway("new")
    elif transfer:
        store.load.return_value = {"active": "other"}
    args = ["--resume", directory.name, "-p", "Keep this follow-up."]
    if transfer:
        assert run.main([*args, "--allow-account-change"]) == 1
        assert len(server.requests) == 2
        assert "Compute a number" not in json.dumps(server.requests[-1])
    else:
        assert run.main(args) == 0
        assert len(server.requests) == 3
        recovered = json.dumps(server.requests[-1]["input"])
        assert "Compute a number" in recovered and "replacement" not in recovered
        assert recovered.count("Keep this follow-up.") == 1
        assert "secret marker" not in recovered and "[withheld: secret]" in recovered
        assert recovered.count("[harness] turn 1 ") == 1
        restored = replay_screen(directory)
        assert restored["items"] == fakes.transcript(directory) and "rollback" not in restored
    if edit_again:
        assert server.requests[1]["input"][0]["content"] == "second replacement"


def test_clipboard_rejection_does_not_poison_live_followups(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[], [fakes.say("No image.")], [fakes.say("Next reply.")]]
    reject_request(server, monkeypatch, 1, 400, {"code": "invalid_image_url"})
    with terminal_client(setup="from firmhand import inputs; inputs.clipboard_image = lambda: b'GIF89aclip'") as client:
        send, expect = client
        send(b"Review \x16\r")
        expect(b"Retrying without images")
        expect(b"No image.")
        send(b"Continue\r")
        expect(b"Next reply.")
    first, retry, next_turn = server.requests
    assert "image_url" in json.dumps(first["input"])
    for request in (retry, next_turn):
        assert "image_url" not in json.dumps(request["input"])
        assert run.providers.IMAGE_REMOVED in json.dumps(request["input"])
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert fakes.meta(directory)["model_calls"] == 2


@pytest.mark.parametrize("status, message, attempts", [
    (422, "tools[0]: missing field name", 1), (422, "messages[1].content: too long", 1),
    (400, "Unsupported reasoning_effort", 1), (422, "input.2: invalid type", 2),
    (400, "invalid transcript", 2), ("error", "Unsupported service tier", 1),
])
def test_edit_repair_is_bounded_and_specific(launch, tmp_path, monkeypatch, status, message, attempts):
    server, _ = launch
    server.script = [[fakes.say("Original.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    (directory / "transcript.json").write_text("[]")
    original = fakes.send_sse

    def reject(handler, events):
        error = {"code": "validation_error", "message": message}
        if status == "error":
            return original(handler, [{"type": "error", **error}])
        return fakes.send_json(handler, status, {"error": error})

    monkeypatch.setattr(fakes, "send_sse", reject)
    assert run.main(["--resume", directory.name, "-p", "Follow up."]) == 1
    assert len(server.requests) == 1 + attempts
    assert ("Original." in json.dumps(server.requests[-1])) == (attempts == 2)
    assert fakes.meta(directory)["model_calls"] == 1


def test_edit_repair_between_prompts_survives_refresh(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Keep this reply.")], [], [], [fakes.say("Fixed.")], [fakes.say("Finished.")]]
    read = run.read_prompt
    original = fakes.send_sse

    def edit(answer=None):
        if answer == "Keep this reply.":
            directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
            (directory / "transcript.json").write_text('[{"role":"user","content":"invalid edit"}]')
        return read(answer)

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 400, {"error": "history rejected"})
        if len(server.requests) == 3:
            return fakes.send_json(handler, 401, {"error": "expired"})
        return original(handler, events)

    monkeypatch.setattr(run, "read_prompt", edit)
    monkeypatch.setattr(fakes, "send_sse", send)
    assert chat(monkeypatch, "Start.\nKeep this question.\nMore.\n") == 0
    assert len(server.requests) == 5 and store.access_token.call_count == 2
    assert server.requests[2] == server.requests[3]
    for request in server.requests[2:]:
        context = json.dumps(request["input"])
        assert "invalid edit" not in context
        assert context.count("Keep this reply.") == context.count("Keep this question.") == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert fakes.meta(directory)["model_calls"] == 3


def test_image_rejection_stops_without_images(launch, monkeypatch):
    server, _ = launch
    reject_request(server, monkeypatch, 1, "error", {"code": "invalid_image"})
    assert run.main() == 1
    assert len(server.requests) == 1


def test_native_retry_policy(provider_call):
    def retry(function, **args):
        return provider_call(function, module="./retry.mld", **args)

    clock = {"seconds": 784111767, "nanos": 500000}
    assert retry("retryAfter", raw="Sun, 06 Nov 1994 08:49:37 GMT", clock=clock) == pytest.approx(9.9995)
    assert retry("retryAfter", raw="Sun, 06 Nov 1994 08:49:07 GMT", clock=clock) == 0
    assert retry("retryAfter", raw=" 0.125 ", clock=clock) == 0.125
    assert retry("retryAfter", raw="not a date", clock=clock) is None
    cfg = {"request_max_retries": 4, "stream_max_retries": 5}
    failure = {"layer": "request", "status": "failed", "http": 503}
    state = {}
    for n in range(4):
        plan = retry("retryPlan", cfg=cfg, failure=failure, previous=state, clock=clock)
        assert plan["event"]["wait_s"] == pytest.approx(0.2 * 2 ** n)
        state = plan["state"]
    assert retry("retryPlan", cfg=cfg, failure=failure, previous=state, clock=clock) is None
    cfg["retry_budget_s"] = 0.1
    assert retry("retryPlan", cfg=cfg, failure=failure, previous={}, clock=clock) is None
    for message, category in [("invalid certificate", "certificate"), ("policy denied", "policy"),
                              ("other private text", "transport")]:
        error = retry("transportFailure", error={"message": message})
        assert error == {"status": "failed", "category": category}
        with pytest.raises(run.Stop) as exc:
            run.Driver.answer(error)
        assert category in str(exc.value) and message not in str(exc.value)


@pytest.mark.parametrize("failure", ["network", "503", "429", "stream"])
def test_transient_retry_after_tool(launch, tmp_path, monkeypatch, failure):
    server, _ = launch
    original = fakes.send_sse
    execute = Mock(return_value="one result")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    received = []

    def send(handler, events):
        received.append(time.monotonic())
        if len(server.requests) == 2:
            if failure == "network":
                handler.close_connection = True
                return
            if failure == "stream":
                return original(handler, [{"type": "error", "code": "rate_limit_error", "retry_after_ms": 350}])
            return fakes.send_json(handler, int(failure), {}, {"Retry-After": "0.35"})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]
    assert run.main() == 0
    execute.assert_called_once()
    assert len(server.requests) == 3 and server.requests[1] == server.requests[2]
    assert received[2] - received[1] >= (0.17 if failure == "network" else 0.34)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["model_calls"] == meta["turn"] == 2 and meta["input_tokens"] == 2002
    assert meta["tool_calls"] == 1
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert "Recovered." in json.dumps(fakes.transcript(directory))


@pytest.mark.parametrize("case, expected", [("refresh", 3), ("budget", 1), ("cap", 2), ("quota", 1)])
def test_transient_retry_limits(launch, tmp_path, monkeypatch, case, expected):
    server, store = launch
    config = tmp_path / ".firmhand" / "config.json"
    config.parent.mkdir()
    settings = {"request_max_retries": 1} if case in ("refresh", "cap") else {"retry_budget_s": 0.25}
    config.write_text(json.dumps(settings))

    def send(handler, events):
        if case == "refresh" and len(server.requests) == 2:
            return fakes.send_json(handler, 401, {})
        error = {"code": "insufficient_quota"} if case == "quota" else {}
        delay = "2" if case == "budget" else "0"
        return fakes.send_json(handler, 503, {"error": error}, {"Retry-After": delay})

    monkeypatch.setattr(fakes, "send_sse", send)
    assert run.main() == 1
    assert len(server.requests) == expected and all(r == server.requests[0] for r in server.requests)
    assert store.access_token.call_count == (2 if case == "refresh" else 1)
    directory, = (config.parent / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert "HTTP 503" in meta["finish_summary"] and meta["model_calls"] == meta["turn"] == 0


@pytest.mark.parametrize("status, code", [(401, "expired"), (400, "token_expired")])
def test_refresh_retries_only_rejected_request(launch, tmp_path, monkeypatch, status, code):
    server, store = launch
    original = fakes.send_sse
    execute = Mock(return_value="tool result")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, status, {"error": {"code": code}})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Finished.")]]
    assert run.main() == 0
    execute.assert_called_once()
    assert len(server.requests) == 3 and server.requests[1] == server.requests[2]
    assert store.access_token.call_count == 2
    store.access_token.assert_called_with(force_refresh=True)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["turn"] == meta["model_calls"] == 2
    assert meta["input_tokens"] == 2002 and meta["tool_calls"] == 1
    assert len(fakes.developer_texts(fakes.transcript(directory))) == 2


@pytest.mark.parametrize("change", ["repeat", "switch", "blanks", "turn_limit"])
def test_refresh_is_bounded(launch, tmp_path, monkeypatch, change):
    server, store = launch
    original = fakes.send_sse
    if change == "turn_limit":
        monkeypatch.setitem(run.agent.DEFAULT_CONFIG, "max_turns", 1)

    def send(handler, events):
        if change == "switch":
            store.load.return_value = {"active": "another"}
        if change == "blanks" and len(server.requests) != 3:
            return original(handler, events)
        fakes.send_json(handler, 401, {"error": "expired"})

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[], [], [], [], [fakes.say("Not reached")]]
    assert run.main() == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    message = fakes.meta(directory)["finish_summary"]
    if change == "turn_limit":
        assert len(server.requests) == 2 and "firmhand login" in message
    elif change == "blanks":
        assert len(server.requests) == 4 and "3 consecutive responses" in message
    elif change == "repeat":
        assert len(server.requests) == 2 and "firmhand login" in message
    else:
        assert len(server.requests) == 1
        store.access_token.assert_called_once_with()
        if change == "switch":
            assert "login changed" in message


def test_refresh_error_does_not_persist_auth_details(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    marker = "untrusted refresh error"
    store.access_token.side_effect = [store.access_token.side_effect(), run.auth.AuthError(marker)]
    monkeypatch.setattr(fakes, "send_sse", lambda handler, events: fakes.send_json(handler, 401, {}))
    assert run.main() == 1
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "firmhand login" in fakes.meta(directory)["finish_summary"]
    out, err = capsys.readouterr()
    assert marker not in out + err
    assert all(marker.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())


def test_long_tool_chain_has_no_implicit_request_cap(launch, tmp_path, monkeypatch):
    server, _ = launch
    tool = Mock(return_value="done")
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", i, source="show 1")] for i in range(1, 22)] + [[fakes.say("Finished.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert len(server.requests) == fakes.meta(directory)["model_calls"] == 22
    assert tool.call_count == 21
    assert fakes.meta(directory)["finish_summary"] == "Finished."


def test_refresh_before_request_reaches_expiry_margin(launch):
    server, store = launch
    issue = store.access_token.side_effect

    def expiring(**kwargs):
        value = issue(**kwargs)
        if not kwargs:
            account = store.load.return_value["accounts"]["original"]
            account["expires_at"] = time.time() + run.auth.REFRESH_MARGIN_S - 1
        return value

    store.access_token.side_effect = expiring
    server.script = [[fakes.say("OK")]]
    assert run.main() == 0
    assert len(server.requests) == 1 and store.access_token.call_count == 2
    store.access_token.assert_called_with(force_refresh=True)


@pytest.mark.parametrize("code, attempts", [("invalid_request_error", 1), ("invalid_token", 2)])
def test_bad_request_refresh_is_specific_and_bounded(launch, monkeypatch, code, attempts):
    server, store = launch

    def reject(handler, events):
        error = {"code": code, "message": "request quoted token_expired"}
        return fakes.send_json(handler, 400, {"error": error})

    monkeypatch.setattr(fakes, "send_sse", reject)
    assert run.main() == 1
    assert len(server.requests) == store.access_token.call_count == attempts


def test_refresh_reuses_concurrent_login_rotation(launch, monkeypatch):
    server, store = launch
    original = fakes.send_sse

    def reject(handler, events):
        if len(server.requests) == 1:
            store.access_token.side_effect()
            return fakes.send_json(handler, 401, {})
        return original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", reject)
    server.script = [[], [fakes.say("OK")]]
    assert run.main() == 0
    assert store.access_token.call_count == 2
    store.access_token.assert_called_with()
