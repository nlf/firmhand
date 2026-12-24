import json
import secrets
import signal
import uuid
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import history_events


def test_subscription_turn(launch, tmp_path, capsys, monkeypatch):
    server, store = launch
    assert not issubclass(run.Driver, run.agent.Agent)
    monkeypatch.setattr(run.agent, "truncate_middle", Mock(side_effect=AssertionError("Python rendered tool output")))
    monkeypatch.setattr(run.agent.Agent, "__init__", Mock(side_effect=AssertionError("Python agent created")))
    monkeypatch.setattr(run.providers.Responses, "body", Mock(side_effect=AssertionError("Python built a request")))
    monkeypatch.setattr(run.providers.Responses, "digest", Mock(side_effect=AssertionError("Python parsed a reply")))
    monkeypatch.setattr(run.providers.Responses, "tool_result", Mock(side_effect=AssertionError("Python tool result")))
    monkeypatch.setattr(run.providers, "deployment", Mock(side_effect=AssertionError("Python chose deployment")))
    batches = []
    accept = run.Driver.accept

    def record(self, batch, plan):
        batches.append(batch)
        return accept(self, batch, plan)

    monkeypatch.setattr(run.Driver, "accept", record)
    server.script = [
        [fakes.call("mlld", 1, source="const @four = 2 + 2\nshow @four", description="Compute two plus two"),
         fakes.call("mlld", 2, source='show @exists(@input.env.FIRMHAND_NEXT_ACCESS)', description="Check isolation")],
        [fakes.say("Four.")],
    ]
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "Four."
    assert [(b["turn"], len(b["calls"]), b["more"]) for b in batches] == [(1, 2, True), (2, 0, False)]
    assert server.paths == ["/v1/responses"] * 2
    store.access_token.assert_called_once()
    first, second = server.requests
    assert first["stream"] is True and first["store"] is False
    assert "max_output_tokens" not in first
    assert first["include"] == ["reasoning.encrypted_content"]
    assert first["tools"] == run.agent.tool_specs(run.agent.getpass.getuser())
    for headers in server.headers:
        names = {k.lower() for k in headers}
        assert {"session_id", "authorization"} <= names
        session_id = next(v for k, v in headers.items() if k.lower() == "session_id")
        assert session_id == str(uuid.UUID(first["prompt_cache_key"]))
    assert second["prompt_cache_key"] == first["prompt_cache_key"]
    assert second["input"][1] == {"type": "reasoning", "summary": [], "encrypted_content": "enc0"}
    outputs = [item for item in second["input"] if item["type"] == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_mlld_1", "call_mlld_2"]
    assert outputs[0]["output"].startswith("4\n[exit 0")
    assert outputs[1]["output"].startswith("false\n[exit 0")
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 2
    assert not (tmp_path / ".firmhand-next" / "sessions").exists()


def test_mlld_carries_history_across_turns(launch, updates, tmp_path, monkeypatch):
    server, _ = launch
    monkeypatch.setattr(run.Driver, "tool_mlld", Mock(side_effect=["first result", "second result"]))
    server.script = [
        [fakes.say("Checking."), fakes.call("mlld", 1, source="show 1")],
        [fakes.call("mlld", 2, source="show 2")],
        [fakes.say("Done.")],
    ]
    assert run.main() == 0
    assert len(updates) == 2
    for turn, update in enumerate(updates, 1):
        previous = server.requests[turn - 1]["input"]
        current = server.requests[turn]["input"]
        assert current[:len(previous)] == previous
        result, status = current[-2:]
        assert result["call_id"] == f"call_mlld_{turn}"
        assert fakes.developer_texts([status])[0].startswith(f"[harness] turn {turn} ")
        assert update == {"turn": turn, "append": [status]}
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    saved = fakes.transcript(directory)
    assert [item.get("id") for item in saved if item["type"] == "reasoning"] == ["rs0", "rs1", "rs2"]
    before_final = [{k: v for k, v in item.items() if k != "id"} for item in saved[:-3]]
    assert server.requests[-1]["input"] == before_final


def test_mid_turn_edit_replaces_history_once(launch, updates, tmp_path, monkeypatch):
    server, _ = launch
    monkeypatch.setattr(run.agent, "estimate_tokens", Mock(side_effect=AssertionError("Python estimated edit")))
    monkeypatch.setattr(run.agent, "viewed_images", Mock(side_effect=AssertionError("Python classified edit")))
    image = tmp_path / "workspace" / "example.gif"
    image.write_bytes(b"GIF89a")

    def tool(self, args, number):
        if self.host.meta["turn"] == 2:
            edited = {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": str(image)}]}
            (self.host.h / "transcript.json").write_text(json.dumps({"items": [edited]}))
        return "finished"

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    server.script = [
        [fakes.call("mlld", 1, source="show 1")],
        [fakes.call("mlld", 2, source="show 2")],
        [fakes.call("mlld", 3, source="show 3")],
        [fakes.say("Done.")],
    ]
    assert run.main() == 0
    assert [set(update) for update in updates] == [{"turn", "append"}, {"turn", "replace"}, {"turn", "append"}]
    history = server.requests[-1]["input"]
    assert history[0]["content"][0]["image_url"].startswith("data:image/gif;base64,")
    assert server.requests[0]["input"][0] not in history
    assert not any(item.get("call_id") == "call_mlld_1" for item in history)
    assert [item["call_id"] for item in history if item["type"] == "function_call_output"] == [
        "call_mlld_2", "call_mlld_3",
    ]
    assert sum("loaded your edited transcript" in text for text in fakes.developer_texts(history)) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.transcript(directory)[0]["content"][0]["image_url"].startswith(run.imagefiles.PREFIX)
    assert fakes.meta(directory)["input_tokens"] == 4006


@pytest.mark.parametrize("fault", ["duplicate", "question", "mixed", "turn", "call_id", "timeout", "gate"])
def test_bad_workspace_exchange_stops_without_repeating_tools(launch, monkeypatch, tmp_path, fault):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)]]
    execute = Mock(return_value="Done.")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    script = run.AGENT_DIR / "dispatch.mld"
    source = script.read_text()
    if fault == "duplicate":
        dispatch = "    let @observed = @runTool("
        source = source.replace(dispatch, "    let @again = @services.workspace(@request)\n" + dispatch)
    elif fault == "mixed":
        source = source.replace("...@intent, records:", '...@intent, skip: "interrupted", records:')
    elif fault == "turn":
        source = source.replace("...@intent, records:", "...@intent, turn: 99, records:")
    elif fault == "call_id":
        source = source.replace("...@intent, records:", '...@intent, call_id: "other", records:')
    elif fault == "timeout":
        source = source.replace("...@intent, records:", "...@intent, timeout: 1.5, records:")
    elif fault == "gate":
        source = source.replace("@services.workspace({ turn: @turn, number: 0 })", "{ turn: @turn, number: 0 }")
    else:
        source = source.replace("@services.workspace({ turn: @turn, number: 0 })",
                                'match ask "Unrelated question" [ "Ready" => null ]')
    assert source != script.read_text(), "fault was not injected"
    script.write_text(source)
    previous = signal.getsignal(signal.SIGINT)
    assert run.main() == 1
    assert signal.getsignal(signal.SIGINT) == previous
    assert execute.call_count == (1 if fault == "duplicate" else 0)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "Unexpected" in fakes.meta(directory)["finish_summary"]
    assert len(server.requests) == 1


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_slot", "wrong_id", "wrong_event", "write_failed"])
def test_result_required_before_next_script(launch, tmp_path, monkeypatch, fault):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)]]
    execute = Mock(return_value="Done.")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    script = run.AGENT_DIR / "dispatch.mld"
    source = script.read_text()
    save = "@services.save_result({ ...@slot, plan: @plan })"
    if fault == "write_failed":
        def fail(self, key, plan):
            raise run.HistoryError("Cannot save result")

        monkeypatch.setattr(run.History, "result", fail)
    else:
        replacement = {
            "missing": "@slot",
            "duplicate": save + "\n    let @again = " + save,
            "wrong_slot": "@services.save_result({ ...@slot, number: 2, plan: @plan })",
            "wrong_id": '@services.save_result({ ...@slot, plan: { ...@plan, item: { call_id: "other" } } })',
            "wrong_event": '@services.save_result({ ...@slot, plan: { ...@plan, event: { kind: "notice" } } })',
        }[fault]
        assert save in source
        script.write_text(source.replace(save, replacement))
    assert run.main() == 1
    execute.assert_called_once()
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand/sessions").iterdir()
    events = [event["type"] for event in history_events(directory)]
    assert events.count("tool_call") == 1 and "firmhand.context" not in events
    assert events.count("tool_failed") == (fault == "duplicate")


@pytest.mark.parametrize("fault,expected", [
    ("early", "Unexpected turn commit"), ("early_facts", "Unexpected turn facts request"),
    ("wrong_turn", "Invalid final checkpoint"), ("duplicate_facts", "Expected turn commit"),
    ("duplicate", "Unexpected turn commit"), ("missing", "Incomplete turn exchange"),
    ("bad_record", "Invalid final checkpoint"),
])
def test_checkpoint_requires_one_commit_after_last_tool(launch, tmp_path, monkeypatch, fault, expected):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    execute = Mock(return_value="Done.")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    script = run.AGENT_DIR / "loop.mld"
    source = script.read_text()
    commit = "let @saved = @services.commit(@checkpointPlan)"
    if fault.startswith("early"):
        dispatch = "let @results = @dispatch("
        method = "commit({})" if fault == "early" else "turn_facts(@turn)"
        source = source.replace(dispatch, f"let @early = @services.{method}\n    " + dispatch)
    elif fault == "duplicate_facts":
        source = source.replace(commit, "let @again = @services.turn_facts(@turn)\n    " + commit)
    elif fault == "bad_record":
        bad = '{ ...@checkpointPlan, records: [{ kind: "event", type: "firmhand.context", data: {} }] }'
        source = source.replace(commit, f"let @saved = @services.commit({bad})")
    elif fault == "wrong_turn":
        source = source.replace(commit, "let @saved = @services.commit({ ...@checkpointPlan, ack: { turn: 99 } })")
    elif fault == "duplicate":
        source = source.replace(commit, commit + "\n    let @again = @services.commit(@checkpointPlan)")
    else:
        source = source.replace(commit, 'done { status: "done", answer: "Not saved" }')
    assert source != script.read_text(), "fault was not injected"
    script.write_text(source)
    assert run.main() == 1
    directory, = (tmp_path / ".firmhand/sessions").iterdir()
    assert expected in fakes.meta(directory)["finish_summary"]
    assert execute.call_count == (0 if fault.startswith("early") else 1)
    assert len(server.requests) == 1
    assert sum(e["type"] == "firmhand.context" for e in history_events(directory)) == (fault == "duplicate")


def test_failed_commit_does_not_acknowledge_or_repeat_tool(launch, tmp_path, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Resumed.")]]
    execute = Mock(return_value="Done.")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    with monkeypatch.context() as patch:
        patch.setattr(run.History, "commit", Mock(side_effect=run.HistoryError("Checkpoint failed")))
        assert run.main() == 1
    assert not updates and len(server.requests) == 1
    directory, = (tmp_path / ".firmhand/sessions").iterdir()
    assert "Checkpoint failed" in fakes.meta(directory)["finish_summary"]
    assert run.main(["--resume", directory.name, "-p", "Continue."]) == 0
    execute.assert_called_once()
    result, = [item for item in server.requests[1]["input"] if item["type"] == "function_call_output"]
    assert result["output"] == "Done."


def test_rejected_tools_return_errors_in_call_order(launch, tmp_path, monkeypatch):
    server, _ = launch
    execute = Mock(return_value="ran")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    monkeypatch.setattr(run.agent, "invalid_arguments", Mock(side_effect=AssertionError("Python validated arguments")))
    good = {"source": "show 42", "description": "Show the answer", "timeout_s": " 10 "}
    calls = [
        {**fakes.call("mlld", 1), "arguments": '{"source":"show 1",}'},
        fakes.call("other", 2, source="show 2"),
        fakes.call("mlld", 3, **good),
        {**fakes.call("mlld", 4), "arguments": '{"source":'},
        fakes.call("mlld", 5, source="show 5", timeout_s=86401),
        fakes.call("mlld", 6, source="show 6", timeout_s=0),
    ]
    server.script = [calls, [fakes.say("Done")]]
    assert run.main() == 0
    execute.assert_called_once_with(good, 3)
    outputs = [item for item in server.requests[1]["input"] if item["type"] == "function_call_output"]
    assert [item["call_id"] for item in outputs] == [call["call_id"] for call in calls]
    assert [item["output"] for item in outputs] == [
        "mlld: arguments are not valid JSON", "unknown tool other", "ran", "mlld: arguments are not valid JSON",
        "mlld: timeout_s must be between 1 and 86400 seconds, got 86401; the script was not run",
        "mlld: timeout_s must be between 1 and 86400 seconds, got 0; the script was not run",
    ]
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["tool_calls"] == len(calls)


def test_native_tool_arguments_match_python(launch, monkeypatch):
    server, _ = launch
    arguments = [
        None, [], "text", False, {}, {"source": 1}, {"description": "x" * 600}, {"source": ""},
        *({"source": "show 1", "timeout_s": t} for t in [None, "", "10s", "2.5", {}, [], 1.5, True, "007", 86400]),
    ]
    calls = [{**fakes.call("mlld", i), "arguments": json.dumps(args)} for i, args in enumerate(arguments)]
    server.script = [calls, [fakes.say("Done")]]
    execute = Mock(return_value="ran")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    assert run.main() == 0
    expected = [run.agent.invalid_arguments("mlld", args) for args in arguments]
    outputs = [item["output"] for item in server.requests[1]["input"] if item["type"] == "function_call_output"]
    assert outputs == [error or "ran" for error in expected]
    assert [call.args[0] for call in execute.call_args_list] == [
        args for args, error in zip(arguments, expected) if not error
    ]


def test_no_login_no_fallback(launch, monkeypatch):
    server, store = launch
    monkeypatch.setenv("OPENAI_API_KEY", secrets.token_urlsafe())
    store.has_login.return_value = False
    with pytest.raises(run.Stop, match="firmhand login"):
        run.main()
    store.access_token.assert_not_called()
    store.api_keys.assert_not_called()
    assert not server.requests


def test_refused_reply_never_runs_its_tools(launch, tmp_path):
    server, _ = launch
    refusal = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}
    server.script = [[fakes.call("mlld", 1, source='file "forbidden" = "ran"', description="Write marker"), refusal]]
    assert run.main() == 1
    assert len(server.requests) == 1
    assert not (tmp_path / "workspace" / "forbidden").exists()
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert [item.get("role") for item in fakes.transcript(directory)] == ["user"]
    assert fakes.meta(directory)["input_tokens"] == 1000


def test_refusal_crosses_bridge_as_usage_only_and_resumes(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    marker = "discarded-provider-data"
    original = fakes.send_sse
    begin = run.Driver.begin
    batches = []

    def send(handler, events):
        frames = list(events)
        if len(server.requests) == 1:
            frames[-1]["response"].update(refusal={"category": marker, "detail": marker}, model=marker,
                                          incomplete_details={"reason": marker})
        original(handler, frames)

    def record(self, batch):
        batches.append(batch)
        return begin(self, batch)

    monkeypatch.setattr(fakes, "send_sse", send)
    monkeypatch.setattr(run.Driver, "begin", record)
    monkeypatch.setattr(run.agent.SessionHost, "handle_refusal", Mock(side_effect=AssertionError("Python refusal")))
    summary = {"type": "reasoning", "summary": [{"type": "summary_text", "text": marker}]}
    server.script = [[summary, fakes.say(marker), fakes.call("mlld", 1, source=marker)], [fakes.say("Resumed.")]]
    assert run.main() == 1 and len(server.requests) == 1
    batch, = batches
    assert batch["disposition"] == "refused" and "reply" not in batch
    assert batch["calls"] == batch["display"] == [] and not batch["more"]
    assert batch["entry"] == {"kind": "refusal", "discarded_blocks": 4}
    out, err = capsys.readouterr()
    assert "declined" in err and marker not in out + err + json.dumps(batch)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert all(marker.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows if r["kind"] in ("model_call", "assistant", "refusal")]
    assert kinds == ["model_call", "refusal"]
    events = history_events(directory)
    assert not any(e["type"] in ("assistant_turn", "tool_call", "firmhand.batch") for e in events)
    checkpoint, = [e["payload"]["data"] for e in events if e["type"] == "firmhand.context"]
    assert checkpoint["usage"]["totals"]["input_tokens"] == 1000
    (directory / "transcript.json").unlink()
    assert run.main(["--resume", directory.name, "-p", "Continue"]) == 0
    assert [item["role"] for item in server.requests[1]["input"]] == ["user", "user"]
    meta = fakes.meta(directory)
    assert meta["turn"] == meta["model_calls"] == 2 and meta["input_tokens"] == 2001


def test_subscription_sse_without_content_type(launch, monkeypatch, updates):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        frames = list(events)
        if len(server.requests) == 1:
            frames[-1]["type"] = "response.incomplete"
            frames[-1]["response"]["status"] = "incomplete"
        original(handler, frames, content_type=None)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("cut off")], [fakes.say("continued")]]
    assert run.main() == 0
    assert len(server.requests) == 2
    history = server.requests[1]["input"]
    assert history[2]["content"][0]["text"] == "cut off"
    assert "the model response was cut off" in fakes.developer_texts(history)[0]
    assert updates == [{"turn": 1, "append": history[3:]}]


@pytest.mark.parametrize("ending", ["truncated", "failed", "after_terminal"])
def test_only_dispatch_completed_items(launch, tmp_path, monkeypatch, ending):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        frames = list(events)
        if ending == "truncated":
            frames.pop()
        if ending == "failed":
            frames[-1]["type"] = "response.failed"
        if ending == "after_terminal":
            frames.append(frames.pop(-2))
        original(handler, frames)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source='file "forbidden" = "ran"', description="Write marker")]]
    assert run.main() == 1
    assert len(server.requests) == 1
    assert not (tmp_path / "workspace" / "forbidden").exists()


def test_documentation_discovery(launch):
    server, _ = launch
    source = 'run cmd { "$FIRMHAND_MLLD_BIN" howto intro }'
    call = fakes.call("mlld", 1, source=source, description="Read the mlld introduction")
    server.script = [[call], [fakes.say("Done")]]
    assert run.main() == 0
    result, = (item for item in server.requests[1]["input"] if item["type"] == "function_call_output")
    assert "mlld howto" in result["output"]
    assert "[exit 0," in result["output"]


@pytest.mark.parametrize("timeout,reason", [(99999, "timeout_s must be between"), (12, "blocked by hook: refused")])
def test_pre_dispatch_failure_is_not_recorded_as_success(launch, tmp_path, monkeypatch, timeout, reason):
    server, _ = launch
    home = tmp_path / ".firmhand"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"bash_timeout_s": timeout}))
    server.script = [[fakes.call("mlld", 1, source="show 42")], [fakes.say("Done")]]
    hook = Mock(return_value="refused")
    monkeypatch.setattr(run.hooks, "attach", lambda h, *_: setattr(h, "pre_bash_hook", hook))
    dispatch = Mock(side_effect=AssertionError("script ran"))
    monkeypatch.setattr(run.Driver, "dispatch", dispatch)
    assert run.main() == 0
    dispatch.assert_not_called()
    assert hook.call_count == (timeout == 12)
    directory, = (home / "sessions").iterdir()
    failed, = [e for e in history_events(directory) if e["type"] == "tool_failed"]
    assert reason in failed["payload"]["error"]
    assert any(i.get("output") == failed["payload"]["error"] for i in server.requests[1]["input"])
