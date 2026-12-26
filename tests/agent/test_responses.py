import json
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run


@pytest.mark.parametrize("options", [
    {},
    {"model": "gw-gpt-test", "accounts": {"": "ignored", "gw-": "team-a", "gw-gpt-": "team-b"}},
    {"model": "gw--test", "accounts": {"gw-": "", "gw--": "team"}},
    {"model": "gw-", "accounts": {"gw-": "team"}},
    {"reasoning_effort": "", "reasoning_summary": "auto", "service_tier": "priority",
     "parallel_tool_calls": False, "prompt_cache_key": False, "max_output_tokens": 1024, "stream": False},
])
def test_native_request_matches_responses_body(launch, tmp_path, provider_call, options):
    _, store = launch
    worker = run.Driver(tmp_path / "session", store)
    worker.host.cfg.update(options)
    worker.host.user = "someone"
    worker.host.prompt = "Use the tool.\nKeep `source` intact."
    worker.host.items = [
        worker.host.provider.user([{"type": "input_text", "text": "Hello!"}]),
        {"type": "reasoning", "id": "missing", "summary": []},
        {"type": "reasoning", "id": "rs", "encrypted_content": "enc", "summary": []},
        {"type": "message", "id": "m", "role": "assistant", "content": [{"id": "nested", "text": "ok"}]},
        fakes.call("mlld", 1, source='show "hi"', description="Say hello"),
        worker.host.provider.tool_result("call_mlld_1", "hi"),
        {"type": "other", "id": "keep", "extra": None},
    ]
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(worker.host.cfg)
    reference.user, reference.prompt = worker.host.user, worker.host.prompt
    reference.items, reference.meta = worker.host.items, worker.host.meta.copy()
    expected = reference.provider.body(reference, plan=True)
    cfg = provider_call("settings", module="./settings.mld", **worker.settings_inputs())
    assert provider_call("body", cfg=cfg, items=worker.transcript()) == expected


def test_native_settings_separate_options_from_host_controls(launch, tmp_path, provider_call):
    _, store = launch
    worker = run.Driver(tmp_path / "session", store)
    worker.host.prompt = "Use the tool."
    worker.host.user = "someone"
    worker.next_prompt = Mock()
    worker.host.cfg.update(max_turns=999, limit=999, api_base="not-a-destination", mlld_box="off",
                      request_extra={"store": True}, shell_environment_policy={"inherit": "all"})
    del worker.host.cfg["parallel_tool_calls"], worker.host.cfg["prompt_cache_key"]
    inputs = worker.settings_inputs()
    assert set(inputs["options"]) == {"model", "accounts", "reasoning_effort", "reasoning_summary",
                                      "keep_reasoning_items", "service_tier", "pricing_per_token",
                                      "request_max_retries",
                                      "stream_max_retries", "retry_budget_s", "stream_idle_timeout_ms",
                                      "max_turns", "max_cost_usd", "cache_keepalive_s", "cache_keepalive_max"}
    inputs["options"].update(limit=999, max_turns=999, chat=False, session="replaced", prompt="replaced")
    cfg = provider_call("settings", module="./settings.mld", **inputs)
    assert "limit" not in cfg and cfg["max_turns"] == 999 and cfg["chat"] is True
    assert cfg["session"] == worker.host.meta["session_id"] and cfg["prompt"] == worker.host.prompt
    assert cfg["parallel_tool_calls"] is True and cfg["prompt_cache_key"] is True
    assert cfg["keep_reasoning_items"] is True
    inputs["options"].update(parallel_tool_calls=None, prompt_cache_key=None, keep_reasoning_items=False)
    cfg = provider_call("settings", module="./settings.mld", **inputs)
    assert cfg["parallel_tool_calls"] is False and cfg["prompt_cache_key"] is False
    assert cfg["keep_reasoning_items"] is False


@pytest.mark.parametrize("model, override", [
    ("gw-gpt-6-astra", {}),
    ("gw-gpt-6-astra", {"input": 0.003, "long_above": "1200"}),
    ("custom", None),
    ("custom", {"input": 0.001, "long_above": 0}),
])
def test_native_settings_match_reference_pricing(launch, tmp_path, provider_call, monkeypatch, model, override):
    _, store = launch
    worker = run.Driver(tmp_path / "session", store)
    worker.host.cfg.update(model=model, pricing_per_token=override)
    home = tmp_path / ".firmhand"
    home.mkdir()
    pricing = {"input": 0.002, "long_above": 4000}
    (home / "models.json").write_text(json.dumps({"models": {model: {"pricing": pricing}}}))
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(worker.host.cfg)
    expected = reference._rates(0)
    cfg = provider_call("settings", module="./settings.mld", **worker.settings_inputs())
    assert cfg["rates"] == expected
    assert cfg["long_above"] == int(expected.get("long_above") or run.agent.LONG_CONTEXT_ABOVE)


@pytest.mark.parametrize("output", [
    None,
    [
        {"type": "reasoning", "summary": [{"text": "not replayable"}]},
        {"type": "reasoning", "encrypted_content": ""},
        {"type": "reasoning", "encrypted_content": "0"},
        {"type": "reasoning", "summary": [], "id": "rs", "encrypted_content": "enc", "content": [], "extra": 1},
        {"type": "message", "role": "user", "content": "steered", "extra": True},
        {"type": "message", "content": [{"type": "text", "text": "first"}, {"type": "image", "text": "ignore"},
                                        None, {"type": "output_text", "text": " second"}]},
        {**fakes.call("mlld", 1, source='show "hello"', description="Say hello"), "status": "completed"},
        {"type": "other", "extra": None},
        {"type": "function_call", "name": "other", "call_id": "call_2", "arguments": ""},
        {"type": "function_call", "name": "mlld", "call_id": "call_3"},
        {"type": "message", "content": " third"},
        fakes.say(" fourth"),
    ],
    [{"type": "message"}, {"type": "message", "content": None}, {"type": "function_call", "arguments": "false"}],
])
def test_native_digest_matches_responses(provider_call, output):
    reply = {"status": "incomplete", "usage": {"input_tokens": 10}, "output": output}
    items, calls, answer = run.providers.Responses().digest(reply)
    assert provider_call("digest", reply=reply) == {
        "reply": {**reply, "output": items}, "calls": calls, "answer": answer,
    }


@pytest.mark.parametrize("top_level", [True, False])
def test_native_refusal_discards_pending_calls(provider_call, top_level):
    reply = {"output": [fakes.say("do not keep"), fakes.call("mlld", 1, source="show 1")]}
    if top_level:
        reply["refusal"] = {"category": "example"}
    else:
        reply["output"].append({"type": "message", "content": [{"type": "refusal"}]})
    result = provider_call("digest", reply=reply)
    assert result == {"refused": True, "discarded_blocks": len(reply["output"]), "calls": [], "answer": ""}


@pytest.mark.parametrize("rates", [
    {"input": 0.001, "cached_input": 0.0001, "output": 0.003, "long_above": 1000,
     "long": {"input": 0.002, "cached_input": 0.0003, "cache_write": 0.005, "output": 0.006}},
    {},
])
def test_native_usage_matches_python(launch, tmp_path, monkeypatch, rates):
    server, _ = launch
    reference = run.agent.Agent(tmp_path / "reference")
    original = fakes.send_sse
    load = run.Driver.load_config

    def configure(self):
        load(self)
        self.host.cfg.update(pricing_per_token=rates, model="test-custom")
        reference.cfg.update(self.host.cfg)

    def send(handler, events):
        frames = list(events)
        reply = frames[-1]["response"]
        reference.meta["turn"] += 1
        if reference.meta["turn"] == 3:
            del reply["usage"]
        else:
            reply["usage"]["input_tokens_details"]["cache_write_tokens"] = 5
            reply["usage"]["cost_usd"] = 0.1234567
        reference.account(reply)
        original(handler, frames)

    monkeypatch.setattr(run.Driver, "load_config", configure)
    assert not hasattr(run.agent.SessionHost, "account")
    assert not hasattr(run.agent.SessionHost, "_rates")
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("other", 1)], [fakes.call("other", 2)], [fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    meta = fakes.meta(directory)
    for key in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens", "cache_write_tokens",
                "model_calls", "last_context_tokens", "cost_known", "cost_usd"):
        assert meta[key] == reference.meta[key], key

    def calls(folder):
        journal = (folder / "log" / "journal.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in journal]
        return [{k: v for k, v in r.items() if k not in ("ts", "latency_s")} for r in rows
                if r["kind"] == "model_call"]

    assert calls(directory) == calls(reference.h)
    notes = fakes.developer_texts(fakes.transcript(directory))
    assert "total in 2,001 (cached 1,800) out 100" in notes[1]
    assert (" | $" in notes[-1]) == bool(rates)


def test_response_plan_routes_answer_and_counts_only_consecutive_blanks(provider_call):
    def plan(output, blanks, status="completed"):
        return provider_call("responsePlan", module="./response.mld", reply={"status": status, "output": output},
                             cfg={"model": "test"}, totals={}, request=None, previousBlanks=blanks,
                             balance={"cost_usd": 0, "cost_known": True, "model_latency_s": 0})

    user = {"type": "message", "role": "user", "content": "new input"}
    for previous in range(3):
        result = plan([fakes.say("  "), user], previous)
        batch = result["batch"]
        assert batch["disposition"] == "empty" and batch["entry"] is None
        assert batch["reply"]["output"] == [user] and result["blanks"] == previous + 1
        assert batch["more"] is (previous < 2)
    call = fakes.call("mlld", 1, source="show 1")
    assert plan([call], 2)["batch"]["disposition"] == "continue"
    assert plan([fakes.say("0")], 0)["batch"]["entry"]["text"] == "0"
    assert plan([fakes.say("false"), call], 0)["batch"]["disposition"] == "commentary"

    for status, extra, expected in (("completed", [call], "commentary"), ("incomplete", [], "commentary"),
                                    ("completed", [], "final")):
        result = plan([fakes.say("Hello"), *extra], 2, status)
        batch = result["batch"]
        assert batch["disposition"] == expected and result["blanks"] == 0
        assert batch["entry"] == {"kind": "assistant", "text": "Hello"}
        assert batch["more"] is (expected == "commentary")


def test_native_balance_and_journal_match_python(tmp_path, provider_call):
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(model="unpriced")
    cfg = {"model": reference.cfg["model"], "rates": {}, "long_above": run.agent.LONG_CONTEXT_ABOVE}
    balance = {key: reference.meta[key] for key in ("cost_usd", "cost_known", "model_latency_s")}
    previous = {}
    # Both exact ties (round to even) and values that only look like ties after decimal scaling.
    cases = [(0.0078125, 0.15), (0.0234375, 0.25), (0.0000005, 0.75), (None, 0.05),
             (0.1234565, 1.05), (0, 0), (-0.0000015, 0.35)]
    for number, (cost, latency) in enumerate(cases, 1):
        reference._req = number
        reply = {"status": "completed", "model": "served", "_latency_s": latency,
                 "usage": {"input_tokens": number, "cost_usd": cost}, "output": ["not journal data"]}
        if number == 1:
            reply.update(status="incomplete", incomplete_details={"reason": "length"})
        reference.account(reply)
        tokens = provider_call("tokenUsage", usage=reply["usage"])
        result = provider_call("account", module="./usage.mld", previous=previous, tokens=tokens,
                               cfg=cfg, reply=reply, balance=balance, request=number)
        expected = json.loads((reference.log_dir / "journal.jsonl").read_text().splitlines()[-1])
        assert result["journal"] == {k: v for k, v in expected.items() if k not in ("ts", "turn")}
        assert result["balance"] == {key: reference.meta[key] for key in balance}
        assert result["usage"]["cost"] == cost
        assert set(result["usage"]) == {"tokens", "totals", "cost"}
        previous, balance = result["usage"]["totals"], result["balance"]
    assert balance["cost_known"] is False


def test_native_stream_matches_python(provider_call):
    def frame(kind, **fields):
        return f"event: {kind}\r\ndata: {json.dumps(fields)}\r\n\r\n"

    item = "response.output_item.done"
    reply = {"status": "completed", "usage": {"input_tokens": 1}, "output": [fakes.say("fallback")]}
    terminal = frame("response.completed", response=reply)
    stream = (
        ": heartbeat\r\n\r\ndata: not json\r\n\r\n"
        + frame(item, item=None)
        + frame(item, item=fakes.say("last"), output_index="10")
        + frame(item, item=fakes.say("middle"))
        + frame(item, item=fakes.say("first"), output_index=0)
        + frame("response.output_item.added", item=fakes.call("mlld", 1, source="show 1"))
        + terminal + frame(item, item=fakes.call("mlld", 2, source="show 2"))
    )
    for body in [stream, terminal, terminal.replace(', "output":', ',\r\ndata: "output":').strip()]:
        expected = run.providers.read_stream(body.encode().splitlines(keepends=True))
        assert provider_call("assemble", body=body) == expected


def test_early_done_marker_never_dispatches_later_calls(launch, monkeypatch):
    server, _ = launch
    execute = Mock(side_effect=AssertionError("tool after end of stream"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)

    def send(handler, events):
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(b"data: [DONE]\n\n")
        for event in events:
            handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    assert run.main() == 1
    execute.assert_not_called()
    assert len(server.requests) == 1


def test_catalog_aliases(provider_call):
    for name in ("gw-gpt-6-astra", "gateway-CLAUDE-opus-5", "vendor/GPT-5:latest@x", "other/Unknown"):
        result = provider_call("baseModel", module="./settings.mld", model=name, known=list(run.agent.PRICING))
        assert result == run.agent.base_model(name)


def test_selected_model_parameters_reset_on_restore(provider_call):
    defaults = dict(context_window=None, max_output_tokens=None, reasoning_effort="low", service_tier=None,
                    image_max_bytes=100, request_extra=None)
    selected = dict(context_window=8000, max_output_tokens=42, image_max_bytes=None, reasoning_effort="high",
                    request_extra="selected")
    for model, settings, window in (("a", selected, 100), ("b", {}, 200), ("auto", {}, 500)):
        plan = provider_call("modelParameters", module="./settings.mld", model=model, provider="copilot",
                             defaults=defaults, selected=settings, enabled=True, window=window)
        assert plan == {**defaults, **settings, "image_max_bytes": 100,
                        "context_window": {"a": 8000, "b": 200, "auto": None}[model]}


def test_native_catalog_alias_window_and_service_precedence(provider_call):
    model = "vendor/gw-gpt-6-astra@latest"
    args = dict(model=model, provider="openai-responses", host="api.openai.com", defaults={}, selected={},
                enabled=False, effort="low", cache={"efforts": {"openai": {"gw-gpt-6-astra": "max"}}})
    choice = provider_call("resolveModel", module="./settings.mld", input=args)
    assert choice["priceKeys"] == [model, "gpt-6-astra", "gpt-6-astra"]
    assert choice["parameters"] == {"context_window": 272000, "reasoning_effort": "max"}
    args["cache"]["window"] = 4000
    args["cache"]["efforts"]["openai"][model] = "medium"
    choice = provider_call("resolveModel", module="./settings.mld", input=args)
    assert choice["parameters"] == {"context_window": 4000, "reasoning_effort": "medium"}


def test_native_tool_needs_complete_envelope_and_item(provider_call):
    call = fakes.call("mlld", 1, source="show 1")
    for status, item_status in [("incomplete", "completed"), ("completed", "in_progress"), ("completed", "incomplete")]:
        response = {"status": status, "output": [{**call, "status": item_status}]}
        event = {"type": f"response.{status}", "response": response}
        for body in (response, f"data: {json.dumps(event)}\n\n"):
            assert provider_call("assemble", body=body) == {"status": "interrupted"}
    response = {"status": "completed", "output": [call]}
    assert provider_call("assemble", body=response) == response
    event = {"type": "response.incomplete", "response": response}
    assert provider_call("assemble", body=f"data: {json.dumps(event)}\n\n") == {"status": "interrupted"}
