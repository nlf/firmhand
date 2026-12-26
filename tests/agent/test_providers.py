import contextlib
import json
import os
import secrets
import sys
from unittest.mock import Mock

import pytest

import fakes
import fake_providers as fake
from firmhand import copilot_bridge
from firmhand.host import driver as run
from .support import configure_api, history_events, replay_screen


@pytest.mark.parametrize("stream", [True, False])
def test_api_key_responses(launch, tmp_path, monkeypatch, stream):
    server, store = launch
    store.has_login.return_value = False
    configure_api(tmp_path, monkeypatch, run.providers.RESPONSES, server.url + "/v1", stream=stream,
                  max_output_tokens=1024)
    server.script = [[fakes.say("Key response.")]]
    assert run.main() == 0
    assert server.paths == ["/v1/responses"]
    body, = server.requests
    assert body["max_output_tokens"] == 1024 and body["stream"] == stream
    key = os.environ["FIXTURE_KEY"]
    assert any(k.lower() == "authorization" and v == "Bearer " + key for k, v in server.headers[0].items())
    assert all(key.encode() not in p.read_bytes() for p in (tmp_path / ".firmhand").rglob("*") if p.is_file())
    store.access_token.assert_not_called()


def test_cli_switch_preserves_context_and_accounting(launch, tmp_path, monkeypatch):
    server, _ = launch
    blocks = [fake.thinking("Private thought", "private-signature"), fake.text("Checking"),
              fake.tool_use("mlld", 1, source='show "portable-result"')]
    with contextlib.closing(fake.FakeAnthropic([blocks, [fake.text("Finished.")]])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-opus-4-8")
        assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = fakes.meta(directory)
    args = ["--resume", directory.name, "--provider", "openai-responses", "-p", "Continue"]
    server.script = [[fakes.say("Switched")], [fakes.say("Still switched")]]
    with pytest.raises(run.Stop, match="allow-account-change"):
        run.main(args)
    assert not server.requests and before == fakes.meta(directory)
    assert run.main(args + ["--allow-account-change", "--model", "test-model", "--effort", "high"]) == 0
    (directory / "transcript.json").unlink()
    assert run.main(args) == 0
    for request in server.requests:
        assert request["model"] == "test-model" and request["reasoning"]["effort"] == "high"
        items = request["input"]
        call, = [i for i in items if i["type"] == "function_call"]
        output, = [i for i in items if i["type"] == "function_call_output"]
        assert output["call_id"] == call["call_id"] and "portable-result" in output["output"]
        assert "Finished." in json.dumps(items) and "private-signature" not in json.dumps(items)
        assert all(i.get("content") for i in items if i.get("role") == "assistant")
    with run.conversation(os.environ["FIRMHAND_MLLD_BIN"], directory) as history:
        original = history.replay((run.AGENT_DIR / "history.mld").read_text(), 2)
    assert "private-signature" in json.dumps(original["items"])
    after = fakes.meta(directory)
    assert after["session_id"] == before["session_id"] and after["tool_calls"] == 1
    assert after["model_calls"] == 4 and after["input_tokens"] > before["input_tokens"]


def test_effort_ranking_matches_catalog_levels(provider_call):
    from firmhand import modelmetadata

    levels = modelmetadata.LEVELS
    for offered in ([], ["none"], ["none", "high"], ["max", "high", "low"], ["none", "low", "xhigh"]):
        for value in (*levels, "unknown", None):
            plan = provider_call("resolveEffort", module="./settings.mld", model={"effort": value},
                                 levels=levels, fallback=run.agent.DEFAULT_CONFIG["reasoning_effort"], offered=offered,
                                 saved=None, current=None, requested=None)
            assert plan == {"effort": run.session.fit_effort(value, offered)}, (value, offered)


def test_model_commands_reconcile_against_destination(launch, tmp_path, agent_mlld):
    server, store = launch
    home = tmp_path / ".firmhand"
    home.mkdir()
    efforts = {"first": "low medium high", "other": "low high", "toggle": "none high", "fixed": ""}
    (home / "models.json").write_text(json.dumps({"efforts": {"api.openai.com": efforts}}))
    link = run.Connection.select(store, model="first", effort="low", binary=agent_mlld)
    assert link.choose("/model", "other").cfg["reasoning_effort"] == "low"
    assert link.choose("/provider", link.provider, "other").cfg["reasoning_effort"] == "high"
    toggle = link.choose("/model", "toggle")
    assert toggle.cfg["reasoning_effort"] == "high"
    assert toggle.choose("/effort", "off").cfg["reasoning_effort"] == "none"
    assert toggle.choose("/effort", "on").cfg["reasoning_effort"] == "high"
    with pytest.raises(run.Stop, match="Choose a reasoning effort: low, medium, high"):
        link.choose("/effort", "on")
    with pytest.raises(run.Stop, match="does not support reasoning effort"):
        link.choose("/model", "fixed").choose("/effort", "high")
    options = {"other": {"reasoning_effort": "medium", "context_window": 16384}}
    (home / "config.json").write_text(json.dumps({"model_options": options}))
    target = link.choose("/model", "other")
    assert target.cfg["reasoning_effort"] == "high" and target.cfg["context_window"] == 16384
    assert not server.requests and not (home / "sessions").exists()


def test_start_and_resume_fit_against_selected_model(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Initial")], [fakes.say("Resumed")], [fakes.say("Transferred")]]
    home = tmp_path / ".firmhand"
    home.mkdir()
    settings = {"model": "default", "reasoning_effort": "low",
                "model_options": {"other": {"reasoning_effort": "xhigh"}}}
    (home / "config.json").write_text(json.dumps(settings))
    cache = home / "models.json"
    cache.write_text(json.dumps({"efforts": {"api.openai.com": {"default": "low", "other": "low high max"}}}))
    monkeypatch.setattr(run.session, "fit_effort", Mock(side_effect=AssertionError("legacy effort fitting")))
    assert run.main(["--model", "other", "-p", "First"]) == 0
    directory, = (home / "sessions").iterdir()
    assert json.loads((directory / "config.json").read_text())["reasoning_effort"] == "max"
    args = ["--resume", directory.name, "-p", "Next"]
    # The checkpoint outranks changed defaults, but must still fit the new catalog.
    del settings["model_options"]
    (home / "config.json").write_text(json.dumps(settings))
    cache.write_text(json.dumps({"efforts": {"api.openai.com": {"default": "low", "other": "low high"}}}))
    assert run.main(args) == 0
    store.load.return_value["active"] = "second"
    assert run.main([*args, "--allow-account-change"]) == 0
    assert [(r["model"], r["reasoning"]["effort"]) for r in server.requests] == [
        ("other", "max"), ("other", "high"), ("default", "low")]


def test_resume_effort_uses_checkpoint_model(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Initial")], [fakes.say("Changed")]]
    home = tmp_path / ".firmhand"
    home.mkdir()
    efforts = {run.session.DEFAULT_MODEL: "low medium", "other": "none high"}
    (home / "models.json").write_text(json.dumps({"efforts": {"api.openai.com": efforts}}))
    assert run.main(["--model", "other", "-p", "First"]) == 0
    directory, = (home / "sessions").iterdir()
    args = ["--resume", directory.name, "-p", "Next", "--effort"]
    with pytest.raises(run.Stop, match="effort"):
        run.main(args + ["medium"])
    assert run.main(args + ["off"]) == 0
    assert len(server.requests) == 2 and server.requests[-1]["reasoning"]["effort"] == "none"


def test_model_transition_and_invalid_effort(launch, tmp_path, provider_call):
    server, _ = launch
    with pytest.raises(run.Stop, match="effort"):
        run.main(["--model", "test-model", "--effort", "impossible", "-p", "No"])
    assert not server.requests and not (tmp_path / ".firmhand" / "sessions").exists()
    previous = {"model": "one", "effort": "high", "api_base": "not-a-route"}
    for request, expected in [({"effort": "low"}, ("one", "low", False)), ({"model": "two"}, ("two", None, True))]:
        plan = provider_call("transition", module="./settings.mld", previous=previous, requested=request,
                             transfer=False)
        assert plan == dict(zip(("model", "effort", "convert"), expected))
    items = [{"type": "reasoning", "encrypted_content": "hidden"},
             {"type": "message", "role": "assistant", "content": [], "vendor": {"anthropic": {"signature": "hidden"}}},
             {"type": "function_call", "id": "hidden", "vendor": {"signature": "hidden"}, "name": "mlld",
              "arguments": "{}", "call_id": "call-1"},
             {"type": "function_call_output", "call_id": "call-1", "output": "ok"}]
    portable = provider_call("portable", module="./transcript.mld", items=items)
    assert len(portable) == 2 and portable[-1] == items[-1] and "hidden" not in json.dumps(portable)
    raw = "abc|123" * 12
    cfg = {"model": "claude-opus-4-8", "prompt": "example", "user": "example"}
    body = provider_call("anthropicBody", module="./providers/anthropic.mld", cfg=cfg,
                         items=[dict(it, call_id=raw) for it in portable])
    call, result = body["messages"]
    assert call["content"][0]["id"] == result["content"][0]["tool_use_id"] == run.providers._anthropic_id(raw, {})


def test_provider_resume_pins_key_and_destination(launch, tmp_path, monkeypatch):
    server, _ = launch
    configure_api(tmp_path, monkeypatch, run.providers.RESPONSES, server.url + "/v1")
    server.script = [[fakes.say("First")], [fakes.say("Again")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    path = directory / "config.json"
    saved = json.loads(path.read_text())
    saved.update(api_base=server.url + "/unexpected", api_key_env="UNSET", auth="chatgpt")
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Continue"])
    assert run.main() == 0
    monkeypatch.setenv("FIXTURE_KEY", secrets.token_urlsafe())
    with pytest.raises(run.Stop, match="allow-account-change"):
        run.main()
    assert server.paths == ["/v1/responses"] * 2


@pytest.mark.parametrize("keep", [True, False])
def test_chat_provider(launch, tmp_path, monkeypatch, keep):
    extra = {"extra_content": {"google": {"thought_signature": "sample"}}}
    first = {"reasoning": "Working", "reasoning_details": [{"index": 0, "type": "text", "text": "Thinking"}],
             "tool_calls": [("mlld", {"source": 'show "7"'}, extra), ("mlld", {"source": 'show "8"'})]}
    with contextlib.closing(fake.FakeChat([first, ("json", {"content": "Done!"}), {"content": "Resumed!"}])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.CHAT, api.url, model="gemini-3-pro",
                      keep_reasoning_items=keep)
        assert run.main() == 0
        assert api.paths == ["/chat/completions"] * 2
        assert api.requests[0]["stream_options"] == {"include_usage": True}
        assert api.requests[0]["tools"][0]["function"]["name"] == "mlld"
        messages = api.requests[1]["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "tool", "user"]
        assert messages[1]["content"].endswith("Compute a number.\n") and messages[-1]["content"]
        if keep:
            assert messages[2]["reasoning_content"] == "Working"
            assert messages[2]["reasoning_details"] == first["reasoning_details"]
        else:
            assert not messages[2].keys() & {"reasoning", "reasoning_content", "reasoning_details"}
        assert messages[2]["tool_calls"][0]["extra_content"] == extra["extra_content"]
        assert [m["tool_call_id"] for m in messages[3:5]] == ["call_0_0", "call_0_1"]
        assert "7" in messages[3]["content"] and "8" in messages[4]["content"]
        directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
        assert ("Working" in (directory / "transcript.json").read_text()) is keep
        meta = fakes.meta(directory)
        assert meta["cached_tokens"] == 1600 and meta["reasoning_tokens"] == 10
        (directory / "transcript.json").unlink()
        monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Continue"])
        assert run.main() == 0
        assert api.requests[-1]["messages"][2:5] == messages[2:5]


@pytest.mark.parametrize("field", ["model", "messages", "tools"])
def test_chat_reserved_fields_rejected_before_send(launch, tmp_path, monkeypatch, field):
    with contextlib.closing(fake.FakeChat([{"content": "unexpected"}])) as api:
        options = {"local": {"request_extra": {field: "private-value"}}}
        configure_api(tmp_path, monkeypatch, run.providers.CHAT, api.url, model="local", model_options=options)
        with pytest.raises(run.Stop, match="request_extra") as exc:
            run.main()
        assert field in str(exc.value) and "private-value" not in str(exc.value)
        assert not api.requests


def test_gateway_resume_pins_saved_route_and_rebinds_once(launch, tmp_path, monkeypatch):
    _, store = launch
    home = tmp_path / ".firmhand"
    home.mkdir()
    monkeypatch.setenv("FIXTURE_KEY", secrets.token_urlsafe())
    model = "gw-gemini-test"
    with contextlib.closing(fake.FakeChat([{"content": f"Reply {i}"} for i in range(4)])) as api:
        def configure(account):
            accounts = {"gw-": account, "gw-gemini-": "ignored", "other-": "third"}
            gateway = dict(api_base=api.url, api_key_env="FIXTURE_KEY", accounts=accounts)
            (home / "config.json").write_text(json.dumps(dict(gateway=gateway, model="other-gemini-default")))

        configure("first")
        assert run.main(["--model", model, "-p", "First"]) == 0
        folder, = (home / "sessions").iterdir()
        args = ["--resume", folder.name, "-p", "More"]
        assert run.main(args) == 0  # The checkpoint, not the current default, selects the account.
        before = fakes.meta(folder), fakes.transcript(folder), history_events(folder)
        configure("second")
        with pytest.raises(run.Stop, match="--allow-account-change"):
            run.main(args)
        assert len(api.requests) == 2
        assert before == (fakes.meta(folder), fakes.transcript(folder), history_events(folder))
        assert run.main([*args, "--allow-account-change", "--model", model]) == 0
        assert run.main(args) == 0
        assert [r["model"] for r in api.requests] == ["gw/gemini-test@first"] * 2 + ["gw/gemini-test@second"] * 2
        assert "Reply 0" in json.dumps(api.requests[2]["messages"])
        link = run.Connection.select(store, model=model, binary=os.environ["FIRMHAND_MLLD_BIN"])
        assert link.same_account(link.choose("/model", "gw-gemini-other"))
        assert not link.same_account(link.choose("/model", "other-gemini-test"))


@pytest.mark.parametrize("mapped", [True, False])
def test_legacy_gateway_requires_one_confirmation(launch, tmp_path, monkeypatch, mapped):
    server, _ = launch
    home = tmp_path / ".firmhand"
    home.mkdir()
    monkeypatch.setenv("FIXTURE_KEY", secrets.token_urlsafe())
    gateway = dict(api_base=server.url + "/v1", api_key_env="FIXTURE_KEY")
    if mapped:
        gateway["accounts"] = {"gw-": "unlisted-team"}
    (home / "config.json").write_text(json.dumps(dict(gateway=gateway, model="gw-test")))
    server.script = [[fakes.say(text)] for text in ("Old", "New", "Same")]
    accept = run.Driver.accept

    def legacy(self, batch, plan):
        self.bound_tag = self.base_tag(self.history)
        return accept(self, batch, plan)

    with monkeypatch.context() as patch:
        patch.setattr(run.Driver, "accept", legacy)
        assert run.main() == 0
    folder, = (home / "sessions").iterdir()
    args = ["--resume", folder.name, "-p", "Continue"]
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main(args)
    assert len(server.requests) == 1
    assert run.main([*args, "--allow-account-change"]) == 0
    assert run.main(args) == 0
    expected = "gw/test@unlisted-team" if mapped else "gw-test"
    assert [r["model"] for r in server.requests] == [expected] * 3
    assert "unlisted-team" not in json.dumps(history_events(folder))


def test_chat_gateway_fallback_without_key(launch, tmp_path, monkeypatch):
    with contextlib.closing(fake.FakeChat([("error", 400, {"error": "stream_options"}), {"content": "OK"}])) as api:
        home = tmp_path / ".firmhand"
        home.mkdir()
        cfg = dict(provider=run.providers.CHAT, api_base=api.url, auth="none", model="local", max_output_tokens=100)
        cfg["request_extra"] = {"temperature": 0.25, "reasoning": {"effort": "high"}}
        (home / "config.json").write_text(json.dumps(cfg))
        assert run.main() == 0
        first, second = api.requests
        assert all(first[key] == value for key, value in cfg["request_extra"].items())
        assert first.pop("stream_options") and first == second and first["max_tokens"] == 100
        assert all("authorization" not in h for h in api.headers)


def test_provider_refusals_share_usage_only_plan(provider_call):
    marker = "discarded-provider-data"
    chat = {"choices": [{"message": {"content": marker}, "finish_reason": "content_filter"}]}
    anthropic = {"content": [fake.text(marker)], "stop_reason": "refusal", "stop_details": {"category": marker}}
    sdk = {"messages": [{"content": marker}], "usage": {"finishReason": "content_filter"}}
    replies = [
        provider_call("assembleChat", module="./providers/chat.mld", body=chat),
        provider_call("assembleAnthropic", module="./providers/anthropic.mld", body=anthropic),
        provider_call("sdkReply", module="./providers/copilot.mld", result=sdk),
    ]
    for reply in replies:
        plan = provider_call("responsePlan", module="./response.mld", reply=reply, cfg={"model": "test"},
                             totals={}, request=None, previousBlanks=2,
                             balance={"cost_usd": 0, "cost_known": True, "model_latency_s": 0})
        batch = plan["batch"]
        assert batch["disposition"] == "refused" and "reply" not in batch and not batch["more"]
        assert not plan["calls"] and marker not in json.dumps(plan)
        assert batch["usage"]["totals"]["model_calls"] == 1


def test_chat_rejects_partial_calls_and_refusals(provider_call):
    msg = {"tool_calls": [{"function": {"name": "mlld", "arguments": "{}"}}]}
    for reason in ["length", "content_filter", None]:
        body = {"choices": [{"message": msg, "finish_reason": reason}]}
        result = provider_call("assembleChat", module="./providers/chat.mld", body=body)
        assert result.get("refusal") or result["status"] == "interrupted"
        assert not result.get("output")
    chunks = [{"choices": [{"delta": msg}]}]
    stream = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    assert provider_call("assembleChat", module="./providers/chat.mld", body=stream)["status"] == "interrupted"


@pytest.mark.parametrize("host, model", [("api.mistral.ai", "mistral-large-4"), ("api.deepseek.com", "deepseek-v4"),
                                         ("openrouter.ai", "anthropic/claude-opus-4-8")])
def test_chat_wire_parity(provider_call, tmp_path, host, model):
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(provider=run.providers.CHAT, api_base=f"https://{host}/v1", model=model,
                         reasoning_effort="high", max_output_tokens=123, request_extra={"temperature": 0.25})
    reference.user, reference.prompt = "example", "Instructions"
    reference.provider = run.providers.Chat()
    call = {"id": "short", "type": "function", "function": {"name": "mlld", "arguments": "{}"}}
    reference.items = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                       {"role": "tool", "tool_call_id": "short", "content": "OK"}, {"role": "user", "content": "Next"}]
    expected = reference.provider.body(reference)
    cfg = {"model": model, "user": reference.user, "prompt": reference.prompt, "effort": "high", "hostname": host,
           "max_output_tokens": 123, "request_extra": {"temperature": 0.25}}
    items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
             {"type": "function_call", "name": "mlld", "call_id": "short", "arguments": "{}"},
             {"type": "function_call_output", "call_id": "short", "output": "OK"},
             {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Next"}]}]
    actual = provider_call("chatBody", module="./providers/chat.mld", cfg=cfg, items=items)
    assert actual == expected


def test_chat_effort_parity(provider_call):
    for host, slug in [("openrouter.ai", "claude-opus"), ("api.deepseek.com", "deepseek-v4"),
                       ("api.z.ai", "glm-5.3"), ("api.moonshot.ai", "kimi-k2.7"), ("api.groq.com", "gpt-oss"),
                       ("generativelanguage.googleapis.com", "gemini-3"), ("api.mistral.ai", "mistral-medium-3"),
                       ("api.qwencloud.com", "qwen4"), ("api.minimax.io", "minimax-m4"), ("local", "gpt-5")]:
        for effort in ["off", "high"]:
            actual = provider_call("effort", module="./providers/chat_options.mld", host=host, slug=slug, effort=effort)
            assert actual == run.providers._chat_effort(effort, host, slug), (host, slug, effort)


@pytest.mark.parametrize("keep", [True, False])
def test_anthropic_provider(launch, tmp_path, monkeypatch, keep):
    thought = fake.thinking("Consider the file", "sample-signature")
    blocks = [thought, fake.text("Checking"), fake.tool_use("mlld", 1, source='show "hello"'),
              fake.tool_use("mlld", 2, source='show "world"')]
    with contextlib.closing(fake.FakeAnthropic([blocks, [fake.text("Finished.")], [fake.text("Resumed.")]])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-opus-4-8",
                      keep_reasoning_items=keep)
        assert run.main() == 0
        assert api.paths == ["/v1/messages"] * 2
        assert all(h.get("x-api-key") == os.environ["FIXTURE_KEY"] and "authorization" not in h for h in api.headers)
        first, second = api.requests
        assert first["max_tokens"] == 128000 and first["thinking"]["type"] == "adaptive"
        assert first["tools"][0]["input_schema"]["required"] == ["source", "description"]
        messages = second["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user", "system"]
        assert messages[0]["content"][0]["text"].endswith("Compute a number.\n") and messages[-1]["content"]
        assert messages[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert messages[1]["content"] == (blocks if keep else blocks[1:])
        assert [b["tool_use_id"] for b in messages[2]["content"]] == [b["id"] for b in blocks[2:]]
        assert "hello" in messages[2]["content"][0]["content"]
        directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
        assert ("sample-signature" in (directory / "transcript.json").read_text()) is keep
        meta = fakes.meta(directory)
        assert meta["input_tokens"] == 2000 and meta["output_tokens"] == 80
        assert meta["cached_tokens"] == 1700 and meta["cache_write_tokens"] == 100
        (directory / "transcript.json").unlink()
        monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Continue"])
        assert run.main() == 0
        assert api.requests[-1]["messages"][1]["content"] == (blocks if keep else blocks[1:])


@pytest.mark.parametrize("stop", ["cut", "max_tokens", "refusal"])
def test_anthropic_no_unfinished_tool(launch, tmp_path, monkeypatch, stop):
    blocks = [fake.tool_use("mlld", 1, source='show "forbidden"')]
    entry = ("cut", blocks) if stop == "cut" else (blocks, stop)
    execute = Mock(side_effect=AssertionError("ran a tool from an unfinished Claude response"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    with contextlib.closing(fake.FakeAnthropic([entry])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-haiku-4-5")
        assert run.main() == 1 and len(api.requests) == 1
        assert "thinking" not in api.requests[0] and api.requests[0]["max_tokens"] == 64000
        execute.assert_not_called()


def test_anthropic_split_signatures_and_usage(provider_call):
    frames = [
        {"type": "message_start", "message": {"model": "claude", "usage": {"input_tokens": 7}}},
        {"type": "content_block_start", "index": 0, "content_block": fake.thinking("One", "")},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": " two"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "a"}},
        {"type": "ping"},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "b"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 2, "cache_read_input_tokens": 3}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    stream = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    result = provider_call("assembleAnthropic", module="./providers/anthropic.mld", body=stream, diagnostic=True)
    assert result["output"][0]["vendor"]["anthropic"] == fake.thinking("One two", "ab")
    assert result["usage"]["input_tokens"] == 10 and result["usage"]["output_tokens"] == 5
    assert result["_events"] == {"completed": 1, "items": 1, "count": len(frames)}


def test_anthropic_json_and_images(provider_call):
    module = "./providers/anthropic.mld"
    redacted = {"type": "redacted_thinking", "data": "opaque"}
    msg = {"content": [redacted, fake.text("Hello")], "stop_reason": "end_turn"}
    reply = provider_call("assembleAnthropic", module=module, body=msg)
    image = {"type": "input_image", "image_url": "data:image/png;base64,abcd"}
    user = {"type": "message", "role": "user", "content": [image]}
    cfg = dict(model="claude-sonnet-4-6", prompt="Hello", user="example", stream=False,
               reasoning_effort="off", parallel_tool_calls=False)
    body = provider_call("anthropicBody", module=module, cfg=cfg, items=[user, *reply["output"]])
    assert body["messages"][1]["content"] == msg["content"]
    assert body["messages"][0]["content"][0]["source"] == {"type": "base64", "media_type": "image/png", "data": "abcd"}
    assert body["tool_choice"]["disable_parallel_tool_use"] and not body["stream"]
    assert body["thinking"] == {"type": "disabled"} and "output_config" not in body


def test_chat_split_reasoning_details(provider_call):
    parts = [{"type": "reasoning.text", "index": 0, "text": text} for text in ["first", " second"]]
    chunks = [{"choices": [{"delta": {"reasoning_details": [part]}}]} for part in parts]
    chunks.append({"choices": [{"finish_reason": "stop", "delta": {"content": "OK"}}]})
    stream = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    result = provider_call("assembleChat", module="./providers/chat.mld", body=stream)
    assert result["output"][0]["vendor"]["reasoning_details"] == [{**parts[0], "text": "first second"}]


def setup_sdk(tmp_path, monkeypatch, **options):
    from firmhand.runtime import copilot

    home = tmp_path / ".firmhand"
    home.mkdir()
    cfg = dict(provider="copilot", model="gpt-5", **options)
    (home / "config.json").write_text(json.dumps(cfg))
    bridge = Mock()
    monkeypatch.setattr(copilot, "Bridge", Mock(return_value=bridge))
    return bridge


@pytest.mark.parametrize("legacy", [False, True])
def test_copilot_host_protocol(launch, tmp_path, monkeypatch, agent_mlld, legacy):
    from firmhand.runtime import copilot

    if legacy:
        monkeypatch.setattr(run, "supports_host_modules", lambda live: False)
    else:
        argv = [agent_mlld, "serve", "live", "--stdio"]
        with contextlib.closing(run.mlldlive.LiveMlld(argv, str(run.AGENT_DIR), {}, os.devnull)) as live:
            if not run.supports_host_modules(live):
                pytest.skip("Native host callbacks need mlld-lang/mlld#719")

    # A transient error triggers the timer. A subsequent bad request asks for a context repair.
    bridge = setup_sdk(tmp_path, monkeypatch)
    failures = iter([503, 400])

    def sdk(operation, body=None):
        if operation == "status":
            return {"authenticated": True, "login": "fixture-user"}
        raise copilot.CopilotError("private detail", next(failures))

    bridge.request.side_effect = sdk
    request = run.mlldlive.LiveMlld.request
    executions, results, receipts = [], [], []

    def record(self, method, **params):
        req = request(self, method, **params)
        if method == "execute" and params["filepath"].endswith("agent.mld"):
            assert ("hostModules" in params) != legacy
            executions.append(req.id)
        if method == "host:result":
            assert params["labels"] == [".untrusted"]
            assert params["requestId"] == executions[-1]
            results.append(params["callId"])
        if method in ("state:update", "ask:answer"):
            receipts.append(params.get("path", "answer"))
        return req

    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", record)
    assert run.main() == 1
    directory, = (tmp_path / ".firmhand/sessions").iterdir()
    assert "HTTP 400" in fakes.meta(directory)["finish_summary"]
    assert len(executions) == 1
    if legacy:
        assert not results
        assert receipts == ["sdk_reply", "answer", "answer", "sdk_reply", "answer", "repaired", "answer"]
    else:
        assert len(results) == len(set(results)) == 4
        assert not receipts


def test_copilot_native_history_matches_sdk_import(provider_call):
    cfg = {"user": "test", "prompt": "original", "model": "gpt-5", "effort": "low"}

    def body(items):
        return provider_call("sdkBody", module="./providers/copilot.mld", cfg=cfg, items=items)

    url = "data:image/png;base64,aW1hZ2U="
    user = {"role": "user", "content": [{"type": "input_text", "text": "look"},
                                       {"type": "input_image", "image_url": url},
                                       {"type": "input_text", "text": " here"}]}
    args = [{"source": "show 1"}, {"source": 'show "🐳"', "timeout_s": 5}]
    calls = [fakes.call("mlld", i, **arg) for i, arg in enumerate(args)]
    items = [user, fakes.say("Working"), *calls,
             *[{"type": "function_call_output", "call_id": c["call_id"], "output": "edited"} for c in calls],
             {"role": "developer", "content": "[harness] unchanged"}, fakes.say("Done")]
    messages = [{"role": "user", "content": [{"type": "text", "text": "look here"},
                                            {"type": "image_url", "image_url": {"url": url}}]},
                {"role": "assistant", "content": "Working", "tool_calls": [
                    {"id": c["call_id"], "function": {"name": "mlld", "arguments": c["arguments"]}} for c in calls]},
                *[{"role": "tool", "tool_call_id": c["call_id"], "content": "edited"} for c in calls],
                {"role": "user", "content": "[harness] unchanged"}, {"role": "assistant", "content": "Done"}]
    assert body(items)["events"] == copilot_bridge.history(messages)
    assert body([dict(calls[0], arguments="{bad json")]) is None
    for invalid in ("file:///image.png", "https://example.org/photo", "data:image/png,plain"):
        assert body([{"role": "user", "content": [{"type": "input_image", "image_url": invalid}]}]) is None


def test_copilot_chunk_boundaries_and_finish_reasons(provider_call):
    def reply(messages, finish="stop"):
        result = {"model": "test", "usage": {"finishReason": finish}, "messages": messages}
        return provider_call("sdkReply", module="./providers/copilot.mld", result=result)

    a = {"toolCallId": "a", "name": "mlld", "arguments": {"source": "show 1"}}
    b = dict(a, toolCallId="b")
    first = {"chunkIndex": 0, "chunkCount": 2, "content": "First ", "toolRequests": [b, a]}
    last = {"chunkIndex": 1, "chunkCount": 2, "content": "second", "toolRequests": [dict(b, arguments={})]}
    message, *calls = reply([first, last])["output"]
    assert message["content"][0]["text"] == "First second"
    assert [call["call_id"] for call in calls] == ["b", "a"]
    assert all(json.loads(call["arguments"]) == a["arguments"] for call in calls)
    assert reply([first]) == reply([last]) == {"status": "interrupted"}
    assert reply([{"toolRequests": [{"name": "mlld"}]}]) == {"status": "interrupted"}
    for reason in ("max_tokens", "length"):
        assert reply([first, last], reason) == {"status": "interrupted"}
        cut = reply([{"content": "partial"}], reason)
        assert cut["status"] == "incomplete" and cut["incomplete_details"] == {"reason": "max_output_tokens"}


def test_copilot_rejects_invalid_edit_before_import(launch, tmp_path, monkeypatch):
    bridge = setup_sdk(tmp_path, monkeypatch)
    imports = []

    def sdk(operation, body=None):
        if operation == "status":
            return {"authenticated": True, "login": "fixture-user"}
        imports.append(body["events"])
        return {"model": "gpt-5", "messages": [{"content": "Done."}], "usage": {}}

    bridge.request.side_effect = sdk
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    photo = {"type": "input_image", "image_url": "https://example.org/photo"}
    (directory / "transcript.json").write_text(json.dumps([{"role": "user", "content": [photo]}]))
    assert run.main(["--resume", directory.name, "-p", "Continue."]) == 0
    assert len(imports) == 2 and "example.org" not in json.dumps(imports)
    assert "last accepted transcript was restored" in json.dumps(imports[1])
    assert fakes.meta(directory)["model_calls"] == 2


def test_copilot_provider(launch, tmp_path, monkeypatch):
    server, store = launch
    bridge = setup_sdk(tmp_path, monkeypatch)
    store.has_login.return_value = False
    calls = []

    def sdk(operation, body=None):
        if operation == "status":
            return {"authenticated": True, "login": "fixture-user"}
        assert operation == "call"
        calls.append(body)
        messages = [{"content": "Done."}]
        if len(calls) == 1:
            tool = {"toolCallId": "one", "name": "mlld", "arguments": {"source": 'show "echo"'}}
            messages = [{"content": "Check", "toolRequests": [tool], "chunkIndex": 0, "chunkCount": 2},
                        {"content": "ing.", "toolRequests": [tool], "chunkIndex": 1, "chunkCount": 2}]
        return {"model": "gpt-5", "messages": messages, "_provider_context_window": 12345,
                "_provider_context_tokens": 12000,
                "usage": {"inputTokens": 50, "outputTokens": 10, "cacheReadTokens": 5, "cacheWriteTokens": 2}}

    bridge.request.side_effect = sdk
    assert run.main() == 0
    assert not server.requests and len(calls) == 2
    assert calls[0]["events"][0]["data"]["content"].endswith("Compute a number.\n")
    assert calls[0]["expected_login"] == "fixture-user"
    assert [t["name"] for t in calls[0]["tools"]] == ["mlld"]
    events = calls[1]["events"]
    assert [e["type"] for e in events] == ["user.message", "assistant.message", "tool.execution_start",
                                          "tool.execution_complete", "user.message"]
    assert events[1]["data"]["content"] == "Checking."
    assert events[2]["data"]["arguments"] == {"source": 'show "echo"'}
    assert events[3]["data"]["toolCallId"] == "one" and "echo" in events[3]["data"]["result"]["content"]
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["last_context_tokens"] == 12000
    assert meta["copilot_window"] == {"model": "gpt-5", "limit": 12345} and meta["input_tokens"] == 100
    assert meta["tool_calls"] == 1 and meta["cached_tokens"] == 10 and meta["cache_write_tokens"] == 4
    assert "fixture-user" not in json.dumps(history_events(directory, conversation=True))
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    store.access_token.assert_not_called()
    bridge.close.assert_called_once()


@pytest.mark.parametrize("case", ["switch", "retry", "refusal"])
def test_copilot_account_and_recovery(launch, tmp_path, monkeypatch, case):
    from firmhand.runtime import copilot

    bridge = setup_sdk(tmp_path, monkeypatch)
    calls = []
    login = "first"

    def sdk(operation, body=None):
        nonlocal login
        if operation == "status":
            return {"authenticated": True, "login": login}
        calls.append(body)
        if case == "retry" and len(calls) == 1:
            raise copilot.CopilotError("untrusted detail", 503)
        if case == "retry":
            return {"messages": [{"content": "OK"}], "model": "gpt-5", "usage": {}}
        login = "second"
        tool = {"toolCallId": "id", "name": "mlld", "arguments": {"source": 'show "test"'}}
        return {"usage": {"contentFilterTriggered": case == "refusal"}, "messages": [{"toolRequests": [tool]}]}

    bridge.request.side_effect = sdk
    runner = Mock(return_value="result")
    monkeypatch.setattr(run.Driver, "tool_mlld", runner)
    assert run.main() == (0 if case == "retry" else 1)
    assert len(calls) == (2 if case == "retry" else 1) and calls[0] == calls[-1]
    assert runner.call_count == (1 if case == "switch" else 0)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert all(b"untrusted detail" not in p.read_bytes() for p in directory.rglob("*") if p.is_file())
    if case == "switch":
        assert "account changed" in fakes.meta(directory)["finish_summary"]


def test_copilot_rejects_custom_destination(launch, tmp_path, monkeypatch):
    bridge = setup_sdk(tmp_path, monkeypatch, api_base=launch[0].url)
    with pytest.raises(run.Stop, match="official SDK"):
        run.main()
    bridge.request.assert_not_called()


def test_copilot_window_rechecks_model_and_ceiling(provider_call):
    def window(limit, configured=None, model="selected"):
        return provider_call("sdkWindow", module="./providers/copilot.mld", model="selected", configured=configured,
                             sample={"model": model, "limit": limit})

    assert window(200000, "120000") == 120000
    assert window(10000, 120000) == 10000
    assert window(200000) == 200000
    assert window(200000, model="previous") is None
    for bad in (0, -2, True, 0.5, "123"):
        assert window(bad) is None


def test_auxiliary_copilot_has_no_conversation_or_tools(launch, tmp_path, monkeypatch):
    bridge = setup_sdk(tmp_path, monkeypatch)

    def sdk(operation, body=None):
        if operation == "status":
            return {"authenticated": True, "login": "fixture-user"}
        return {"model": "gpt-5", "messages": [{"content": "Title"}],
                "_provider_context_window": 12345, "usage": {"inputTokens": 50}}

    bridge.request.side_effect = sdk
    cfg = dict(provider="copilot", auth="auto", model="gpt-5", api_base="https://api.githubcopilot.com")
    assert run.auxiliary(cfg, "Provide a title", "Example") == "Title"
    assert bridge.request.call_args.args[1]["tools"] == []
    assert not (tmp_path / ".firmhand" / "sessions").exists()
    bridge.close.assert_called_once()


def test_chat_interleaved_calls_and_signatures(provider_call):
    def fragment(index, name, args, **vendor):
        return {"index": index, "function": {"name": name, "arguments": args}, **vendor}

    signature = {"google": {"thought_signature": "sample"}}
    deltas = [
        {"tool_calls": [fragment(1, "ml", '{"b":', id="second", extra_content=signature)]},
        {"tool_calls": [fragment(0, "mlld", '{"a":', id="first"), fragment(1, "ld", "2}")]},
        {"tool_calls": [fragment(0, "", "1}")]},
        {},
    ]
    chunks = [{"choices": [{"delta": delta}]} for delta in deltas]
    chunks[-1]["choices"][0]["finish_reason"] = "tool_calls"
    chunks.append({"choices": [], "model": "gateway", "usage": {"completion_tokens": 42}})
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in chunks)
    for tail in ("", "data: [DONE]\n\ndata: {\"error\":true}\n\n"):
        reply = provider_call("assembleChat", module="./providers/chat.mld", body=body + tail, diagnostic=True)
        _, first, second = reply["output"]
        assert first["call_id"] == "first" and first["arguments"] == '{"a":1}'
        assert second["call_id"] == "second" and second["arguments"] == '{"b":2}' and second["name"] == "mlld"
        assert second["vendor"]["extra_content"] == signature
        assert reply["model"] == "gateway" and reply["usage"]["output_tokens"] == 42
        assert reply["_events"] == {"count": len(chunks) + bool(tail), "completed": 1, "items": 3}


def test_chat_damaged_or_late_fragment_cannot_complete_call(provider_call):
    call = {"index": 0, "function": {"name": "mlld", "arguments": "{}"}}
    delta = {"choices": [{"delta": {"tool_calls": [call]}}]}
    frame = f"data: {json.dumps(delta)}\n\n"
    finish = 'data: {"choices":[{"finish_reason":"tool_calls"}]}\n\n'
    for body in (frame + "data: {broken\n\n" + finish, finish + frame):
        reply = provider_call("assembleChat", module="./providers/chat.mld", body=body + "data: [DONE]\n\n")
        assert reply == {"status": "interrupted"}


def test_buffered_anthropic_requires_tool_use_stop(provider_call):
    tool = fake.tool_use("mlld", 1, source="show 1")
    for stop in ("end_turn", "stop_sequence", "max_tokens", "model_context_window_exceeded", "refusal", "tool_use"):
        body = {"stop_reason": stop, "content": [tool]}
        result = provider_call("assembleAnthropic", module="./providers/anthropic.mld", body=body)
        if stop == "tool_use":
            assert result["output"][0]["type"] == "function_call"
        elif stop == "refusal":
            assert result["refusal"] and not result["output"]
        else:
            assert result == {"status": "interrupted"}
