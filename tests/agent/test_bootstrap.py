"""Run the shipped loop as a file, with neither a live SDK process nor a Python driver."""
import contextlib
import json
import subprocess
import time

import pytest

import fake_providers as fake
import fakes
from firmhand.host import driver as run


def test_direct_bootstrap(launch, agent_mlld, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Native answer")], [fakes.call("mlld", 1, source='show "hello"', description="Print")]]
    config = tmp_path / "direct.json"
    command = [agent_mlld, str(run.AGENT_DIR / "agent.mld"), "--task", "Test native input", "--config", str(config)]

    def direct(auth):
        config.write_text(json.dumps(dict(auth=auth, api_base=server.url, model="gw-gpt-6-astra")))
        return subprocess.run(command, capture_output=True, text=True, timeout=15, env={"HOME": str(tmp_path)})

    for mode in ("auto", "api_key"):
        assert direct(mode).returncode != 0
    assert not server.requests
    result = direct("none")
    assert result.returncode == 0, result.stderr.splitlines()[-1]
    reply = json.loads(result.stdout)
    assert reply["answer"] == "Native answer" and reply["status"] == "done"
    assert reply["usage"]["totals"]["input_tokens"] == 1000
    assert reply["balance"]["cost_known"] and reply["balance"]["cost_usd"] > 0
    body, = server.requests
    assert body["model"] == "gw-gpt-6-astra" and body["stream"]
    assert "<context>" in str(body["input"]) and "Test native input" in str(body["input"])
    assert "{transcript_path}" not in body["instructions"] and "transcript.json" in body["instructions"]
    stop = json.loads(direct("none").stdout)
    assert stop["status"] == "requires_workspace" and stop["tools"] == [{"valid": True, "timeout_s": 120}]
    assert len(server.requests) == 2


def invoke(agent_mlld, home, *options):
    command = [agent_mlld, str(run.AGENT_DIR / "agent.mld"), "--task", "First question", *options]
    return subprocess.run(command, capture_output=True, text=True, timeout=30, env={"HOME": str(home)})


@pytest.mark.parametrize("provider, path, answer", [
    ("openai-chat", "/chat/completions", "Chat"), ("anthropic", "/v1/messages", "Messages"),
])
def test_direct_provider_selection(launch, agent_mlld, tmp_path, provider, path, answer):
    home = tmp_path / ".firmhand"
    home.mkdir()
    config = home / "direct.json"
    server = (fake.FakeChat([{"content": answer}]) if provider == "openai-chat"
              else fake.FakeAnthropic([[fake.text(answer)]]))
    with contextlib.closing(server) as api:
        module = run.AGENT_DIR / "providers/transport.mld"
        policy = 'policy @directFixture = { * { http: { private_hosts: ["' + api.url[7:] + '"] } } }\n'
        module.write_text(policy + module.read_text())
        options = dict(provider=provider, api_base=api.url, model="custom")
        config.write_text(json.dumps(dict(options, auth="api_key")))
        refused = invoke(agent_mlld, tmp_path)
        assert refused.returncode != 0 and "official endpoint" in refused.stderr and not api.requests
        config.write_text(json.dumps(dict(options, auth="none")))
        result = invoke(agent_mlld, tmp_path, "--model", "override", "--effort", "high")
        assert result.returncode == 0, result.stderr.splitlines()[-1]
        reply = json.loads(result.stdout)
        assert reply["status"] == "done" and reply["answer"] == answer, reply
        assert api.paths == [path] and api.requests[0]["model"] == "override"
        assert not {"authorization", "x-api-key"}.intersection(api.headers[0])


@pytest.mark.parametrize("extra", [{"model": "other"}, {"tools": []}, {"messages": None}, [["model", "other"]]])
def test_direct_rejects_chat_overrides(launch, agent_mlld, tmp_path, extra):
    with contextlib.closing(fake.FakeChat([{"content": "unexpected"}])) as api:
        home = tmp_path / ".firmhand"
        home.mkdir()
        cfg = dict(provider="openai-chat", api_base=api.url, auth="none", model="local", request_extra=extra)
        (home / "direct.json").write_text(json.dumps(cfg))
        result = invoke(agent_mlld, tmp_path)
        assert result.returncode != 0 and "request_extra" in result.stderr and not api.requests, result.stderr


@pytest.mark.parametrize("budget, expected", [(1, 2), (0, 1)])
def test_direct_retry_budget(launch, agent_mlld, tmp_path, monkeypatch, budget, expected):
    server, _ = launch
    server.script = [[], [fakes.say("Recovered")]]
    config = tmp_path / "direct.json"
    config.write_text(json.dumps(dict(auth="none", api_base=server.url, retry_budget_s=budget, max_turns=1)))
    original = fakes.send_sse

    timestamps = []

    def transient(handler, events):
        timestamps.append(time.monotonic())
        if len(server.requests) == 1:
            return fakes.send_json(handler, 503, {"message": "private diagnostic"}, {"Retry-After": "0.1"})
        return original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", transient)
    result = invoke(agent_mlld, tmp_path, "--config", str(config))
    assert result.returncode == 0, result.stderr.splitlines()[-1]
    assert "private diagnostic" not in result.stdout
    reply = json.loads(result.stdout)
    assert len(server.requests) == expected, reply
    if budget:
        assert timestamps[1] - timestamps[0] >= 0.1
        assert server.requests[0] == server.requests[1]
        assert reply["answer"] == "Recovered" and reply["usage"]["totals"]["model_calls"] == 1
    else:
        assert reply["http"] == 503


def test_direct_conversation(launch, agent_mlld, tmp_path):
    server, _ = launch
    server.script = [[], [fakes.say("First answer")], [fakes.say("Second answer")]]
    config = tmp_path / "direct.json"
    config.write_text(json.dumps(dict(auth="none", api_base=server.url, max_turns=2)))
    command = [agent_mlld, str(run.AGENT_DIR / "agent.mld"), "--conversation", "--config", str(config)]

    def converse(questions):
        return subprocess.run(command, input=json.dumps(questions), capture_output=True, text=True,
                              timeout=45, env={"HOME": str(tmp_path)})

    assert converse(["First question", " "]).returncode != 0 and not server.requests
    result = converse(["First question", "Next question"])
    assert result.returncode == 0, result.stderr.splitlines()[-1]
    reply = json.loads(result.stdout)
    assert reply.get("answers") == ["First answer", "Second answer"], reply
    assert reply["answer"] == "Second answer" and reply["usage"]["totals"]["model_calls"] == 3
    first, repeated, last = server.requests
    assert first == repeated and "Next question" not in str(first)
    assert str(last["input"]).count("<context>") == 1
    assert "First answer" in str(last["input"]) and last["input"][-1]["content"][0]["text"] == "Next question"
