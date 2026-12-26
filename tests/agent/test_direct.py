"""Exercise the standalone workspace launcher without a Python agent or driver."""
import base64
import contextlib
import hashlib
import json
import os
import secrets
import subprocess
from pathlib import Path

import pytest

import fake_providers as fake
import fakes
from firmhand.host import driver as run


@pytest.fixture(scope="module", autouse=True)
def workspace_runtime(agent_mlld):
    # A direct import on older interpreters would try to download a registry module.
    probe = 'policy @probe = { * { capabilities: { workspace_run: true } } }'
    result = subprocess.run([agent_mlld, "-e", probe], cwd=run.AGENT_DIR, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=10)
    if "Unknown key `workspace_run`" in result.stderr:
        pytest.skip("Workspace execution needs mlld with @mlld/run (mlld-lang/mlld#719)")
    assert result.returncode == 0, result.stderr


@pytest.fixture
def standalone(launch, agent_mlld, tmp_path):
    server, _ = launch

    def invoke(*responses, prompts=None, reject=None, shell=False, api=server, keys=None, resume=None,
               transfer=False, environment=None, **options):
        api.script = api.script[:len(api.requests)] + list(responses)
        count = len(api.requests)
        config = tmp_path / "direct.json"
        config.write_text(json.dumps({"auth": "none", "api_base": api.url, **options}))
        command = ["/bin/sh", run.AGENT_DIR / "direct.sh", "--config", config]
        command.extend(["--conversation"] if prompts else ["--task", "Test native input"])
        if resume:
            command.extend(["--resume", resume])
        if transfer:
            command.append("--allow-account-change")
        env = dict(HOME=str(tmp_path), FIRMHAND_MLLD_BIN=agent_mlld, TMPDIR=os.environ.get("TMPDIR", "/tmp"))
        env.update(keys if keys is not None else dict(OPENAI_API_KEY="marker", ANTHROPIC_API_KEY="marker"))
        env.update(environment or {})
        if shell:
            # Do not nest a second kernel box inside the test runner for these fixed local commands.
            env["MLLD_BOX"] = "off"
        result = subprocess.run(command, input=json.dumps(prompts) if prompts else None,
                                capture_output=True, text=True, timeout=45, env=env)
        if reject:
            assert result.returncode != 0 and reject in result.stderr, result.stderr
            assert len(api.requests) == count
            return
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    return server, invoke


def outputs(server):
    return [item["output"] for item in server.requests[-1]["input"] if item.get("type") == "function_call_output"]


def test_direct_workspace(standalone):
    server, invoke = standalone
    Path("sample.txt").write_text("from workspace")
    reply = invoke([fakes.call("mlld", 1, source='const @text = <sample.txt>\nshow @text', description="Read"),
                    fakes.call("mlld", 2, source='output "done" to "result.txt"')], [fakes.say("All done")])
    assert reply.get("answer") == "All done" and reply["status"] == "done", reply
    assert reply["usage"]["totals"]["model_calls"] == 2
    assert "from workspace" not in str(reply)
    assert str(Path.cwd().resolve()) in str(server.requests[0]["input"])
    first, second = outputs(server)
    assert first.startswith("from workspace\n[exit 0") and ".src:file" in first
    assert second.startswith("[exit 0") and Path("result.txt").read_text().strip() == "done"
    assert not (run.AGENT_DIR / "result.txt").exists()


@pytest.mark.parametrize("keep", [True, False])
def test_direct_reasoning_retention(standalone, tmp_path, keep):
    server, invoke = standalone
    options = {} if keep else {"keep_reasoning_items": False}
    reply = invoke([fakes.call("mlld", 1, source='show "ok"')], [fakes.say("Done")], **options)
    assert reply["usage"]["totals"]["reasoning_tokens"] == 40
    assert any(i.get("type") == "reasoning" for i in server.requests[1]["input"]) is keep
    folder, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert ("encrypted_content" in (folder / "transcript.json").read_text()) is keep
    invoke([fakes.say("Resumed")], resume=folder.name, **options)
    assert sum(i.get("type") == "reasoning" for i in server.requests[-1]["input"]) == (2 if keep else 0)


def test_direct_chat_config_rejected_before_session_creation(standalone, tmp_path):
    _, invoke = standalone
    with contextlib.closing(fake.FakeChat([{"content": "unexpected"}])) as api:
        invoke(api=api, provider="openai-chat", model="local", reject="request_extra",
               model_options={"local": {"request_extra": {"tools": []}}})
    assert not list((tmp_path / ".firmhand/sessions").glob("*/transcript.json"))


def test_direct_chat_resume_validates_the_saved_model_before_saving(standalone, tmp_path):
    _, invoke = standalone
    with contextlib.closing(fake.FakeChat([])) as api:
        pin_test_provider(api)
        cfg = dict(api=api, provider="openai-chat")
        sid = invoke({"content": "First"}, model="saved", **cfg)["session"]
        folder = tmp_path / ".firmhand/sessions" / sid
        before = fakes.transcript(folder), fakes.meta(folder)
        invalid = {"request_extra": {"model": "elsewhere"}}
        invoke(resume=sid, model="default", model_options={"saved": invalid}, reject="request_extra", **cfg)
        assert (fakes.transcript(folder), fakes.meta(folder)) == before
        invoke({"content": "Second"}, resume=sid, model="default", model_options={"default": invalid}, **cfg)
        assert [body["model"] for body in api.requests] == ["saved", "saved"]


def test_direct_validation_and_clipping(standalone):
    server, invoke = standalone
    invoke([fakes.call("mlld", 1, source='output "bad" to "bad.txt"', timeout_s=0),
            fakes.call("other", 2, source='output "bad" to "bad.txt"'),
            fakes.call("mlld", 3, source='show "🍎abcdef🍏"')], [fakes.say("Done")], tool_output_max_chars=4)
    bad, unknown, clipped = outputs(server)
    assert "timeout_s" in bad and "unknown tool" in unknown and not Path("bad.txt").exists()
    assert clipped.startswith("🍎a\n…[5 chars truncated]…\n🍏\n[exit 0")


def test_direct_isolation(standalone):
    server, invoke = standalone
    inspect = """run cmd {
  sh -c 'if [ -n "$OPENAI_API_KEY$ANTHROPIC_API_KEY" ]; then echo present; else echo absent; fi'
}"""
    nested = 'import { @process } from @mlld/run\nconst @r = @process(\'output "bad" to "bad.txt"\')'
    reply = invoke([fakes.call("mlld", 1, source=inspect),
                    fakes.call("mlld", 2, source='const .secret @v = "not for provider"\nshow @v'),
                    fakes.call("mlld", 3, source=nested)], [fakes.say("Done")], shell=True)
    check, protected, child = outputs(server)
    assert check.startswith("absent"), check
    assert protected == "[withheld: secret]" and "not for provider" not in str(reply)
    assert "[exit 1" in child and not Path("bad.txt").exists()


def test_direct_conversation_after_tool(standalone):
    server, invoke = standalone
    reply = invoke([fakes.call("mlld", 1, source='show "ok"')], [fakes.say("First")], [fakes.say("Second")],
                   prompts=["A", "B"], max_turns=2)
    assert reply["answers"] == ["First", "Second"]
    assert len(server.requests) == 3 and len(outputs(server)) == 1
    assert server.requests[-1]["input"][-1]["content"][0]["text"] == "B"


def test_direct_workspace_turn_limit(standalone, tmp_path):
    server, invoke = standalone
    reply = invoke([fakes.call("mlld", 1, source='show "ok"')], max_turns=1)
    assert reply["status"] == "stopped_max_turns" and len(server.requests) == 1
    meta = fakes.meta(tmp_path / ".firmhand/sessions" / reply["session"])
    assert meta["status"] == "error" and meta["finish_summary"] == "stopped_max_turns"


def test_direct_refusal(standalone, tmp_path):
    server, invoke = standalone
    refusal = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}
    reply = invoke([fakes.call("mlld", 1, source='output "bad" to "bad.txt"'), refusal])
    assert reply["status"] == "refused" and len(server.requests) == 1 and not Path("bad.txt").exists()
    folder = tmp_path / ".firmhand/sessions" / reply["session"]
    assert not any(b"bad.txt" in f.read_bytes() for f in folder.rglob("*") if f.is_file())


def test_direct_workspace_guards(standalone, tmp_path):
    _, invoke = standalone
    invoke(auth="api_key", reject="official endpoint")
    invoke(auth="api_key", keys={}, api_base="https://api.openai.com/v1", reject="Set OPENAI_API_KEY")
    (tmp_path / "mlld-config.json").write_text("{}")
    invoke(reject="policy session")


def test_direct_timeout(standalone):
    server, invoke = standalone
    invoke([fakes.call("mlld", 1, source="run cmd { sleep 3 }")], [fakes.say("Done")], shell=True, bash_timeout_s=1)
    assert outputs(server) == ["[killed after 1s timeout]"]


def test_direct_dispatch_policy(standalone):
    server, invoke = standalone
    script = run.AGENT_DIR / "workspace.mld"
    policy = 'policy @testGate = { .untrusted { deny: [.op:tool:w] } }\n'
    script.write_text(policy + script.read_text())
    invoke([fakes.call("mlld", 1, source='output "bad" to "bad.txt"')], [fakes.say("Done")])
    assert "policy denied" in outputs(server)[0] and not Path("bad.txt").exists()


def pin_test_provider(api):
    # Change the official destinations only in the agent copy. Keyed tests never contact a public host.
    root = run.AGENT_DIR
    catalog = root / "catalog.json"
    data = json.loads(catalog.read_text())
    data["defaults"]["api_base"] = api.url
    catalog.write_text(json.dumps(data))
    bootstrap = root / "bootstrap.mld"
    bootstrap.write_text(bootstrap.read_text().replace("https://api.anthropic.com", api.url))
    transport = root / "providers/transport.mld"
    source = transport.read_text().replace("api.anthropic.com", "127.0.0.1").replace("api.openai.com", "127.0.0.1")
    policy = 'policy @localProvider = { * { http: { private_hosts: ["' + api.url[7:] + '"] } } }\n'
    transport.write_text(policy + source)


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_direct_keyed_workspace(standalone, provider):
    _, invoke = standalone
    servers = {"openai-responses": fakes.FakeResponses, "openai-chat": fake.FakeChat, "anthropic": fake.FakeAnthropic}
    keys = {name: secrets.token_urlsafe() for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
    with contextlib.closing(servers[provider]([])) as api:
        pin_test_provider(api)
        args = {"source": 'const @text = <sample.txt>\nshow @text', "description": "Read"}
        Path("sample.txt").write_text("workspace result")
        script = {
            "openai-responses": [[fakes.call("mlld", 1, **args)], [fakes.say("Done")]],
            "openai-chat": [{"tool_calls": [("mlld", args)]}, {"content": "Done"}],
            "anthropic": [[fake.tool_use("mlld", 1, **args)], [fake.text("Done")]],
        }
        reply = invoke(*script[provider], provider=provider, api=api, keys=keys, auth="api_key", model="custom")
        assert reply["status"] == "done" and reply["answer"] == "Done"
        assert reply["usage"]["totals"]["model_calls"] == len(api.requests) == 2
        assert "workspace result" in str(api.requests[1])
        assert not any(key in str((api.requests, reply)) for key in keys.values())
        for raw in api.headers:
            headers = {name.lower(): value for name, value in raw.items()}
            if provider == "anthropic":
                assert headers.get("x-api-key") == keys["ANTHROPIC_API_KEY"] and "authorization" not in headers
            else:
                assert headers.get("authorization") == "Bearer " + keys["OPENAI_API_KEY"] and "x-api-key" not in headers


def test_direct_keyed_isolation(standalone):
    server, invoke = standalone
    pin_test_provider(server)
    keys = {name: secrets.token_urlsafe() for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
    # Reserve both the selected and absent provider sources. Neither check ever prints a value.
    selected = '''secret @alias = { from: "env:OPENAI_API_KEY", as: "CHECK" }
run cmd { true } using secret:alias'''
    absent = '''policy @child = { * { secrets: { alias: { from: "env:ANTHROPIC_API_KEY", as: "CHECK" } } } }
run cmd { true } using secret:alias'''
    inspect = """run cmd {
  sh -c 'if [ -n "$OPENAI_API_KEY$ANTHROPIC_API_KEY" ]; then echo present; else echo absent; fi'
}"""
    ambient = 'const @status = @input.env.OPENAI_API_KEY ? "present" : "absent"\nshow @status'
    calls = [fakes.call("mlld", i, source=source) for i, source in enumerate([selected, absent, inspect, ambient], 1)]
    reply = invoke(calls, [fakes.say("Done")], auth="api_key", keys=keys, shell=True)
    direct, policy, command, env = outputs(server)
    assert "POLICY_DENIED" in direct and "POLICY_DENIED" in policy
    assert command.startswith("absent") and env.startswith("absent") and reply["answer"] == "Done"


def test_direct_requires_reserved_source_denial(standalone):
    server, invoke = standalone
    pin_test_provider(server)
    # A missing environment variable alone is not proof that this interpreter has the #723 fix.
    script = run.AGENT_DIR / "workspace.mld"
    script.write_text(script.read_text().replace("env:FIRMHAND_NEXT_ACCESS", "env:UNRESERVED_TEST_SOURCE"))
    invoke(auth="api_key", reject="workspace credential isolation")


def test_standalone_history_and_resume(standalone, tmp_path, capsys):
    server, invoke = standalone
    Path("sample.txt").write_text("first-private-middle-last")
    reply = invoke([fakes.call("mlld", 1, source='const @t = <sample.txt>\nshow @t')], [fakes.say("Done")],
                   tool_output_max_chars=6)
    sid = reply["session"]
    folder = tmp_path / ".firmhand/sessions" / sid
    saved = fakes.transcript(folder)
    assert run.main(["--history", sid]) == 0
    assert json.loads(capsys.readouterr().out) == {"turn": 2, "items": saved}
    assert not any(b"private-middle" in f.read_bytes() for f in folder.rglob("*") if f.is_file())
    Path("sample.txt").unlink()
    result = invoke([fakes.say("Resumed")], resume=sid)
    assert result["answer"] == "Resumed" and result["session"] == sid
    assert len(server.requests) == result["usage"]["totals"]["model_calls"] == 3
    assert server.requests[0]["prompt_cache_key"] == server.requests[-1]["prompt_cache_key"]
    assert len(outputs(server)) == 1 and "truncated" in outputs(server)[0]
    assert run.main(["--history", sid]) == 0
    assert json.loads(capsys.readouterr().out) == {"turn": 3, "items": fakes.transcript(folder)}


def test_gateway_tags_across_launchers(standalone, tmp_path, monkeypatch):
    _, invoke = standalone
    with contextlib.closing(fake.FakeChat([])) as api:
        pin_test_provider(api)
        model = "gw-gemini-test"
        keys = {"OPENAI_API_KEY": secrets.token_urlsafe()}
        monkeypatch.setenv("FIXTURE_KEY", keys["OPENAI_API_KEY"])
        cfg = dict(provider="openai-chat", api=api, model=model, keys=keys, auth="api_key")
        sid = invoke({"content": "First"}, accounts={"gw-": "first"}, **cfg)["session"]
        home = tmp_path / ".firmhand"
        gateway = dict(api_base=api.url, api_key_env="FIXTURE_KEY", accounts={"gw-": "first", "alt-": "another"})
        (home / "config.json").write_text(json.dumps(dict(gateway=gateway, model=model)))
        api.script.append({"content": "Hosted"})
        args = ["--resume", sid, "-p", "Continue"]
        assert run.main(args) == 0
        before = fakes.meta(home / "sessions" / sid), fakes.transcript(home / "sessions" / sid)
        move = dict(resume=sid, accounts={"gw-": "second"}, **cfg)
        invoke(reject="--allow-account-change", **move)
        assert before == (fakes.meta(home / "sessions" / sid), fakes.transcript(home / "sessions" / sid))
        invoke({"content": "Moved"}, transfer=True, **move)
        invoke({"content": "Same"}, **move)
        with pytest.raises(run.Stop, match="--allow-account-change"):
            run.main(args)
        assert [r["model"] for r in api.requests] == ["gw/gemini-test@first"] * 2 + ["gw/gemini-test@second"] * 2


def test_standalone_hosted_round_trip(standalone, tmp_path):
    server, invoke = standalone
    sid = invoke([fakes.say("First")], model="local")["session"]
    home = tmp_path / ".firmhand"
    folder = home / "sessions" / sid
    meta = fakes.meta(folder)
    assert meta["transcript_sha"] == hashlib.sha256((folder / "transcript.json").read_bytes()).hexdigest()
    cfg = dict(provider="openai-responses", auth="none", api_base=server.url, model="local")
    (home / "config.json").write_text(json.dumps(cfg))
    server.script.append([fakes.say("Second")])
    assert run.main(["--resume", sid, "-p", "Hosted follow-up"]) == 0
    assert "First" in str(server.requests[-1]["input"])
    result = invoke([fakes.say("Third")], resume=sid)
    assert result["usage"]["totals"]["model_calls"] == 3
    assert "Second" in str(server.requests[-1]["input"])
    assert len({r["prompt_cache_key"] for r in server.requests}) == 1


def test_standalone_resume_guards(standalone, tmp_path):
    server, invoke = standalone
    sid = invoke([fakes.say("First")])["session"]
    folder = tmp_path / ".firmhand/sessions" / sid
    invoke(resume="../" + sid, reject="Unknown session")
    with run.agent.Agent(folder)._session_lock():
        invoke(resume=sid, reject="Session is busy")
    invoke(resume=sid, api_base=server.url + "/other", reject="--allow-account-change")
    path = folder / "transcript.json"
    path.unlink()
    path.symlink_to(folder / "config.json")
    invoke(resume=sid, reject="linked transcript")
    path.unlink()
    tape, = (folder / ".llm/tapes/history").glob("*.tape.jsonl")
    tape.write_bytes(tape.read_bytes().replace(b"Test native input", b"Changed input"))
    invoke(resume=sid, reject="verify failed")


def test_standalone_keyed_transfer(standalone, tmp_path):
    server, invoke = standalone
    pin_test_provider(server)
    keys = {"OPENAI_API_KEY": secrets.token_urlsafe()}
    sid = invoke([fakes.say("First")], keys=keys, auth="api_key")["session"]
    folder = tmp_path / ".firmhand/sessions" / sid
    assert not any(keys["OPENAI_API_KEY"].encode() in f.read_bytes() for f in folder.rglob("*") if f.is_file())
    invoke(resume=sid, auth="api_key", reject="--allow-account-change")
    reply = invoke([fakes.say("Second")], resume=sid, auth="api_key", transfer=True)
    assert reply["answer"] == "Second" and "First" in str(server.requests[-1]["input"])


def test_standalone_recovers_hosted_batch(standalone, tmp_path, monkeypatch):
    server, invoke = standalone
    home = tmp_path / ".firmhand"
    home.mkdir(exist_ok=True)
    # Keep the hosted tape inside this fixture even when TMPDIR is inside a checkout.
    (home / "mlld-config.json").write_text("{}")
    cfg = dict(provider="openai-responses", auth="none", api_base=server.url, model="local")
    (home / "config.json").write_text(json.dumps(cfg))
    server.script = [[fakes.call("mlld", i, source='output "bad" to "bad.txt"') for i in (1, 2)]]

    def stop(*args):
        raise run.HistoryError("interrupted")

    monkeypatch.setattr(run.Driver, "tool_mlld", stop)
    assert run.main() == 1
    folder, = (home / "sessions").iterdir()
    result = invoke([fakes.say("Recovered")], resume=folder.name)
    assert result["usage"]["totals"]["model_calls"] == 2
    first, second = outputs(server)
    assert "Outcome unknown" in first and "Not started" in second
    assert not Path("bad.txt").exists()


def test_standalone_withheld_id_survives_resume(standalone, tmp_path):
    server, invoke = standalone
    Path("private.txt").write_text("protected marker")
    script = 'const .secret @text = <private.txt>\nshow @text'
    reply = invoke([fakes.call("mlld", 1, source=script)], [fakes.say("First")])
    assert outputs(server) == ["[withheld: secret]"]
    folder = tmp_path / ".firmhand/sessions" / reply["session"]
    path = folder / "transcript.json"
    path.write_text(path.read_text().replace("[withheld: secret]", "protected marker"))
    reused = 'const @text = <private.txt>\nshow @text'
    invoke([fakes.call("mlld", 1, source=reused)], [fakes.say("Second")], resume=reply["session"])
    assert outputs(server) == ["[withheld: secret]"] * 2
    assert "protected marker" not in str(server.requests)
    assert not any(b"protected marker" in f.read_bytes() for f in folder.rglob("*") if f.is_file())


def edit_script(items):
    def edit(body):
        path = body["instructions"].split("Your editable context is stored in ")[1].split(". The framework")[0]
        return [fakes.call("mlld", 1, source=f'output {json.dumps(items)} to {json.dumps(path)}')]

    return edit


def test_standalone_tool_edit(standalone, tmp_path, capsys):
    server, invoke = standalone
    replacement = [{"role": "user", "content": "Shorter version"}]
    reply = invoke(edit_script(replacement), [fakes.say("After edit")])
    folder = tmp_path / ".firmhand/sessions" / reply["session"]
    assert str(folder / "transcript.json") in server.requests[0]["instructions"]
    sent = server.requests[-1]["input"]
    assert outputs(server)[0].startswith("[exit 0")
    assert sent[0] == replacement[0] and "Test native input" not in str(sent)
    assert any("loaded your edited" in text for text in fakes.developer_texts(sent))
    assert fakes.meta(folder)["transcript_edits"] == 1
    assert run.main(["--history", folder.name]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(folder)


def test_standalone_resume_edit(standalone, tmp_path):
    server, invoke = standalone
    sid = invoke([fakes.say("Original")])["session"]
    path = tmp_path / ".firmhand/sessions" / sid / "transcript.json"
    path.write_text(json.dumps({"items": [{"role": "user", "content": "Shorter"}]}))
    invoke([fakes.say("Edited")], resume=sid)
    assert server.requests[-1]["input"][0]["content"] == "Shorter"
    path.write_text("{invalid")
    invoke([fakes.say("Next")], resume=sid)
    assert "Edited" in str(server.requests[-1]["input"]) and "Original" not in str(server.requests[-1]["input"])
    assert "could not be loaded" in path.read_text()


@pytest.mark.parametrize("transfer", [True, False])
def test_standalone_edit_rollback_after_stop(standalone, monkeypatch, tmp_path, transfer):
    server, invoke = standalone
    first = invoke(edit_script([{"role": "user", "content": "Bad edit"}]), max_turns=1)
    sid = first["session"]
    original = fakes.send_sse

    def reject(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 400, {"error": {"message": "invalid transcript"}})
        return original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", reject)
    if transfer:
        reply = invoke([], resume=sid, transfer=True, api_base=server.url + "/other")
        assert reply["http"] == 400 and len(server.requests) == 2
        assert server.requests[-1]["input"][0]["content"] == "Bad edit"
        return
    reply = invoke([], [fakes.say("Recovered")], resume=sid)
    assert reply["answer"] == "Recovered" and reply["usage"]["totals"]["model_calls"] == 2
    assert server.requests[1]["input"][0]["content"] == "Bad edit"
    retry = server.requests[2]["input"]
    assert "Test native input" in str(retry[0]) and "last accepted transcript" in str(retry[-1])
    assert len(outputs(server)) == 1 and len(server.requests) == 3
    assert fakes.transcript(tmp_path / ".firmhand/sessions" / sid)[0] == retry[0]


def image_message(*paths):
    blocks = [{"type": "input_image", "image_url": str(path), "detail": "low"} for path in paths]
    return [{"type": "message", "role": "user", "content": blocks}]


def test_standalone_image_snapshot(standalone, tmp_path):
    server, invoke = standalone
    path = Path("capture image $(touch unexpected).gif")
    data = b"GIF89a\x00\xffexample"
    path.write_bytes(data)
    reply = invoke(edit_script(image_message(path)), [fakes.say("Seen")])
    folder = tmp_path / ".firmhand/sessions" / reply["session"]
    block = server.requests[-1]["input"][0]["content"][0]
    encoded = "data:image/gif;base64," + base64.b64encode(data).decode()
    assert block == {"type": "input_image", "image_url": encoded, "detail": "low"}
    digest = hashlib.sha256(data).hexdigest()
    ref = "firmhand-image:" + digest
    assert fakes.transcript(folder)[0]["content"][0]["image_url"] == ref
    blob = folder / "image-blobs" / digest
    assert blob.read_bytes() == data and not Path("unexpected").exists()
    path.unlink()
    cfg = dict(provider="openai-responses", auth="none", api_base=server.url, model="local")
    (folder.parent.parent / "config.json").write_text(json.dumps(cfg))
    server.script.append([fakes.say("Hosted")])
    assert run.main(["--resume", folder.name, "-p", "Hosted follow-up"]) == 0
    assert server.requests[-1]["input"][0]["content"][0] == block
    invoke([fakes.say("Again")], resume=folder.name)
    assert server.requests[-1]["input"][0]["content"][0] == block
    assert not any(encoded.encode() in f.read_bytes() for f in folder.rglob("*") if f.is_file())
    blob.write_bytes(b"GIF89aChanged")
    invoke([fakes.say("Ignored")], resume=folder.name)
    assert "snapshot has changed" in server.requests[-1]["input"][0]["content"][0]["text"]


def test_standalone_image_checks(standalone, tmp_path):
    server, invoke = standalone
    gif = Path("sample file.gif").resolve()
    gif.write_bytes(b"GIF89aData")
    Path("bad.png").write_bytes(b"not PNG")
    Path("big.png").write_bytes(b"GIF89aTOOBIG")
    Path("outside").symlink_to("/etc/hosts")
    items = image_message(gif.as_uri(), "file://other" + str(gif), "bad.png", "big.png", "outside",
                          "firmhand-image:../sample", "https://example.com/image.png")
    reply = invoke(edit_script(items), [fakes.say("Checked")], image_max_bytes=10)
    uri, remote, bad, big, link, invalid, public = server.requests[-1]["input"][0]["content"]
    assert uri["image_url"].startswith("data:image/gif;")
    assert "not a local file URL" in remote["text"]
    assert "not a supported" in bad["text"] and "too large" in big["text"]
    assert "outside the working" in link["text"] and "invalid image snapshot" in invalid["text"]
    assert public == items[0]["content"][-1]
    folder = tmp_path / ".firmhand/sessions" / reply["session"]
    blob, = (folder / "image-blobs").iterdir()
    blob.unlink()
    blob.symlink_to(gif)
    invoke([fakes.say("Blocked")], resume=folder.name)
    assert "invalid image snapshot" in server.requests[-1]["input"][0]["content"][0]["text"]


@pytest.mark.parametrize("provider", ["openai-chat", "anthropic"])
def test_standalone_image_provider(standalone, tmp_path, provider):
    _, invoke = standalone
    chat = provider == "openai-chat"
    server = fake.FakeChat if chat else fake.FakeAnthropic
    with contextlib.closing(server([])) as api:
        pin_test_provider(api)
        answer = {"content": "Done"} if chat else [fake.text("Done")]
        options = dict(provider=provider, api=api, model="local")
        sid = invoke(answer, **options)["session"]
        folder = tmp_path / ".firmhand/sessions" / sid
        data = b"GIF89aImage"
        Path("image.gif").write_bytes(data)
        (folder / "transcript.json").write_text(json.dumps(image_message("image.gif")))
        invoke(answer, resume=sid, **options)
        parts = [m["content"] for m in api.requests[-1]["messages"] if m["role"] == "user"][0]
        encoded = base64.b64encode(data).decode()
        if chat:
            assert parts[0]["image_url"]["url"] == "data:image/gif;base64," + encoded
        else:
            assert parts[0]["source"] == {"type": "base64", "media_type": "image/gif", "data": encoded}
        assert fakes.transcript(folder)[0]["content"][0]["image_url"].startswith("firmhand-image:")


def test_standalone_image_rejection(standalone, tmp_path, monkeypatch):
    server, invoke = standalone
    Path("tiny.gif").write_bytes(b"GIF89a")
    original = fakes.send_sse

    def reject(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 400, {"error": {"code": "invalid_image_url"}})
        return original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", reject)
    sid = invoke(edit_script(image_message("tiny.gif")), [], [fakes.say("Recovered")])["session"]
    assert "data:image/gif" in str(server.requests[1]["input"])
    assert "data:image/" not in str(server.requests[2]["input"]) and len(outputs(server)) == 1
    invoke([fakes.say("Again")], resume=sid)
    assert "data:image/" not in str(server.requests[-1]["input"])
    assert "firmhand-image:" not in str(fakes.transcript(tmp_path / ".firmhand/sessions" / sid))


def skill(root, folder, name, description, disabled=""):
    path = root / "skills" / folder / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f'---\nname: "{name}"\ndescription: {description}\ndisable-model-invocation: {disabled}\n---\n'
                    "Never include skill bodies.")


@pytest.mark.parametrize("trust", ["trusted", "untrusted", None])
def test_standalone_context(standalone, tmp_path, monkeypatch, trust, agent_mlld):
    server, invoke = standalone
    home = tmp_path / "personal settings"
    repo = Path.cwd()
    subprocess.run(["git", "init", "-q"], check=True)
    work = repo / "sub dir" / "leaf"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    env = dict(FIRMHAND_HOME=str(home), SHELL="/bin/zsh")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    skill(home, "first", "shared", "personal skill")
    skill(home, "second", "", "personal fallback")
    skill(repo / ".agents", "first", "shared", "disabled override", "YeS")
    skill(repo / ".firmhand", "second", "project", ">-\n  a multi-line\n  description")
    skill(work / ".agents", "first", "overridden", "root skill")
    skill(work / ".firmhand", "last", "overridden", "'visible override'")
    skill(work.parent / ".agents", "hidden", "other", "intermediate skills not included")
    (home / "AGENTS.md").write_text("Personal instructions.")
    (repo / "AGENTS.md").write_text("Outer rules.")
    (repo / "CLAUDE.md").write_text("Ignore when AGENTS.md exists.")
    (work.parent / "CLAUDE.md").write_text("Middle rules.")
    (work / "AGENTS.md").write_text("Inner rules. 🎈")
    projects = {str(work): "trusted"}
    if trust:
        projects[str(repo)] = trust
    (home / "config.json").write_text(json.dumps(dict(projects=projects, unrelated="settings stay private")))
    trusted = trust == "trusted"
    expected = run.session.context_block(work, project=trusted) + "Test native input\n"
    reply = invoke([fakes.say("Read")], environment=env, project_instructions=True, projects={str(repo): "trusted"})
    actual = server.requests[0]["input"][0]["content"][0]["text"]
    assert actual == expected
    assert run.native_context(agent_mlld, work, project=trusted) + "Test native input\n" == actual
    assert ("Outer rules" in actual) == trusted and ("personal skill" in actual) != trusted
    assert "Never include" not in actual and "disabled override" not in actual
    folder = home / "sessions" / reply["session"]
    assert json.loads((folder / "config.json").read_text())["project_instructions"] is trusted
    assert (folder / "task.md").read_text().rstrip() == expected.rstrip()
    for f in folder.rglob("*"):
        if f.is_file():
            data = f.read_bytes()
            assert b"settings stay private" not in data and b"Never include skill bodies" not in data
    if trusted:
        (home / "config.json").write_text("{}")
        (home / "AGENTS.md").write_text("Changed personal instructions.")
        (work / "AGENTS.md").write_text("Changed project instructions.")
        invoke([fakes.say("Again")], resume=folder.name, environment=env)
        follow = server.requests[-1]["input"]
        assert follow[0]["content"][0]["text"] == expected and str(follow).count("<context>") == 1


def test_standalone_context_boundaries(standalone, tmp_path, agent_mlld, monkeypatch):
    server, invoke = standalone
    repo = Path.cwd()
    subprocess.run(["git", "init", "-q"], check=True)
    home = tmp_path / ".firmhand"
    home.mkdir()
    (home / "config.json").write_text(json.dumps(dict(projects={str(repo): "trusted"})))
    outside = tmp_path / "private.md"
    outside.write_text("---\ndescription: outside metadata\n---\nprivate content")
    (repo / "AGENTS.md").symlink_to(outside)
    (home / "AGENTS.md").write_text("🎈" * 40000 + "skip the tail")
    (repo / ".agents" / "skills" / "escape").mkdir(parents=True)
    (repo / ".agents" / "skills" / "escape" / "SKILL.md").symlink_to(outside)
    skill(tmp_path, "hidden", "linked", "hidden description")
    (repo / ".firmhand").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("SHELL", "/bin/sh")
    invoke([fakes.say("Safe")], environment={"SHELL": "/bin/sh"})
    actual = server.requests[0]["input"][0]["content"][0]["text"]
    assert run.native_context(agent_mlld, repo, project=True) + "Test native input\n" == actual
    assert "outside metadata" not in actual and "private content" not in actual and "hidden description" not in actual
    assert "skip the tail" not in actual and "[truncated; full file:" in actual and actual.count("🎈") == 40000


def test_shared_context_links(standalone, tmp_path, monkeypatch):
    server, invoke = standalone
    repo = Path.cwd()
    subprocess.run(["git", "init", "-q"], check=True)
    home = tmp_path / ".firmhand"
    home.mkdir()
    settings = dict(projects={str(repo): "trusted"}, provider="openai-responses", auth="none",
                    api_base=server.url, model="local", unrelated="private settings")
    (home / "config.json").write_text(json.dumps(settings))
    (home / "style.md").write_text("Personal style")
    (home / "AGENTS.md").symlink_to("style.md")
    skill(home, "personal", "local", "personal link")
    path = home / "skills/personal/SKILL.md"
    path.rename(path.with_name("body.md"))
    path.symlink_to("body.md")
    (home / "skills/escape").mkdir()
    (home / "skills/escape/SKILL.md").symlink_to(home / "config.json")
    (repo / "rules.md").write_text("From git root")
    skill(repo, "tool", "", "project link")
    (repo / ".agents").mkdir()
    (repo / ".agents/skills").symlink_to("../skills", target_is_directory=True)
    sibling = repo.with_name(repo.name + "-outside")
    sibling.mkdir()
    (sibling / "rules.md").write_text("External rule")
    skill(sibling, "outside", "", "external skill")
    (repo / "AGENTS.md").symlink_to(sibling / "rules.md")
    (repo / "CLAUDE.md").write_text("Safe fallback")
    (repo / "skills/outside").symlink_to(sibling / "skills/outside", target_is_directory=True)
    (repo / "skills/newline").mkdir()
    (repo / "target\n").write_text("---\ndescription: correct target\n---\n")
    (repo / "target").symlink_to(sibling / "skills/outside/SKILL.md")
    (repo / "skills/newline/SKILL.md").symlink_to("../../target\n")
    work = repo / "sub"
    work.mkdir()
    (work / "AGENTS.md").symlink_to("../rules.md")
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHELL", "/bin/sh")
    expected = run.session.context_block(work)
    assert "External rule" not in expected and "external skill" not in expected and "escape" not in expected
    assert "Safe fallback" in expected and "From git root" in expected and "Personal style" in expected
    assert "personal link" in expected and "project link" in expected and "Never include" not in expected
    assert "correct target" in expected
    assert str(work / "AGENTS.md") in expected and str(repo / ".agents/skills/tool/SKILL.md") in expected
    monkeypatch.setattr(run.session, "front_matter", lambda *_: pytest.fail("Python parsed the agent's skills"))
    invoke([fakes.say("Standalone")], environment={"SHELL": "/bin/sh"})
    server.script.append([fakes.say("Hosted")])
    assert run.main(["-p", "Test native input"]) == 0
    for req in server.requests:
        assert req["input"][0]["content"][0]["text"] == expected + "Test native input\n"
    assert len(server.requests) == 2
    for f in (home / "sessions").rglob("*"):
        if f.is_file():
            assert b"Never include skill bodies" not in f.read_bytes()


def test_shared_context_private_links(standalone, tmp_path, agent_mlld):
    server, invoke = standalone
    home = tmp_path / ".firmhand"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"unrelated": "never show this"}))
    (home / "AGENTS.md").symlink_to("config.json")
    skill(tmp_path, "hidden", "outside", "not personal")
    (home / "skills").symlink_to(tmp_path / "skills", target_is_directory=True)
    invoke([fakes.say("Standalone")])
    hosted = run.native_context(agent_mlld, Path.cwd(), project=False)
    for text in [hosted, server.requests[0]["input"][0]["content"][0]["text"]]:
        assert "<user_instructions" not in text and "<skills>" not in text
        assert "never show this" not in text and "not personal" not in text


def test_context_worktree_under_home(standalone, tmp_path, agent_mlld, monkeypatch):
    server, invoke = standalone
    home = tmp_path / ".firmhand"
    work = home / "worktrees/repo/branch"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    subprocess.run(["git", "init", "-q"], check=True)
    (home / "config.json").write_text(json.dumps(dict(projects={str(work): "trusted"})))
    (work / "project.md").write_text("Branch instructions")
    (work / "AGENTS.md").symlink_to("project.md")
    (home / "AGENTS.md").symlink_to(work / "project.md")
    skill(work / ".agents", "here", "local", "branch skill")
    skill(work.parent / "other", "there", "sibling", "sibling skill")
    (work / ".firmhand").symlink_to("../other", target_is_directory=True)
    invoke([fakes.say("Worktree")])
    hosted = run.native_context(agent_mlld, work, project=True)
    for text in [hosted, server.requests[0]["input"][0]["content"][0]["text"]]:
        assert "Branch instructions" in text and "branch skill" in text
        assert "<user_instructions" not in text and "sibling skill" not in text


def test_standalone_context_without_git(standalone, tmp_path):
    server, invoke = standalone
    cwd = Path.cwd()
    home = tmp_path / ".firmhand"
    home.mkdir()
    (tmp_path / "AGENTS.md").write_text("Not a parent repository")
    (cwd / "CLAUDE.md").write_text("Only this folder")
    servers = dict(visible=dict(command="private command"), remote=dict(url="private url"), disabled={})
    (home / "config.json").write_text(json.dumps(dict(projects={str(cwd): "trusted"}, mcp_servers=servers)))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    command = bin_dir / "firmhand"
    command.write_text("#!/bin/sh\ntouch unexpected\n")
    command.chmod(0o700)
    env = dict(GIT_CEILING_DIRECTORIES=str(tmp_path), PATH=str(bin_dir) + os.pathsep + os.defpath)
    invoke([fakes.say("Done")], environment=env)
    actual = server.requests[0]["input"][0]["content"][0]["text"]
    assert "Only this folder" in actual and "Not a parent" not in actual and "git repository:" not in actual
    assert "firmhand mcp" in actual and "- visible" in actual and "- remote" in actual
    assert "disabled" not in actual and "private" not in actual and not Path("unexpected").exists()


def test_direct_refresh(standalone, tmp_path):
    _, invoke = standalone
    tool = fake.tool_use("mlld", 1, source='const @delay = for parallel(2, 700ms) @i in [1,2] => @i\nshow "ready"')
    with contextlib.closing(fake.FakeAnthropic([])) as api:
        pin_test_provider(api)
        reply = invoke([tool], [fake.text("Done")], provider="anthropic", api=api, model="claude-opus-4-8",
                       cache_keepalive_s=0.15, cache_keepalive_max=1)
        original = api.requests[1]
        resumed = invoke([fake.text("Resumed")], resume=reply["session"], provider="anthropic", api=api,
                         model="claude-opus-4-8")
    assert len(api.keepalives) == 1
    assert api.keepalives == [dict(api.requests[0], stream=False, max_tokens=0)]
    assert "ready" in json.dumps(original["messages"][-2])
    journal = tmp_path / ".firmhand/sessions" / reply["session"] / "log/journal.jsonl"
    entry = json.loads(journal.read_text())
    assert entry["turn"] == 1 and entry["hit"] and entry["kind"] == "cache_keepalive"
    assert "messages" not in entry and "tools" not in entry
    meta = fakes.meta(tmp_path / ".firmhand/sessions" / reply["session"])
    assert meta["model_calls"] == 3 and meta["last_context_tokens"] == 1000
    assert meta["cached_tokens"] == 3 * 850 + 995
    assert resumed["usage"]["totals"]["cache_keepalives"] == 1


def test_direct_refresh_cost_limit(standalone, tmp_path):
    _, invoke = standalone
    tool = fake.tool_use("mlld", 1, source='const @delay = for parallel(2, 500ms) @i in [1,2] => @i')
    with contextlib.closing(fake.FakeAnthropic([])) as api:
        pin_test_provider(api)
        reply = invoke([tool], provider="anthropic", api=api, model="claude-opus-5-5",
                       cache_keepalive_s=0.1, max_cost_usd=0.00182)
    assert len(api.keepalives) == 1 and len(api.requests) == 1
    assert reply["status"] == "stopped_max_cost"
    meta = fakes.meta(tmp_path / ".firmhand/sessions" / reply["session"])
    assert meta["turn"] == meta["model_calls"] == 1 and meta["cost_usd"] == 0.001839
