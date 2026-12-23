"""Real Firmhand CLI and mlld, synthetic local harnesses. No model API calls."""
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from fakes import FakeResponses, make_session, say
from firmhand import cli, conversations as c, ui
from firmhand.runtime.mlldlive import LiveMlld

PARENT = "12345678-abcd-4321-bcde-000000000001"
CHILD = "12345678-abcd-4321-bcde-000000000002"
MESSAGE = "--resubmit 'quoted' $(echo nope)\nこんにちは"

FAKE = '''import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
flags = sys.argv[1:]
message = sys.stdin.read()
with open("calls", "a") as f:
    print(json.dumps([name, flags, message, "FIRMHAND_SESSION" in os.environ]), file=f)
if message == "crash":
    print("private stderr", file=sys.stderr)
    sys.exit(2)
if message == "slow":
    import time
    time.sleep(30)
fork = any(x in flags for x in ("fork", "--fork", "--fork-session"))
sid = CHILD if fork or CHILD in flags else PARENT
if PARENT.upper() in flags:
    sid = PARENT.upper()
if message == "wrong":
    sid = PARENT if sid == CHILD else CHILD
reply = "answer: " + message
def emit(**event):
    print(json.dumps(event))
if name == "claude":
    emit(type="result", session_id=sid, subtype="success", is_error=False, result=reply)
elif name == "codex":
    emit(type="thread.started", thread_id=sid)
    emit(type="item.completed", item=dict(type="command_execution", text="not an answer"))
    emit(type="item.completed", item=dict(type="agent_message", text=reply))
    emit(type="turn.completed")
elif name == "pi":
    emit(type="session", id=sid)
    emit(type="message_end", message=dict(role="assistant", content=[dict(type="thinking", text="private"),
         dict(type="text", text=reply)], stopReason="stop"))
    emit(type="agent_end")
elif name == "agy":
    emit(event="init", conversation_id=sid)
    emit(event="step_update", step_update=dict(state="DONE", text="not an answer"))
    emit(event="result", result=dict(status="SUCCESS", response=reply))
'''


@pytest.fixture
def harnesses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in c.HARNESSES:
        exe = folder / name
        exe.write_text(f"#!{sys.executable}\nPARENT={PARENT!r}\nCHILD={CHILD!r}\n" + FAKE)
        exe.chmod(0o755)
    driver = folder / "firmhand"
    driver.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(c.MODULE.parents[1])!r})\n"
                      "from firmhand.cli import main\nsys.exit(main())\n")
    driver.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.defpath)
    monkeypatch.setenv("FIRMHAND_SESSION", "not-a-native-session")
    return tmp_path / "calls"


@pytest.mark.parametrize("name,flag", [("agy", "--conversation"), ("claude", "--resume"),
                                       ("codex", "resume"), ("pi", "--session")])
def test_fresh_and_resumed_turns(harnesses, name, flag, capsys):
    assert cli.main(["converse", name, "first", "--model", "test-model", "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["mode"] == "start" and first["reply"] == "answer: first"
    assert first["ref"] == dict(harness=name, session=PARENT, model="test-model", dir=str(Path.cwd()))
    next_turn = c.turn("send", first["ref"], MESSAGE)
    assert next_turn["ref"] == first["ref"] and next_turn["reply"] == "answer: " + MESSAGE
    start, send = map(json.loads, harnesses.read_text().splitlines())
    assert PARENT not in start[1] and send[1][send[1].index(flag) + 1] == PARENT
    assert send[2:] == [MESSAGE, False] and "test-model" in send[1] and MESSAGE not in send[1]
    assert not any("dangerously" in arg for arg in send[1])


@pytest.mark.parametrize("name,flag", [("claude", "--fork-session"), ("codex", "fork"), ("pi", "--fork")])
def test_native_fork_and_followup(harnesses, name, flag, capsys):
    assert cli.main(["converse", name, "--session", PARENT, "--fork", "--json", "hello"]) == 0
    child = json.loads(capsys.readouterr().out)
    assert child["ref"]["session"] == CHILD and child["mode"] == "fork"
    c.turn("send", child["ref"], "follow up")
    fork, send = map(json.loads, harnesses.read_text().splitlines())
    assert PARENT in fork[1] and flag in fork[1]
    assert CHILD in send[1] and PARENT not in send[1] and flag not in send[1]


def test_invalid_operations_do_not_launch(harnesses):
    for mode, ref in [("fork", dict(harness="agy", session=PARENT)), ("send", dict(harness="pi")),
                      ("start", dict(harness="codex", session=PARENT)), ("fork", dict(harness="claude")),
                      ("send", dict(harness="claude", session=PARENT[:6])), ("start", dict(harness="other"))]:
        with pytest.raises(ValueError):
            c.turn(mode, ref, "do not send")
    assert not harnesses.exists()


@pytest.mark.parametrize("mode", ["fork", "send"])
def test_mismatched_session_not_returned_or_retried(harnesses, mode):
    with pytest.raises(ValueError, match="Unexpected session"):
        c.turn(mode, dict(harness="pi", session=PARENT), "wrong")
    assert len(harnesses.read_text().splitlines()) == 1


def test_timeout_and_error_do_not_expose_diagnostics(harnesses, capsys):
    assert cli.main(["converse", "claude", "crash"]) == 1
    out, err = capsys.readouterr()
    assert not out and "exited 2" in err and "private" not in err
    with pytest.raises(ValueError, match="timed out"):
        c.turn("start", dict(harness="agy", timeout=1), "slow")


@pytest.mark.parametrize("name,stream", [
    ("pi", [{"type": "session", "id": PARENT}, {"type": "message_end", "message": {
        "role": "assistant", "stopReason": "error", "content": [{"type": "text", "text": "no"}]}},
        {"type": "agent_end"}]),
    ("claude", [dict(type="result", session_id=PARENT, result="no", is_error=True, subtype="success")]),
    ("agy", [dict(event="init", conversation_id=PARENT), dict(event="result", result=dict(status="FAILED"))]),
    ("codex", [{"type": "thread.started", "thread_id": PARENT},
               {"type": "item.completed", "item": {"type": "agent_message", "text": "partial"}}]),
])
def test_unsuccessful_or_partial_reply_is_not_an_answer(name, stream):
    with pytest.raises(ValueError, match="successful"):
        c._result(name, "\n".join(map(json.dumps, stream)).encode())


def test_terminal_ask_forks_and_prints_reusable_address(harnesses):
    shown = []
    app = SimpleNamespace(cwd=harnesses.parent, say=lambda text, *args: shown.append(text),
                          wait=lambda label, work: (True, work()))
    ui.Interactive.ask_harness(app, f"--fork claude:{PARENT} why now?")
    assert shown == [f"claude:{CHILD} · fork", "answer: why now?"]
    ui.Interactive.ask_harness(app, f"claude:{CHILD} what next?")
    first, second = map(json.loads, harnesses.read_text().splitlines())
    assert "--fork-session" in first[1] and CHILD in second[1]
    assert second[2] == "what next?"


def test_terminal_cancel_signals_worker(harnesses):
    pending = []
    app = SimpleNamespace(cwd=harnesses.parent, say=lambda *args: None,
                          wait=lambda label, work: (False, pending.append(work)))
    ui.Interactive.ask_harness(app, "agy never sent")
    with pytest.raises(ValueError, match="cancelled"):
        pending[0]()
    assert not harnesses.exists()


def test_stop_a_running_client(harnesses):
    stop = threading.Event()
    timer = threading.Timer(0.5, stop.set)
    timer.start()
    try:
        with pytest.raises(ValueError, match="cancelled"):
            c.turn("start", dict(harness="pi", timeout=3), "slow", stop=stop)
        assert len(harnesses.read_text().splitlines()) == 1
    finally:
        timer.cancel()


def _live(script, installed_mlld):
    if not installed_mlld:
        pytest.skip("mlld not installed")
    live = LiveMlld([installed_mlld, "serve", "live", "--stdio"], str(Path.cwd()), dict(os.environ), "stderr")
    try:
        frame = live.request("process", script=script, filePath=str(Path.cwd() / "turn.mld")).wait(20)
    finally:
        live.close()
    assert "result" in frame, frame.get("error")
    return frame["result"]


def test_real_mlld_round_trip(harnesses, installed_mlld):
    script = f'import {{ @start, @send, @fork }} from "{c.MODULE}"\n' + '''
const @a = @start({ harness: "codex" }, "hello")
const @b = @fork(@a.ref, "discuss")
const @c = @send(@b.ref, "again")
show @c.reply
'''
    result = _live(script, installed_mlld)
    assert result["output"].strip() == "answer: again"
    assert ".untrusted" in result["output_security"]["labels"]
    start, fork, send = map(json.loads, harnesses.read_text().splitlines())
    assert PARENT not in start[1] and PARENT in fork[1] and CHILD in send[1]

def test_btw_from_real_mlld(harnesses, installed_mlld, monkeypatch):
    server = FakeResponses([[say("Answer from snapshot")]])
    try:
        root = make_session(harnesses.parent, server.url, auth="none")
        (root / "transcript.json").write_text(json.dumps({"items": [say("A saved turn")]}))
        monkeypatch.setenv("FIRMHAND_SESSION", str(root))
        script = f'import {{ @btw }} from "{c.MODULE}"\nshow @btw("Why?")'
        result = _live(script, installed_mlld)
        assert result["output"].strip() == "Answer from snapshot"
        assert ".untrusted" in result["output_security"]["labels"]
        request, = server.requests
        assert not request.get("tools") and "A saved turn" in str(request)
        assert not harnesses.exists()
    finally:
        server.close()




def test_real_mlld_discover_then_continue_exact_pi_session(harnesses, installed_mlld, monkeypatch):
    root = harnesses.parent / "pi"
    root.mkdir()
    session = PARENT.upper()
    path = root / f"date_{session}.jsonl"
    path.write_text(json.dumps(dict(type="session", cwd=str(harnesses.parent), id=session)) + "\n" +
                    json.dumps(dict(type="session_info", name="Review")) + "\n")
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", str(root))
    script = f'import {{ @discover, @send }} from "{c.MODULE}"\n' + '''
const @rows = @discover({ harness: "pi", title: "review" })
show @rows[0].title
const @reply = @send(@rows[0].ref, "follow up")
show @reply.reply
'''
    result = _live(script, installed_mlld)
    assert result["output"].split() == ["Review", "answer:", "follow", "up"]
    assert ".untrusted" in result["output_security"]["labels"]
    name, flags, message, _ = json.loads(harnesses.read_text())
    assert name == "pi" and flags[flags.index("--session") + 1] == session and message == "follow up"
