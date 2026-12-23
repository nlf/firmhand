import json
from types import SimpleNamespace

import pytest

from fake_providers import FakeAnthropic, FakeChat, text
from fakes import FakeResponses, call, make_session, say
from firmhand import btw, cli, ui
from firmhand.runtime import providers


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_saved_side_question_uses_snapshot_without_writing(tmp_path, monkeypatch, capsys, provider):
    server = {providers.RESPONSES: lambda: FakeResponses([[say("aside only")]]),
              providers.CHAT: lambda: FakeChat([{"content": "aside only"}]),
              providers.ANTHROPIC: lambda: FakeAnthropic([[text("aside only")]])}[provider]()
    try:
        root = make_session(tmp_path, server.url, provider=provider, request_extra={"tools": ["not available"]})
        monkeypatch.setenv("FIRMHAND_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("FIRMHAND_SESSION", str(root))
        monkeypatch.setattr(btw._Reader, "credentials", lambda *a: ("offline", "api_key"))
        items = providers.convert([say("earlier answer")], providers.RESPONSES, provider)
        path = root / "transcript.json"
        path.write_text(json.dumps({"items": items}))
        before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
        assert cli.main(["btw", "why?"]) == 0
        assert capsys.readouterr().out == "aside only\n"
        request, = server.requests
        assert "earlier answer" in str(request) and "why?" in str(request)
        assert not request.get("tools")
        assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    finally:
        server.close()


def test_btw_does_not_follow_a_tool_call(tmp_path, monkeypatch):
    server = FakeResponses([[call("mlld", 1, source="show 1")]])
    try:
        root = make_session(tmp_path, server.url)
        monkeypatch.setenv("FIRMHAND_SESSION", str(root))
        monkeypatch.setattr(btw._Reader, "credentials", lambda *a: ("offline", "api_key"))
        (root / "transcript.json").write_text('{"items": []}')
        with pytest.raises(ValueError, match="complete text"):
            btw.saved("why?", None)
        assert len(server.requests) == 1
    finally:
        server.close()


def test_terminal_side_question_does_not_steer_busy_turn(monkeypatch):
    lines = []
    agent = SimpleNamespace(cfg={}, items=[say("original")])
    app = SimpleNamespace(agent=agent, busy=True, say=lambda s: lines.append(s), wait=lambda _, f: (True, f()))
    monkeypatch.setattr(btw.Aside, "answer", lambda self: self.text)
    assert "/btw" in ui.Interactive.BUSY_OK
    ui.Interactive.command(app, "/btw what happened?")
    assert "original" in lines[0] and "what happened?" in lines[0]
    assert agent.items == [say("original")]