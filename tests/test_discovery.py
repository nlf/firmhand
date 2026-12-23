import json
import os
import sqlite3

import pytest

from firmhand import cli, discovery

SID = "12345678-abcd-4321-bcde-000000000001"


def write(path, *events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in events) + "\n{incomplete")
    return path


@pytest.fixture
def catalog(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR"):
        monkeypatch.delenv(key, raising=False)
    cwd = str(tmp_path / "team" / "project" / "sub")
    claude = write(tmp_path / f".claude/projects/key/{SID}.jsonl",
                   dict(type="user", cwd=cwd, sessionId=SID, message=dict(role="user", content="shared phrase")),
                   dict(type="ai-title", aiTitle="Generated"), dict(type="custom-title", customTitle="API notes"),
                   dict(type="assistant", message=dict(role="assistant", content=[
                       dict(type="thinking", thinking="hidden"), dict(type="text", text="résumé design"),
                       dict(type="tool_use", input=dict(command="git clone git@github.com:team/tool.git"))])))
    pi = write(tmp_path / f".pi/agent/sessions/key/date_{SID.upper()}.jsonl",
               dict(type="session", cwd=str(tmp_path / "team" / "project-2"), id=SID.upper()),
               dict(type="session_info", name="Old name"), dict(type="session_info", name="API design"),
               dict(type="message", message=dict(role="toolResult", content="hidden")),
               dict(type="message", message=dict(role="user", content="shared phrase in team/example " + "x" * 500)))
    codex = write(tmp_path / f".codex/sessions/2026/rollout-date-{SID}.jsonl",
                  dict(type="session_meta", payload=dict(id=SID, cwd=cwd)),
                  dict(type="response_item", payload=dict(type="message", role="assistant", content=[
                      dict(type="output_text", text="Shared phrase")])),
                  dict(type="response_item", payload=dict(type="function_call_output", output="hidden")))
    with sqlite3.connect(tmp_path / ".codex/state_5.sqlite") as db:
        db.execute("create table threads(id, title, cwd, git_origin_url)")
        db.execute("insert into threads values(?, ?, ?, ?)", (SID, "Initial", cwd, "https://github.com/team/project"))
    write(tmp_path / ".codex/session_index.jsonl", dict(id=SID, thread_name="Updated"))
    for i, path in enumerate((pi, claude, codex)):
        os.utime(path, (i + 1, i + 1))
    write(tmp_path / f".gemini/antigravity-cli/brain/{SID}/.system_generated/logs/transcript_full.jsonl",
          dict(type="USER_INPUT", content="<USER_REQUEST>shared phrase</USER_REQUEST>hidden"),
          dict(type="PLANNER_RESPONSE", content="A response", thinking="hidden"),
          dict(type="GENERIC", content="hidden"))
    exe = tmp_path / "agy"
    exe.write_text(f'''#!/bin/sh
[ "$*" = "conversations list --limit 0" ] || exit 2
echo "{SID}  2.1 MB   2026-12-22 15:44  idle  Design Review" >&2
''')
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    return tmp_path


def test_titles_pagination_and_exact_addresses(catalog, capsys):
    assert cli.main(["conversations", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["title"] for r in rows] == ["Design Review", "Updated", "API notes", "API design"]
    assert all("preview" not in r for r in rows)
    assert rows[0]["ref"] == {"harness": "agy", "session": SID}
    assert rows[-1]["ref"]["session"] == SID.upper()
    assert discovery.discover(dict(title="api", limit=1, offset=1)) == rows[3:]
    assert cli.main(["conversations", "--harness", "agy"]) == 0
    assert f"agy:{SID}" in capsys.readouterr().out


def test_only_dialogue_is_content(catalog):
    assert not discovery.discover(dict(content="hidden"))
    assert not discovery.discover(dict(content="git clone"))
    assert len(discovery.discover(dict(content="SHARED PHRASE"))) == 4
    hit, = discovery.discover(dict(title="notes", content="RÉSUMÉ", preview=True))
    assert hit["matches"] == {"content": "assistant"}
    assert hit["preview"] == "résumé design"
    hit, = discovery.discover(dict(harness="pi", preview=True))
    assert len(hit["preview"]) <= 160


def test_workspace_and_repository_are_distinct(catalog):
    under = discovery.discover(dict(path=str(catalog / "team" / "project")))
    assert [r["ref"]["harness"] for r in under] == ["codex", "claude"]
    assert discovery.discover(dict(project="PROJECT")) == under
    for repo, evidence in [("team/project", "origin"), ("team/tool", "tool"), ("team/example", "mention")]:
        hit, = discovery.discover(dict(repo=repo, content="shared"))
        assert hit["matches"]["repo"] == evidence
        assert "https://" not in str(hit)
    assert discovery.discover(dict(repo="team/tool", project="project-2")) == []


def test_no_index_and_missing_files(catalog):
    (catalog / ".codex/state_5.sqlite").unlink()
    hit, = discovery.discover(dict(harness="codex", project="project"))
    assert hit["title"] == "Updated"
    (catalog / "agy").unlink()
    assert not discovery.discover(dict(harness="agy"))


@pytest.mark.parametrize("query", [{"limit": False}, {"preview": 1}, {"offset": -1}, {"dir": "bad"}, {"title": ""}])
def test_invalid_filters_do_not_broaden_the_search(query):
    with pytest.raises(ValueError):
        discovery.discover(query)
