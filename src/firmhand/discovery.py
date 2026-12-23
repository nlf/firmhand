"""Read native harness catalogs without resuming a session or copying dialogue into an index."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from firmhand.conversations import HARNESSES, _session


@dataclass
class Entry:
    harness: str
    sid: str
    path: Path
    updated: float
    title: str = ""
    cwd: str = ""
    origin: str = ""


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _object(raw: bytes) -> dict[str, Any]:
    try:
        result = json.loads(raw)
        return result if isinstance(result, dict) else {}
    except (ValueError, RecursionError):
        return {}


def _codex_index(home: Path) -> dict[str, dict[str, str]]:
    # Newer builds store automatic titles and git metadata in the threads table, renames in the JSONL index.
    index: dict[str, dict[str, str]] = {}
    for path in sorted(home.glob("state_*.sqlite"), reverse=True):
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
                columns = {row[1] for row in db.execute("pragma table_info(threads)")}
                fields = [k for k in ("id", "name", "title", "cwd", "git_origin_url") if k in columns]
                if "id" not in fields:
                    continue
                for row in db.execute(f"select {', '.join(fields)} from threads"):
                    index[row[0]] = dict(zip(fields, map(_string, row)))
                break
        except sqlite3.Error:
            continue
    try:
        with (home / "session_index.jsonl").open("rb") as stream:
            for line in stream:
                row = _object(line)
                if sid := _string(row.get("id")):
                    index.setdefault(sid, {})["name"] = _string(row.get("thread_name"))
    except OSError:
        pass
    return index


def _agy(home: Path) -> Iterator[Entry]:
    # agy's list is local and carries auto-titles not present in the transcript or the rename annotations.
    try:
        run = subprocess.run(["agy", "conversations", "list", "--limit", "0"], capture_output=True,
                             stdin=subprocess.DEVNULL, timeout=10, text=True, errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return
    if run.returncode:
        return
    for line in (run.stdout + "\n" + run.stderr).splitlines():
        row = re.match(r"^([\da-fA-F-]{36})\s+.*?\s+(\d{4}-\d\d-\d\d \d\d:\d\d)\s+\S+\s*(.*)$", line)
        if not row:
            continue
        try:
            sid = _session(row[1])
            updated = datetime.strptime(row[2], "%Y-%m-%d %H:%M").timestamp()
        except ValueError:
            continue
        folder = home / "brain" / sid / ".system_generated" / "logs"
        path = folder / "transcript_full.jsonl"
        if not path.is_file():
            path = folder / "transcript.jsonl"
        yield Entry("agy", sid, path, updated, row[3].strip())


def _catalog(harness: str) -> Iterator[Entry]:
    home = Path.home()
    if harness == "agy":
        yield from _agy(home / ".gemini" / "antigravity-cli")
        return
    if harness == "codex":
        root = Path(os.environ.get("CODEX_HOME", home / ".codex")).absolute()
        index = _codex_index(root)
        paths = (root / "sessions").glob("**/rollout-*.jsonl")
    elif harness == "claude":
        root = Path(os.environ.get("CLAUDE_CONFIG_DIR", home / ".claude"))
        paths = (root / "projects").glob("*/*.jsonl")
    else:
        root = Path(os.environ.get("PI_CODING_AGENT_DIR", home / ".pi/agent"))
        paths = Path(os.environ.get("PI_CODING_AGENT_SESSION_DIR", root / "sessions")).glob("**/*.jsonl")
    for path in paths:
        try:
            meta = path.lstat()
            if not stat.S_ISREG(meta.st_mode):
                continue
            sid = _session(path.stem[-36:])
            entry = Entry(harness, sid, path, meta.st_mtime)
            if harness == "codex":
                info = index.get(sid, {})
                entry.title = info.get("name") or info.get("title", "")
                entry.cwd = info.get("cwd", "")
                entry.origin = info.get("git_origin_url", "")
            yield entry
        except (OSError, ValueError):
            continue


def _header(entry: Entry) -> bool:
    if entry.harness == "agy" or (entry.harness == "codex" and entry.cwd):
        return True
    with entry.path.open("rb") as stream:
        for line in stream:
            row = _object(line)
            if entry.harness == "claude":
                if not row.get("cwd"):
                    continue
                sid = row.get("sessionId")
            elif entry.harness == "pi":
                if row.get("type") != "session":
                    continue
                sid = row.get("id")
            else:
                if row.get("type") != "session_meta" or not isinstance(row.get("payload"), dict):
                    continue
                row = row["payload"]
                sid = row.get("id")
                git = row.get("git")
                if isinstance(git, dict):
                    entry.origin = _string(git.get("repository_url"))
            if sid and sid != entry.sid:
                return False
            entry.cwd = _string(row.get("cwd"))
            return True
    return False


def _name(entry: Entry) -> str:
    if entry.harness not in ("pi", "claude"):
        return entry.title
    # A rename can appear anywhere, including before the latest turn. Avoid decoding large tool results.
    name = auto = ""
    with entry.path.open("rb") as stream:
        for line in stream:
            if b'"session_info"' not in line[:192] and b'-title"' not in line[:192]:
                continue
            row = _object(line)
            if row.get("type") == "session_info":
                name = _string(row.get("name"))
            elif row.get("type") == "custom-title":
                name = _string(row.get("customTitle"))
            elif row.get("type") == "ai-title":
                auto = _string(row.get("aiTitle"))
    return name or auto


def _calls(calls: Any) -> Iterator[tuple[str, str]]:
    if not isinstance(calls, list):
        return
    for call in calls:
        if not isinstance(call, dict):
            continue
        args = call.get("input") or call.get("args") or call.get("arguments")
        if isinstance(args, str):
            args = _object(args.encode())
        if isinstance(args, dict):
            for key in ("command", "cmd", "path", "file_path", "workdir", "CommandLine", "AbsolutePath"):
                if text := _string(args.get(key)):
                    yield "tool", text


def _messages(entry: Entry, *, tools: bool) -> Iterator[tuple[str, str]]:
    with entry.path.open("rb") as stream:
        for line in stream:
            if entry.harness == "codex" and b'"response_item"' not in line[:160]:
                continue
            if entry.harness == "claude" and b'"message"' not in line:
                continue
            row = _object(line)
            kind = row.get("type")
            if entry.harness == "agy":
                text = _string(row.get("content"))
                if kind == "USER_INPUT":
                    yield "user", text.partition("</USER_REQUEST>")[0].removeprefix("<USER_REQUEST>")
                elif kind == "PLANNER_RESPONSE":
                    yield "assistant", text
                    if tools:
                        yield from _calls(row.get("tool_calls"))
                continue
            if entry.harness == "codex":
                msg = row.get("payload")
                if kind != "response_item" or not isinstance(msg, dict):
                    continue
                if msg.get("type") != "message":
                    if tools and msg.get("type") == "function_call":
                        yield from _calls([msg])
                    continue
            elif kind in ("message", "user", "assistant") and isinstance(row.get("message"), dict):
                msg = row["message"]
            else:
                continue
            role, content = msg.get("role"), msg.get("content")
            if role not in ("user", "assistant"):
                continue
            if isinstance(content, str):
                yield role, content
            elif isinstance(content, list):
                if tools and role == "assistant":
                    yield from _calls(content)
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("input_text", "text", "output_text"):
                        yield role, _string(part.get("text"))


def _preview(text: str, needle: str) -> str:
    start = max(0, text.casefold().find(needle) - 60)
    return " ".join(text[start:start + 160].split())


FIELDS = ("harness", "title", "content", "path", "project", "repo", "limit", "offset", "preview")


def discover(filters: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(filters, dict) or set(filters).difference(FIELDS):
        raise ValueError("Unknown conversation filters.")
    limit, offset = filters.get("limit", 20), filters.get("offset", 0)
    if type(limit) is not int or not 1 <= limit <= 200 or type(offset) is not int or offset < 0:
        raise ValueError("Use a limit from 1 to 200 and a nonnegative offset.")
    preview = filters.get("preview", False)
    if type(preview) is not bool:
        raise ValueError("preview must be a boolean.")
    for key, value in filters.items():
        if key not in ("limit", "offset", "preview") and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Expected a nonempty string for {key}.")
    names = [filters["harness"]] if "harness" in filters else HARNESSES
    if any(name not in HARNESSES for name in names):
        raise ValueError("Unknown harness.")
    path = Path(filters["path"]).expanduser().resolve() if "path" in filters else None
    title = filters.get("title", "").casefold()
    project = filters.get("project", "").casefold()
    content = filters.get("content", "").casefold()
    repo = filters.get("repo", "").casefold().removesuffix(".git")
    if "repo" in filters and not repo.strip():
        raise ValueError("Expected a repository name.")
    entries = sorted((entry for name in names for entry in _catalog(name)),
                     key=lambda e: (e.updated, e.harness, e.sid), reverse=True)
    results = []
    for entry in entries:
        try:
            if not _header(entry):
                continue
            if path and (not entry.cwd or not Path(entry.cwd).is_relative_to(path)):
                continue
            if project and project not in {part.casefold() for part in Path(entry.cwd).parts}:
                continue
            if title:
                name = " ".join(_name(entry).split())
                if title not in name.casefold():
                    continue
            matches = {}
            snippet = ""
            if repo and repo in entry.origin.casefold():
                matches["repo"] = "origin"
            if content or (repo and not matches) or preview:
                for role, text in _messages(entry, tools=bool(repo)):
                    folded = text.casefold()
                    if repo and repo in folded:
                        matches.setdefault("repo", "tool" if role == "tool" else "mention")
                    if role != "tool" and content and content in folded:
                        matches.setdefault("content", role)
                        if preview and not snippet:
                            snippet = _preview(text, content)
                    elif preview and not content and role == "user" and not snippet:
                        snippet = _preview(text, "")
                    if ((not content or "content" in matches) and (not repo or "repo" in matches)
                            and (not preview or snippet)):
                        break
                if (content and "content" not in matches) or (repo and "repo" not in matches):
                    continue
            if not title:
                name = " ".join(_name(entry).split())
        except OSError:
            continue
        if offset:
            offset -= 1
            continue
        ref = {"harness": entry.harness, "session": entry.sid}
        if entry.cwd:
            ref["dir"] = entry.cwd
        results.append({"ref": ref, "title": name[:180], "matches": matches,
                        "updated": datetime.fromtimestamp(entry.updated, timezone.utc).isoformat(timespec="seconds")})
        if snippet:
            results[-1]["preview"] = snippet
        if len(results) == limit:
            break
    return results


def command(args: Any) -> int:
    try:
        filters = {k: v for k, v in vars(args).items() if k in FIELDS and v is not None}
        if args.request and filters:
            raise ValueError("Do not combine JSON input with filter flags.")
        hits = discover(json.load(sys.stdin) if args.request else filters)
        if args.request or args.json:
            print(json.dumps(hits))
        else:
            for hit in hits:
                ref = hit["ref"]
                line = (f'{ref["harness"]}:{ref["session"]}  {hit["updated"]}  {hit["title"] or "(untitled)"}'
                        f'  {ref.get("dir", "")}')
                if "preview" in hit:
                    line += "  " + hit["preview"]
                print("".join(ch for ch in line if ch.isprintable()))
        return 0
    except (OSError, ValueError) as exc:
        print(f"conversations: {exc}", file=sys.stderr)
        return 1


def register(sub: Any) -> None:
    p = sub.add_parser("conversations", help="list and search local harness sessions, newest first")
    p.set_defaults(func=command)
    p.add_argument("--harness", choices=HARNESSES)
    p.add_argument("--title", help="literal substring of the native title")
    p.add_argument("--content", help="literal substring of user or assistant text")
    p.add_argument("--path", help="recorded working directory at or below PATH")
    p.add_argument("--project", help="directory component of the recorded working directory")
    p.add_argument("--repo", help="repository in recorded git origin, dialogue or tool command/path")
    p.add_argument("--limit", type=int, help="maximum matches (default 20; maximum 200)")
    p.add_argument("--preview", action="store_true", default=None, help="include up to 160 characters of dialogue")
    p.add_argument("--offset", type=int, help="skip this many matches")
    p.add_argument("--json", action="store_true", help="return reusable references with titles and matching fields")
    p.add_argument("--request", action="store_true", help="read JSON filters from stdin (used by mlld)")
