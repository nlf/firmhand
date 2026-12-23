"""One direct turn on a local harness. No daemon, remote plugin or implicit session selection."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

HARNESSES = ("claude", "codex", "pi", "agy")
MODULE = Path(__file__).with_suffix(".mld")


def _session(value: Any) -> str:
    # Pi also accepts prefixes and filenames; a short ID might select the wrong conversation.
    if not isinstance(value, str) or len(value) != 36:
        raise ValueError("Expected a full native session UUID.")
    try:
        if str(uuid.UUID(value)) == value.lower():
            return value
    except ValueError:
        pass
    raise ValueError("Expected a full native session UUID.")


def _argv(harness: str, session: str | None, fork: bool, model: str | None) -> list[str]:
    flags = ["--model", model] if model else []
    if harness == "claude":
        if session:
            flags += ["--resume", session]
        if fork:
            flags += ["--fork-session"]
        return ["claude", "-p", "--output-format", "json", "--disable-slash-commands", *flags]
    if harness == "codex":
        subcommand = ["fork" if fork else "resume", session] if session else []
        return ["codex", "exec", *flags, *subcommand, "--json", "-"]
    if harness == "pi":
        if session:
            flags += ["--fork" if fork else "--session", session]
        return ["pi", "-p", "--mode", "json", *flags]
    if harness == "agy":
        if fork:
            raise ValueError("agy cannot fork a conversation; the original was not contacted.")
        if session:
            flags += ["--conversation", session]
        return ["agy", "--output-format", "stream-json", "--disable-slash-commands", *flags, "-p"]
    raise ValueError("Choose claude, codex, pi or agy.")


def _result(harness: str, output: bytes) -> tuple[str, str]:
    # Never return the stream, reasoning, command output or stderr as a substitute for a final answer.
    session = reply = None
    complete = False
    try:
        frames = [output] if harness == "claude" else output.splitlines()
        for line in frames:
            if not line.strip():
                continue
            event = json.loads(line)
            kind = event.get("type")
            if harness == "claude":
                session, reply = event.get("session_id"), event.get("result")
                complete = kind == "result" and event.get("subtype") == "success" and not event.get("is_error")
            elif harness == "codex":
                if kind == "thread.started":
                    session = event.get("thread_id")
                elif kind == "item.completed" and event["item"]["type"] == "agent_message":
                    reply = event["item"].get("text")
                elif kind in ("turn.completed", "turn.failed"):
                    complete = kind == "turn.completed"
            elif harness == "pi":
                if kind == "session":
                    session = event.get("id")
                elif kind == "message_end" and event["message"]["role"] == "assistant":
                    message = event["message"]
                    parts = message.get("content") or []
                    reply = "".join(p["text"] for p in parts if p.get("type") == "text")
                    if message.get("stopReason") in ("error", "aborted", "toolUse"):
                        reply = None
                elif kind == "agent_end":
                    complete = not event.get("willRetry")
            elif harness == "agy":
                if event.get("event") == "init":
                    session = event.get("conversation_id")
                elif event.get("event") == "result":
                    reply = event["result"].get("response")
                    complete = event["result"]["status"].upper() == "SUCCESS"
    except (ValueError, KeyError, AttributeError, TypeError):
        raise ValueError(f"Malformed {harness} event stream.") from None
    if not complete or not isinstance(reply, str) or not reply.strip():
        raise ValueError(f"{harness} did not return a successful final text reply.")
    return _session(session), reply


def _run(argv: list[str], message: str, cwd: Path, timeout: int, stop: threading.Event) -> bytes:
    if stop.is_set():
        raise ValueError("Turn cancelled.")
    env = os.environ.copy()
    env.pop("FIRMHAND_SESSION", None)
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise ValueError(f"Could not start {argv[0]}; check PATH and the working directory.") from None
    try:
        deadline = time.monotonic() + timeout
        data = message.encode()
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f"{argv[0]} timed out. Check its history before resending.")
            try:
                output, _ = proc.communicate(data, timeout=min(remaining, 0.25))
                break
            except subprocess.TimeoutExpired:
                # communicate resumes flushing the original input. Never send a second copy.
                data = None
        else:
            raise ValueError("Turn cancelled.")
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        raise
    if proc.returncode:
        raise ValueError(f"{argv[0]} exited {proc.returncode}. Check its sign-in, session ID and CLI version.")
    return output


def turn(mode: str, ref: dict[str, Any], message: str, *, stop: threading.Event | None = None) -> dict[str, Any]:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("A nonempty message is required.")
    if not isinstance(ref, dict) or set(ref) - {"harness", "session", "model", "dir", "timeout"}:
        raise ValueError("Expected a conversation reference with harness, session, model, dir or timeout.")
    if mode not in ("start", "send", "fork"):
        raise ValueError("Expected start, send or fork.")
    if mode == "start" and "session" in ref:
        raise ValueError("Start takes no session; use send or fork with an existing session.")
    if mode != "start" and "session" not in ref:
        raise ValueError("Send and fork require a session.")
    harness, model = ref.get("harness"), ref.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip() or model.startswith("-")):
        raise ValueError("Invalid model name.")
    session = _session(ref["session"]) if "session" in ref else None
    timeout, directory = ref.get("timeout", 300), ref.get("dir", ".")
    if type(timeout) is not int or not 1 <= timeout <= 86400:
        raise ValueError("Timeout must be 1 to 86400 seconds.")
    if not isinstance(directory, str) or not directory:
        raise ValueError("Expected a working directory.")
    cwd = Path(directory).resolve(strict=True)
    argv = _argv(harness, session, mode == "fork", model)
    actual, reply = _result(harness, _run(argv, message, cwd, timeout, stop or threading.Event()))
    if (mode == "send" and actual != session) or (mode == "fork" and actual == session):
        raise ValueError(f"Unexpected session ID from {harness}; check its history before resending.")
    return {"ref": {**ref, "session": actual, "dir": str(cwd)}, "mode": mode, "reply": reply}


def command(args: argparse.Namespace) -> int:
    stop = threading.Event()
    previous = None
    try:
        if args.module or args.request:
            if args.harness or args.message or args.session or args.fork or args.model or args.dir or args.timeout:
                raise ValueError("Do not combine module or request mode with a turn.")
            if args.module:
                print(MODULE)
                return 0
            data = json.load(sys.stdin)
            if not isinstance(data, dict) or set(data) != {"mode", "ref", "message"}:
                raise ValueError("Expected mode, ref and message.")
            mode, ref, message = data["mode"], data["ref"], data["message"]
        else:
            ref = {k: v for k, v in vars(args).items()
                   if k in ("harness", "session", "model", "dir", "timeout") and v is not None}
            mode = "fork" if args.fork else "send" if args.session is not None else "start"
            message = sys.stdin.read() if args.message == "-" else args.message
        # mlld can cancel its command while the native client is in a separate process group.
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGTERM, lambda *_: stop.set())
        result = turn(mode, ref, message, stop=stop)
        if args.json or args.request:
            print(json.dumps(result))
        else:
            print(result["reply"])
            print(f'{result["ref"]["harness"]} session: {result["ref"]["session"]}', file=sys.stderr)
        return 0
    except (OSError, ValueError) as exc:
        print(f"converse: {exc}", file=sys.stderr)
        return 1
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def register(sub: Any) -> None:
    p = sub.add_parser("converse", help="start, continue or fork one turn on a local harness")
    p.set_defaults(func=command)
    p.add_argument("harness", choices=HARNESSES, nargs="?")
    p.add_argument("message", nargs="?", help="message, or - for stdin")
    p.add_argument("--session", metavar="UUID", help="continue this exact session instead of starting one")
    p.add_argument("--fork", action="store_true", default=argparse.SUPPRESS, help="fork --session first (not agy)")
    p.add_argument("--model", help="native model name")
    p.add_argument("--dir", help="harness working directory")
    p.add_argument("--timeout", type=int, help="turn timeout in seconds (default: 300)")
    p.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="return ref, mode and reply")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--module", action="store_true", help="print the import path of the bundled mlld module")
    group.add_argument("--request", action="store_true", help="read one JSON turn from stdin (used by mlld)")