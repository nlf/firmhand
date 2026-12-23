"""Streaming client adapter. Keep provider events, raw responses and mutable workspace history local."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import time

from firmhand.runtime import agent, auth, mlldlive, progress, providers

from . import AGENT_DIR, pinned_project, project
from .connection import Stop, endpoint, provider_project
from .driver import Driver, host_call, native_context, status_facts, supports_host_modules, tool_timeout
from .history import History, HistoryError

STREAM_MODULE = "@firmhand/stream"
STREAM_FUNCTIONS = {"exchange": ["action"]}


def interpreter():
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise HistoryError("mlld is not installed")
    return binary


class StreamingClient(agent.StreamHost):
    def context(self, cwd, **options):
        with pinned_project(AGENT_DIR):
            return native_context(interpreter(), cwd, **options)

    def run_turn(self, interactive=False):
        with pinned_project(AGENT_DIR), contextlib.closing(History(interpreter(), project())) as planner:
            return StreamTurn(self, planner).run()

    def tool_mlld(self, args, k):
        return self.execute_script(args, k, self._run_mlld, seconds=self.seconds)


class StreamTurn:
    def __init__(self, host, planner):
        self.host = host
        self.planner = planner
        self.phase = "stream"
        self.failure = None
        self.progress = progress.Reminder() if host.cfg.get("progress_updates") is True else None

    def provider_post(self, url, headers, body):
        host = self.host
        try:
            target = endpoint(url)
        except (ValueError, Stop) as exc:
            raise agent.ModelError(0, "Invalid provider endpoint.") from exc
        # Keep the credential out of the planner, workspace and all live RPCs, including on refresh.
        env = {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"]}
        key = headers.get("x-api-key") or headers.get("Authorization", "").removeprefix("Bearer ")
        if key:
            env["FIRMHAND_NEXT_ACCESS"] = key
        allowed = ("Content-Type", "session_id", "x-session-id", "anthropic-version")
        public = {k: v for k, v in headers.items() if k in allowed}
        public["User-Agent"] = host.user_agent
        payload = dict(provider=host.provider.name, url=url, headers=public, body=body, keyed=bool(key),
                       idle=round(1000 * providers.response_timeout(host)))

        # mlld enforces the byte-idle limit. Pings can keep that socket alive without advancing the reply.
        limit = providers.stall_timeout(host)
        last = None

        def check(*_):
            host._check_cancel()
            if last is not None and time.monotonic() - last > limit:
                raise providers.StreamStalled(f"only keep-alives and no reply data for {limit:g} s")

        def receive(frame):
            nonlocal last
            if frame["type"] != "state:write":
                return
            write = frame["write"]
            event = write["value"]
            if write["path"] != "display" or not isinstance(event, dict):
                raise HistoryError("Unexpected provider display event")
            last = time.monotonic()
            host._response_started = True
            if event["event"] != "activity":
                host._on_stream(event["event"], {"delta": event["delta"]} if "delta" in event else {})

        with provider_project(project(), *target) as root:
            with contextlib.closing(mlldlive.LiveMlld(self.planner.live.argv, str(root), env, os.devnull)) as live:
                host._check_cancel()
                req = live.request("execute", filepath=str(root / "display.mld"), payload=payload, state={}, tape=False)
                frame = req.wait(float("inf"), receive, check)
        host._check_cancel()
        if "error" in frame:
            raise HistoryError("Provider request failed in mlld")
        result = json.loads(frame["result"]["output"])
        # A gateway may quote its incoming headers in an error. Never pass the credential into call tracing.
        if result.get("http") and key and key in str(result["body"]):
            result["body"] = "Provider rejected the request (details withheld)."
        return self.provider_result(result)

    def provider_result(self, result):
        after = result.get("after")
        if result.get("http"):
            error = result["body"]
            detail = error if isinstance(error, str) else json.dumps(error)
            raise providers.HTTPStatusError(int(result["http"]), detail, after)
        if "body" in result:
            return result["body"]
        reply = result["reply"]
        if reply.get("status") in ("completed", "incomplete"):
            return reply["message"] if self.host.provider.name == providers.ANTHROPIC else reply
        if reply.get("status") == "interrupted":
            raise providers.StreamInterrupted("the stream ended before a complete reply")
        if reply.get("status") == "network":
            raise TimeoutError("provider connection failed")
        if reply.get("category") == "provider":
            code = reply.get("code")
            error = json.dumps({"error": {"code": code, "message": code or "provider stream failed"}})
            raise providers.StreamFailure(code, error, reply.get("after", after))
        raise agent.ModelError(0, "Provider HTTP transport failed.")

    def stream(self):
        host = self.host
        host.stage_stream()
        host.start_stream(self.progress)
        try:
            self.response = host.call_model()
        except agent.ModelError as exc:
            self.failure = host.recover_stream(exc)
            return dict(failed=bool(self.failure), repaired=not self.failure)
        except auth.NeedLogin as exc:
            self.failure = "error", str(exc)
            return {"failed": True}
        received = host.receive_stream(self.response)
        if isinstance(received, str):
            self.failure = "stopped_refusal", received
            return {"failed": True}
        self.items, self.calls, self.text = received
        self.phase = "received"
        calls = [{k: call.get(k) for k in ("name", "call_id", "arguments", "invalid")} for call in self.calls]
        return dict(calls=calls, incomplete=self.response.get("status") == "incomplete", spoken=bool(self.text.strip()))

    def apply(self, action):
        host = self.host
        host._check_cancel()
        if not isinstance(action, dict) or not isinstance(action.get("op"), str):
            raise HistoryError("Invalid streaming action")
        op = action["op"]
        if self.phase == "received" and op in ("accept", "empty"):
            if op == "empty":
                count = action.get("count")
                if (type(count) not in (int, float) or count < 1 or count % 1 != 0
                        or type(action.get("retry")) is not bool):
                    raise HistoryError("Invalid empty stream acknowledgement")
                error = host.empty_stream(self.items, int(count), action["retry"])
                if error:
                    self.failure = "error", error
                self.phase = "stream"
                return {"ok": not error}
            self.start = host.accept_stream(self.response, self.items, self.text, self.progress)
            self.index = 0
            return self.after_result()
        if op != self.phase or self.failure:
            raise HistoryError("Unexpected stream operation")
        if op == "stream":
            return dict(self.stream(), cost=host.meta["cost_usd"])
        elif op == "tool":
            call = self.calls[self.index]
            if (type(action.get("index")) not in (int, float) or action["index"] != self.index
                    or action.get("id") != call.get("call_id")
                    or len(action.keys() & {"args", "error"}) != 1):
                raise HistoryError("Out-of-order streaming dispatch")
            if "args" in action:
                if call.get("name") != agent.TOOL or not isinstance(action["args"], dict):
                    raise HistoryError("Invalid stream tool")
                host.seconds = tool_timeout(action.get("timeout"))
            elif not isinstance(action["error"], str):
                raise HistoryError("Invalid stream tool rejection")
            host.apply_tool(self.index + 1, call, action.get("args", {}), action.get("error"))
            self.index += 1
            return self.after_result()
        elif op == "commit":
            turn, line = host.meta["turn"], action.get("line")
            if (type(action.get("turn")) not in (int, float) or action["turn"] != turn
                    or not isinstance(line, str) or not line.startswith(f"[harness] turn {turn} | context ")
                    or line.splitlines() != [line]):
                raise HistoryError("Invalid stream checkpoint")
            host.commit_stream(self.calls, line)
            self.phase = "stream"
            return {"ok": True, "turn": turn, "cost": host.meta["cost_usd"]}
        raise HistoryError("Invalid stream receipt")

    def after_result(self):
        if self.index < len(self.calls):
            self.phase = "tool"
            return {"ok": True}
        self.host.prepare_stream_checkpoint(self.start, self.calls)
        self.phase = "commit"
        return {"ok": True, "status": status_facts(self.host)}

    def run(self):
        host = self.host
        cfg = host.cfg
        payload = dict(limit=int(cfg.get("max_turns") or 0), budget=float(cfg.get("max_cost_usd") or 0),
                       cost=host.meta["cost_usd"], timeout=cfg.get("bash_timeout_s"))
        pending = None
        native = supports_host_modules(self.planner.live)

        def receive(frame):
            nonlocal pending
            if frame["type"] == "host:call":
                if not native:
                    raise HistoryError("Unexpected streaming callback")
                call_id, _, action = host_call(frame, req.id, module=STREAM_MODULE, functions=STREAM_FUNCTIONS)
                receipt = self.apply(action)
                host._check_cancel()
                self.planner.request("host:result", requestId=req.id, callId=call_id, value=receipt,
                                     labels=[".untrusted"])
            elif frame["type"] == "state:write":
                write = frame["write"]
                if native or write["path"] != "action" or pending is not None:
                    raise HistoryError("Unexpected streaming action")
                pending = write["value"]
            elif frame["type"] == "guard_ask":
                ask = frame["guard_ask"]
                if pending is None or not Driver.expected_ask(ask, "Stream receipt", "Ready", free_text=False):
                    raise HistoryError("Unexpected streaming question")
                receipt = self.apply(pending)
                pending = None
                self.planner.request("state:update", requestId=req.id, path="receipt", value=receipt)
                self.planner.request("ask:answer", requestId=req.id, askId=ask["askId"], chosen="1")

        entry = "hosted-stream.mld" if native else "stream.mld"
        if native:
            options = {"hostModules": {STREAM_MODULE: STREAM_FUNCTIONS}}
        else:
            options = {"state": {}, "asks": "host", "askTimeoutMs": 86_400_000}
        req = self.planner.live.request("execute", filepath=str(project() / entry), payload=payload,
                                        tape=False, **options)
        host.provider_post = self.provider_post if native else None
        try:
            frame = req.wait(float("inf"), receive, lambda *_: host._check_cancel())
        finally:
            host.provider_post = None
        if "error" in frame or pending is not None:
            raise HistoryError("Streaming turn failed in mlld")
        status = json.loads(frame["result"]["output"])["status"]
        if self.failure and status == "failed":
            return self.failure
        if status in ("stopped_max_turns", "stopped_max_cost"):
            key = "max_turns" if status == "stopped_max_turns" else "max_cost_usd"
            return status, f"{key}={cfg[key]} reached"
        if status != "replied" or self.phase != "stream":
            raise HistoryError("Unexpected streaming result")
        return status, self.text
