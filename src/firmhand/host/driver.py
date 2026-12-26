"""Run Firmhand’s mlld agent in the terminal or headlessly."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import select
import shutil
import signal
import sys
import tempfile
import time
import uuid
from pathlib import Path

from firmhand import hooks, session
from firmhand.attachments import Message
from firmhand.runtime import agent, auth, imagefiles, mlldlive, providers

from . import AGENT_DIR, pinned_project, project
from .connection import Connection, SetupNeeded, Stop
from .history import History, HistoryError
from .workspace import Project

HOST_MODULE = "@firmhand/driver"
HOST_FUNCTIONS = {
    "pause": ["seconds"], "repair": ["reason"], "sdk_request": ["body"], "workspace": ["intent"],
    "save_result": ["packet"], "turn_facts": ["turn"], "commit": ["plan"],
}
LEGACY_RECEIPTS = {
    "pause": ("Delay elapsed", None),
    "repair": ("Context repair", "repaired"),
    "sdk_request": ("Copilot response", "sdk_reply"),
    "workspace": ("Workspace receipt", "receipt"),
    "save_result": ("Result receipt", "receipt"),
    "turn_facts": ("Turn facts", "facts"),
    "commit": ("Turn receipt", "saved"),
}


def host_call(frame, request_id, *, module=HOST_MODULE, functions=HOST_FUNCTIONS):
    name, args, call_id = frame.get("function"), frame.get("args"), frame.get("callId")
    if (frame.get("module") != module or frame.get("requestId") != request_id
            or not isinstance(call_id, str) or not call_id or not isinstance(name, str)
            or not isinstance(args, dict) or list(args) != functions.get(name)):
        raise Stop("Unexpected host callback from agent.mld")
    return call_id, name, args[functions[name][0]]


def tool_timeout(seconds):
    # host:call encodes even whole numbers as floats. Never truncate a fractional timeout.
    if type(seconds) in (int, float) and 1 <= seconds <= 86400 and int(seconds) == seconds:
        return int(seconds)
    raise Stop("Unexpected workspace timeout from agent.mld")


def workspace_slot(batch, number, packet):
    return (batch is not None and number <= len(batch["calls"]) and isinstance(packet, dict)
            and type(packet.get("turn")) in (int, float) and packet["turn"] == batch["turn"]
            and type(packet.get("number")) in (int, float) and packet["number"] == number)


def workspace_call(batch, number, intent):
    if not workspace_slot(batch, number, intent):
        raise Stop("Unexpected tool dispatch from agent.mld")
    if number == 0:
        if set(intent) != {"turn", "number"}:
            raise Stop("Unexpected workspace gate from agent.mld")
        return None
    if (not isinstance(intent.get("call_id"), str) or intent["call_id"] != batch["calls"][number - 1]
            or len(intent.keys() & {"args", "error", "skip"}) != 1):
        raise Stop("Unexpected tool dispatch from agent.mld")
    call = {**intent, "turn": batch["turn"], "number": number}
    if "args" in call:
        call["timeout"] = tool_timeout(call.get("timeout"))
    return call


def supports_host_modules(live):
    # Negotiate on an empty script. Never replay a conversation after a failed execute.
    frame = live.request("process", script="", tape=False, hostModules={}).wait(10)
    if "error" not in frame:
        return True
    error = frame["error"]
    unknown = "unknown process/execute param 'hostModules'"
    if error.get("code") == "INVALID_REQUEST" and error.get("message", "").startswith(unknown):
        return False
    raise Stop("Cannot check mlld host module support.")


class EndChat(Exception):
    """Left a resumed session without sending a message."""


class Reconnect(Exception):
    """The next prompt belongs to a new, separately credentialed driver."""


def as_message(value):
    if value is None or isinstance(value, Message):
        return value
    return Message(value)


def attach_images(ack, messages):
    # Never send the data URLs through the free-text answer channel or persist them in a tape event.
    if any(message.images for message in messages):
        ack["images"] = [[agent.image_part(data) for data in message.images] for message in messages]


def status_facts(host, copilot=None):
    if copilot is None:
        copilot = host.cfg.get("provider") == providers.COPILOT
    m = host.meta
    window, estimate = host.cfg.get("context_window"), host.context_est
    return dict(turn=m["turn"], used=m["last_context_tokens"], input=m["input_tokens"],
                cached=m["cached_tokens"], output=m["output_tokens"], cost=m["cost_usd"],
                known=m.get("cost_known", True), window=int(window) if window else None,
                copilot=copilot, estimate=estimate, minutes=(agent.now() - m["t0"]) / 60)


class Driver:
    def __init__(self, directory, store, *, followup=None, initial=None, pins=None, allow_account_change=False,
                 cwd=None, diagnostic=False):
        self.cwd = cwd or Path.cwd()
        self.diagnostic = diagnostic
        self.auxiliary = None
        self.cancelled = None
        self.host = agent.SessionHost(directory)
        self.host.structured_notes = True
        self.target = store if isinstance(store, Connection) else None
        self.link = self.target if self.target and not self.target.plan else None
        self.store = self.target.store if self.target else store
        self.allow_account_change = allow_account_change
        self.bound_tag = None
        self.next_prompt = None
        self.resume_prompt = None
        self.resume_screen = None
        self.steering = read_steering
        self.followup = followup
        self.initial = initial
        self.pins = pins or {}
        self.previous = None
        self.turn_started = None
        self.restart = False
        self.replace_pending = False
        self.withheld = set()
        self.rollback = None

    def run(self):
        try:
            return self.host.run_task(self.start, self.run_turn, seed_task=False)
        finally:
            if self.link and self.link.sdk:
                self.link.sdk.close()

    def start(self):
        if self.link and self.link.sdk:
            self.link.check()
        self.account = self.link.identity if self.link else self.store.load().get("active")
        if self.target and self.target.plan:
            if self.target.identity is not None and self.target.identity != self.account:
                raise Stop("ChatGPT login changed during the session; stopped before sending.")
            self.target.identity = self.account
        if not isinstance(self.account, str) or not self.account:
            raise Stop("Cannot identify the active ChatGPT account. Run `firmhand login`.")
        self.host.load_config()
        for name in ("max_turns", "max_cost_usd"):
            cap = self.host.cfg.get(name)
            if cap is None:
                continue
            valid = type(cap) is int or (name == "max_cost_usd" and type(cap) is float and math.isfinite(cap))
            if not valid or cap < 0:
                raise Stop(f"Invalid session limit: {name}")
        resumed = self.load_state()
        self.load_config()
        self.host.prepare()
        if not self.diagnostic:
            hooks.attach(self.host, self.host.h, self.cwd)
        self.show_session(self.host.meta["turn"])
        return resumed

    def apply_window(self, sample):
        model = self.host.cfg["model"]
        limit = self.history.pure("providers/copilot.mld", "sdkWindow", model=model,
                                  configured=self.link.cfg.get("context_window"), sample=sample)
        if limit is not None:
            self.host.cfg["context_window"] = limit
            self.host.meta["copilot_window"] = sample
            self.show_session(self.host.meta["turn"])

    def base_tag(self, history):
        # Native forks keep the tape key. Unrelated sessions should not carry a shared account identifier.
        if self.link:
            return agent.sha(f"firmhand:provider:{history.session}:{self.account}".encode())
        return agent.sha(f"firmhand:chatgpt:{history.session}:{self.account}".encode())

    def load_state(self):
        if self.followup is None and not self.resume_prompt:
            existing = self.host.load_state()
            if existing and self.initial:
                if self.host.meta["turn"]:
                    raise Stop("Session changed. Reopen it with /sessions.")
                # No checkpoint yet. Don't resend the failed first submission with the new prompt.
                self.host.items = []
                self.restart = True
            return existing
        # The host holds the session lock here. Check the tape before writing or running any tools.
        info = agent.read_json(self.host.h / "session.json", {})
        if info.get("cwd") != str(self.cwd):
            raise Stop("Resume from the original working directory.")
        meta = agent.read_json(self.host.state_dir / "meta.json", {})
        if not meta or not re.fullmatch("[0-9a-f]{32}", str(meta.get("session_id"))):
            raise Stop("Missing or invalid session metadata.")
        with conversation(self.pins["mlld_bin"], self.host.h) as self.history:
            script = (project() / "history.mld").read_text(encoding="utf-8")
            progress = self.resume_screen
            if progress:
                def check_cancelled(done, deadline):
                    if progress.cancelled():
                        raise EndChat

                self.history.on_wait = check_cancelled
                progress.verifying(meta.get("turn"))
            restored = self.history.replay(script, None, recover=True, timeline=bool(self.resume_prompt),
                                           on_verified=progress.verified if progress else None)
            if progress:
                progress.reconstructed()
            if restored["turn"] != meta.get("turn"):
                raise Stop("Session metadata and the last completed turn disagree. Inspect the session with --history.")
            cfg = self.host.cfg
            saved = restored.get("rollback")
            plan = self.history.pure(
                "resume.mld", "resumeRoute", selection=restored.get("selection"),
                destination=dict(base=self.base_tag(self.history), previous=restored.get("account_tag"),
                                 accounts=self.link.cfg.get("accounts") if self.link else None),
                current={"model": cfg["model"], "effort": cfg.get("reasoning_effort")},
                requested=self.target.requested if self.target else None,
                unfinished=restored["replace_pending"], saved=saved is not None,
            )
            transfer = plan["transfer"]
            if not self.allow_account_change and transfer:
                reason = ("The ChatGPT account has changed" if restored.get("account_tag") else
                          "The previous ChatGPT account is unknown")
                if self.link:
                    reason = "The provider, endpoint, gateway account or credential differs from the previous turn"
                raise Stop(f"{reason}. Use --allow-account-change to send this context to the active account.")
            self.bound_tag = plan["account"]
            edit = self.history.validate_edit("resume", plan["edit"])
            if self.target:
                self.target.restore(self.history, plan)
                if self.target.route != plan["route"]:
                    raise Stop("Gateway account changed during resume.")
                self.apply_model()
            self.history.withheld.update(restored["withheld"])
            recovery = restored.get("recovery")
            if self.resume_prompt:
                # Hold the session lock while browsing. Do not open a new tape or repair a batch until submission.
                self.show_session(restored["turn"])
                self.show_context(restored["items"], meta, restored["tail_count"])
                self.history.on_wait = None
                self.followup = self.resume_prompt(restored)
                if self.followup is None:
                    raise EndChat
                self.check_login()
            if recovery:
                # Checkpoint the recovered context before a new prompt can add events to this batch.
                self.history.open()
                self.history.recover(recovery, restored["items"], restored["account_tag"])
                self.notice("Recovered an unfinished batch. Check for running scripts and file changes.")
            self.host.items = restored["items"]
            self.previous = restored["previous"]
            self.withheld = self.history.withheld
            self.host.meta.update(meta)
            self.host.meta.update(restored["meta"])
            self.host.transcript_sha = meta.get("transcript_sha", "")
            self.host.saved_len = restored["saved_len"]
            self.apply_edit(edit, (), saved, transfer=transfer)
            self.load_transcript_if_edited(when="between turns", transfer=transfer)
            if plan["convert"]:
                context = self.history.pure("resume.mld", "convertContext", items=self.host.items,
                                            fallback=self.rollback)
                self.host.items, self.rollback = context["items"], context["fallback"]
        return True

    def edit_state(self):
        return {"edited": self.host.edited_pending, "pending": self.replace_pending,
                "fallback": self.rollback is not None}

    def apply_edit(self, plan, additions, saved=None, **facts):
        action = plan["rollback"]
        # Authorizing the working context never authorizes a hidden fallback, even for a new edit during transfer.
        if facts.get("transfer") and action != "clear":
            raise HistoryError("Cannot transfer transcript fallback")
        if action == "restore":
            if not isinstance(saved, list) or not all(isinstance(item, dict) for item in saved):
                raise HistoryError("Invalid transcript fallback")
            self.rollback = self.history.redact(saved)
        elif action == "capture":
            self.rollback = self.history.redact(self.host.items)
        elif action == "extend":
            self.rollback.extend(additions)
        elif action == "clear":
            self.rollback = None
        self.host.edited_pending = plan["edited"]
        if plan["pending"] != "keep":
            self.replace_pending = plan["pending"]
        return plan.get("replace", False)

    def load_transcript_if_edited(self, when, *, transfer=False):
        def merge(before, items, tail, tokens, when):
            edited, plan = self.history.merge_edit(before, items, tail, tokens, when,
                                                   state=self.edit_state(), transfer=transfer)
            self.apply_edit(plan["edit"], (), transfer=transfer)
            return edited, plan

        self.host.load_transcript_if_edited(when, merge=merge)

    def repair(self, reason):
        turn = self.host.meta["turn"] + 1
        if reason.get("turn") != turn or reason.get("http") not in (None, 400, 422):
            raise Stop("Unexpected context repair from agent.mld")
        fixed = self.history.pure("session-edits.mld", "repairPlan", items=self.host.items,
                                  rollback=self.rollback, reason=reason)
        if not fixed:
            return {"turn": turn, "changed": False, "items": []}
        self.check_login()
        kind = fixed["kind"]
        self.host.items = self.history.redact(fixed["items"])
        self.apply_edit(self.history.validate_edit("repair", fixed.get("edit")), ())
        self.host.context_est = None
        self.host.save_transcript(good=False)
        self.host.save_meta()
        self.host.journal(kind, http=reason.get("http"))
        self.show_context(self.host.items, self.host.meta)
        self.notice("Rejected transcript edit reverted. Retrying with the previous context."
                    if kind == "transcript_revert" else "Provider rejected image input. Retrying without images.")
        return {"turn": turn, "changed": True, "items": self.transcript()}

    def apply_model(self):
        cfg = self.target.cfg
        for key in ("model", "context_window", "reasoning_effort", "service_tier", "accounts", "image_max_bytes"):
            self.host.cfg[key] = cfg.get(key)

    def load_config(self):
        if self.followup is not None:
            # Never let a saved config redirect the credentialed driver or change the workspace sandbox.
            self.host.cfg.update(self.pins, workdir=str(self.cwd))
        if self.target:
            self.apply_model()

        # The host always edits Responses-shaped items. Conversion happens only at the wire boundary.
        self.host.cfg["provider"] = providers.RESPONSES

    def tool_mlld(self, args, number):
        return self.host.execute_script(args, number, self.dispatch, self.render_result,
                                        seconds=self.tool_timeout, blocked=self.blocked)

    def blocked(self, reason):
        self.tool_status = "blocked"
        return reason

    def render_result(self, text, limit, path, rc, duration, timeout, security):
        return self.history.tool_output(self.tool_id, text, limit, path, rc, duration, timeout, security)

    def dispatch(self, live, args, cmd, timeout, write):
        try:
            result = Project.execute(self.host, live, args, cmd, timeout, write)
        except (OSError, RuntimeError, ValueError) as exc:
            raise Stop("Cannot verify or update workspace policy history; check mlld and the project tape.") from exc
        if (result.get("error") or {}).get("code") == "INVALID_REQUEST":
            raise Stop("Model-authored workspace sessions require mlld with host_session.author support.")
        self.tool_security = result.get("security") or {}
        self.tool_status = result["status"]
        return result

    def show_session(self, turn):
        cfg = self.host.cfg
        self.host.observe("session", model=cfg["model"], turn=turn, effort=cfg.get("reasoning_effort"),
                          window=cfg.get("context_window"))

    @staticmethod
    def display_stats(meta):
        # Never pass the rest of the host state (including account and policy identifiers) to the UI.
        keys = ("tool_calls", "transcript_edits", "cost_usd", "cost_known", "auth")
        return {key: meta[key] for key in keys if key in meta}

    def show_context(self, items, meta, tail=0):
        if self.host.observer:
            self.host.observe("working", items=items[:], path=self.host.h / "transcript.json",
                              saved=meta.get("transcript_sha", ""), tail=tail, stats=self.display_stats(meta))

    def notice(self, text):
        if self.host.observer:
            self.host.observe("notice", text=text)
        else:
            print(text, file=sys.stderr)

    @contextlib.contextmanager
    def batch_signals(self):
        # Keep Ctrl-C deferred across interleaved RPC events until every requested call has an outcome.
        self.interrupted = self.executing = False

        def interrupt(signum, frame):
            self.interrupted = True
            if self.executing:
                raise KeyboardInterrupt

        previous = signal.signal(signal.SIGINT, interrupt)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)
        if self.interrupted:
            raise KeyboardInterrupt

    def tool(self, call):
        self.tool_id = call["call_id"]
        self.tool_security = {}
        self.tool_status = None
        output = None
        if "skip" not in call:
            self.history.call(call)
            self.host.meta["tool_calls"] += 1
        if "args" in call:
            args = call["args"]
            event = call["display"]
            if self.host.observer:
                self.host.observe(**event)
            else:
                print(event["title"], file=sys.stderr)
            try:
                self.executing = True
                if self.interrupted:
                    raise KeyboardInterrupt
                self.tool_timeout = call["timeout"]
                output = self.tool_mlld(args, call["number"])
            except KeyboardInterrupt:
                self.interrupted = True
                self.tool_status = "interrupted"
            finally:
                self.executing = False
        return self.history.tool_facts(self.tool_id, self.tool_status, output, self.tool_security)

    def begin(self, batch):
        self.redirects = []
        self.apply_edit(self.history.validate_edit("accepted", batch.get("accepted")), ())
        turn = self.host.meta["turn"] = batch["turn"]
        entry = batch["entry"]
        self.host.meta.update(batch["usage"]["totals"])
        self.host.meta.update(batch["balance"])
        self.host.context_est = None
        self.host.journal(**batch["journal"])
        if entry:
            self.host.journal(**entry)
        if batch["disposition"] == "refused":
            self.host.trace.note(self.host._req, **entry)
            self.host.log(f"classifier refusal on {self.host.cfg['model']}: stopped")
            self.history.record_opening(batch, self.host.items, self.bound_tag)
            raise Stop("the model's safety classifier declined this turn; nothing from that response was kept or run")
        if self.diagnostic:
            self.host.observe("diagnostic", **batch["events"])
        for event in batch["display"]:
            if event["kind"] == "usage":
                event = {**self.display_stats(self.host.meta), **event, "turn": turn}
            self.host.observe(**event)
        reply = batch["reply"]
        self.host.items.extend(reply["output"])
        if reply["status"] == "incomplete":
            detail = json.dumps(reply.get("incomplete_details"))
            self.host.notes.append(dict(kind="cut", detail=detail))
        if batch["pending"] is not bool(batch["calls"]):
            raise Stop("Unexpected workspace checkpoint instruction")
        if batch["pending"]:
            # A killed launcher cannot run its interrupt handler. Persist usage and identity before any side effects.
            prefix = self.host.items if self.replace_pending else None
            self.history.record_opening(batch, prefix, self.bound_tag)
            self.host.save_meta()

    def refresh(self, batch, charge):
        # The callback carries only usage and sanitized journal rows, never the request or provider error.
        usage, balance = charge["usage"], charge["balance"]
        previous = batch["usage"]
        totals = usage["totals"]
        fields = {*previous["totals"], "cache_keepalives", "cache_keepalive_cost_usd"}
        if (not set(totals) <= fields or not set(previous["totals"]) <= set(totals)
                or usage["tokens"] != previous["tokens"] or set(balance) != set(batch["balance"])
                or balance["cost_usd"] < batch["balance"]["cost_usd"]
                or totals["model_calls"] != previous["totals"]["model_calls"]
                or totals["last_context_tokens"] != previous["totals"]["last_context_tokens"]):
            raise Stop("Invalid cache refresh charge")
        for key, value in totals.items():
            if key != "cache_keepalive_cost_usd":
                totals[key] = int(value)
        batch.update(usage=usage, balance=balance)
        self.host.meta.update(totals)
        self.host.meta.update(balance)
        for entry in charge["entries"]:
            self.host.journal(**entry)
        self.host.save_meta()

    def turn_facts(self):
        self.load_transcript_if_edited(when="mid-turn")
        return {"state": self.edit_state(), "notices": self.host.notes, "interrupted": self.interrupted,
                "status": status_facts(self.host, bool(self.link and self.link.sdk))}

    def accept(self, batch, plan):
        self.history.finish_turn(batch=batch, plan=plan, account=self.bound_tag, fallback=self.rollback)
        self.host.items.extend(plan["notes"])
        self.apply_edit(plan["edit"], plan["notes"])
        self.host.notes = []
        if self.interrupted:
            self.host.meta["status"] = "interrupted"
        self.host.save_transcript()
        self.host.save_meta()
        self.history.commit(plan, self.host.items)
        self.show_context(self.host.items, self.host.meta)
        if plan["route"] == "stop":
            return None
        # outgoing() may return self.host.items itself. Freeze the prefix before appending new messages locally.
        ack = plan["ack"]
        if plan["update"] == "replace":
            ack["replace"] = self.transcript()[:]
        if plan["steer"] and not self.interrupted:
            # Also catch input during the last tool. All calls must be paired before the new user messages.
            steering = self.redirects + self.steering()
            if steering:
                self.check_login()
                messages = [as_message(value) for value in steering]
                submitted = self.submit(messages)
                ack["steer"] = [event["text"] for event in submitted["steer"]]
                for message, event in zip(messages, submitted["steer"]):
                    self.host.observe(**event, labels=message.labels)
                attach_images(ack, messages)
        return plan["route"], ack

    def settings_inputs(self):
        # The full session config can contain environment overrides and connection details.
        fields = ("model", "accounts", "cache_keepalive_s", "cache_keepalive_max",
                  "parallel_tool_calls", "prompt_cache_key", "reasoning_effort",
                  "reasoning_summary", "keep_reasoning_items", "service_tier",
                  "pricing_per_token", "request_max_retries",
                  "stream_max_retries", "retry_budget_s", "stream_idle_timeout_ms", "max_turns", "max_cost_usd")
        model = str(self.host.cfg["model"])
        catalog = session.models_cache().get("models")
        cached = {}
        if isinstance(catalog, dict):
            for name in getattr(self.target, "price_keys", (model, model.lower())):
                entry = catalog.get(name)
                if isinstance(entry, dict) and isinstance(entry.get("pricing"), dict):
                    cached[name] = entry["pricing"]
        return {
            "options": {key: self.host.cfg[key] for key in fields if key in self.host.cfg},
            "prices": {"cached": cached},
            "host": {"id": self.host.meta["session_id"], "user": self.host.user,
                     "prompt": self.host.prompt_facts or self.host.prompt,
                     "chat": self.next_prompt is not None, "tui": bool(self.host.observer),
                     "timeout": self.host.cfg.get("bash_timeout_s"), "diagnostic": self.diagnostic,
                     "auxiliary": self.auxiliary is not None,
                     "connection": self.link.inputs() if self.link else {}},
        }

    def transcript(self):
        return imagefiles.outgoing(self.host, self.host.provider.name)

    @staticmethod
    def expected_ask(ask, question, label, *, free_text=True):
        return (ask.get("source") == "person" and ask.get("menu") == "developer"
                and bool(ask.get("freeText")) == free_text
                and ask.get("question") == [{"text": question, "agentWritten": False}]
                and ask.get("options") == [{"id": "1", "label": label, "agentWritten": False}])

    def prompt_reply(self, ask, pending):
        if not pending or not self.expected_ask(ask, "Next message", "End chat"):
            raise Stop("Unexpected question from agent.mld")
        answer, ack = pending
        # Persistent chat waits inside the same execution. Finish before waiting, not at driver exit.
        self.post_turn("replied")
        message = self.next_prompt(answer)
        if message is None:
            return None, {"chosen": "1"}
        self.turn_started = time.monotonic()
        self.check_login()
        self.load_transcript_if_edited(when="between turns")
        plan = self.submit([message], followup=True)
        if plan["edit"]["replace"]:
            # mlld appends the free-text answer itself after adopting the revised prefix.
            ack = {"turn": ack["turn"], "replace": self.transcript()[:-1]}
        else:
            ack.update(plan["ack"])
        attach_images(ack, [message])
        return ack, {"text": message.text}

    def host_service(self, name, value, deadline):
        if name == "sdk_request" and self.link and self.link.sdk:
            if not isinstance(value, dict) or set(value) != {"model", "prompt", "events", "tools", "effort"}:
                raise Stop("Unexpected SDK request from agent.mld")
            response = self.link.call_sdk(value)
            limit = response.get("_provider_context_window")
            if self.auxiliary is None and limit is not None:
                self.apply_window({"model": self.host.cfg["model"], "limit": limit})
            return response
        if self.auxiliary is None:
            if name == "repair" and isinstance(value, dict):
                return self.repair(value)
            if name == "pause" and type(value) in (float, int) and 0 <= value < 3600:
                time.sleep(min(value, max(0, deadline - time.monotonic())))
                return True
        raise Stop("Unexpected host request from agent.mld")

    def drive(self, live, checkpoint, *, refresh_at=None):
        deadline = time.monotonic() + 3600

        def check_timeout(done, _):
            if self.cancelled and self.cancelled.is_set():
                raise Stop("Request cancelled")
            if time.monotonic() >= deadline:
                raise Stop("Timed out waiting for the model.")

        pending = active = legacy = awaiting_result = None
        next_slot = 0
        closing = False
        stack = contextlib.ExitStack()

        def update(ack, path="ack"):
            updated = live.request("state:update", requestId=req.id, path=path, value=ack).wait(10)
            if "error" in updated:
                raise Stop("Cannot deliver the updated context to agent.mld")

        def commit(plan):
            nonlocal deadline, pending, active, closing
            if not closing:
                raise Stop("Unexpected turn commit from agent.mld")
            batch, active, closing = active, None, False
            transition = self.accept(batch, plan)
            stack.close()
            if transition is not None:
                route, ack = transition
                if route == "continue":
                    if ack.get("steer"):
                        deadline = time.monotonic() + 3600
                    return ack
                # A user can still edit the transcript while the prompt is open.
                pending = batch["entry"]["text"], ack
            return {"turn": batch["turn"]}

        def service(name, argument):
            nonlocal next_slot, awaiting_result, closing
            if name == "commit":
                return commit(argument)
            if closing:
                raise Stop("Expected turn commit from agent.mld")
            if name == "turn_facts":
                if (active is None or awaiting_result is not None
                        or type(argument) not in (int, float) or argument != active["turn"]
                        or next_slot != (len(active["calls"]) + 1 if active["calls"] else 0)):
                    raise Stop("Unexpected turn facts request from agent.mld")
                closing = True
                return self.turn_facts()
            if name == "save_result":
                if awaiting_result is None or not workspace_slot(active, next_slot, argument):
                    raise Stop("Unexpected workspace result from agent.mld")
                item, event = self.history.result(awaiting_result, argument.get("plan"))
                if "refresh" in argument:
                    self.refresh(active, argument["refresh"])
                self.host.items.append(item)
                self.host.observe(**event)
                awaiting_result = None
            elif name == "workspace":
                if awaiting_result is not None:
                    raise Stop("Unexpected dispatch before saving workspace result")
                call = workspace_call(active, next_slot, argument)
                if call is not None:
                    awaiting_result = call["call_id"]
                    return self.tool(call)
            else:
                if active is not None:
                    raise Stop("Unexpected host callback during tool batch")
                return self.host_service(name, argument, deadline)
            result = {"turn": active["turn"], "number": next_slot}
            next_slot += 1
            if self.next_prompt and not self.interrupted and not self.redirects:
                self.redirects = self.steering()
            result.update(interrupted=self.interrupted, redirected=bool(self.redirects))
            return result

        def receive(frame):
            nonlocal deadline, pending, active, next_slot, legacy
            waiting = pending is not None or legacy is not None
            if frame["type"] == "host:call":
                if not native or waiting:
                    raise Stop("Unexpected host callback from agent.mld")
                call_id, name, argument = host_call(frame, req.id)
                value = service(name, argument)
                check_timeout(None, None)
                result = live.request("host:result", requestId=req.id, callId=call_id,
                                      value=value, labels=[".untrusted"]).wait(10)
                if "error" in result:
                    raise Stop("Cannot deliver host response to agent.mld")
                return
            if frame["type"] == "guard_ask":
                ask = frame["guard_ask"]
                if legacy is not None:
                    name, value = legacy
                    question, slot = LEGACY_RECEIPTS[name]
                    if not self.expected_ask(ask, question, "Ready", free_text=False):
                        raise Stop("Unexpected host question from agent.mld")
                    result = service(name, value)
                    check_timeout(None, None)
                    if slot:
                        update(result, slot)
                    reply = {"chosen": "1"}
                    legacy = None
                else:
                    ack, reply = self.prompt_reply(ask, pending)
                    pending = None
                    if ack is not None:
                        update(ack)
                    deadline = time.monotonic() + 3600
                result = live.request("ask:answer", requestId=req.id, askId=ask["askId"], **reply).wait(10)
                if "error" in result:
                    raise Stop("Cannot deliver input to agent.mld")
                return
            if frame["type"] != "state:write":
                return
            path, value = frame["write"]["path"], frame["write"]["value"]
            if waiting:
                raise Stop("Unexpected state write from agent.mld")
            if not native and path in LEGACY_RECEIPTS:
                legacy = path, value
                return
            if self.auxiliary is not None:
                raise Stop("Unexpected state write in one-shot request")
            if path == "progress" and active is None:
                if (not isinstance(value, dict) or set(value) != {"phase", "chars"}
                        or value["phase"] not in ("thinking", "writing")
                        or type(value["chars"]) is not int or value["chars"] < 0):
                    raise Stop("Unexpected response progress from agent.mld")
                self.host.observe("response_progress", **value)
                return
            if path == "retry" and active is None:
                self.host.observe("retry", **value)
                if not self.host.observer:
                    self.host.log(f"{value['reason']}; retrying in {value['wait_s']:.2g}s")
                return
            if path != "batch" or active is not None:
                raise Stop("Unexpected state write from agent.mld")
            stack.enter_context(self.batch_signals())
            active = value
            next_slot = 0
            self.begin(active)

        prompts = {"asks": "host", "askTimeoutMs": 86_400_000}
        # These counters live in session metadata, not the conversation tape. Refresh starts a new driver too.
        balance = {key: self.host.meta[key] for key in ("cost_usd", "cost_known", "model_latency_s")}
        payload = {**self.settings_inputs(), "previous": self.previous, "items": self.transcript(),
                   "checkpoint": checkpoint, "balance": balance, "request": self.host._req}
        if refresh_at is not None:
            payload["refresh_at"] = refresh_at
        if self.auxiliary is not None:
            payload["text"] = self.auxiliary
        check_timeout(None, None)
        native = supports_host_modules(live)
        check_timeout(None, None)
        entry = "hosted-agent.mld" if native else "agent.mld"
        if native:
            prompts["hostModules"] = {HOST_MODULE: HOST_FUNCTIONS}
        req = live.request("execute", filepath=str(Path(live.cwd) / entry), payload=payload,
                           state={"ack": {"turn": 0}}, tape=False, **prompts)
        with stack:
            frame = req.wait(float("inf"), receive, check_timeout)
        if "error" in frame:
            # Never echo a raw provider error or a full interpreter frame.
            raise Stop(f"mlld run failed ({frame['error'].get('code', 'unknown')})")
        if active is not None or legacy is not None or pending is not None:
            raise Stop("Incomplete turn exchange from agent.mld")
        return json.loads(frame["result"]["output"])

    @staticmethod
    def answer(result, provider="ChatGPT", *, allow_empty=False):
        if result["status"] == "stopped_max_cost":
            raise Stop("Session cost limit (max_cost_usd) reached.")
        if result["status"] == "stopped_max_turns":
            raise Stop("Prompt turn limit (max_turns) reached.")
        if result["status"] == "empty":
            raise Stop("The model returned no text or tool calls in 3 consecutive responses; no final answer received")
        if result["status"] == "usage_limit":
            raise Stop(f"ChatGPT subscription usage limit reached. Manage usage: {auth.USAGE_URL}")
        if result["status"] == "context_full":
            raise Stop("The conversation no longer fits the context window.")
        if result["status"] == "rate_limit":
            raise Stop(f"{provider} rate limit reached. Try again later.")
        if provider == "ChatGPT" and (result.get("http") == 401 or result["status"] == "login_rejected"):
            raise Stop("ChatGPT rejected the login. Run `firmhand login`.")
        # Provider modules reduce untrusted errors to a fixed vocabulary before crossing the bridge.
        code = result.get("code")
        detail = f" · {code}" if code else ""
        if result.get("http"):
            raise Stop(f"{provider} request failed (HTTP {result['http']}){detail}")
        if result["status"] == "failed":
            reason = {
                "certificate": "TLS certificate verification failed",
                "policy": "request denied by mlld policy",
                "transport": "HTTP transport failed before receiving a response",
                "provider": "provider reported a failed response",
            }.get(result.get("category"), "request failed")
            raise Stop(f"{provider}: {reason}{detail}.")
        if result["status"] == "network":
            raise Stop(f"Could not reach {provider}. Check your connection and try again.")
        if result["status"] == "interrupted":
            raise Stop(f"{provider} stream ended before a complete response arrived.")
        if result["status"] != "done" or (not allow_empty and not result["answer"].strip()):
            raise Stop(f"{provider} did not return a usable final answer.")
        return result["answer"]

    def submit(self, messages, *, initial=False, prefix="", followup=False):
        entries = []
        for message in messages:
            images = [{"type": "input_image", "image_url": imagefiles.store(self.host.h, data), "detail": "auto"}
                      for data in message.images]
            entries.append({"text": message.shared or message.text, "before": message.context_before, "images": images})
        plan = self.history.submit(entries, prefix, initial=initial, restart=self.restart,
                                   state=self.edit_state(), followup=followup)
        if "task" in plan:
            suffix = "\n" if self.diagnostic else ""
            (self.host.h / "task.md").write_text(plan["task"] + suffix, encoding="utf-8")
        if "title" in plan:
            session.set_title(self.host.h, plan["title"])
        self.host.items.extend(plan["items"])
        self.apply_edit(plan["edit"], plan["items"])
        for event in plan["journal"]:
            self.host.journal(**event)
        self.host.save_transcript()
        self.host.save_meta()
        self.show_context(self.host.items, self.host.meta)
        return plan

    def post_turn(self, status):
        if self.diagnostic or self.turn_started is None:
            return
        elapsed = time.monotonic() - self.turn_started
        self.turn_started = None
        cwd = self.cwd
        hooks.run_event("post_turn", {"session": self.host.h.name, "cwd": str(cwd), "status": status,
                                      "elapsed_s": round(elapsed, 1)}, cwd=cwd, blocking=False)

    def run_turn(self, interactive=False):
        self.turn_started = time.monotonic()
        status = "error"
        try:
            with conversation(self.host.cfg["mlld_bin"], self.host.h) as self.history:
                if self.bound_tag is None:
                    self.bound_tag = self.base_tag(self.history)
                    if self.link and self.link.route:
                        self.bound_tag = self.history.pure("gateway.mld", "gatewayTag", base=self.bound_tag,
                                                          route=self.link.route)
                if self.link and self.link.sdk and self.host.meta.get("copilot_window"):
                    self.apply_window(self.host.meta["copilot_window"])
                self.history.withheld.update(self.withheld)
                self.history.open()
                if self.followup is None:
                    prefix, first = self.initial
                    self.submit([first], initial=True, prefix=prefix)
                    self.initial = None
                else:
                    self.host.repair_tool_pairs(self.history.pair_calls)
                    self.submit([self.followup])
                status, summary = self.run_driver()
                return status, summary
        except (HistoryError, Stop) as exc:
            return "error", str(exc)
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            self.post_turn(status)

    def check_login(self):
        if self.link:
            return self.link.check()
        snapshot = self.store.load()
        if snapshot.get("active") != self.account or not self.store.has_login():
            raise Stop("ChatGPT login changed during the session; stopped before sending.")

        return snapshot.get("accounts", {}).get(self.account, {})

    def run_driver(self):
        # Never add the credential to os.environ, the workspace process or the RPC.
        self.host.meta["auth"] = "chatgpt"
        argv = [self.host.cfg["mlld_bin"], "serve", "live", "--stdio"]
        if self.link:
            self.check_login()
            self.host.meta["auth"] = "copilot" if self.link.sdk else ("api_key" if self.link.access else "none")
            env = {"HOME": str(Path.home()), "PATH": os.environ["PATH"]}
            if self.link.access:
                env["FIRMHAND_NEXT_ACCESS"] = self.link.access
            with self.link.driver(project()) as root:
                with contextlib.closing(mlldlive.LiveMlld(argv, str(root), env, os.devnull)) as live:
                    result = self.drive(live, None)
            return "done", self.answer(result, self.link.provider, allow_empty=self.auxiliary is not None)
        checkpoint = access = None
        try:
            while True:
                current = self.check_login()
                # Reuse a replacement already issued to another session rather than rotating it again.
                if checkpoint is not None and current.get("access_token") == access:
                    access = self.store.access_token(force_refresh=True)
                else:
                    access = self.store.access_token()
                # Check both fields in one snapshot, even if the active account changed twice during refresh.
                current = self.store.load()
                active = current.get("accounts", {}).get(self.account, {})
                if current.get("active") != self.account or active.get("access_token") != access:
                    raise Stop("ChatGPT login changed during the session; stopped before sending.")
                env = {"HOME": str(Path.home()), "PATH": os.environ["PATH"], "FIRMHAND_NEXT_ACCESS": access}
                with contextlib.closing(mlldlive.LiveMlld(argv, str(project()), env, os.devnull)) as live:
                    expiry = active.get("expires_at")
                    deadline = float(expiry) - auth.REFRESH_MARGIN_S if expiry else None
                    result = self.drive(live, checkpoint, refresh_at=deadline)
                if result["status"] != "refresh":
                    return "done", self.answer(result, allow_empty=self.auxiliary is not None)
                checkpoint = result["checkpoint"]
        except auth.AuthError:
            return "error", "Could not refresh ChatGPT login. Check the connection or run `firmhand login`."
        except Stop as exc:
            return "error", str(exc)


SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")


def has_history(directory):
    # The legacy clients use the same session IDs but have no mlld conversation tape.
    return (directory / ".llm" / "tapes" / "history").is_dir()


def session_directory(name):
    if not SESSION_ID.fullmatch(name):
        raise Stop("Unknown session ID")
    directory = session.sessions_dir() / name
    if directory.is_symlink() or not directory.is_dir():
        raise Stop("Unknown session ID")
    if not has_history(directory):
        raise Stop("This session has no mlld history.")
    return directory


def conversation(binary, directory):
    # Native forks copy the prefix byte-for-byte, including its original host session key.
    info = agent.read_json(directory / "session.json", {})
    key = info.get("history_session", directory.name)
    if not isinstance(key, str) or not SESSION_ID.fullmatch(key):
        raise Stop("Invalid history session key")
    return contextlib.closing(History(binary, directory, session=key))


def copy_images(source, target, urls):
    folder = source / imagefiles.DIRECTORY
    for url in set(urls):
        if not url.startswith(imagefiles.PREFIX):
            continue
        digest = url[len(imagefiles.PREFIX):]
        if not re.fullmatch("[a-f0-9]{64}", digest) or folder.is_symlink() or (folder / digest).is_symlink():
            raise Stop("Invalid image snapshot")
        (target / imagefiles.DIRECTORY).mkdir(exist_ok=True)
        shutil.copyfile(folder / digest, target / imagefiles.DIRECTORY / digest)


def fork_session(binary, source, turn):
    if agent.read_json(source / "session.json", {}).get("cwd") != str(Path.cwd()):
        raise Stop("Fork from the original working directory.")
    name = "branch-" + uuid.uuid4().hex
    temporary = source / ".llm" / "tapes" / name
    script = (project() / "history.mld").read_text(encoding="utf-8")
    parent = agent.SessionHost(source)
    with contextlib.closing(parent), parent._session_lock(), conversation(binary, source) as tape:
        try:
            title = agent.read_json(source / "session.json", {}).get("title")
            data = tape.replay(script, turn, branch=name, title=title)
            return save_branch(source, temporary, data)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)


def save_branch(source, temporary, data):
    target = session.create(Path.cwd(), interactive=False, overrides={"provider": providers.RESPONSES},
                            fit_reasoning=False)
    try:
        info = agent.read_json(target / "session.json", {})
        branch = data["branch"]
        info.update(branch["info"])
        agent.write_json(target / "session.json", info)
        for filename in ("config.json", "prompt.md"):
            shutil.copyfile(source / filename, target / filename)
        tapes = target / ".llm" / "tapes"
        tapes.mkdir(parents=True)
        temporary.rename(tapes / "history")
        copy_images(source, target, branch["images"])
        with contextlib.closing(agent.SessionHost(target)) as child:
            # Workspace policy history is never rewound, even when conversation context is.
            meta = agent.read_json(source / ".state" / "meta.json", {})
            for field in ("mlld_session", "mlld_parent_session", "mlld_store"):
                if field in meta:
                    child.meta[field] = meta[field]
            session.fork_mlld(child.meta, source, target)
            child.meta.update(branch["meta"])
            child.items = data["items"]
            child.save_transcript()
            child.save_meta()
        return target
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def rename_session(binary, directory, text):
    try:
        with contextlib.closing(History(binary, project())) as planner:
            title = planner.pure("titles.mld", "renameTitle", text=text)
        if not isinstance(title, str) or not title:
            raise ValueError("Missing title")
        session.set_title(directory, title)
    except (HistoryError, OSError, ValueError):
        return "Could not save the session title."
    return "Renamed: " + title


def list_sessions(binary, *, everywhere=False):
    root = session.sessions_dir()
    if not root.is_dir():
        return []
    candidates = []
    for directory in root.iterdir():
        if directory.is_symlink() or not SESSION_ID.fullmatch(directory.name) or not has_history(directory):
            continue
        meta = directory / ".state" / "meta.json"
        with contextlib.suppress(OSError):
            candidates.append((meta.stat().st_mtime_ns, directory.name))
    if not candidates:
        return []
    ids = [name for _, name in sorted(candidates, reverse=True)]
    with contextlib.closing(History(binary, root)) as reader:
        script = (project() / "sessions.mld").read_text(encoding="utf-8")
        result = reader.request("process", script=script, filePath=str(root / "sessions.mld"),
                                payload={"ids": ids, "cwd": None if everywhere else str(Path.cwd())}, tape=False)
        return json.loads(result["output"])


def read_steering():
    # A POSIX terminal in line mode becomes readable on Enter. A pipe holds future prompts, not live input.
    if os.name != "posix" or not sys.stdin.isatty():
        return []
    try:
        fd = sys.stdin.fileno()
    except OSError:
        return []
    messages = []
    while select.select([fd], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            break
        if line.strip():
            messages.append(line.strip())
    return messages


def read_prompt(answer=None):
    if answer is not None:
        print(answer, flush=True)
    while True:
        if sys.stdin.isatty():
            print("> ", end="", file=sys.stderr, flush=True)
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return None
        if not line:
            return None
        if line.strip():
            return line.strip()


def check_mlld(binary):
    # Different 2.2 builds report the same version. Exercise the exact workspace RPC in isolation.
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        (path / "mlld-config.json").write_text("{}", encoding="utf-8")
        env = {"HOME": root, "PATH": os.environ["PATH"]}
        argv = [str(Path(binary).absolute()), "serve", "live", "--stdio"]
        with contextlib.closing(mlldlive.LiveMlld(argv, root, env, os.devnull)) as live:
            try:
                frame = live.request("process", script="=> 42", filePath=str(path / "probe.mld"),
                                     host_session={"host": "firmhand", "name": "firmhand", "session": "probe",
                                                   "author": "model"}).wait(10)
            except OSError:
                raise Stop("Cannot start or reach mlld serve live --stdio.") from None
            if str((frame.get("result") or {}).get("output")).strip() != "42":
                raise Stop("Incompatible mlld: install a build with host_session.author support.")


def project_ready(cwd, tui, store):
    trusted = session.trust(cwd)
    if trusted or not session.has_project_context(cwd):
        return True
    if not tui:
        hint = " Run firmhand interactively here to choose trust." if trusted is None else ""
        print("This folder is not trusted. Omitting project instructions and skills." + hint, file=sys.stderr)
    elif trusted is None:
        from .accounts import Dialog
        dialog = Dialog(store)
        choice = dialog.pick("Do you trust the files in this folder?", [
            (True, "Yes, I trust this folder", "Load project instructions and skills"),
            (False, "No", "Leave project instructions and skills out"),
        ], dialog.clean(session.project_key(cwd)))
        if choice is None:
            return False
        session.set_trust(cwd, choice)
    return True


def main(argv=None, *, default_tui=False):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=not default_tui)
    mode.add_argument("-p", metavar="TASK")
    mode.add_argument("--chat", action="store_true", help="read one prompt per line until EOF")
    mode.add_argument("--tui", action="store_true", help="open the interactive terminal client (default for firmhand)")
    mode.add_argument("--check", action="store_true", help="check provider configuration and mlld availability offline")
    mode.add_argument("--sessions", action="store_true", help="list local sessions for this workspace offline")
    mode.add_argument("--fork", metavar="SESSION", help="branch a completed conversation without changing files")
    mode.add_argument("--history", metavar="SESSION", help="reconstruct working context from the local tape")
    parser.add_argument("--model", help="model ID for this session")
    parser.add_argument("--provider", choices=list(providers.PROVIDERS), help="provider for this invocation")
    parser.add_argument("--effort", help="reasoning effort supported by the selected model")
    parser.add_argument("--resume", metavar="SESSION", help="continue a session with -p, --chat or --tui")
    parser.add_argument("--allow-account-change", action="store_true",
                        help="allow --resume to send existing context to a different account or provider")
    parser.add_argument("--turn", type=int, help="completed turn to reconstruct (default: latest)")
    parser.add_argument("first", nargs="?", help="initial message for the interactive terminal")
    args = parser.parse_args(argv)
    if default_tui and not any((args.chat, args.p is not None, args.check, args.sessions,
                                args.fork is not None, args.history is not None)):
        args.tui = True
    if args.first is not None and (not args.tui or not args.first.strip()):
        parser.error("an initial message requires the TUI and non-empty text")
    if args.tui and (os.name != "posix" or not sys.stdin.isatty() or not sys.stdout.isatty()):
        parser.error("--tui requires a POSIX terminal; use --chat for line input")
    if args.allow_account_change and args.resume is None:
        parser.error("--allow-account-change requires --resume")
    args.chat = args.chat or args.tui
    if args.resume is not None and not (args.chat or (args.p and args.p.strip())):
        parser.error("--resume requires --chat, --tui or a non-empty -p message")
    if args.turn is not None and (not (args.history or args.fork) or args.turn < 1):
        parser.error("--turn requires --history or --fork and a positive turn number")
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise Stop("mlld is not installed")
    with pinned_project(AGENT_DIR):
        return run_command(args, binary)


def run_command(args, binary):
    if args.sessions:
        print(json.dumps(list_sessions(binary), indent=2))
        return 0
    if args.fork is not None:
        print(fork_session(binary, session_directory(args.fork), args.turn).name)
        return 0
    if args.history is not None:
        directory = session_directory(args.history)
        with conversation(binary, directory) as history:
            script = (project() / "history.mld").read_text(encoding="utf-8")
            data = history.replay(script, args.turn)
            print(json.dumps({"turn": data["turn"], "items": data["items"]}, ensure_ascii=False, indent=2))
        return 0
    store = auth.Store()

    def configured():
        return Connection.select(store, args.provider, args.model, args.effort, binary=binary,
                                 resuming=args.resume is not None)

    try:
        link = configured()
    except SetupNeeded:
        if not args.tui:
            raise
        from .accounts import Dialog
        if not Dialog(store).manage("/login"):
            return 0
        args.provider = None
        link = configured()
    if args.check:
        check_mlld(binary)
        label = "ChatGPT subscription login found" if link.plan else f"{link.provider} configured"
        print(f"{label}; mlld available (offline check).")
        return 0
    if args.tui:
        try:
            from .terminal import Terminal
        except ImportError as exc:
            raise Stop("The terminal client needs project dependencies. Run `uv sync` first.") from exc
        try:
            while True:
                if args.resume is None and not project_ready(Path.cwd(), True, store):
                    return 0
                # A fresh editor prevents prompt recall or queued steering from crossing sessions.
                with Terminal(lambda: list_sessions(binary), provider=link.label, store=store,
                              resuming=args.resume is not None, config=link.cfg, first=args.first) as screen:
                    args.first = None
                    rc = run_session(args, link, binary, screen)
                if not screen.switch:
                    return rc
                action, target = screen.switch
                args.allow_account_change = False
                if action == "fork":
                    # The previous worker must release its lock before the tape can be branched.
                    target = fork_session(binary, session_directory(screen.session_id), target).name
                args.resume = target
                link = configured()
        except KeyboardInterrupt:
            return 130
    return run_session(args, link, binary, None)


def discover_context(planner, cwd, *, project, mcp_names=None):
    cwd = cwd.resolve()
    repo = session.git_root(cwd)
    home = auth.home().resolve()
    plan = planner.pure("discovery.mld", "sources", cwd=str(cwd), home=str(home), repo=str(repo or ""),
                        trusted=project, system=session.system_facts(), mcp=session.mcp_facts(mcp_names))
    excerpts = list(session.context_excerpts(plan["sources"], repo or cwd, home))
    return planner.pure("discovery.mld", "firstContext", facts=plan["facts"], excerpts=excerpts)


def native_context(binary, cwd, **options):
    with contextlib.closing(History(binary, project())) as planner:
        return discover_context(planner, cwd, **options)


def run_session(args, link, binary, screen):
    cwd = Path.cwd()
    worker = None
    authorized = args.allow_account_change

    def change_target(command, *values):
        nonlocal link, authorized
        candidate = None
        try:
            if command in ("/login", "/logout", "/accounts"):
                # A cancelled transfer must not leave the old driver using a removed or replaced credential.
                if link.plan:
                    active = link.store.load().get("active")
                    screen.needs_login = not link.store.has_login() or link.identity not in (None, active)
                elif link.sdk:
                    screen.needs_login = command == "/logout"
                else:
                    screen.needs_login = link.key() != link.access
                if command == "/logout":
                    return "Signed out. Choose /login to continue." if screen.needs_login else "Credential removed."
                candidate = Connection.select(link.store, binary=binary)
            else:
                candidate = link.choose(command, *values)
            candidate.pin()
            if worker and not candidate.same_account(link):
                if not screen.confirm_transfer(candidate.label, candidate.base):
                    if screen.needs_login:
                        return "Transfer cancelled. Use /accounts or /login to reconnect."
                    return "Kept current connection."
                authorized = True
            if link.sdk and (not worker or worker.target is not link):
                link.sdk.close()
            link = candidate
            screen.set_target(link.label, link.cfg)
            screen.needs_login = False
            return f"Selected {link.label} · {screen.model}"
        except Stop as exc:
            return str(exc)
        finally:
            if candidate and candidate is not link and candidate.sdk:
                candidate.sdk.close()

    def prompt(*values):
        nonlocal authorized
        if worker:
            authorized = False
        text = screen.prompt(*values) if screen else read_prompt(*values)
        return submission(as_message(text))

    def submission(text):
        if worker and worker.target is not link:
            if text is not None:
                raise Reconnect(text)
            if link.sdk:
                link.sdk.close()
        return text

    if screen:
        screen.export_rows = lambda: export_rows(binary, directory)
        screen.rename = lambda text: rename_session(binary, directory, text)
        screen.change_target = change_target
        screen.set_target(link.label, link.cfg)
    if args.resume is not None:
        directory = session_directory(args.resume)
        if screen:
            screen.session(directory)
    initial = None
    if args.resume is not None and screen:
        # Delay the first prompt until the locked tape has passed the normal resume checks.
        message = None
    else:
        message = prompt() if args.chat else Message(args.p.strip())
        if message is None:
            if link.sdk:
                link.sdk.close()
            return 0
    if args.resume is None:
        if not screen:
            project_ready(cwd, False, link.store)
        directory = session.create(cwd, interactive=False, overrides=link.overrides(binary), fit_reasoning=False)
        text = message.text
        context = native_context(binary, cwd, project=session.trust(cwd) is True)
        initial = context, Message(text + "\n", message.images, context_before=message.context_before)
        message = None
        if screen:
            screen.session(directory)
    if not screen:
        print(f"Session: {directory.name}", file=sys.stderr)
    while True:
        worker = Driver(directory, link, followup=message, initial=initial,
                       pins=link.overrides(binary), allow_account_change=authorized)
        initial = None
        if screen and args.resume and message is None:
            worker.resume_screen = screen.resume
            worker.resume_prompt = lambda restored: submission(screen.resume_prompt(restored))
        if args.chat:
            worker.next_prompt = prompt
        if screen:
            # Direct stderr writes move the cursor behind the full-screen renderer’s back.
            worker.host.log_to_stderr = False
            worker.host.observer = screen.event
            worker.steering = screen.steering
        try:
            rc = worker.run()
            if not screen or not rc:
                break
            error = worker.host.meta["finish_summary"]
        except (Stop, HistoryError, agent.SessionBusy) as exc:
            if screen and screen.resume:
                if screen.resume.cancelled():
                    return 0
                raise Stop(f"Could not resume {directory.name} ({screen.resume.stage}): {exc}") from None
            # Don't enter a session that failed its initial workspace or account checks.
            if not screen or not screen.busy:
                raise
            error = str(exc)
        except EndChat:
            return 0
        except Reconnect as changed:
            message, = changed.args
            continue
        except KeyboardInterrupt:
            if screen and screen.resume:
                return 130
            worker.notice("Interrupted. Check workspace files before continuing; scripts may have made changes.")
            # Never interpret the next line of a pipe as a decision to continue after an interrupt.
            if not (args.chat and sys.stdin.isatty() and worker.host.meta["turn"]):
                return 130
            if screen:
                screen.interrupted()
            authorized = False
            message = screen.prompt() if screen else as_message(read_prompt())
            if message is None:
                return 130
            # Reopen from tape, not from a possibly incomplete driver.
            if worker.target is link:
                worker.check_login()
            continue
        # The failed driver has released both the lock and its credentials. Only new input can restart it.
        authorized = False
        screen.failed(error)
        message = screen.prompt()
        if message is None:
            return 0
        if args.resume is None and worker.followup is None and not worker.host.meta.get("turn"):
            initial = context, message
            message = None
    if rc or not args.chat:
        print(worker.host.meta["finish_summary"], file=sys.stderr if rc else sys.stdout)
    return rc


def export_rows(binary, directory):
    # Interrupts can close the live writer before the next prompt. Use a separate read-only replay.
    try:
        with conversation(binary, directory) as reader:
            script = (project() / "history.mld").read_text(encoding="utf-8")
            return reader.replay(script, None, recover=True, timeline=True)["timeline"]
    except (HistoryError, Stop) as exc:
        raise ValueError("Cannot read session history") from exc


def sessions_command(argv):
    from firmhand import cli, ui
    from . import export

    parser = argparse.ArgumentParser(prog="firmhand sessions")
    cli.session_arguments(parser)
    args = parser.parse_args(argv)
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary and args.action != "rm":
        raise Stop("mlld is not installed")
    if args.action == "list":
        rows = list_sessions(binary, everywhere=args.all)
        for row in rows[:args.limit]:
            where = "  " + str(row["cwd"]) if args.all else ""
            print(ui.clean(f"{row['id']}  {row['turn']} turns  {row['status']}  {row['title']}{where}"))
        if not rows:
            print("No sessions yet." if args.all else "No sessions here yet.")
        return 0

    directory = session.find(args.id) if args.id else None
    if directory is None or session_directory(directory.name) != directory:
        raise Stop("No single session matches that ID. See `firmhand sessions`.")
    if args.action == "rm":
        return cli.cmd_sessions(args)
    html = args.html or (args.output and args.output.lower().endswith((".html", ".htm")))
    try:
        cfg = agent.read_json(directory / "config.json", {})
        stats = agent.read_json(directory / ".state/meta.json", {})
        text = export.render(directory, cfg, stats, export_rows(binary, directory), not html)
    except (KeyError, TypeError, ValueError) as exc:
        raise Stop("Cannot export this session. Check the saved history.") from exc
    if args.output:
        export.write(Path(args.output), text)
        print(f"Exported to {args.output}")
    else:
        print(text)
    return 0


def console():
    args = sys.argv[1:]
    if args and args[0] in ("login", "logout", "status"):
        from .accounts import command
        return command(args)
    if args and args[0] in ("sessions", "skills", "mcp"):
        from firmhand import cli
        try:
            if args[0] == "sessions":
                with pinned_project(AGENT_DIR):
                    return sessions_command(args[1:])
            return cli.main(args)
        except (Stop, HistoryError, OSError) as exc:
            sys.exit(str(exc))
    # The legacy CLI interprets any other positional argument as a prompt for its Python agent.
    if args and args[0] in ("--version", "models", "trace", "acp", "web", "stats", "doctor", "gc", "update", "check"):
        from firmhand.cli import main as command
        return command(args)
    return launch(args, default_tui=True)


def launch(args, *, default_tui=False):
    try:
        return main(args, default_tui=default_tui)
    except (Stop, HistoryError, agent.SessionBusy, auth.AuthError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    sys.exit(console())


def live_check(store, preset, model, effort, task):
    from collections import Counter

    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise Stop("mlld is not installed")
    events = Counter()

    def observe(kind, data):
        if kind == "diagnostic":
            events.update(data)

    with tempfile.TemporaryDirectory(prefix="firmhand-check-") as td:
        directory, work = Path(td) / "20000101-000000-000000", Path(td) / "work"
        directory.mkdir()
        work.mkdir()
        (work / "check_token.txt").write_text("ok\n", encoding="utf-8")
        link = Connection.select(store, model=model, effort=effort, binary=binary, preset=preset, cwd=work)
        cfg = dict(link.cfg, **link.overrides(binary), workdir=str(work), max_turns=6)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "prompt.md", directory / "prompt.md")
        agent.write_json(directory / "config.json", cfg)
        agent.write_json(directory / "session.json", dict(id=directory.name, cwd=str(work)))
        prefix = native_context(binary, work, project=False)
        run = Driver(directory, link, initial=(prefix, as_message(task)), cwd=work, diagnostic=True)
        run.host.log_to_stderr = False
        run.host.observer = observe
        rc = run.run()
        return rc, run.host.meta, run.host.items, events


def auxiliary(config, prompt, text, cancelled=None, *, expected=None):
    """One private UI inference. Never open a conversation, workspace, hook, or tape."""
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary or (cancelled and cancelled.is_set()):
        return ""
    cfg = {**agent.DEFAULT_CONFIG, **config}
    provider = providers.get(cfg.get("provider"))
    cfg.update(provider=provider.name, api_key_env=providers.key_env(config, provider),
               mlld_bin=binary, reasoning_effort="low", parallel_tool_calls=True,
               request_extra={}, max_turns=1, max_cost_usd=None)
    if provider.name == providers.COPILOT:
        cfg.pop("max_output_tokens", None)
    link = Connection(auth.Store(), cfg)
    with pinned_project(AGENT_DIR), tempfile.TemporaryDirectory(prefix="firmhand-ui-") as td:
        worker = Driver(Path(td), link)
        worker.host.cfg = cfg
        worker.host.prompt = prompt
        worker.auxiliary = text
        worker.cancelled = cancelled
        try:
            link.pin()
            if expected:
                from .transfer import matches_auxiliary
                if not matches_auxiliary(link, expected):
                    return ""
            worker.account = link.identity
            status, answer = worker.run_driver()
            if status != "done":
                raise Stop("UI request failed")
            return answer
        finally:
            worker.host.close()
            if link.sdk:
                link.sdk.close()
