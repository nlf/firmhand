"""Streaming client adapter. Keep provider events, raw responses and mutable workspace history local."""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import ssl
import time
from urllib.parse import urlsplit

from firmhand.runtime import agent, auth, imagefiles, mlldlive, progress, providers

from . import AGENT_DIR, pinned_project, project
from .connection import Stop, endpoint, provider_project
from .driver import Driver, host_call, native_context, status_facts, supports_host_modules, tool_timeout
from .history import History, HistoryError, redact_results
from .transfer import Destination

STREAM_MODULE = "@firmhand/stream"
STREAM_FUNCTIONS = {"exchange": ["action"]}


def interpreter():
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise HistoryError("mlld is not installed")
    return binary


class StreamingClient(agent.StreamHost):
    def __init__(self, root=agent.H):
        super().__init__(root)
        self.destination = Destination()
        self.sdk_display = None
        self.cache_plan = None
        self.withheld = set()
        self.rollback = None
        self.offline_notice = None

    def _cache_keepalive(self):
        plan = self.cache_plan
        if not plan or not self._last_wire:
            return None
        # No budgets or request bodies enter the workspace. Its wait hook owns the deadline and cancellation.
        remaining = plan["cap"]
        rates = self.pricing()
        cfg = dict(rates=rates, long_above=int(rates.get("long_above") or agent.LONG_CONTEXT_ABOVE))
        counters = ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens",
                    "cache_keepalives", "cache_keepalive_cost_usd")

        def tick(done, deadline):
            nonlocal remaining
            age = time.monotonic() - self._cache_t0
            if (not self._last_wire or not remaining or self._cancel.is_set()
                    or not plan["interval"] <= age < plan["expires"]):
                return
            remaining -= 1
            totals = {k: self.meta.get(k, 0) for k in counters}
            bill = dict(usage=dict(totals=totals, cost=0), balance=dict(cost_usd=self.meta["cost_usd"]))
            facts = dict(cfg=cfg, plan=plan, bill=bill)

            def read(token, wire, tracker):
                if self.provider_post and self.cfg.get("auth") != "google":
                    return self.provider.post(self, token, wire, cache=facts, done=done, deadline=deadline)
                try:
                    usage = self.provider.keepalive(self, token, wire, tracker)
                    result = {"tokens": self.token_counts(usage)}
                except Exception as exc:  # SDK failures may include the original request; only pass the status.
                    result = {"status": getattr(exc, "status_code", None)}
                with self.private_planner() as planner:
                    return planner.pure("keepalive.mld", "cacheReceipt", **facts, result=result)

            try:
                result = self._read_cache(done, deadline, read)
            except (RuntimeError, OSError):
                result = None
            if not result or not result[0]:
                self._last_wire = None
                if result:
                    self.journal("cache_keepalive", ok=False, status=result[1])
                return
            receipt = result[0]
            if receipt["stop"]:
                self._last_wire = None
            self._keepalive_off = receipt["off"]
            if receipt["entry"]["ok"]:
                for field in counters:
                    self.meta[field] = receipt["usage"]["totals"][field]
                self.meta["cost_usd"] = receipt["balance"]["cost_usd"]
            self.journal(**receipt["entry"])

        return tick

    def before_submit(self):
        if not self.destination.prepared:
            self.destination.authorize(self, None)
        self.destination.commit(self)

    def credentials(self, force_refresh=False):
        if self.cfg.get("auth") == "google":
            current = auth.google_token(force_refresh, bind_source=True), "google"
        else:
            current = super().credentials(force_refresh)
        self.destination.check(self, current)
        return current

    def transfer_context(self):
        with self.private_planner() as edits:
            plan = edits.pure("resume.mld", "resumePlan", selection=None, current={}, requested=None,
                              transfer=True, unfinished=False, saved=self.edited_pending)
        if plan["edit"]["rollback"] != "clear":
            raise HistoryError("Cannot transfer transcript fallback")
        self.rollback = self._last_wire = None
        self.edited_pending = False
        self.save_transcript()

    def context(self, cwd, **options):
        with pinned_project(AGENT_DIR):
            return native_context(interpreter(), cwd, **options)

    def restore_transcript(self, raw):
        keys = self.meta.get("stream_withheld", [])
        if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
            raise HistoryError("Invalid protected tool IDs")
        self.withheld.update(keys)
        expected = self.meta.get("transcript_sha")
        self.offline_notice = None
        changed = raw is not None and bool(expected) and agent.sha(raw) != expected
        self.rollback = None
        if changed or self.edited_pending:
            path = self.state_dir / "transcript.last_good.json"
            saved = agent.read_json(path, {})
            previous = saved.get("items") if isinstance(saved, dict) else None
            if previous is not None:
                if not isinstance(previous, list) or not all(isinstance(i, dict) for i in previous):
                    raise HistoryError("Invalid streaming transcript fallback")
                previous = redact_results(previous, self.withheld)
            if self.edited_pending:
                self.rollback = previous
        if changed:
            # Merge the very bytes we checked before startup repairs can promote an edit to last good.
            if previous is None:
                raise HistoryError("Missing streaming transcript fallback")
            self.items = list(previous)
            self.saved_len = self.rollback_at = len(previous)
            self.saved_bytes = path.stat().st_size
            self.transcript_sha = expected
            self.load_transcript_if_edited(when="between turns", raw=raw)
            # A branch may change both item counts before this notice reaches the provider.
            self.offline_notice = self.notes.pop()
        else:
            super().restore_transcript(raw)
            self.items = redact_results(self.items, self.withheld)
            self.rollback_at = self.saved_len

    def flush_notes(self):
        if self.offline_notice:
            self.notes.insert(0, self.offline_notice)
            self.offline_notice = None
        super().flush_notes()

    def save_transcript(self, good=True):
        if self.offline_notice:
            # A startup pair repair or context-only save can precede the first submission by another restart.
            self.flush_notes()
        if self.withheld:
            self.meta["stream_withheld"] = sorted(self.withheld)
            self.items = redact_results(self.items, self.withheld)
        super().save_transcript(good)
        if not self.edited_pending:
            self.rollback = None
        elif self.rollback is not None:
            # Extend only with items appended after the merge, once image paths have been frozen.
            self.rollback.extend(self.items[self.rollback_at:])
            self.rollback_at = self.saved_len
            agent.write_json(self.state_dir / "transcript.last_good.json", {"items": self.rollback})
            self.save_meta()

    def start_stream(self, progress):
        super().start_stream(progress)
        # Queued follow-ups normally stay in memory until the provider accepts the request.
        if self.edited_pending and self.rollback is not None and len(self.items) > self.rollback_at:
            self.save_transcript()

    @contextlib.contextmanager
    def private_planner(self):
        # The streaming interpreter may be waiting for this very callback. Use a private no-effects
        # planner over the same pinned modules, and never send the fallback through the exchange.
        pin = pinned_project(AGENT_DIR) if project() == AGENT_DIR else contextlib.nullcontext()
        with pin, contextlib.closing(History(interpreter(), project())) as edits:
            edits.withheld = self.withheld
            yield edits

    def provider_request(self, kind):
        # Only wire options and the visible history go to the no-effects planner, never the credential or rollback.
        cfg = self.cfg
        limit = cfg.get("max_output_tokens")
        options = dict(model=str(cfg.get("model") or ""), accounts=cfg.get("accounts"), user=self.user,
                       prompt=self.prompt, session=self.meta["session_id"],
                       provider=None if kind == "chatgpt" else self.provider.name,
                       provider_history=True, stream=bool(cfg.get("stream", True)),
                       prompt_cache_key=bool(cfg.get("prompt_cache_key", True)), service_tier=cfg.get("service_tier"),
                       reasoning_effort=cfg.get("reasoning_effort") or "medium",
                       reasoning_summary=cfg.get("reasoning_summary") or None,
                       parallel_tool_calls=bool(cfg.get("parallel_tool_calls", True)),
                       max_output_tokens=int(limit) if limit and kind != "chatgpt" else None)
        items = imagefiles.outgoing(self, self.provider.name)
        module, function = "providers/openai.mld", "body"
        if self.provider.name == providers.CHAT:
            module, function = "providers/chat.mld", "chatBody"
            providers.validate_chat_extra(cfg.get("request_extra"))
            options.update(hostname=urlsplit(cfg["api_base"]).hostname or "", effort=cfg.get("reasoning_effort"),
                           request_extra=cfg.get("request_extra"), send_reasoning=cfg.get("send_reasoning", "auto"),
                           no_options=getattr(self, "_no_stream_options", False))
        elif self.provider.name == providers.ANTHROPIC:
            module, function = "providers/anthropic.mld", "streamRequest"
            options.update(request_ends=self.request_ends)
            items = self.provider.materialize_images(items, cfg.get("workdir") or "/app")
        elif self.provider.name == providers.COPILOT:
            module, function = "providers/copilot.mld", "sdkBody"
            options = dict(model=cfg["model"], prompt=self.prompt, user=self.user, provider_history=True,
                           effort=cfg.get("reasoning_effort"))
        with self.private_planner() as planner:
            planner.on_wait = lambda *_: self._check_cancel()
            body = planner.pure(module, function, cfg=options, items=items)
        self._check_cancel()
        points = None
        if self.provider.name == providers.ANTHROPIC:
            points, body = body["points"], body["body"]
        model = cfg["model"]
        if self.provider.name == providers.COPILOT:
            if body is None:
                raise providers.HTTPStatusError(400, "Invalid Copilot transcript; check tool calls and inline images.")
        else:
            model = providers.deployment(model, cfg.get("accounts"))
        if not isinstance(body, dict) or body.get("model") != model:
            raise HistoryError("Invalid provider request destination")
        return body, points

    def restore_sdk_window(self):
        self.sdk_display = None
        sample = self.meta.get("copilot_window")
        if isinstance(sample, dict):
            with self.private_planner() as planner:
                self.apply_sdk_window(planner, sample)

    def apply_sdk_window(self, planner, sample):
        plan = planner.pure("providers/copilot.mld", "streamWindow", model=self.cfg["model"],
                            displayed=self.cfg.get("context_window"), previous=self.sdk_display, sample=sample)
        if plan is not None:
            self.sdk_display = plan
            self.cfg["context_window"] = int(plan["limit"])
            self.meta["copilot_window"] = sample

    def sdk_reply(self, result):
        with self.private_planner() as planner:
            planner.on_wait = lambda *_: self._check_cancel()
            reply = planner.pure("providers/copilot.mld", "sdkStreamReply", result=result)
            limit = result.get("_provider_context_window")
            if limit is not None and reply.get("status") in ("completed", "incomplete"):
                self.apply_sdk_window(planner, dict(model=result.get("model"), limit=limit))
        self._check_cancel()
        if reply.get("status") == "interrupted":
            raise providers.StreamInterrupted("Copilot ended before a complete reply")
        if reply.get("status") not in ("completed", "incomplete"):
            raise providers.HTTPStatusError(400, "Copilot ended the request without an assistant response.")
        if "context" in reply:
            reply["_provider_context_tokens"] = int(reply.pop("context"))
        return reply

    def context_prefix(self, matches, recorded, occurrence):
        def rows(items):
            return dict(length=len(items), matches=matches(items))

        if self.edited_pending and self.rollback is None:
            raise HistoryError("Missing streaming transcript fallback")
        fallback = rows(self.rollback) if self.rollback is not None else None
        with self.private_planner() as edits:
            plan = edits.pure("edits.mld", "cutContext", working=rows(self.items), fallback=fallback,
                              recorded=recorded, occurrence=occurrence, offline=bool(self.offline_notice))
        if plan is None:
            return None
        if not isinstance(plan, dict):
            raise HistoryError("Invalid streaming context boundary")
        cut, before, note = plan.get("cut"), plan.get("rollback"), plan.get("notice")
        if (type(cut) is not int or not 0 <= cut <= len(self.items)
                or (before is not None and (self.rollback is None or type(before) is not int
                                            or not 0 <= before <= len(self.rollback)))
                or (before is None and cut and fallback is not None)
                or (note is not None and not isinstance(note, str))):
            raise HistoryError("Invalid streaming context boundary")
        return self.items[:cut], self.rollback[:before] if before is not None else None, note

    def save_prefix(self, items, rollback, notice):
        self.items, self.rollback, self.offline_notice = items, rollback, notice
        self.edited_pending = rollback is not None
        self.rollback_at = len(items)
        self.save_transcript()

    def repair_tool_pairs(self):
        def pair(items, text):
            if not items:
                return 0
            with self.private_planner() as edits:
                before = len(items)
                count = edits.pair_calls(items, text, self.provider.name)
                if self.edited_pending and self.rollback is not None:
                    # Insertions in the working prefix are not new submissions to the fallback.
                    self.rollback_at += len(items) - before
                return count

        return super().repair_tool_pairs(pair)

    def load_transcript_if_edited(self, when="before the call", *, raw=None):
        def merge(before, items, tail, tokens, when):
            with self.private_planner() as edits:
                fallback = self.edited_pending and self.rollback is not None
                state = dict(edited=self.edited_pending, pending=False, fallback=fallback)
                edited, plan = edits.merge_edit(before, items, tail, tokens, when, state=state, transfer=False)
                action = plan["edit"]["rollback"]
                if action == "capture":
                    self.rollback = edits.redact(self.items)
                elif action != "keep" or not fallback:
                    raise HistoryError("Invalid streaming edit fallback")
                self.rollback_at = len(plan["items"])
                return edited, plan

        super().load_transcript_if_edited(when, merge=merge, raw=raw)

    def run_turn(self, interactive=False):
        if not self.destination.tag:
            self.before_submit()
        with pinned_project(AGENT_DIR), contextlib.closing(History(interpreter(), project())) as planner:
            planner.withheld = self.withheld
            return StreamTurn(self, planner).run()


class StreamTurn:
    def __init__(self, host, planner):
        self.host = host
        self.planner = planner
        self.phase = "stream"
        self.failure = None
        self.serial = 0
        self.chain = None
        self.steers = []
        self.progress = progress.Reminder() if host.cfg.get("progress_updates") is True else None

    def read_ws(self, chain):
        self.chain = None
        try:
            response, self.steers = next(chain)
        except StopIteration:
            raise providers.StreamInterrupted("Missing WebSocket continuation") from None
        if self.steers:
            self.chain = chain
        else:
            chain.close()
        return response

    def provider_post(self, url, headers, body, *, cache=None, done=None, deadline=None):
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

        if cache:
            payload["cache"] = cache

        # mlld enforces the byte-idle limit. Pings can keep that socket alive without advancing the reply.
        limit = providers.stall_timeout(host)
        last = None

        def check(*_):
            host._check_cancel()
            if cache and (done.is_set() or time.monotonic() >= deadline):
                raise TimeoutError("Tool finished during cache refresh")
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
                check()
                req = live.request("execute", filepath=str(root / "display.mld"), payload=payload, state={}, tape=False)
                frame = req.wait(float("inf"), receive, check)
        host._check_cancel()
        if "error" in frame:
            raise HistoryError("Provider request failed in mlld")
        result = json.loads(frame["result"]["output"])
        if cache:
            return result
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
            failure = providers.StreamFailure(code, error, reply.get("after", after))
            failure.repair = reply.get("repair")
            raise failure
        raise agent.ModelError(0, "Provider HTTP transport failed.")

    def failed_attempt(self, exc):
        # Provider bodies and connection diagnostics stay with the client; only fixed facts enter the planner.
        host = self.host
        host._check_cancel()
        self.phase = "failed"
        self.serial += 1
        self.detail = ""
        self.status = None
        self.error = exc.with_traceback(None)
        facts = {}
        if isinstance(exc, (providers.HTTPStatusError, providers.StreamFailure)):
            http = isinstance(exc, providers.HTTPStatusError)
            status = exc.status if http else (429 if exc.code == agent.USAGE_LIMIT_CODE else 200)
            self.status = status
            self.error = agent.ModelError(status, exc.body)
            code = self.error.code if http else exc.code
            self.reason = f"HTTP {status}" if http else f"the stream failed ({code})"
            self.detail = agent.error_detail(exc.body)
            facts.update(kind="http" if http else "provider", http=status, after=exc.retry_after,
                         permanent=code in agent.NON_RETRYABLE_CODES,
                         rate=code in ("rate_limit_error", "rate_limit_exceeded"),
                         capacity=code in ("server_overloaded", "policy_capacity_unavailable"),
                         refreshable=bool(self.credentials and self.credentials[1] in ("chatgpt", "google")))
        elif isinstance(exc, auth.AuthError):
            self.reason = f"sign-in refresh: {exc}"
            facts.update(kind="auth")
        elif isinstance(exc, json.JSONDecodeError):
            self.status = 200
            self.error = agent.ModelError(200, f"the API returned a response that could not be parsed ({exc})")
            self.reason = "the response could not be read"
            facts.update(kind="unreadable")
        elif isinstance(exc, agent.ModelError):
            facts.update(kind="model", permanent=True)
        else:
            if not isinstance(exc, providers.StreamInterrupted):
                if not agent.network_error(exc):
                    raise exc
                if isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError):
                    return self.failed_attempt(agent.ModelError(0, agent._connection_problem(exc)))
                if host._response_started:
                    self.error = providers.StreamInterrupted(agent._connection_problem(exc))
            self.reason = agent._connection_problem(self.error)
            if isinstance(self.error, providers.StreamInterrupted):
                self.detail = str(self.error)
                facts.update(kind="interrupted")
            else:
                facts.update(kind="network", local=agent.refused_here(exc, host.cfg.get("api_base")),
                             disconnected=agent.connection_failure(exc))
        if isinstance(self.error, agent.ModelError):
            facts.update(host.rejection_facts(self.error))
            repair = getattr(exc, "repair", None)
            if isinstance(repair, dict):
                # Native SSE discards the original error after classifying it in the provider interpreter.
                facts["edit"] |= host.edited_pending and repair.get("edit") is True
                facts["image"] |= repair.get("images") is True
        facts["websocket"] = getattr(host, "_last_transport", None) == "websocket" and not host._ws_off
        self.facts = facts
        return {"failure": facts, "serial": self.serial}

    def retry(self, action):
        host = self.host
        layer = action.get("layer")
        fallback = layer == "fallback" or action.get("fallback") is True
        if self.facts.get("kind") == "model" or (layer == "request" and not self.credentials):
            raise HistoryError("Unexpected streaming retry")
        if fallback and not self.facts["websocket"]:
            raise HistoryError("Unexpected transport fallback")
        if layer == "refresh":
            if self.refreshed or self.facts.get("http") != 401 or not self.facts.get("refreshable"):
                raise HistoryError("Unexpected credential refresh")
            self.refreshed = self.force_refresh = True
        elif layer != "fallback":
            wait, attempt, limit = (action.get(k) for k in ("wait_s", "attempt", "max_retries"))
            bounded = type(limit) in (int, float) and 0 <= limit <= 100 and limit % 1 == 0
            if (layer not in ("request", "stream", "connection") or type(wait) not in (int, float)
                    or not math.isfinite(wait) or wait < 0 or type(attempt) not in (int, float)
                    or attempt < 1 or attempt % 1 or not (bounded or (layer == "connection" and limit is None))):
                raise HistoryError("Invalid streaming retry")
            host.wait_retry(wait, self.reason, int(attempt) - 1, self.status, self.detail, layer=layer,
                            max_retries=None if limit is None else int(limit))
        if fallback:
            host.fallback_http(self.detail or self.reason)
        host._check_cancel()
        return self.attempt(reuse=layer == "request")

    def recover(self, action):
        host = self.host
        status, repairs = action.get("status"), action.get("repairs")
        if (status not in ("error", "stopped_usage_limit", "context_full") or not isinstance(repairs, list)
                or any(kind not in ("edit", "pairs", "images", "reasoning") for kind in repairs)):
            raise HistoryError("Invalid streaming recovery")
        self.credentials = None
        if isinstance(self.error, agent.ModelError):
            error = self.error
            error.retried_s = host._retry_waited
        else:
            error = host._gave_up(self.error, local=self.facts.get("local", False))
        notes = action.get("notes", {})
        if not isinstance(notes, dict):
            raise HistoryError("Invalid streaming recovery notes")
        for kind in repairs:
            note = notes.get(kind)
            if note is not None and (not isinstance(note, str) or not note.startswith("[harness] ")):
                raise HistoryError("Invalid streaming recovery note")
            if host.apply_stream_repair(kind, error, note):
                self.phase = "resume"
                return {"serial": self.serial, "repaired": kind}
        self.failure = host.stream_failure(status, error)
        return {"serial": self.serial, "failed": True}

    def attempt(self, reuse=False):
        host = self.host
        if self.chain is None and not reuse:
            self.credentials = None
            try:
                self.credentials = host.credentials(self.force_refresh)
            except auth.NeedLogin as exc:
                self.failure = "error", str(exc)
                return {"failed": True}
            except auth.AuthError as exc:
                return self.failed_attempt(exc)
            self.force_refresh = False
            host.meta["auth"] = self.credentials[1]
        host._check_cancel()
        try:
            if self.chain is not None:
                # This response is already in flight. Keep the socket's transport and cancellation state.
                self.response = host._receive_once(lambda: self.read_ws(self.chain))
            else:
                self.response = host._send_once(*self.credentials)
        except (agent.ModelError, providers.HTTPStatusError, providers.StreamFailure, providers.StreamInterrupted,
                json.JSONDecodeError, *agent.NETWORK_ERRORS) as exc:
            return self.failed_attempt(exc)
        self.credentials = None
        self.phase = "received"
        self.refused = host.refusal_details(self.response) is not None
        receipt = dict(turn=host.pending_turn, billing=self.billing_facts())
        if self.refused:
            return dict(receipt, refused=True)
        self.items, self.calls, self.text = host.provider.digest(
            self.response, bool(host.cfg.get("keep_reasoning_items", True)))
        calls = [{k: call.get(k) for k in ("name", "call_id", "arguments", "invalid")} for call in self.calls]
        if host.provider.name == providers.RESPONSES and calls:
            # Per-item completion is a dispatch fact, not a field in replayable history.
            items = (it for it in self.response["output"] if it.get("type") == "function_call")
            for call, item in zip(calls, items, strict=True):
                call["status"] = item.get("status")
        return dict(receipt, calls=calls, incomplete=self.response.get("status") == "incomplete",
                    spoken=bool(self.text.strip()), continuing=bool(self.steers))

    def billing_facts(self):
        # Only numeric measurements cross this boundary, not provider extensions or refused content.
        host, resp = self.host, self.response
        usage = resp.get("usage") or {}
        self.tokens = host.token_counts(usage)
        previous = {k: host.meta.get(k, 0) for k in (*self.tokens, "model_calls")}
        balance = {k: host.meta[k] for k in ("cost_usd", "cost_known", "model_latency_s")}
        cost = usage.get("cost_usd")
        context = resp.get("_provider_context_tokens")
        return dict(previous=previous, balance=balance, tokens=self.tokens, _latency_s=resp["_latency_s"],
                    usage={"cost_usd": cost if type(cost) in (int, float) else None},
                    context=context if type(context) is int and context > 0 else None)

    def charge(self, action):
        host, resp = self.host, self.response
        totals, balance = action.get("totals"), action.get("balance")

        def number(value):
            return type(value) in (int, float) and math.isfinite(value)

        if (not number(action.get("turn")) or action["turn"] != host.pending_turn
                or not isinstance(totals, dict) or set(totals) != {*self.tokens, "model_calls", "last_context_tokens"}
                or not all(number(n) and n % 1 == 0 for n in totals.values())
                or totals["model_calls"] != host.meta["model_calls"] + 1
                or not isinstance(balance, dict) or set(balance) != {"cost_usd", "cost_known", "model_latency_s"}
                or not number(balance["cost_usd"]) or type(balance["cost_known"]) is not bool
                or not number(balance["model_latency_s"]) or not number(action.get("latency"))
                or "cost" not in action or (action["cost"] is not None and not number(action["cost"]))):
            raise HistoryError("Invalid streaming charge")
        host.meta["turn"], host.pending_turn = host.pending_turn, None
        host.begin_response()
        host.meta.update({k: int(v) for k, v in totals.items()})
        host.meta.update(balance)
        host.context_est = None
        host.journal("model_call", request=host._req, model=resp.get("model"), request_model=str(host.cfg.get("model")),
                     status=resp.get("status"), **self.tokens, cost_usd=action["cost"], latency_s=action["latency"],
                     incomplete=resp.get("incomplete_details"))

    def execute_tool(self, args, number):
        def dispatch(*fields):
            result = self.host._run_mlld(*fields)
            self.tool_status = result["status"]
            self.tool_security = result.get("security") or {}
            return result

        def blocked(reason):
            self.tool_status = "blocked"
            return reason

        def render(*fields):
            return self.planner.tool_output(self.calls[self.index]["call_id"], *fields)

        return self.host.execute_script(args, number, dispatch, render, seconds=self.seconds, blocked=blocked)

    def tool_exchange(self, action):
        host = self.host
        call = self.calls[self.index]
        key = call.get("call_id")
        if (type(action.get("turn")) not in (int, float) or action["turn"] != host.meta["turn"]
                or type(action.get("index")) not in (int, float) or action["index"] != self.index
                or action.get("id") != key):
            raise HistoryError("Out-of-order streaming dispatch")
        slot = dict(turn=host.meta["turn"], index=self.index, id=key)
        if self.phase == "result":
            item = action.get("item")
            if (not isinstance(item, dict) or item.get("type") != "function_call_output"
                    or item.get("call_id") != key or not isinstance(item.get("output"), str)
                    or (key in self.planner.withheld and item["output"] != "[withheld: secret]")):
                raise HistoryError("Invalid streamed tool outcome")
            host.finish_tool(call, self.tool_args, item["output"])
            self.index += 1
            return {**slot, **self.after_result()}
        if len(action.keys() & {"args", "error"}) != 1:
            raise HistoryError("Invalid stream tool instruction")
        if "args" in action:
            if call.get("name") != agent.TOOL or not isinstance(action["args"], dict):
                raise HistoryError("Invalid stream tool")
            self.seconds = tool_timeout(action.get("timeout"))
        elif not isinstance(action["error"], str):
            raise HistoryError("Invalid stream tool rejection")
        self.tool_args = action.get("args", {})
        self.tool_status, self.tool_security = "error", {}
        output = host.start_tool(self.index + 1, call, self.tool_args, action.get("error"), self.execute_tool)
        facts = self.planner.tool_facts(key, self.tool_status, output, self.tool_security)
        self.phase = "result"
        return dict(slot, ok=True, facts=facts)

    def apply(self, action):
        host = self.host
        host._check_cancel()
        if not isinstance(action, dict) or not isinstance(action.get("op"), str):
            raise HistoryError("Invalid streaming action")
        op = action["op"]
        if self.phase == "received" and op in ("accept", "empty", "refused"):
            if self.refused != (op == "refused"):
                raise HistoryError("Unexpected stream disposition")
            self.charge(action)
            host.cache_plan = action.get("cache")
            if self.refused:
                self.failure = "stopped_refusal", host.handle_refusal(self.response)
                host.save_transcript()
                host.save_meta()
                self.phase = "stopped"
                return {"ok": True}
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
            for text in self.steers:
                host.items.append(host.provider.user([{"type": "input_text", "text": text}]))
            self.index = 0
            return self.after_result()
        if (self.phase == "failed" and op in ("retry", "recover")) or self.phase == op == "resume":
            if type(action.get("serial")) not in (int, float) or action["serial"] != self.serial:
                raise HistoryError("Unexpected streaming attempt")
            if op == "resume":
                host.flush_notes()
                return self.attempt()
            return self.retry(action) if op == "retry" else self.recover(action)
        if op != self.phase or self.failure:
            raise HistoryError("Unexpected stream operation")
        if op == "stream":
            if self.chain is None:
                host.stage_stream()
            # Recovery can save metadata before the provider accepts the request. Only traces need the next ID.
            host.pending_turn = host.meta["turn"] + 1
            host.start_stream(self.progress if self.chain is None else None)
            host._retry_waited = 0.0
            self.refreshed = self.force_refresh = False
            return self.attempt()
        elif op in ("tool", "result"):
            return self.tool_exchange(action)
        elif op == "commit":
            turn, line = host.meta["turn"], action.get("line")
            if (type(action.get("turn")) not in (int, float) or action["turn"] != turn
                    or not isinstance(line, str) or not line.startswith(f"[harness] turn {turn} | context ")
                    or line.splitlines() != [line]):
                raise HistoryError("Invalid stream checkpoint")
            host.commit_stream(self.calls, line)
            if self.steers:
                host.steered(self.steers)
                self.steers = []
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
        rates = host.pricing()
        payload = dict(max_turns=int(cfg.get("max_turns") or 0), max_cost_usd=float(cfg.get("max_cost_usd") or 0),
                       provider=host.provider.name, rates=rates,
                       cache_keepalive_s=cfg.get("cache_keepalive_s"),
                       cache_keepalive_max=cfg.get("cache_keepalive_max"),
                       long_above=int(rates.get("long_above") or agent.LONG_CONTEXT_ABOVE),
                       cost=host.meta["cost_usd"], timeout=cfg.get("bash_timeout_s"),
                       request_max_retries=host._retry_limit("request_max_retries"),
                       stream_max_retries=host._retry_limit("stream_max_retries"),
                       retry_budget_s=cfg.get("retry_budget_s"),
                       reconnect=cfg.get("unbounded_connection_retries", True))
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
        host.ws_reader = self.read_ws
        host.provider_post = self.provider_post if native else None
        try:
            frame = req.wait(float("inf"), receive, lambda *_: host._check_cancel())
        finally:
            host.provider_post = None
            host.pending_turn = None
            host.ws_reader = None
            if self.chain is not None:
                self.chain.close()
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
