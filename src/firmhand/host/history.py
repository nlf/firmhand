"""Host side of the private conversation tape, separate from workspace policy checks."""
from __future__ import annotations

import json
import os

from firmhand.runtime import mlldlive, providers

from . import project

# Both verification and replay read the entire tape, even when the current context is small.
REPLAY_TIMEOUT_S = 300


class HistoryError(Exception):
    pass


def redact_results(items, withheld):
    # Mask provider-shaped replacements before crossing the RPC boundary, not just at presentation time.
    if not withheld:
        return list(items)
    marker = "[withheld: secret]"

    def hidden(key):
        return isinstance(key, str) and key in withheld

    def clean_block(block):
        if isinstance(block, dict) and block.get("type") == "tool_result" and hidden(block.get("tool_use_id")):
            return {**block, "content": marker}
        return block

    def clean(row):
        if row.get("type") == "function_call_output" and hidden(row.get("call_id")):
            return {**row, "output": marker}
        if row.get("role") == "tool" and hidden(row.get("tool_call_id")):
            return {**row, "content": marker}
        if row.get("role") == "user" and isinstance(row.get("content"), list):
            return {**row, "content": [clean_block(block) for block in row["content"]]}
        return row

    return [clean(item) for item in items]


def message_ids(row, anthropic):
    role = row.get("role")
    if anthropic:
        parts = row.get("content")
        blocks = [b for b in parts if isinstance(b, dict)] if isinstance(parts, list) else []
        calls = [b.get("id") for b in blocks if role == "assistant" and b.get("type") == "tool_use"]
        results = [b.get("tool_use_id") for b in blocks if role == "user" and b.get("type") == "tool_result"]
    else:
        calls = [c.get("id") for c in row.get("tool_calls") or [] if role == "assistant" and isinstance(c, dict)]
        results = [row.get("tool_call_id")] if role == "tool" else []
    return dict(calls=calls, results=results)


class History:
    def __init__(self, binary, directory, *, session=None):
        self.directory = directory
        self.session = session or directory.name
        self.live = mlldlive.LiveMlld([binary, "serve", "live", "--stdio"], str(directory),
                                      {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"]}, os.devnull)
        self.tape = None
        self.withheld = set()
        self.on_wait = None

    def request(self, method, *, timeout_s=30, **params):
        try:
            frame = self.live.request(method, **params).wait(timeout_s, on_wait=self.on_wait)
        except TimeoutError:
            raise HistoryError(f"Session history request timed out after {timeout_s}s ({method})") from None
        except ConnectionError:
            raise HistoryError(f"Lost connection to mlld while accessing session history ({method})") from None
        except OSError:
            raise HistoryError(f"Session history unavailable ({method})") from None
        if "error" in frame:
            # RPC errors can quote the record that was refused.
            raise HistoryError(f"Cannot access session history ({method})")
        return frame["result"]

    def open(self):
        result = self.request("tape:open", name="history", host="firmhand", session=self.session,
                              basePath=str(self.directory), lockWaitMs=0)
        self.tape = result["tape"]

    def submit(self, messages, prefix, *, initial=False, restart=False, state=None, followup=False):
        plan = self.pure("recording.mld", "submission", messages=messages, prefix=prefix, initial=initial,
                         restart=restart, state=state or {"edited": False, "pending": False}, followup=followup)
        if not isinstance(plan, dict) or not plan.get("items") or not plan.get("records"):
            raise HistoryError("Missing user submission")
        self.validate_edit("submit", plan["edit"])
        self.record(plan.pop("records"))
        return plan

    def close(self):
        try:
            if self.tape:
                self.request("tape:close", tape=self.tape)
        finally:
            self.live.close()

    def pure(self, module, function, **args):
        # Never resolve executable code relative to the session directory.
        response = self.request("call", module=str(project() / module), function=function, args=args, noEffects=True)
        return response.get("value")

    def write(self, function, **args):
        records = self.pure("recording.mld", function, **args)
        if not isinstance(records, list) or not records:
            raise HistoryError("Missing conversation records")
        self.record(records)

    def record(self, records):
        self.request("tape:record", tape=self.tape, records=records)

    def call(self, call):
        records = call["records"]
        if (not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict)
                or records[0].get("kind") != "tool_call" or records[0].get("toolUseId") != call["call_id"]
                or records[0].get("tool") != "harness:firmhand/mlld" or records[0].get("args") != call.get("args", {})):
            raise HistoryError("Invalid tool intent")
        self.record(records)

    def tool_output(self, key, text, limit, path, rc, duration, timeout, security):
        # Neither raw protected output nor the large middle of a tool log should cross the RPC boundary.
        if key in self.withheld or mlldlive._secret(security):
            return "[withheld: secret]"
        last = None
        chars = len(text)
        if 0 < limit < chars:
            text, last = text[:limit], text[-limit:]
        return dict(text=text, last=last, chars=chars, limit=limit, path=path, exit=rc, duration=duration,
                    timeout=timeout)

    def tool_facts(self, key, status, output, security):
        # Withhold at the process boundary, including hooks and reused protected IDs.
        if mlldlive._secret(security):
            self.withheld.add(key)
        hidden = key in self.withheld
        marks = {k: security[k] for k in ("labels", "influenced", "untrusted") if k in security}
        return dict(call_id=key, status=status, output=None if hidden else output, security=marks, withheld=hidden)

    def result(self, key, plan):
        item = plan.get("item") if isinstance(plan, dict) else None
        if (not isinstance(item, dict) or item.get("call_id") != key or item.get("type") != "function_call_output"
                or not isinstance(item.get("output"), str) or not isinstance(plan.get("failed"), bool)
                or not isinstance(plan.get("records"), list) or len(plan["records"]) != 1
                or not isinstance(plan.get("event"), dict)):
            raise HistoryError("Invalid tool outcome")
        record, = plan["records"]
        if (not isinstance(record, dict) or record.get("kind") != "tool_result" or record.get("toolUseId") != key
                or record.get("tool") != mlldlive.HostSession.TOOL or not isinstance(record.get("labels"), list)):
            raise HistoryError("Invalid tool result record")
        event = plan["event"]
        if event.get("kind") == "skipped":
            if event.get("reason") not in ("redirected", "interrupted") or not plan["failed"]:
                raise HistoryError("Invalid skipped tool event")
        elif (event.get("kind") != "outcome" or event.get("id") != key or event.get("output") != item["output"]
              or event.get("failed") is not plan["failed"]):
            raise HistoryError("Inconsistent tool event")
        if key in self.withheld:
            if (".secret" not in record["labels"] or "value" in record or "error" in record
                    or item["output"] != "[withheld: secret]"):
                raise HistoryError("Invalid protected tool outcome")
        elif mlldlive._secret(record) or record.get("error" if plan["failed"] else "value") != item["output"]:
            raise HistoryError("Inconsistent tool outcome")
        self.record(plan["records"])
        return item, event

    def redact(self, items):
        return redact_results(items, self.withheld)

    @staticmethod
    def validate_edit(event, plan):
        if event == "accepted":
            if plan != {"edited": False, "pending": "keep", "rollback": "clear"}:
                raise HistoryError("Invalid transcript acceptance")
            return plan
        if (not isinstance(plan, dict) or not isinstance(plan.get("edited"), bool)
                or not isinstance(plan.get("pending"), bool)
                or plan.get("rollback") not in ("restore", "capture", "extend", "clear", "keep")
                or (event == "submit" and not isinstance(plan.get("replace"), bool))):
            raise HistoryError("Invalid transcript edit transition")
        return plan

    def merge_edit(self, before, items, tail, tokens, when, *, state, transfer):
        edited = self.redact(items)
        plan = self.pure("edits.mld", "mergeEdit", before=self.redact(before), edited=edited, tail=self.redact(tail),
                         tokens=tokens, between=when == "between turns", state=state, transfer=transfer)
        if (not isinstance(plan, dict) or not isinstance(plan.get("items"), list)
                or len(plan["items"]) != len(edited) + len(tail)):
            raise HistoryError("Cannot reconcile edited transcript")
        self.validate_edit("merge", plan.get("edit"))
        return edited, plan

    def pair_calls(self, items, text, provider=providers.RESPONSES):
        # The insertion plan needs no conversation text, arguments or tool output.
        if provider == providers.RESPONSES:
            rows = [{"type": i.get("type"), "call_id": i.get("call_id")} for i in items]
            if not any(row["type"] == "function_call" for row in rows):
                return 0
            gaps = self.pure("edits.mld", "pairCalls", items=rows, text=text)
        else:
            anthropic = provider == providers.ANTHROPIC
            rows = [message_ids(row, anthropic) for row in items]
            if not any(row["calls"] for row in rows):
                return 0
            gaps = self.pure("edits.mld", "pairMessages", items=rows, text=text, anthropic=anthropic)
        if not isinstance(gaps, list):
            raise HistoryError("Cannot repair missing tool results")
        previous = 0
        for gap in gaps:
            if (not isinstance(gap, dict) or not isinstance(gap.get("item"), dict)
                    or type(gap.get("at")) is not int or not previous <= gap["at"] <= len(items)
                    or type(gap.get("count", 1)) is not int or gap.get("count", 1) < 1):
                raise HistoryError("Invalid tool result insertion")
            previous = gap["at"]
        for gap in reversed(gaps):
            items.insert(gap["at"], gap["item"])
        return sum(gap.get("count", 1) for gap in gaps)

    @staticmethod
    def checkpoint_data(batch, records, *, opening, notes, snapshot=False):
        pending = opening and batch["disposition"] != "refused"
        assistant = pending or (not opening and not batch["calls"])
        if (not isinstance(records, list) or len(records) != (2 if assistant else 1)
                or not all(isinstance(record, dict) for record in records)):
            raise HistoryError("Missing opening checkpoint" if opening else "Missing final checkpoint")
        end = records[-1]
        data = end.get("data")
        if (end.get("kind") != "event" or end.get("type") != ("firmhand.batch" if pending else "firmhand.context")
                or not isinstance(data, dict) or data.get("turn") != batch["turn"] or data.get("notes") != notes
                or data.get("usage") != batch["usage"] or data.get("selection") != batch.get("selection")
                or data.get("account_tag") is not None or "rollback" in data or ("replace" in data) != snapshot
                or (snapshot and data["replace"] != [])):
            raise HistoryError("Invalid opening checkpoint" if opening else "Invalid final checkpoint")
        if assistant:
            reply = records[0]
            try:
                output = json.loads(reply.get("message"))
            except (TypeError, ValueError):
                raise HistoryError("Invalid checkpoint assistant message") from None
            if (reply.get("kind") != "assistant" or reply.get("toolUseIds") != batch["calls"]
                    or output != batch["reply"]["output"]):
                raise HistoryError("Invalid checkpoint assistant message")
            if pending and (data.get("ids") != batch["calls"] or data.get("output_count") != len(output)):
                raise HistoryError("Invalid pending tool batch")
        # Native host callbacks encode whole numbers as floats. Preserve the original tape counter types.
        data.update(turn=batch["turn"], usage=batch["usage"])
        return data

    def finish_turn(self, *, batch, plan, account, fallback):
        if (not isinstance(plan, dict) or not isinstance(plan.get("notes"), list)
                or not all(isinstance(plan.get(flag), bool) for flag in ("steer", "snapshot"))
                or plan.get("update") not in ("append", "replace")
                or plan.get("route") not in ("continue", "prompt", "stop")):
            raise HistoryError("Cannot reconcile transcript notes")
        edit = self.validate_edit("checkpoint", plan.get("edit"))
        expected = {"turn": batch["turn"]}
        if plan["update"] == "append":
            expected["append"] = plan["notes"]
        if plan.get("ack") != expected or edit["rollback"] != ("keep" if fallback is None else "extend"):
            raise HistoryError("Invalid final checkpoint")
        plan["ack"]["turn"] = batch["turn"]
        data = self.checkpoint_data(batch, plan.get("records"), opening=False, notes=plan["notes"],
                                    snapshot=plan["snapshot"])
        data["account_tag"] = account
        if fallback is not None:
            data["rollback"] = self.redact(fallback) + plan["notes"]

    def commit(self, plan, items):
        records = plan["records"]
        if plan["snapshot"]:
            records[-1]["data"]["replace"] = self.redact(items)
        self.record(records)

    def record_opening(self, batch, replacement, account_tag):
        records = batch.pop("opening", None)
        data = self.checkpoint_data(batch, records, opening=True, notes=[])
        data["account_tag"] = account_tag
        if replacement is not None:
            data["replace"] = self.redact(replacement)
        self.record(records)

    def recover(self, batch, items, account_tag):
        # Recovery must be durable before the next driver starts or a new user message is recorded.
        self.write("checkpoint", batch=batch, model=None, notes=[], replacement=self.redact(items),
                   account=account_tag, pending=False, rollback=None)

    def replay(self, script, turn, *, branch=None, title=None, recover=False, timeline=False, on_verified=None):
        checked = self.request("tape:verify", timeout_s=REPLAY_TIMEOUT_S, name="history", host="firmhand",
                               session=self.session, basePath=str(self.directory))
        if not checked.get("verified") or not checked.get("files"):
            raise HistoryError("Missing or invalid session tape")
        if on_verified:
            on_verified()
        # Only the packaged script is executable. The virtual path resolves the tape within this session.
        # Pin imports to the installation, not a namesake file beside the tape.
        for module in ("transcript.mld", "titles.mld", "usage.mld", "events.mld"):
            script = script.replace(f'"./{module}"', json.dumps(str(project() / module)))
        result = self.request("process", timeout_s=REPLAY_TIMEOUT_S, script=script,
                              filePath=str(self.directory / "history.mld"),
                              payload={"session": self.session, "turn": turn, "branch": branch,
                                       "recover": recover, "timeline": timeline,
                                       "source": {"id": self.directory.name, "title": title}},
                              tape=False)
        data = json.loads(result["output"])
        if data.get("status") == "missing":
            raise HistoryError("No matching completed turn in this session")
        return data
