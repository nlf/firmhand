"""Destination pins for clients that use a working transcript instead of a native conversation tape."""
from __future__ import annotations

import json
import secrets
from urllib.parse import urlsplit

from firmhand.runtime import agent, auth, copilot, providers


class Confirmation(Exception):
    def __init__(self, message, challenge):
        super().__init__(message)
        self.challenge = challenge


CHANGED = "The account or session changed. Send your message again to check the destination."


def fingerprint(cfg, session_id, kind, identity):
    # A model is not an account, but a gateway can assign an account by model prefix.
    accounts = cfg.get("accounts")
    model = str(cfg.get("model") or "")
    account = None
    if isinstance(accounts, dict):
        account = next((v for k, v in accounts.items()
                        if k and v and model.startswith(k) and len(model) > len(k)), None)
    base = str(cfg.get("api_base") or "").rstrip("/")
    data = [session_id, cfg.get("provider") or providers.RESPONSES, base, account, kind, identity]
    return agent.sha(json.dumps(data).encode())


def matches_auxiliary(link, expected):
    session_id, tag = expected
    if link.plan or link.sdk:
        kind, identity = ("chatgpt" if link.plan else "copilot"), link.identity
    else:
        kind, identity = ("api_key" if link.access else "none"), link.access
    return fingerprint(link.cfg, session_id, kind, identity) == tag


def identity(host, credentials=None):
    cfg, provider = host.cfg, host.provider
    if credentials is None:
        # Preflight must not refresh a subscription or fetch a bearer token just to ask the user.
        if provider.name == providers.COPILOT:
            if provider.bridge is None:
                provider.bridge = copilot.Bridge()
            try:
                status = provider.bridge.request("status")
            except copilot.CopilotError:
                raise auth.NeedLogin("Cannot verify the Copilot account.") from None
            login = status.get("login") if status.get("authenticated") else None
            if not login:
                raise auth.NeedLogin("Sign in with GitHub Copilot first.")
            provider.expected_login = login
            return "copilot", login
        if cfg.get("auth") == "google":
            return "google", auth.google_source()
        if agent.plan_signs(cfg):
            token, kind = None, "chatgpt"
        else:
            key = None
            if (cfg.get("auth") or "auto") in ("auto", "api_key"):
                key = providers.api_key(providers.key_env(cfg, provider))
            return ("api_key", key) if key else ("none", None)
    else:
        token, kind = credentials
    if kind == "chatgpt":
        data = auth.Store().load()
        active = data.get("active")
        account = data["accounts"].get(active)
        if not account or (credentials is not None and account.get("access_token") != token):
            raise auth.NeedLogin(CHANGED)
        return kind, active
    if kind == "google":
        return kind, auth.google_source(token)
    if kind == "copilot":
        return kind, provider.expected_login
    return kind, token


def working_hash(host):
    try:
        raw = (host.h / "transcript.json").read_bytes()
        data = json.loads(raw.decode("utf-8"))
        items = data.get("items") if isinstance(data, dict) else data
        if isinstance(items, list) and all(isinstance(item, dict) for item in items):
            return agent.sha(raw)
    except (OSError, ValueError):
        pass
    # An unreadable edit must not authorize the hidden last-good copy used to recover from it.
    raise auth.NeedLogin("Repair transcript.json before transferring this session.")


class Destination:
    def __init__(self):
        self.pending = self.approved = self.tag = None
        self.prepared = False

    def authorize(self, host, answer):
        self.prepared = False
        host.sync()
        if host.provider.name == providers.CHAT:
            providers.validate_chat_extra(host.cfg.get("request_extra"))
        old = host.meta.get("stream_account")
        kind, subject = identity(host)
        tag = fingerprint(host.cfg, host.meta["session_id"], kind, subject)
        pending, self.pending = self.pending, None
        self.approved = None
        if old != tag and (old or host.items or host.edited_pending or host.meta["turn"]):
            current = working_hash(host)
            binding = (tag, old, current)
            if not pending or pending != (answer, binding):
                url = urlsplit(host.cfg["api_base"])
                if not url.hostname or url.username is not None or url.query or url.fragment:
                    raise auth.NeedLogin("Cannot verify the destination address.")
                label = f"{host.provider.name} at {url.scheme}://{url.netloc} ({kind})"
                reason = "The account or endpoint changed." if old else "This session has no saved account identity."
                message = (f"{reason} Send the current transcript and your message to {label}? "
                           "The previous rollback copy will not be sent.")
                challenge = secrets.token_hex(16)
                self.pending = (challenge, binding)
                raise Confirmation(message, challenge)
            self.approved = binding
        elif answer is not None:
            raise auth.NeedLogin(CHANGED)
        self.tag = tag
        self.prepared = True

    def commit(self, host):
        # submit() holds the cross-process session lock here. A confirmation is for one specific file and
        # destination, not a standing permission to send whatever another window may have written meanwhile.
        self.prepared = False
        approval, self.approved = self.approved, None
        old = host.meta.get("stream_account")
        disk = agent.read_json(host.state_dir / "meta.json", {})
        if not self.tag or disk.get("stream_account") != old:
            raise auth.NeedLogin(CHANGED)
        if approval:
            current = fingerprint(host.cfg, host.meta["session_id"], *identity(host))
            if approval != (current, old, working_hash(host)) or approval[2] != host.transcript_sha:
                raise auth.NeedLogin(CHANGED)
            host.transfer_context()
            host.meta["stream_transferred"] = True
        elif old != self.tag and (old or host.items or host.edited_pending or host.meta["turn"]):
            raise auth.NeedLogin(CHANGED)
        host.meta["stream_account"] = self.tag
        if old != self.tag:
            host.save_meta()

    def check(self, host, credentials):
        tag = fingerprint(host.cfg, host.meta["session_id"], *identity(host, credentials))
        if tag != self.tag or tag != host.meta.get("stream_account"):
            raise auth.NeedLogin(CHANGED)
