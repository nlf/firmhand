"""Trusted provider selection. A session file never chooses a credential or its destination."""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from firmhand import modelmetadata, session
from firmhand.runtime import agent, copilot, providers

from . import copy_project, project
from .history import History, HistoryError


class Stop(Exception):
    pass


class SetupNeeded(Stop):
    """A missing credential or incomplete connection, not a malformed settings file."""


class Connection:
    parameters = ("context_window", "max_output_tokens", "image_max_bytes", "request_extra", "service_tier",
                  "reasoning_effort")

    @classmethod
    def resolve_model(cls, planner, cfg, model, requested, *, current=None, saved=None, defer=False):
        options = cfg.get("model_options") or {}
        selected = options.get(model) or {}
        defaults = cfg["model_defaults"]
        cache = session.models_cache()
        window = modelmetadata.clean((cache.get("models") or {}).get(model)).get("context_window")
        efforts = modelmetadata.clean_efforts(cache.get("efforts"))
        # The planner needs precedence, not the contents of arbitrary request extensions.

        def facts(source, name):
            return {k: name if k == "request_extra" and source.get(k) is not None else source.get(k)
                    for k in cls.parameters}

        choice = planner.pure("settings.mld", "resolveModel", input={
            "model": model, "provider": cfg["provider"], "host": urlsplit(cfg["api_base"]).hostname or "",
            "accounts": cfg.get("accounts"),
            "cache": {"window": window, "efforts": efforts}, "effort": cfg.get("reasoning_effort"),
            "defaults": facts(defaults, "default"), "selected": facts(selected, "selected"),
            "enabled": bool(options), "requested": requested, "saved": saved, "current": current, "defer": defer,
        })
        if choice.get("error"):
            raise Stop(choice["error"])
        plan = choice.get("parameters")
        if not isinstance(plan, dict) or set(plan).difference(cls.parameters):
            raise Stop("Invalid model parameter selection.")
        if "request_extra" in plan:
            source = selected if plan["request_extra"] == "selected" else defaults
            plan["request_extra"] = source.get("request_extra")
        if cfg["provider"] == providers.CHAT and not defer:
            try:
                providers.validate_chat_extra(plan.get("request_extra", cfg.get("request_extra")))
            except providers.RequestConfigError as exc:
                raise Stop(str(exc)) from None
        cfg.update(plan, model=model)
        return choice["priceKeys"], choice.get("route")

    @classmethod
    def select(cls, store, provider=None, model=None, effort=None, *, binary, resuming=False, current=None,
               preset=None, cwd=None):
        if provider and provider not in providers.PROVIDERS:
            raise Stop("Choose a provider: " + ", ".join(providers.PROVIDERS))
        if model is not None and (not model or not model.isprintable() or any(c.isspace() for c in model)):
            raise Stop("Enter a model ID without spaces.")
        overrides = dict(preset or {})
        overrides.update({k: v for k, v in (("provider", provider), ("model", model)) if v})
        try:
            settings = session.read_settings()
            cfg = session.new_config(cwd or Path.cwd(), interactive=False, overrides=overrides, fit_reasoning=False)
            cfg["stream"] = settings.get("stream", True)
            # A gateway still chooses a default account after its last prefix mapping is removed.
            if cfg.get("gateway") and cfg.get("accounts") is None:
                cfg["accounts"] = {}
            if not cfg.get("model") or not cfg.get("api_base"):
                raise SetupNeeded("Set a model and api_base for this provider in config.json.")
            with contextlib.closing(History(binary, project())) as planner:
                keys, route = cls.resolve_model(planner, cfg, cfg["model"], effort, current=current, defer=resuming)
            target = cls(store, cfg)
        except HistoryError as exc:
            raise Stop("Cannot select reasoning effort with mlld serve live.") from exc
        except (ValueError, session.SettingsError) as exc:
            raise Stop("Invalid provider configuration.") from exc
        if target.plan and not store.has_login():
            raise SetupNeeded("No ChatGPT subscription login. Run `firmhand login`.")
        target.price_keys, target.route = keys, route
        target.binary = binary
        target.requested = {"model": model, "effort": effort, "defaultModel": cfg["model"]}
        target.explicit_provider = provider
        return target

    def choose(self, command, *args):
        if len(args) != 1 and not (command == "/provider" and len(args) == 2):
            raise Stop("Use /model ID, /provider NAME [MODEL] or /effort LEVEL.")
        if command == "/provider":
            return self.select(self.store, *args, binary=self.binary)
        if command == "/effort":
            return self.select(self.store, self.explicit_provider, self.cfg["model"], args[0], binary=self.binary)
        current = {"provider": self.provider, "effort": self.cfg.get("reasoning_effort")}
        return self.select(self.store, self.explicit_provider, args[0], binary=self.binary, current=current)

    def pin(self):
        if self.plan:
            self.identity = self.store.load().get("active")
            if not self.identity:
                raise Stop("Cannot identify the active ChatGPT account.")
        else:
            self.check()

    def same_account(self, other):
        return (self.plan, self.provider, self.base, self.identity, self.route) == (
            other.plan, other.provider, other.base, other.identity, other.route)

    def overrides(self, binary):
        return {"model": self.cfg["model"], **{k: self.cfg[k] for k in self.parameters if k in self.cfg},
                "auth": "chatgpt" if self.plan else self.mode, "provider": self.provider,
                "api_base": self.base, "api_key_env": self.env,
                "mlld_bin": str(Path(binary).absolute()), "mlld_box": "on",
                "shell_environment_policy": {"inherit": "core"}}

    @property
    def label(self):
        return "ChatGPT" if self.plan else self.provider

    def restore(self, history, plan):
        model = plan["model"]
        if not isinstance(model, str) or not model or not model.isprintable() or any(c.isspace() for c in model):
            raise Stop("Invalid saved model.")
        # A saved choice may select model parameters, never a gateway route or credential.
        self.price_keys, self.route = self.resolve_model(
            history, self.cfg, model, self.requested["effort"], saved=plan["effort"])

    @property
    def options(self):
        return {k: self.cfg[k] for k in ("request_extra", "send_reasoning", "max_output_tokens", "stream")
                if k in self.cfg}

    def __init__(self, store, cfg):
        self.cfg = cfg
        self.store = store
        self.provider = cfg["provider"]
        self.base = str(cfg.get("api_base") or "").rstrip("/")
        self.mode = cfg.get("auth") or "auto"
        self.env = cfg.get("api_key_env")
        default = providers.get(self.provider)
        own = self.base == default.api_base.rstrip("/")
        # No implicit billing change when a subscription expires or is signed out.
        self.plan = self.provider == providers.RESPONSES and own and self.mode in ("auto", "chatgpt")
        self.sdk = self.identity = self.route = None
        if self.plan:
            return
        if self.provider == providers.COPILOT:
            if (not own or self.mode != "auto" or cfg.get("gateway") or cfg.get("request_extra")
                    or cfg.get("max_output_tokens") or self.env not in (None, default.api_key_env)):
                raise Stop("Copilot requires its official SDK connection without custom request options.")
            self.sdk = copilot.Bridge(home=store.root)
            self.access = self.identity = None
            self.hostname = "api.githubcopilot.com"
            return
        if self.mode not in ("api_key", "auto", "none"):
            raise Stop("Unsupported provider authentication or subscription address.")
        self.hostname, self.authority, self.local = endpoint(self.base)
        if self.mode == "none":
            self.env = None
        self.access = self.key()
        if self.access is not None and not isinstance(self.access, str):
            raise Stop("Invalid API key configuration.")
        if not self.access and (self.env or self.provider == providers.ANTHROPIC or self.mode == "api_key"):
            raise SetupNeeded("Missing provider API key. Run `firmhand login` or set the configured key variable.")
        self.identity = agent.sha(json.dumps([self.provider, self.base, self.access]).encode())

    def key(self):
        if self.env:
            return os.environ.get(self.env) or self.store.api_keys().get(self.env)
        return None

    def check(self):
        if self.sdk:
            try:
                status = self.sdk.request("status")
            except copilot.CopilotError:
                raise Stop("Cannot check Copilot sign-in. Install the copilot extra and run `firmhand login copilot`.")
            login = status.get("login")
            if not status.get("authenticated") or not login:
                raise Stop("Cannot identify the signed-in GitHub account. Run `firmhand login copilot`.")
            if self.identity is not None and login != self.identity:
                raise Stop("The active Copilot account changed during this session.")
            self.identity = login
            return
        if self.key() != self.access:
            raise Stop("Provider credential changed during the session; stopped before sending.")

    def call_sdk(self, body):
        self.check()
        try:
            return self.sdk.request("call", {**body, "expected_login": self.identity})
        except copilot.CopilotError as error:
            # SDK errors can echo request content. Only pass the numeric status to the retry planner.
            return {"http": error.status}

    def inputs(self):
        return dict(self.options, provider=self.provider, base=self.base, hostname=self.hostname,
                    keyed=bool(self.access))

    @contextlib.contextmanager
    def driver(self, root):
        if self.sdk:
            yield root
            return
        with provider_project(root, self.hostname, self.authority, self.local) as path:
            yield path


def endpoint(base):
    url = urlsplit(base)
    local = url.hostname in ("localhost", "127.0.0.1")
    if (not url.hostname or not re.fullmatch(r"[a-zA-Z0-9.-]+(:[0-9]+)?", url.netloc)
            or url.query or url.fragment or any(ord(c) <= 32 for c in base)
            or not (url.scheme == "https" or (local and url.scheme == "http"))):
        raise Stop("Set api_base to an HTTPS endpoint or a local server without embedded credentials.")
    return url.hostname, url.netloc, local


@contextlib.contextmanager
def provider_project(root, hostname, authority, local):
    # mlld requires a literal host in a secret declaration. Only substitute a validated DNS name;
    # no secret, user data or arbitrary URL enters the module source.
    with copy_project(root) as path:
        module = path / "providers/transport.mld"
        script = module.read_text().replace("provider.invalid", hostname)
        if local:
            hosts = json.dumps([authority])
            script = "policy @endpoint = { * { http: { private_hosts: " + hosts + " } } }\n" + script
        module.write_text(script)
        yield path
