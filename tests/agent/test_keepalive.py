import contextlib
import json

import pytest

import fake_providers as fake
import fakes
from firmhand.host import driver as run
from .support import configure_api


PRICES = {"input": 1e-5, "cached_input": 1e-6, "cache_write": 1.25e-5, "output": 5e-5}


def test_host_refresh(launch, tmp_path, monkeypatch):
    tool = fake.tool_use("mlld", 1, source='const @delay = for parallel(2, 700ms) @i in [1,2] => @i\nshow "ready"')
    with contextlib.closing(fake.FakeAnthropic([[tool], [fake.text("Done")]])) as api:
        configure_api(tmp_path, monkeypatch, "anthropic", api.url, model="claude-opus-5-5",
                      cache_keepalive_s=0.15, cache_keepalive_max=2)
        assert run.main() == 0
    assert "ready" in json.dumps(api.requests[1]["messages"][-2])
    assert len(api.keepalives) == 2
    assert api.keepalives == [dict(api.requests[0], stream=False, max_tokens=0)] * 2
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["model_calls"] == meta["turn"] == 2 and meta["last_context_tokens"] == 1000
    assert meta["cache_keepalives"] == 2
    assert meta["cached_tokens"] == 2 * 850 + 2 * 995
    assert meta["cost_usd"] == pytest.approx(2 * (0.00162 + 0.000219))
    entries = [json.loads(line) for line in (directory / "log/journal.jsonl").read_text().splitlines()]
    hits = [e for e in entries if e["kind"] == "cache_keepalive"]
    assert len(hits) == 2 and all(e["hit"] and e["cost_usd"] == 0.000219 for e in hits)


@pytest.mark.parametrize("mode", ["miss", "unsupported", "zero", "null", "short", "unknown", "cap"])
def test_stop_refresh(launch, tmp_path, monkeypatch, mode):
    pause = 'const @delay = for parallel(2, 320ms) @i in [1,2] => @i\nshow "ran"'
    actions = [fake.tool_use("mlld", i, source=pause) for i in (1, 2)]
    script = [actions, [fake.text("Done")]]
    if mode == "unsupported":
        script.insert(1, [fake.tool_use("mlld", 3, source=pause)])
    with contextlib.closing(fake.FakeAnthropic(script)) as api:
        api.refuse_empty = mode == "unsupported"
        if mode == "miss":
            api.keepalive_usage.update(cache_read_input_tokens=400, cache_creation_input_tokens=595)
        interval = {"zero": 0, "null": None, "short": 240}.get(mode, 0.1)
        configure_api(tmp_path, monkeypatch, "anthropic", api.url,
                      model="unknown-model" if mode == "unknown" else "claude-opus-5-5",
                      cache_keepalive_s=interval, cache_keepalive_max=1 if mode == "cap" else None)
        assert run.main() == 0
    assert len(api.keepalives) == {"miss": 1, "unsupported": 1, "cap": 2}.get(mode, 0)
    assert len(api.requests) == len(script)
    folder, = (tmp_path / ".firmhand/sessions").iterdir()
    totals = fakes.meta(folder)
    assert totals["tool_calls"] == (3 if mode == "unsupported" else 2)
    if mode == "miss":
        assert totals["cache_keepalive_cost_usd"] == pytest.approx(0.003075)
    elif mode == "cap":
        assert totals["cache_keepalives"] == 2
    else:
        assert not totals.get("cache_keepalives")


def test_refresh_policy(provider_call):
    tokens = dict(input_tokens=1000, cache_write_tokens=50, cached_tokens=850)
    cfg = dict(cache_keepalive_s=240, rates={**PRICES, "long": {**PRICES, "cache_write": 3e-6}},
               long_above=999, max_cost_usd=0.006)

    def plan(**options):
        return provider_call("cachePlan", module="./keepalive.mld", cfg=dict(cfg, **options), tokens=tokens, cost=0.004)

    def allowed(policy, cost):
        return provider_call("refreshAllowed", module="./keepalive.mld", plan=policy, cost=cost, count=0)

    for seconds in (-1, True, 0, 300, None):
        assert not plan(cache_keepalive_s=seconds)
    assert not plan(cache_keepalive_max=0)
    assert not allowed(plan(max_cost_usd=0.0048), 0.004)
    assert allowed(plan(), 0.004)
    assert not allowed(plan(), 0.005045)  # still under budget, but a second read spends more than rewriting


def test_stalled_refresh_does_not_extend_tool_deadline(launch, tmp_path, monkeypatch):
    tool = fake.tool_use("mlld", 1, source='const @delay = for parallel(2, 3s) @i in [1,2] => @i', timeout_s=1)

    def stall(handler, body):
        handler.connection.settimeout(5)
        try:
            handler.connection.recv(1)
        except OSError:
            pass

    with contextlib.closing(fake.FakeAnthropic([[tool], [fake.text("Done")]])) as api:
        api.answer_keepalive = stall
        configure_api(tmp_path, monkeypatch, "anthropic", api.url, model="claude-opus-5-5", cache_keepalive_s=0.1)
        assert run.main() == 0
    assert len(api.keepalives) == 1 and len(api.requests) == 2
    assert "killed after 1s timeout" in json.dumps(api.requests[1])
