"""Live streaming planner with scripted transport attempts, no provider connection or real sleeps."""
import json
import ssl

import pytest

from fakes import make_session, say
from firmhand.host import stream
from firmhand.runtime import agent, auth, providers


@pytest.fixture
def client(tmp_path, monkeypatch):
    host = stream.StreamingClient(make_session(tmp_path, 'https://example.invalid/v1', auth='none'))
    host.log_to_stderr = False
    host.start()
    host.waits, host.actions, host.events, host.sends = [], [], [], []
    host._sleep = host.waits.append
    host.observer = lambda event, data: host.events.append((event, data))
    apply = stream.StreamTurn.apply

    def record(self, action):
        result = apply(self, action)
        host.actions.append((action, result))
        return result

    def send(client, token, kind):
        host.sends.append(list(client.items))
        result = host.script.pop(0)
        if callable(result):
            result = result(client)
        if isinstance(result, Exception):
            raise result
        return {'status': 'completed', 'output': [say(result)]}

    monkeypatch.setattr(stream.StreamTurn, 'apply', record)
    monkeypatch.setattr(host.provider, 'send', send)
    return host


def test_request_retries_reset_after_stream_failure_without_spending_turns(client):
    client.cfg.update(max_turns=1, request_max_retries=1, stream_max_retries=1)
    busy = providers.HTTPStatusError(503, 'local diagnostic', 0.25)
    client.script = [busy, providers.StreamInterrupted('cut'), busy, 'done']
    assert client.run_turn() == ('replied', 'done')
    assert len(client.sends) == 4 and all(items == client.sends[0] for items in client.sends)
    assert client.waits == pytest.approx([0.25, 0.2, 0.25], abs=0.021)
    assert client.meta['throttle_waits'] == 2 and client.meta['turn'] == 1
    assert [(a['layer'], a['attempt']) for a, _ in client.actions if a['op'] == 'retry'] == [
        ('request', 1), ('stream', 1), ('request', 1)]
    assert 'local diagnostic' not in str(client.actions)


def test_refresh_is_once_and_transient_auth_failure_keeps_force_refresh(client):
    refreshes = []

    def credentials(force):
        refreshes.append(force)
        if len(refreshes) == 2:
            raise auth.AuthError('temporary outage')
        return None, 'chatgpt'

    client.credentials = credentials
    client.script = [providers.HTTPStatusError(401, 'expired')] * 2
    assert client.run_turn()[0] == 'error'
    assert refreshes == [False, True, True] and len(client.waits) == 1
    assert [a['layer'] for a, _ in client.actions if a['op'] == 'retry'] == ['refresh', 'stream']


@pytest.mark.parametrize('failure', [providers.HTTPStatusError(503, '{"error":{"code":"quota_exceeded"}}', 1),
                                     providers.StreamFailure('server_overloaded', '{}'),
                                     ssl.SSLCertVerificationError('bad certificate')])
def test_permanent_error_never_waits(client, failure):
    client.script = [failure]
    assert client.run_turn()[0] == 'error'
    assert len(client.sends) == 1 and not client.waits


def test_combined_wait_budget_respects_retry_after(client):
    client.cfg.update(request_max_retries=1, retry_budget_s=3)
    client.script = [providers.HTTPStatusError(503, 'busy', 1), providers.HTTPStatusError(429, 'limited', 3)]
    assert client.run_turn()[0] == 'error'
    assert client.waits == [1] and len(client.sends) == 2


def test_retry_after_exhausting_request_budget(client):
    client.cfg.update(request_max_retries=0, stream_max_retries=1)
    client.script = [providers.HTTPStatusError(503, 'busy', 0), 'done']
    assert client.run_turn()[0] == 'replied' and client.waits == [0]
    assert [e['layer'] for k, e in client.events if k == 'retry'] == ['stream']


def test_reconnect_delay_caps_and_timeout_is_bounded(client):
    client.cfg.update(request_max_retries=0, stream_max_retries=0)
    client.script = [ConnectionError('offline')] * 6 + [TimeoutError('slow')]
    assert client.run_turn()[0] == 'error'
    assert client.waits == [5, 10, 20, 40, 60, 60]
    assert all(e['waiting_for_network'] and e['max_retries'] is None for k, e in client.events if k == 'retry')


def test_websocket_falls_back_once_after_stream_retries(client):
    def cut(host):
        host._last_transport = 'http' if host._ws_off else 'websocket'
        host._response_started = True
        return ConnectionResetError('cut')

    client.cfg.update(stream_max_retries=1)
    client.script = [cut] * 4
    assert client.run_turn()[0] == 'error'
    assert client._ws_off and len(client.sends) == 4
    assert [e['layer'] for k, e in client.events if k == 'retry'] == ['stream', 'stream']
    assert sum(k == 'transport_fallback' for k, e in client.events) == 1


def test_retry_cancel_never_sends_again(client):
    def cancel(seconds):
        client.cancel()

    client._sleep = cancel
    client.script = [providers.StreamInterrupted('cut')]
    with pytest.raises(agent.Cancelled):
        client.run_turn()
    assert len(client.sends) == 1


def test_mismatched_attempt_cannot_retry(client, monkeypatch):
    apply = stream.StreamTurn.apply

    def corrupt(self, action):
        if action['op'] == 'retry':
            action = {**action, 'serial': -1}
        return apply(self, action)

    monkeypatch.setattr(stream.StreamTurn, 'apply', corrupt)
    client.script = [providers.HTTPStatusError(503, json.dumps({'error': 'busy'})), 'unexpected']
    with pytest.raises(stream.HistoryError):
        client.run_turn()
    assert len(client.sends) == 1 and not client.waits


def test_local_refusal_stops_after_two_retries(client):
    client.cfg.update(api_base='http://127.0.0.1:5500')
    client.script = [ConnectionRefusedError('offline')] * 3
    status, message = client.run_turn()
    assert status == 'error' and 'nothing is listening' in message
    assert [e['max_retries'] for k, e in client.events if k == 'retry'] == [2, 2]


def test_websocket_advice_applies_before_fallback(client):
    def busy(host):
        host._last_transport = 'websocket'
        return providers.HTTPStatusError(429, 'limited', 3)

    client.cfg.update(stream_max_retries=0)
    client.script = [busy, 'done']
    assert client.run_turn() == ('replied', 'done')
    assert client._ws_off and client.waits == [3]


def test_malformed_json_retries_once(client):
    client.script = [json.JSONDecodeError('bad', '', 0)] * 2
    assert client.run_turn()[0] == 'error'
    assert len(client.waits) == 1
