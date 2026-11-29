"""
Component 3 live alert stream: event building, hub isolation and the
WebSocket gate/handshake. No database: the history sync is stubbed here;
the database-backed paths are covered by rollback-protected tests.
"""

import asyncio
import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import backend.app.services.smokehouse_alert_stream as stream
from backend.app.main import app
from backend.app.services.smokehouse_push import alert_event_for_transition

URL = "/api/v1/smokehouse/ws/alerts"
AT = datetime(2026, 11, 29, 6, 0, tzinfo=timezone.utc)


def event(kind, level, alert_id="fr-7-L1-40", prediction_id=41, smokehouse_id="SH_A"):
    return alert_event_for_transition(
        {"kind": kind, "level": level, "alert_id": alert_id, "notify": kind in ("started", "escalated")},
        prediction_id=prediction_id,
        smokehouse_id=smokehouse_id,
        batch_code="B1",
        layer_code="L1",
        recorded_at=AT,
    )


# ------------------------------------------------------------- events


@pytest.mark.parametrize("kind", ["none", "unchanged"])
def test_no_event_when_nothing_changed(kind):
    assert event(kind, "Warning") is None


def test_no_event_without_alert_id():
    assert event("started", "Warning", alert_id=None) is None


@pytest.mark.parametrize(
    "kind,level,notify",
    [("started", "Warning", True), ("escalated", "Critical", True), ("deescalated", "Warning", False), ("resolved", "Normal", False)],
)
def test_transition_events(kind, level, notify):
    message = event(kind, level)
    assert (message["type"], message["kind"], message["level"], message["notify"]) == ("fire_risk_event", kind, level, notify)
    assert message["event_id"] == "fr-7-L1-40-41"  # stable: alert + causing prediction
    assert message["experimental"] is True and "does not" in message["disclaimer"]
    assert message["recorded_at"] == "2026-11-29T06:00:00+00:00"


# ------------------------------------------------------------- hub


def test_hub_isolates_smokehouses_and_bounds_queues():
    async def scenario():
        hub = stream.AlertHub(max_connections=2)
        loop = asyncio.get_running_loop()
        a = stream.AlertConnection(frozenset({"SH_A"}), loop)
        b = stream.AlertConnection(frozenset({"SH_B", "SH_C"}), loop)
        assert hub.register(a) and hub.register(b)
        assert not hub.register(stream.AlertConnection(frozenset({"SH_A"}), loop))  # connection limit
        assert hub.publish("SH_A", {"n": 1}) == 1
        assert hub.publish("SH_C", {"n": 2}) == 1
        assert hub.publish("SH_Z", {"n": 3}) == 0
        await asyncio.sleep(0)  # let call_soon_threadsafe callbacks run
        assert [a.queue.get_nowait()] == [{"n": 1}] and a.queue.empty()
        assert [b.queue.get_nowait()] == [{"n": 2}] and b.queue.empty()
        for n in range(stream.QUEUE_LIMIT + 1):  # a client that never reads
            hub.publish("SH_A", {"n": n})
        await asyncio.sleep(0)
        assert a.overflowed.is_set() and a.queue.qsize() == stream.QUEUE_LIMIT
        hub.unregister(a)
        assert hub.connection_count() == 1 and hub.publish("SH_A", {}) == 0

    asyncio.run(scenario())


# ------------------------------------------------------------- gate


def enable(monkeypatch):
    monkeypatch.setenv("C3_ALERT_STREAM", "1")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)


@pytest.mark.parametrize("env,reason", [({}, "disabled"), ({"C3_ALERT_STREAM": "1", "WEB_CONCURRENCY": "4"}, "multi_worker")])
def test_stream_stays_off_unless_enabled_single_worker(monkeypatch, env, reason):
    for name in ("C3_ALERT_STREAM", "WEB_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = stream.load_stream_config()
    assert (config.enabled, config.reason) == (False, reason)


def local_client():
    return TestClient(app, client=("127.0.0.1", 5555))


def test_disabled_stream_refuses_handshake(monkeypatch):
    monkeypatch.delenv("C3_ALERT_STREAM", raising=False)
    with pytest.raises(WebSocketDisconnect) as refused:
        with local_client().websocket_connect(URL):
            pass
    assert refused.value.code == stream.CLOSE_POLICY


def closed_with(ws):
    with pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_text()
    return closed.value.code


@pytest.mark.parametrize(
    "first,code",
    [
        ({"type": "hello", "protocol": 1}, stream.CLOSE_BAD_REQUEST),
        ({"type": "auth", "protocol": 1, "smokehouse_ids": []}, stream.CLOSE_BAD_REQUEST),
        ({"type": "auth", "protocol": 1, "smokehouse_ids": [f"S{i}" for i in range(11)]}, stream.CLOSE_BAD_REQUEST),
        ({"type": "auth", "protocol": 1, "smokehouse_ids": ["*"]}, stream.CLOSE_FORBIDDEN_SMOKEHOUSE),
    ],
)
def test_bad_subscription_is_closed(monkeypatch, first, code):
    enable(monkeypatch)
    with local_client().websocket_connect(URL) as ws:
        ws.send_text(json.dumps(first))
        if code == stream.CLOSE_FORBIDDEN_SMOKEHOUSE:
            assert ws.receive_json()["type"] == "error"
        assert closed_with(ws) == code


def test_oversized_first_frame_is_closed(monkeypatch):
    enable(monkeypatch)
    with local_client().websocket_connect(URL) as ws:
        ws.send_text("x" * (stream.MAX_FRAME_BYTES + 1))
        assert closed_with(ws) == stream.CLOSE_TOO_BIG


def test_authorised_client_gets_sync_and_only_its_smokehouse_events(monkeypatch):
    enable(monkeypatch)
    syncs = []
    monkeypatch.setattr(stream, "_sync_for", lambda ids: syncs.append(ids) or {"type": "sync", "smokehouse_ids": sorted(ids), "active": [], "recent_events": [], "health": []})
    hub = stream.get_alert_hub()
    with local_client().websocket_connect(URL) as ws:
        ws.send_text(json.dumps({"type": "auth", "protocol": 1, "smokehouse_ids": ["SH_A"]}))
        ok = ws.receive_json()
        assert ok["type"] == "auth_ok" and ok["smokehouse_ids"] == ["SH_A"]
        assert ws.receive_json()["type"] == "sync" and syncs == [frozenset({"SH_A"})]
        assert hub.connection_count() == 1
        assert hub.publish("SH_B", event("started", "Warning", smokehouse_id="SH_B")) == 0  # not subscribed
        assert hub.publish("SH_A", event("escalated", "Critical")) == 1
        received = ws.receive_json()
        assert (received["kind"], received["level"], received["smokehouse_id"]) == ("escalated", "Critical", "SH_A")
        ws.send_text(json.dumps({"type": "resync"}))
        assert ws.receive_json()["type"] == "sync" and len(syncs) == 2
        ws.send_text("y" * (stream.MAX_FRAME_BYTES + 1))
        assert closed_with(ws) == stream.CLOSE_TOO_BIG
    assert hub.connection_count() == 0  # cleaned up on disconnect


def test_two_clients_of_one_smokehouse_both_receive(monkeypatch):
    enable(monkeypatch)
    monkeypatch.setattr(stream, "_sync_for", lambda ids: {"type": "sync", "active": [], "recent_events": [], "health": []})
    auth = json.dumps({"type": "auth", "protocol": 1, "smokehouse_ids": ["SH_A", "SH_B"]})
    client = local_client()
    with client.websocket_connect(URL) as first, client.websocket_connect(URL) as second:
        for ws in (first, second):
            ws.send_text(auth)
            assert ws.receive_json()["type"] == "auth_ok" and ws.receive_json()["type"] == "sync"
        assert stream.get_alert_hub().publish("SH_B", event("started", "Warning", smokehouse_id="SH_B")) == 2
        assert first.receive_json()["event_id"] == second.receive_json()["event_id"]
    assert stream.get_alert_hub().connection_count() == 0
