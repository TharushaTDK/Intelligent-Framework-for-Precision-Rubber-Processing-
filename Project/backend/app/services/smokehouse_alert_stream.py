"""
Component 3: live experimental fire-risk alert stream (WebSocket).

Newly committed predictions that change a layer's alert are published by
smokehouse_push.dispatch_prediction_push() to an in-process hub. Each
authorised WebSocket client receives only events of the smokehouses it
subscribed to and is allowed to see.

ACCESS: the stream is OFF unless C3_ALERT_STREAM=1. Clients subscribe in the
FIRST message to the exact smokehouse IDs they want (1-10, no wildcard).
There are no access keys: anyone who can reach the backend can listen, so
keep the backend on a private network; use wss:// (TLS) on a network.

DELIVERY: live events are best-effort and NOT durable. After every
(re)connection, and every SYNC_INTERVAL_S, the client receives a "sync"
message rebuilt from the stored alert history, so missed events are
recovered from the database. Event IDs are stable, so clients drop repeats.
The hub lives in ONE process: run the backend with a single worker. With
WEB_CONCURRENCY > 1 the stream refuses to start.

These are experimental ML predictions: nothing here drives a siren or a
fire-alarm system.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocket, WebSocketState

from backend.app.database import session as session_module
from backend.app.schemas.smokehouse import FIRE_RISK_ALERT_DISCLAIMER
from backend.app.services.smokehouse_service import get_alerts_overview

logger = logging.getLogger(__name__)

PROTOCOL = 1
AUTH_TIMEOUT_S = 5.0
HEARTBEAT_S = 20.0
IDLE_TIMEOUT_S = 60.0  # no client message (e.g. pong) for this long -> closed
SYNC_INTERVAL_S = 60.0  # refreshes active alerts and monitoring health
MAX_FRAME_BYTES = 4096
QUEUE_LIMIT = 64
MAX_CONNECTIONS = 16
MAX_SMOKEHOUSES = 10
MAX_SMOKEHOUSE_ID_LENGTH = 50

CLOSE_POLICY = 1008
CLOSE_TOO_BIG = 1009
CLOSE_IDLE = 4000
CLOSE_SLOW_CLIENT = 4009
CLOSE_BAD_REQUEST = 4400
CLOSE_UNAUTHORIZED = 4401
CLOSE_FORBIDDEN_SMOKEHOUSE = 4403
CLOSE_AUTH_TIMEOUT = 4408
CLOSE_TOO_MANY = 4429

NOTIFY_KINDS = ("started", "escalated")
EVENT_KINDS = ("started", "escalated", "deescalated", "resolved")


# --------------------------------------------------------------- config


@dataclass(frozen=True)
class StreamConfig:
    enabled: bool
    reason: str = ""


def load_stream_config() -> StreamConfig:
    if os.environ.get("C3_ALERT_STREAM") != "1":
        return StreamConfig(False, reason="disabled")
    if os.environ.get("WEB_CONCURRENCY", "1").strip() not in ("", "1"):
        return StreamConfig(False, reason="multi_worker")
    return StreamConfig(True)


# --------------------------------------------------------------- messages


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(timezone.utc).isoformat() if value else None


def event_message(
    *,
    alert_id: str,
    prediction_id: int,
    kind: str,
    level: str,
    smokehouse_id: str,
    batch_code: str,
    layer_code: str,
    recorded_at: datetime | None,
) -> dict:
    """One alert event. event_id is stable: alert + the prediction that caused it."""

    return {
        "type": "fire_risk_event",
        "protocol": PROTOCOL,
        "event_id": f"{alert_id}-{prediction_id}",
        "alert_id": alert_id,
        "kind": kind,
        "level": level,
        "notify": kind in NOTIFY_KINDS,
        "smokehouse_id": smokehouse_id,
        "batch_code": batch_code,
        "layer_code": layer_code,
        "prediction_id": prediction_id,
        "recorded_at": _iso(recorded_at),
        "experimental": True,
        "disclaimer": FIRE_RISK_ALERT_DISCLAIMER,
    }


def build_sync_message(db, smokehouse_ids: frozenset[str], now: datetime | None = None) -> dict:
    """Current state from stored history: active alerts (with their latest event),
    notifiable events of the last 24 h and monitoring-health warnings."""

    overview = get_alerts_overview(db, now)

    def from_episode(episode, item) -> dict:
        return event_message(
            alert_id=episode.alert_id,
            prediction_id=item.prediction_id,
            kind=item.kind,
            level=item.level,
            smokehouse_id=episode.smokehouse_id,
            batch_code=episode.batch_code,
            layer_code=episode.layer_code,
            recorded_at=item.recorded_at,
        )

    active = [
        {
            "alert_id": episode.alert_id,
            "smokehouse_id": episode.smokehouse_id,
            "batch_code": episode.batch_code,
            "layer_code": episode.layer_code,
            "level": episode.level,
            "peak_level": episode.peak_level,
            "status": episode.status,
            "started_at": _iso(episode.started_at),
            "last_prediction_at": _iso(episode.last_prediction_at),
            "latest_event": from_episode(episode, episode.events[-1]) if episode.events else None,
        }
        for episode in overview["fire_risk"]
        if episode.smokehouse_id in smokehouse_ids
    ]
    return {
        "type": "sync",
        "protocol": PROTOCOL,
        "generated_at": _iso(overview["generated_at"]),
        "smokehouse_ids": sorted(smokehouse_ids),
        "active": active,
        "recent_events": [
            from_episode(episode, item)
            for episode, item in overview["recent_events"]
            if episode.smokehouse_id in smokehouse_ids
        ],
        "health": [
            {
                "alert_id": item.alert_id,
                "kind": item.kind,
                "smokehouse_id": item.smokehouse_id,
                "batch_code": item.batch_code,
                "layer_code": item.layer_code,
                "since": _iso(item.since),
                "detail": item.detail,
            }
            for item in overview["health"]
            if item.smokehouse_id in smokehouse_ids
        ],
        "experimental": True,
        "disclaimer": FIRE_RISK_ALERT_DISCLAIMER,
    }


def _sync_for(smokehouse_ids: frozenset[str]) -> dict:
    with session_module.SessionLocal() as db:
        return build_sync_message(db, smokehouse_ids)


# --------------------------------------------------------------- hub


class AlertConnection:
    """One authorised client: its smokehouses and a bounded outgoing queue."""

    _ids = itertools.count(1)

    def __init__(self, smokehouse_ids: frozenset[str], loop: asyncio.AbstractEventLoop) -> None:
        self.id = next(self._ids)
        self.smokehouse_ids = frozenset(smokehouse_ids)
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_LIMIT)
        self.overflowed = asyncio.Event()

    def offer(self, message: dict) -> None:
        """Runs on the connection's event loop. A full queue means the client
        cannot keep up: it is disconnected and recovers through a sync."""

        if self.overflowed.is_set():
            return
        try:
            self.queue.put_nowait(message)
        except asyncio.QueueFull:
            self.overflowed.set()


class AlertHub:
    def __init__(self, max_connections: int = MAX_CONNECTIONS) -> None:
        self._lock = threading.Lock()
        self._connections: set[AlertConnection] = set()
        self.max_connections = max_connections

    def register(self, connection: AlertConnection) -> bool:
        with self._lock:
            if len(self._connections) >= self.max_connections:
                return False
            self._connections.add(connection)
            return True

    def unregister(self, connection: AlertConnection) -> None:
        with self._lock:
            self._connections.discard(connection)

    def connection_count(self) -> int:
        with self._lock:
            return len(self._connections)

    def publish(self, smokehouse_id: str, message: dict) -> int:
        """Thread-safe; returns the number of clients the event was queued for."""

        with self._lock:
            targets = [c for c in self._connections if smokehouse_id in c.smokehouse_ids]
        queued = 0
        for connection in targets:
            try:
                connection.loop.call_soon_threadsafe(connection.offer, message)
                queued += 1
            except RuntimeError:  # its event loop has closed: the connection is gone
                self.unregister(connection)
        return queued


_HUB = AlertHub()


def get_alert_hub() -> AlertHub:
    return _HUB


# --------------------------------------------------------------- endpoint


async def _close(websocket: WebSocket, code: int, reason: str) -> None:
    try:
        if websocket.application_state == WebSocketState.CONNECTED:
            await websocket.close(code=code, reason=reason)
    except Exception:
        pass


def _decode(message: dict) -> tuple[dict | None, int | None]:
    """(parsed object, close code on error)."""

    text = message.get("text")
    if text is None:
        return None, CLOSE_BAD_REQUEST  # binary frames are not part of the protocol
    if len(text.encode("utf-8")) > MAX_FRAME_BYTES:
        return None, CLOSE_TOO_BIG
    try:
        parsed = json.loads(text)
    except ValueError:
        return None, CLOSE_BAD_REQUEST
    if not isinstance(parsed, dict):
        return None, CLOSE_BAD_REQUEST
    return parsed, None


def _requested_smokehouses(value) -> frozenset[str] | None:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_SMOKEHOUSES:
        return None
    ids = set()
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item.strip()) > MAX_SMOKEHOUSE_ID_LENGTH:
            return None
        ids.add(item.strip())
    return frozenset(ids)


async def serve_alert_stream(websocket: WebSocket, hub: AlertHub | None = None) -> None:
    hub = hub or get_alert_hub()
    config = load_stream_config()

    # Refused before the handshake completes (the client sees HTTP 403).
    if not config.enabled:
        await websocket.close(code=CLOSE_POLICY)
        return

    await websocket.accept()

    try:
        first = await asyncio.wait_for(websocket.receive(), AUTH_TIMEOUT_S)
    except (asyncio.TimeoutError, TimeoutError):
        await _close(websocket, CLOSE_AUTH_TIMEOUT, "auth_timeout")
        return
    if first["type"] == "websocket.disconnect":
        return

    auth, error = _decode(first)
    if error:
        await _close(websocket, error, "bad_auth_message")
        return
    if auth.get("type") != "auth" or auth.get("protocol") != PROTOCOL:
        await _close(websocket, CLOSE_BAD_REQUEST, "bad_auth_message")
        return

    requested = _requested_smokehouses(auth.get("smokehouse_ids"))
    if requested is None:
        await _close(websocket, CLOSE_BAD_REQUEST, "bad_smokehouse_ids")
        return
    if "*" in requested:
        await websocket.send_json({"type": "error", "code": "smokehouse_not_authorized", "smokehouse_ids": ["*"]})
        await _close(websocket, CLOSE_FORBIDDEN_SMOKEHOUSE, "no_wildcard")
        return

    connection = AlertConnection(requested, asyncio.get_running_loop())
    if not hub.register(connection):
        await websocket.send_json({"type": "error", "code": "too_many_connections"})
        await _close(websocket, CLOSE_TOO_MANY, "too_many_connections")
        return

    logger.info("C3 alert stream client %s connected (%d smokehouse(s)).", connection.id, len(requested))
    tasks: list[asyncio.Task] = []
    try:
        await websocket.send_json(
            {
                "type": "auth_ok",
                "protocol": PROTOCOL,
                "smokehouse_ids": sorted(requested),
                "heartbeat_s": HEARTBEAT_S,
                "idle_timeout_s": IDLE_TIMEOUT_S,
                "server_time": _iso(datetime.now(timezone.utc)),
                "delivery": "best_effort_live_events_plus_history_sync",
            }
        )

        async def queue_sync() -> None:
            try:
                connection.offer(await run_in_threadpool(_sync_for, connection.smokehouse_ids))
            except Exception:
                logger.warning("C3 alert stream sync failed for client %s.", connection.id)
                connection.offer({"type": "sync_unavailable", "protocol": PROTOCOL})

        async def sender() -> str:
            while True:
                message = await connection.queue.get()
                await websocket.send_text(json.dumps(message, default=str))

        async def receiver() -> str:
            while True:
                try:
                    message = await asyncio.wait_for(websocket.receive(), IDLE_TIMEOUT_S)
                except (asyncio.TimeoutError, TimeoutError):
                    return "idle"
                if message["type"] == "websocket.disconnect":
                    return "disconnected"
                parsed, error = _decode(message)
                if error:
                    return "too_big" if error == CLOSE_TOO_BIG else "bad_frame"
                if parsed.get("type") == "resync":
                    await queue_sync()
                # "pong" and unknown types only prove the client is alive.

        async def heartbeat() -> str:
            last_sync = time.monotonic()
            while True:
                await asyncio.sleep(HEARTBEAT_S)
                connection.offer({"type": "ping", "server_time": _iso(datetime.now(timezone.utc))})
                if time.monotonic() - last_sync >= SYNC_INTERVAL_S:
                    last_sync = time.monotonic()
                    await queue_sync()

        async def slow_client() -> str:
            await connection.overflowed.wait()
            return "slow"

        await queue_sync()  # recovery: current state right after (re)connecting
        tasks = [asyncio.create_task(coro()) for coro in (sender, receiver, heartbeat, slow_client)]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finished = next(iter(done))
        reason = "error" if finished.cancelled() or finished.exception() else finished.result()
        close_codes = {"idle": CLOSE_IDLE, "slow": CLOSE_SLOW_CLIENT, "too_big": CLOSE_TOO_BIG, "bad_frame": CLOSE_BAD_REQUEST}
        if reason in close_codes:
            await _close(websocket, close_codes[reason], reason)
        logger.info("C3 alert stream client %s closed (%s).", connection.id, reason)
    finally:
        for task in tasks:
            task.cancel()
        hub.unregister(connection)
