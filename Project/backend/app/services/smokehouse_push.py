"""
Component 3: publish fire-risk alert events from newly stored predictions.

Called once for every NEWLY committed prediction, from a manual reading or
from authenticated ESP32 telemetry; never for duplicates or retries. It
reuses the stored alert history (evaluate_prediction_alert), so an event can
only come from a genuine backend prediction, and publishes it to the live
WebSocket alert stream (services/smokehouse_alert_stream.py).

No third-party push service is used. Publishing is best-effort: a failure
or a missing listener never affects the stored reading or prediction, and
clients recover missed events from the stored history when they reconnect.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models.smokehouse import (
    SmokehouseBatch,
    SmokehouseLayer,
    SmokehousePrediction,
    SmokehouseReading,
)
from backend.app.services.smokehouse_alert_stream import EVENT_KINDS, AlertHub, event_message, get_alert_hub
from backend.app.services.smokehouse_service import evaluate_prediction_alert


def alert_event_for_transition(
    transition: dict,
    *,
    prediction_id: int,
    smokehouse_id: str,
    batch_code: str,
    layer_code: str,
    recorded_at,
) -> dict | None:
    """Event message for a transition, or None when nothing changed
    (no alert, or a repeated Warning/Critical)."""

    kind = transition.get("kind")
    alert_id = transition.get("alert_id")
    if kind not in EVENT_KINDS or not alert_id:
        return None
    return event_message(
        alert_id=alert_id,
        prediction_id=prediction_id,
        kind=kind,
        level=transition["level"],
        smokehouse_id=smokehouse_id,
        batch_code=batch_code,
        layer_code=layer_code,
        recorded_at=recorded_at,
    )


@dataclass(frozen=True)
class PushDispatchResult:
    status: str  # "no_event" | "no_listeners" | "published"
    message: dict | None = None
    listeners: int = 0


def dispatch_prediction_push(
    db: Session,
    prediction_id: int,
    hub: AlertHub | None = None,
) -> PushDispatchResult:
    """Publish the alert event (if any) caused by one newly stored prediction."""

    row = db.execute(
        select(
            SmokehouseBatch.batch_code,
            SmokehouseBatch.smokehouse_id,
            SmokehouseLayer.layer_code,
            SmokehousePrediction.fire_risk_label,
            SmokehouseReading.recorded_at,
        )
        .join(SmokehouseReading, SmokehousePrediction.reading_id == SmokehouseReading.id)
        .join(SmokehouseLayer, SmokehouseReading.layer_id == SmokehouseLayer.id)
        .join(SmokehouseBatch, SmokehouseLayer.batch_id == SmokehouseBatch.id)
        .where(SmokehousePrediction.id == prediction_id)
    ).one_or_none()

    if row is None:
        return PushDispatchResult(status="no_event")

    transition = evaluate_prediction_alert(db, row.batch_code, row.layer_code, prediction_id, row.fire_risk_label)
    message = alert_event_for_transition(
        transition,
        prediction_id=prediction_id,
        smokehouse_id=row.smokehouse_id,
        batch_code=row.batch_code,
        layer_code=row.layer_code,
        recorded_at=row.recorded_at,
    )
    if message is None:
        return PushDispatchResult(status="no_event")

    listeners = (hub or get_alert_hub()).publish(row.smokehouse_id, message)
    return PushDispatchResult(status="published" if listeners else "no_listeners", message=message, listeners=listeners)
