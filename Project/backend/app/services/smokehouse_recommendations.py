"""
Component 3: layer-wise smart drying recommendations (advisory only).

Derived on request from the STORED readings and predictions of each layer
(no extra tables), so they always reflect the latest 10-minute prediction.

What the rules may use:
  * the models' own outputs (remaining drying time, experimental fire-risk
    level) and their recent trend;
  * data quality: missing, stale or faulty readings (existing monitoring
    health checks);
  * relative differences between the layers of the same batch.

What they never do:
  * invent temperature or humidity targets. The project holds no validated
    operating range for smokehouse drying. VALIDATED_OPERATING_RANGE stays
    None until a range with a citable source is supplied; until then no
    recommendation names a target value;
  * promise a reduction in drying time (model estimates are not guarantees);
  * recommend increasing heat. Advice to check the heat/smoke supply is only
    given when the experimental fire risk is Normal and the data is fresh;
  * control the fire, a siren or any equipment.

The numbers below are change-detection sensitivities (how big a change must
be before it is mentioned), not agronomic limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models.smokehouse import (
    SmokehouseBatch,
    SmokehouseDeviceAssignment,
    SmokehouseLayer,
    SmokehousePrediction,
    SmokehouseReading,
)
from backend.app.services.smokehouse_service import (
    ALERT_LEVELS,
    MONITORING_STALE_AFTER,
    SmokehouseNotFoundError,
    SmokehouseServiceError,
    _monitoring_health,
)

# A validated operating range would look like:
#   {"temperature_c": (low, high), "humidity_pct": (low, high), "source": "<citation>"}
# None: no validated source is available, so no target values are used.
VALIDATED_OPERATING_RANGE: dict | None = None

GUIDANCE_NOTE = (
    "No validated temperature or humidity operating range is configured for this project, "
    "so recommendations never name target values. They are based on the models' predictions, "
    "their recent trend, data freshness and differences between layers."
)
ADVISORY_NOTE = (
    "Advisory only. Drying times are model estimates, not guarantees, and the fire-risk level is "
    "an experimental prediction. Nothing here controls the fire; the physical fire alarm remains independent."
)

# Change-detection sensitivities (not drying targets).
TREND_WINDOW = timedelta(minutes=60)
TREND_MIN_POINTS = 3
HUMIDITY_RISE_PCT = 10.0  # rise in %RH over the trend window worth mentioning
LAG_MIN_HOURS = 2.0  # a layer predicted to finish this much later ...
LAG_MIN_RATIO = 0.25  # ... and this much later relative to the earliest layer
HISTORY_PER_LAYER = 30
LAYER_CODES = ("L1", "L2", "L3")

SEVERITY_ORDER = {"critical": 0, "warning": 1, "advisory": 2, "info": 3}


@dataclass(frozen=True)
class LayerPoint:
    recorded_at: datetime
    temperature_c: float
    humidity_pct: float
    remaining_hours: float
    fire_risk: str


@dataclass(frozen=True)
class Recommendation:
    code: str
    severity: str  # critical | warning | advisory | info
    title: str
    message: str
    reasons: tuple[str, ...]


@dataclass
class LayerRecommendations:
    layer_code: str
    status: str  # ok | stale | no_data | inactive
    latest: LayerPoint | None
    age_minutes: float | None
    recommendations: list[Recommendation] = field(default_factory=list)


def _fmt_hours(hours: float) -> str:
    return f"{hours:.1f} h"


def derive_layer_recommendations(
    layer_code: str,
    points: list[LayerPoint],
    *,
    now: datetime,
    batch_active: bool,
    health_details: list[str],
    other_layers_remaining: dict[str, float],
    other_layers_elevated: bool = False,
) -> LayerRecommendations:
    """Pure rule set for one layer. `points` are oldest first.
    other_layers_elevated: another layer of the same smokehouse currently has a
    Warning/Critical prediction (the heat supply is shared)."""

    points = sorted(points, key=lambda p: p.recorded_at)
    latest = points[-1] if points else None
    age = (now - latest.recorded_at).total_seconds() / 60 if latest else None
    result = LayerRecommendations(layer_code, "ok", latest, age)
    recs = result.recommendations

    if not batch_active:
        result.status = "inactive"
        recs.append(Recommendation("batch_not_running", "info", "Batch is not running",
                                   "Recommendations are only made for running batches.", ("The batch is completed or cancelled.",)))
        return result

    if latest is None:
        result.status = "no_data"
        recs.append(Recommendation("no_data", "info", "No readings yet",
                                   "Recommendations start after this layer's first reading and prediction.",
                                   ("No stored reading for this layer.",)))
        return result

    stale = now - latest.recorded_at > MONITORING_STALE_AFTER
    elevated = latest.fire_risk in ALERT_LEVELS
    recent_alert = any(p.fire_risk in ALERT_LEVELS for p in points if p.recorded_at >= latest.recorded_at - TREND_WINDOW)

    # 1. Experimental fire risk (safety first; never "add heat").
    if latest.fire_risk == "Critical":
        recs.append(Recommendation(
            "fire_risk_critical", "critical", "Do not add fuel or increase heat",
            "The experimental model predicts Critical fire risk for this layer. Inspect the layer now and follow "
            "your smokehouse fire-safety procedure. The physical fire alarm, not this prediction, decides whether "
            "there is a fire.",
            (f"Latest prediction: Critical fire risk at {latest.temperature_c:.1f} °C, {latest.humidity_pct:.1f} % RH.",),
        ))
    elif latest.fire_risk == "Warning":
        recs.append(Recommendation(
            "fire_risk_warning", "warning", "Do not increase heat",
            "The experimental model predicts a fire-risk Warning for this layer. Keep the heat as it is or lower it "
            "according to your procedure, and inspect the layer if the warning persists or gets worse.",
            (f"Latest prediction: Warning at {latest.temperature_c:.1f} °C, {latest.humidity_pct:.1f} % RH.",),
        ))

    # 2. Data quality: stale or faulty readings block every heat-related suggestion.
    if stale:
        result.status = "stale"
        recs.append(Recommendation(
            "data_stale", "warning", "Readings are out of date",
            "Do not change the heat based on this screen until fresh readings arrive. Check the sensor and its "
            "connection, or enter a new manual reading.",
            (f"Latest reading is {age:.0f} min old (fresh readings are expected at least every "
             f"{int(MONITORING_STALE_AFTER.total_seconds() // 60)} min).",),
        ))
    for detail in health_details:
        recs.append(Recommendation("monitoring_problem", "warning", "Monitoring problem", detail,
                                   ("Reported by the smokehouse monitoring checks.",)))

    data_ok = not stale and not health_details
    # Advice that mentions the heat/smoke supply is only allowed when nothing in
    # the smokehouse is at elevated experimental risk and the data is fresh.
    heat_topic_ok = data_ok and not elevated and not recent_alert and not other_layers_elevated

    # 3. Model says the layer may already be dry.
    if latest.remaining_hours <= 0:
        recs.append(Recommendation(
            "check_dryness", "advisory", "Check whether the sheets are dry",
            "The drying-time model estimates no remaining drying time for this layer. Inspect the sheets with your "
            "usual method before deciding to remove them; do not rely on the model alone.",
            (f"Model estimate {latest.remaining_hours:.1f} h (shown as 0 h).",),
        ))

    window_start = latest.recorded_at - TREND_WINDOW
    window = [p for p in points if p.recorded_at >= window_start]
    earlier = window[0] if window else None  # oldest reading within the last hour
    has_trend = data_ok and earlier is not None and len(window) >= TREND_MIN_POINTS and earlier is not latest \
        and (latest.recorded_at - earlier.recorded_at) >= TREND_WINDOW - timedelta(minutes=15)

    # 4. Humidity rising in the layer (ventilation check; no target value).
    if has_trend and latest.humidity_pct - earlier.humidity_pct >= HUMIDITY_RISE_PCT:
        recs.append(Recommendation(
            "humidity_rising", "advisory", "Humidity is rising in this layer",
            "Check that the vents are open as usual and not blocked, and that sheets are not packed too closely.",
            (f"Humidity rose from {earlier.humidity_pct:.1f} % to {latest.humidity_pct:.1f} % between "
             f"{earlier.recorded_at:%H:%M} and {latest.recorded_at:%H:%M} UTC.",),
        ))

    # 5. Drying progress stalled (only when safe to talk about the heat supply).
    if has_trend and heat_topic_ok and latest.remaining_hours > 0 \
            and latest.remaining_hours >= earlier.remaining_hours:
        recs.append(Recommendation(
            "progress_stalled", "advisory", "Drying progress has slowed",
            "The predicted remaining drying time has not decreased over the last hour. Check that the smoke and "
            "heat supply, vents and sheet spacing are as usual for your smokehouse. Do not raise the temperature "
            "because of this alone.",
            (f"Predicted remaining time: {_fmt_hours(earlier.remaining_hours)} at {earlier.recorded_at:%H:%M} UTC, "
             f"{_fmt_hours(latest.remaining_hours)} at {latest.recorded_at:%H:%M} UTC.",
             "Experimental fire risk was Normal for every layer."),
        ))

    # 6. This layer is predicted to finish much later than another layer.
    if heat_topic_ok and latest.remaining_hours > 0 and other_layers_remaining:
        fastest_code, fastest = min(other_layers_remaining.items(), key=lambda item: item[1])
        gap = latest.remaining_hours - max(fastest, 0.0)
        if gap >= LAG_MIN_HOURS and gap >= LAG_MIN_RATIO * max(fastest, 1.0):
            recs.append(Recommendation(
                "layer_uneven", "advisory", "Drying is uneven between layers",
                f"This layer is predicted to need about {_fmt_hours(gap)} more than {fastest_code}. Check that heat "
                "and smoke reach this layer as evenly as the others (vents, sheet spacing, obstructions). "
                "Model estimates only; no change in drying time is guaranteed.",
                (f"Predicted remaining time: this layer {_fmt_hours(latest.remaining_hours)}, "
                 f"{fastest_code} {_fmt_hours(max(fastest, 0.0))}.",),
            ))

    # 7. Nothing to report.
    if not recs:
        recs.append(Recommendation(
            "steady", "info", "No issues found in the latest data",
            f"Predicted remaining drying time about {_fmt_hours(latest.remaining_hours)} (an estimate, not a "
            "guarantee). Continue your routine checks.",
            (f"Latest reading {latest.temperature_c:.1f} °C, {latest.humidity_pct:.1f} % RH, "
             f"fire risk {latest.fire_risk}, {age:.0f} min old.",),
        ))

    recs.sort(key=lambda r: SEVERITY_ORDER[r.severity])
    return result


# ------------------------------------------------------------------ loader


def get_batch_recommendations(db: Session, batch_code: str, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    try:
        batch = db.scalar(
            select(SmokehouseBatch)
            .options(
                selectinload(SmokehouseBatch.layers),
                selectinload(SmokehouseBatch.device_assignments).selectinload(SmokehouseDeviceAssignment.device),
            )
            .where(SmokehouseBatch.batch_code == batch_code)
        )
        if batch is None:
            raise SmokehouseNotFoundError("Batch not found.")

        points: dict[str, list[LayerPoint]] = {}
        for layer in batch.layers:
            rows = db.execute(
                select(
                    SmokehouseReading.recorded_at,
                    SmokehouseReading.temperature_c,
                    SmokehouseReading.humidity_pct,
                    SmokehousePrediction.remaining_drying_time_hours,
                    SmokehousePrediction.fire_risk_label,
                )
                .join(SmokehousePrediction, SmokehousePrediction.reading_id == SmokehouseReading.id)
                .where(SmokehouseReading.layer_id == layer.id)
                .order_by(SmokehouseReading.recorded_at.desc(), SmokehousePrediction.id.desc())
                .limit(HISTORY_PER_LAYER)
            ).all()
            points[layer.layer_code] = [LayerPoint(r[0], float(r[1]), float(r[2]), float(r[3]), r[4]) for r in reversed(rows)]

        batch_active = batch.status == "active"
        health = _monitoring_health(db, [batch], now) if batch_active else []
    except SQLAlchemyError as exc:
        raise SmokehouseServiceError("Database error while preparing recommendations.") from exc

    fresh_elevated = {
        code for code, pts in points.items()
        if pts and now - pts[-1].recorded_at <= MONITORING_STALE_AFTER and pts[-1].fire_risk in ALERT_LEVELS
    }
    fresh_remaining = {
        code: pts[-1].remaining_hours
        for code, pts in points.items()
        if pts and now - pts[-1].recorded_at <= MONITORING_STALE_AFTER
    }
    layers = []
    for code in LAYER_CODES:
        if code not in points:
            continue
        details = [h.detail for h in health if h.layer_code in (None, code)]
        layers.append(
            derive_layer_recommendations(
                code,
                points[code],
                now=now,
                batch_active=batch_active,
                health_details=details,
                other_layers_remaining={k: v for k, v in fresh_remaining.items() if k != code},
                other_layers_elevated=bool(fresh_elevated - {code}),
            )
        )
    return {
        "batch_code": batch.batch_code,
        "smokehouse_id": batch.smokehouse_id,
        "generated_at": now,
        "guidance_note": GUIDANCE_NOTE if VALIDATED_OPERATING_RANGE is None else f"Operating range source: {VALIDATED_OPERATING_RANGE.get('source')}",
        "advisory_note": ADVISORY_NOTE,
        "layers": layers,
    }
