from __future__ import annotations

import hashlib
import logging
import re
import hmac
import secrets
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from datetime import datetime, timedelta, timezone

from typing import Sequence

import numpy as np

import pandas as pd

from sqlalchemy import case, delete, func, select

from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from sqlalchemy.orm import Session, selectinload

from backend.app.database.models import (

    SmokehouseBatch,

    SmokehouseLayer,

    SmokehousePrediction,

    SmokehouseReading,

)

from backend.app.database.models.smokehouse import (
    SmokehouseDevice,
    SmokehouseDeviceAssignment,
    SmokehouseDeviceSensor,
    SmokehouseMeasurement,
    SmokehouseTelemetryMessage,
)

from backend.app.ml.component_3_smokehouse.feature_builder import (

    FeatureBuildError,

    HistoricalReading,

    build_feature_row,

)

from backend.app.ml.component_3_smokehouse.model_loader import (

    ModelLoadError,

    get_models,

)

from backend.app.schemas.smokehouse import (

    SmokehouseBatchCreate,

    SmokehouseBatchStatusUpdate,

    SmokehouseReadingCreate,

)

# ============================================================

# SERVICE EXCEPTIONS

# ============================================================


class SmokehouseServiceError(RuntimeError):

    """

    Base exception for Component 3 backend service failures.

    """


class SmokehouseNotFoundError(SmokehouseServiceError):

    """

    Raised when a requested smokehouse resource does not exist.

    """


class SmokehouseConflictError(SmokehouseServiceError):

    """

    Raised when an operation conflicts with existing data.

    """


class SmokehouseValidationError(SmokehouseServiceError):

    """

    Raised when client-supplied data is structurally valid at

    the API schema level but cannot be used to build the

    finalized runtime feature row.

    Examples include temporal/history inconsistencies detected

    by the feature builder.

    This is different from internal model-loading, inference,

    or database failures.

    """

# ============================================================
# FIRE-RISK STATUS GUIDANCE
# ============================================================


def build_fire_risk_guidance(
    fire_risk_label: str,
) -> str:
    """
    Convert the finalized classifier label into a simple
    operator-facing status message.

    IMPORTANT:

    This is NOT the final Add Fire / Hold Fire / Reduce Fire
    decision engine.

    No temperature, humidity, probability, or drying-time
    thresholds are invented here.

    The message only explains the already-produced ML class.
    """

    guidance_by_label = {
        "Normal": (
            "Normal fire-risk condition. "
            "Continue monitoring smokehouse conditions."
        ),
        "Warning": (
            "Warning fire-risk condition. "
            "Check smokehouse conditions before making any "
            "fire-management adjustment."
        ),
        "Critical": (
            "Critical fire-risk condition. "
            "Immediate operator inspection of smokehouse "
            "conditions is required."
        ),
    }

    try:
        return guidance_by_label[fire_risk_label]
    except KeyError as exc:
        raise SmokehouseServiceError(
            "Cannot generate guidance for an unknown "
            "fire-risk label."
        ) from exc


# ============================================================
# ML INFERENCE RESULT
# ============================================================

@dataclass(frozen=True)
class SmokehouseInferenceResult:

    """

    Final runtime prediction result produced by Component 3.

    """

    remaining_drying_time_hours: float

    fire_risk_label: str

    normal_probability: float

    warning_probability: float

    critical_probability: float

    missing_numeric_features: tuple[str, ...]

    historical_reading_count: int

    regression_model_version: str

    classification_model_version: str

    guidance: str

    feature_row: pd.DataFrame

# ============================================================

# SAVED READING + PREDICTION RESULT

# ============================================================


@dataclass(frozen=True)
class SmokehouseReadingPredictionResult:

    """

    Database result after a sensor reading and its prediction

    are successfully persisted.

    """

    reading: SmokehouseReading

    prediction: SmokehousePrediction

    inference: SmokehouseInferenceResult

# ============================================================

# DATABASE — CREATE BATCH

# ============================================================


def create_smokehouse_batch(

    db: Session,

    request: SmokehouseBatchCreate,

) -> SmokehouseBatch:
    """

    Create one smokehouse drying batch together with its

    three configured layers.

    """

    batch_code = request.batch_code.strip()

    smokehouse_id = request.smokehouse_id.strip()

    # --------------------------------------------------------

    # Check duplicate batch code

    # --------------------------------------------------------

    try:

        existing = db.scalar(

            select(

                SmokehouseBatch

            ).where(

                SmokehouseBatch.batch_code

                == batch_code

            )

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while checking batch code."

        ) from exc

    if existing is not None:

        raise SmokehouseConflictError(

            f"Batch code '{batch_code}' already exists."

        )

    # --------------------------------------------------------

    # Resolve start time

    # --------------------------------------------------------

    started_at = (

        request.started_at

        if request.started_at is not None

        else datetime.now(timezone.utc)

    )

    # --------------------------------------------------------

    # Construct batch and layers

    # --------------------------------------------------------

    batch = SmokehouseBatch(

        batch_code=batch_code,

        smokehouse_id=smokehouse_id,

        started_at=started_at,

        status="active",

        reading_mode=request.reading_mode,

    )

    batch.layers = [

        SmokehouseLayer(

            layer_code=layer.layer_code,

            number_of_sheets=(

                layer.number_of_sheets

            ),

            layer_area_m2=(

                layer.layer_area_m2

            ),

        )

        for layer in request.layers

    ]
    # --------------------------------------------------------
    # Optional smokehouse measurement (server-calculated volume)
    # --------------------------------------------------------

    measurement = (
        build_smokehouse_measurement(smokehouse_id, request.measurement)
        if request.measurement is not None
        else None
    )


    # --------------------------------------------------------

    # Save

    # --------------------------------------------------------

    try:

        if measurement is not None:

            db.add(measurement)

            db.flush()

            batch.measurement_id = measurement.id

        db.add(batch)

        db.commit()

    except IntegrityError as exc:

        db.rollback()

        raise SmokehouseConflictError(

            "Smokehouse batch could not be created because "

            "the data conflicts with an existing database record."

        ) from exc

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError(

            "Database error while creating smokehouse batch."

        ) from exc

    # --------------------------------------------------------

    # Read back with layers

    # --------------------------------------------------------

    try:

        saved = db.scalar(

            select(

                SmokehouseBatch

            )

            .options(

                selectinload(SmokehouseBatch.layers),
                selectinload(SmokehouseBatch.measurement),
                selectinload(SmokehouseBatch.device_assignments)

            )

            .where(

                SmokehouseBatch.id

                == batch.id

            )

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while reading the newly created batch."

        ) from exc

    if saved is None:

        raise SmokehouseServiceError(

            "Batch was committed but could not be read back."

        )

    return saved

# ============================================================

# DATABASE — GET BATCH BY CODE

# ============================================================


def get_smokehouse_batch_by_code(

    db: Session,

    batch_code: str,

) -> SmokehouseBatch:
    """

    Retrieve one batch and its three layers.

    """

    normalized_batch_code = str(

        batch_code

    ).strip()

    if not normalized_batch_code:

        raise SmokehouseServiceError(

            "batch_code must not be empty."

        )

    try:

        batch = db.scalar(

            select(

                SmokehouseBatch

            )

            .options(

                selectinload(SmokehouseBatch.layers),
                selectinload(SmokehouseBatch.measurement),
                selectinload(SmokehouseBatch.device_assignments)

            )

            .where(

                SmokehouseBatch.batch_code

                == normalized_batch_code

            )

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving smokehouse batch."

        ) from exc

    if batch is None:

        raise SmokehouseNotFoundError(

            f"Batch '{normalized_batch_code}' was not found."

        )

    return batch


def list_batches_by_smokehouse(

    db: Session,

    smokehouse_id: str,

) -> list[SmokehouseBatch]:
    """

    Retrieve every drying batch recorded for one smokehouse_id,
    most recently started first.

    This is a listing query, not a lookup by primary identifier:
    an empty result means the smokehouse_id has no recorded
    batches yet, not that something went wrong.

    """

    normalized_smokehouse_id = str(

        smokehouse_id

    ).strip()

    if not normalized_smokehouse_id:

        raise SmokehouseServiceError(

            "smokehouse_id must not be empty."

        )

    try:

        batches = db.scalars(

            select(

                SmokehouseBatch

            )

            .where(

                SmokehouseBatch.smokehouse_id

                == normalized_smokehouse_id

            )

            .order_by(

                SmokehouseBatch.started_at.desc()

            )

        ).all()

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while listing smokehouse batches."

        ) from exc

    return list(batches)


# ============================================================

# DASHBOARD: ALL BATCHES WITH THEIR LATEST STORED STATE

# ============================================================

# ============================================================

# DEVICE CREDENTIAL HELPERS (not yet used by any route)

# ============================================================
#
# For future ESP32 enrollment and authentication once migration
# d3c7f1a9b2e4 is applied. Tokens are 256-bit random secrets shown to
# the installer exactly once; only the SHA-256 hash is stored
# (smokehouse_devices.token_hash). A fast hash is appropriate because
# the token is high-entropy random data, not a human password. Never
# log a token.

DEVICE_TOKEN_BYTES = 32

MIN_DEVICE_TOKEN_LENGTH = 32


def generate_device_token() -> str:
    """Return a new random device token (URL-safe, 256 bits)."""

    return secrets.token_urlsafe(DEVICE_TOKEN_BYTES)


def hash_device_token(token: str) -> str:
    """Return the hex SHA-256 hash stored for a device token."""

    if not isinstance(token, str) or len(token) < MIN_DEVICE_TOKEN_LENGTH:

        raise SmokehouseValidationError("Device token is malformed.")

    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_device_token(token: str, stored_hash: str | None) -> bool:
    """Constant-time check of a presented token against its stored hash."""

    if not stored_hash:

        return False

    try:

        presented_hash = hash_device_token(token)

    except SmokehouseValidationError:

        return False

    return hmac.compare_digest(presented_hash, stored_hash)


# ============================================================

# SMOKEHOUSE MEASUREMENTS

# ============================================================

VOLUME_QUANTUM = Decimal("0.001")


def compute_smokehouse_volume(
    roof_shape: str,
    length_m: Decimal,
    width_m: Decimal,
    wall_height_m: Decimal,
    ridge_height_m: Decimal | None,
) -> Decimal:
    """
    Internal volume in m3, rounded half-up to 0.001 m3 (database policy).

        flat:  length * width * wall_height
        gable: length * width * wall_height
               + 0.5 * length * width * (ridge_height - wall_height)

    Inputs must already be rounded to 1 mm, as stored.
    """

    base = length_m * width_m * wall_height_m

    if roof_shape == "flat":

        if ridge_height_m is not None:

            raise SmokehouseValidationError("A flat roof must not have a ridge height.")

        volume = base

    elif roof_shape == "gable":

        if ridge_height_m is None or ridge_height_m <= wall_height_m:

            raise SmokehouseValidationError(
                "A gable roof needs a ridge height greater than the wall height."
            )

        volume = base + Decimal("0.5") * length_m * width_m * (ridge_height_m - wall_height_m)

    else:

        raise SmokehouseValidationError("roof_shape must be 'flat' or 'gable'.")

    return volume.quantize(VOLUME_QUANTUM, rounding=ROUND_HALF_UP)


def build_smokehouse_measurement(
    smokehouse_id: str,
    request,
) -> SmokehouseMeasurement:
    """
    Unsaved measurement row for a batch. Always user-entered and
    unverified; the client cannot supply volume or verification.
    """

    measured_at = (
        request.measured_at
        if request.measured_at is not None
        else datetime.now(timezone.utc)
    )

    if measured_at > datetime.now(timezone.utc) + MAX_FUTURE_CLOCK_SKEW:

        raise SmokehouseValidationError("measured_at must not be in the future.")

    return SmokehouseMeasurement(
        smokehouse_id=smokehouse_id,
        roof_shape=request.roof_shape,
        length_m=request.length_m,
        width_m=request.width_m,
        wall_height_m=request.wall_height_m,
        ridge_height_m=request.ridge_height_m,
        volume_m3=compute_smokehouse_volume(
            request.roof_shape,
            request.length_m,
            request.width_m,
            request.wall_height_m,
            request.ridge_height_m,
        ),
        unit="m",
        measurement_source="user_entered",
        verification_status="unverified",
        measured_at=measured_at,
    )


# ============================================================

# DEVICE FOUNDATION (internal; NOT routed)

# ============================================================
#
# No route exposes these yet: device enrolment and assignment need
# administrator authentication, which the application does not have.


def issue_device_credential(device: SmokehouseDevice) -> str:
    """
    Issue a new credential for a device object: store only its hash and
    return the plaintext token, to be shown to an authorised installer
    exactly once. Does not commit.
    """

    token = generate_device_token()

    device.token_hash = hash_device_token(token)

    device.token_issued_at = datetime.now(timezone.utc)

    device.token_revoked_at = None

    return token


def revoke_device_credential(device: SmokehouseDevice) -> None:
    """Revoke a device's credential. Does not commit."""

    device.status = "revoked"

    if device.token_issued_at is not None and device.token_revoked_at is None:

        device.token_revoked_at = max(datetime.now(timezone.utc), device.token_issued_at)


def validate_device_assignment(
    device: SmokehouseDevice,
    batch: SmokehouseBatch,
    device_has_open_assignment: bool,
) -> None:
    """
    Readiness rules for assigning a device to a batch. The database's
    partial unique indexes remain the final guard against races.
    """

    if device.status != "active" or device.token_hash is None or device.token_revoked_at is not None:

        raise SmokehouseConflictError("Device is not active with a valid credential.")

    if device.provisioning_status != "provisioned":

        raise SmokehouseConflictError("Device has not been provisioned.")

    if batch.status != "active":

        raise SmokehouseConflictError("Batch is not active.")

    if batch.reading_mode != "automatic":

        raise SmokehouseConflictError("Only automatic batches can be assigned a device.")

    if device_has_open_assignment:

        raise SmokehouseConflictError("Device is already assigned to another running batch.")

    if batch.open_device_assignment is not None:

        raise SmokehouseConflictError("Batch already has an assigned device.")


def assign_device_to_batch(
    db: Session,
    device: SmokehouseDevice,
    batch: SmokehouseBatch,
) -> SmokehouseDeviceAssignment:
    """
    Create an open assignment (internal; not routed). Concurrent
    conflicts surface as IntegrityError from the partial unique
    indexes and are reported as conflicts.
    """

    try:

        device_open = db.scalar(
            select(SmokehouseDeviceAssignment.id).where(
                SmokehouseDeviceAssignment.device_id == device.id,
                SmokehouseDeviceAssignment.released_at.is_(None),
            )
        ) is not None

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while checking device assignment.") from exc

    validate_device_assignment(device, batch, device_open)

    assignment = SmokehouseDeviceAssignment(device_id=device.id, batch_id=batch.id)

    try:

        db.add(assignment)

        db.commit()

    except IntegrityError as exc:

        db.rollback()

        raise SmokehouseConflictError("Device or batch already has an open assignment.") from exc

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError("Database error while assigning device.") from exc

    return assignment


DASHBOARD_STATUSES = ("active", "completed", "cancelled")

# Largest allowed lead of a reading timestamp over server time.
MAX_FUTURE_CLOCK_SKEW = timedelta(minutes=5)


@dataclass(frozen=True)
class SmokehouseDashboardPredictionResult:

    layer_code: str
    predicted_at: datetime
    reading_recorded_at: datetime
    remaining_drying_time_hours: float
    fire_risk_label: str


@dataclass(frozen=True)
class SmokehouseDashboardReadingResult:

    layer_code: str
    recorded_at: datetime
    temperature_c: float
    humidity_pct: float
    source: str


@dataclass(frozen=True)
class SmokehouseDashboardBatchResult:
    """
    Read-only dashboard view of one batch. Every value comes from
    stored rows; nothing is estimated or filled in.
    """

    batch_code: str
    smokehouse_id: str
    status: str
    started_at: datetime
    ended_at: datetime | None
    layer_count: int
    total_sheets: int
    reading_count: int
    reading_sources: tuple[str, ...]
    last_reading_at: datetime | None
    latest_prediction: SmokehouseDashboardPredictionResult | None
    latest_reading: SmokehouseDashboardReadingResult | None = None
    reading_mode: str = "manual"


def list_dashboard_batches(

    db: Session,

    status: str | None = None,

) -> list[SmokehouseDashboardBatchResult]:
    """
    List every batch (optionally filtered by status) with its
    stored reading count, reading sources, last reading time and
    most recent stored prediction across all layers.

    Running batches come first, then most recently started.
    Batches are fully isolated: every aggregate is grouped by
    batch id, so readings and predictions never cross batches.
    """

    if status is not None and status not in DASHBOARD_STATUSES:

        raise SmokehouseValidationError(

            f"status must be one of {', '.join(DASHBOARD_STATUSES)}."

        )

    try:

        batch_query = (

            select(SmokehouseBatch)

            .options(selectinload(SmokehouseBatch.layers))

            .order_by(

                case((SmokehouseBatch.status == "active", 0), else_=1),

                SmokehouseBatch.started_at.desc(),

            )

        )

        if status is not None:

            batch_query = batch_query.where(SmokehouseBatch.status == status)

        batches = list(db.scalars(batch_query).all())

        if not batches:

            return []

        batch_ids = [batch.id for batch in batches]

        stats = {

            row.batch_id: row

            for row in db.execute(

                select(

                    SmokehouseLayer.batch_id,

                    func.count(SmokehouseReading.id).label("reading_count"),

                    func.max(SmokehouseReading.recorded_at).label("last_reading_at"),

                )

                .join(SmokehouseReading, SmokehouseReading.layer_id == SmokehouseLayer.id)

                .where(SmokehouseLayer.batch_id.in_(batch_ids))

                .group_by(SmokehouseLayer.batch_id)

            ).all()

        }

        sources: dict[int, set[str]] = {}

        for batch_id, source in db.execute(

            select(SmokehouseLayer.batch_id, SmokehouseReading.source)

            .join(SmokehouseReading, SmokehouseReading.layer_id == SmokehouseLayer.id)

            .where(SmokehouseLayer.batch_id.in_(batch_ids))

            .distinct()

        ).all():

            sources.setdefault(batch_id, set()).add(source)

        ranked = (

            select(

                SmokehouseLayer.batch_id.label("batch_id"),

                SmokehouseLayer.layer_code.label("layer_code"),

                SmokehouseReading.recorded_at.label("recorded_at"),

                SmokehousePrediction.predicted_at.label("predicted_at"),

                SmokehousePrediction.remaining_drying_time_hours.label("remaining_hours"),

                SmokehousePrediction.fire_risk_label.label("fire_risk_label"),

                func.row_number()

                .over(

                    partition_by=SmokehouseLayer.batch_id,

                    order_by=(

                        SmokehouseReading.recorded_at.desc(),

                        SmokehousePrediction.predicted_at.desc(),

                        SmokehousePrediction.id.desc(),

                    ),

                )

                .label("rank"),

            )

            .join(SmokehouseReading, SmokehouseReading.layer_id == SmokehouseLayer.id)

            .join(SmokehousePrediction, SmokehousePrediction.reading_id == SmokehouseReading.id)

            .where(SmokehouseLayer.batch_id.in_(batch_ids))

            .subquery()

        )

        latest = {

            row.batch_id: row

            for row in db.execute(select(ranked).where(ranked.c.rank == 1)).all()

        }

        # Most recent stored reading per batch (any layer), whether or
        # not a prediction exists for it.
        ranked_readings = (

            select(

                SmokehouseLayer.batch_id.label("batch_id"),

                SmokehouseLayer.layer_code.label("layer_code"),

                SmokehouseReading.recorded_at.label("recorded_at"),

                SmokehouseReading.temperature_c.label("temperature_c"),

                SmokehouseReading.humidity_pct.label("humidity_pct"),

                SmokehouseReading.source.label("source"),

                func.row_number()

                .over(

                    partition_by=SmokehouseLayer.batch_id,

                    order_by=(

                        SmokehouseReading.recorded_at.desc(),

                        SmokehouseReading.id.desc(),

                    ),

                )

                .label("rank"),

            )

            .join(SmokehouseReading, SmokehouseReading.layer_id == SmokehouseLayer.id)

            .where(SmokehouseLayer.batch_id.in_(batch_ids))

            .subquery()

        )

        latest_readings = {

            row.batch_id: row

            for row in db.execute(

                select(ranked_readings).where(ranked_readings.c.rank == 1)

            ).all()

        }

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while listing dashboard batches."

        ) from exc

    results: list[SmokehouseDashboardBatchResult] = []

    for batch in batches:

        stat = stats.get(batch.id)

        prediction_row = latest.get(batch.id)

        reading_row = latest_readings.get(batch.id)

        results.append(

            SmokehouseDashboardBatchResult(

                batch_code=batch.batch_code,

                smokehouse_id=batch.smokehouse_id,

                status=batch.status,

                reading_mode=batch.reading_mode,

                started_at=batch.started_at,

                ended_at=batch.ended_at,

                layer_count=len(batch.layers),

                total_sheets=sum(layer.number_of_sheets for layer in batch.layers),

                reading_count=int(stat.reading_count) if stat else 0,

                reading_sources=tuple(sorted(sources.get(batch.id, set()))),

                last_reading_at=stat.last_reading_at if stat else None,

                latest_prediction=(

                    SmokehouseDashboardPredictionResult(

                        layer_code=prediction_row.layer_code,

                        predicted_at=prediction_row.predicted_at,

                        reading_recorded_at=prediction_row.recorded_at,

                        remaining_drying_time_hours=float(prediction_row.remaining_hours),

                        fire_risk_label=prediction_row.fire_risk_label,

                    )

                    if prediction_row is not None

                    else None

                ),

                latest_reading=(

                    SmokehouseDashboardReadingResult(

                        layer_code=reading_row.layer_code,

                        recorded_at=reading_row.recorded_at,

                        temperature_c=float(reading_row.temperature_c),

                        humidity_pct=float(reading_row.humidity_pct),

                        source=reading_row.source,

                    )

                    if reading_row is not None

                    else None

                ),

            )

        )

    return results

# ============================================================

# ML INFERENCE

# ============================================================


def predict_smokehouse_state(

    *,

    smokehouse_id: str,

    layer_id: str,

    temperature_c: float,

    humidity_pct: float,

    recorded_at: datetime,

    batch_started_at: datetime,

    number_of_sheets: int,

    layer_area_m2: float,

    history: Sequence[HistoricalReading],

    smokehouse_volume_m3: float | None = None,

    rain_condition: str | None = None,

) -> SmokehouseInferenceResult:
    """

    Run the complete finalized Component 3 inference workflow.

    Raw/current inputs

            +

    historical readings

            ↓

    exact 19-feature row (incl. Month, optional Rain_Level)

            ↓

    drying-time regression

            +

    ordinal fire-risk classifier

    """

    # ========================================================

    # 1. BUILD EXACT MODEL FEATURES

    # ========================================================

    try:

        feature_result = build_feature_row(

            smokehouse_id=smokehouse_id,

            layer_id=layer_id,

            temperature_c=temperature_c,

            humidity_pct=humidity_pct,

            recorded_at=recorded_at,

            batch_started_at=batch_started_at,

            number_of_sheets=number_of_sheets,

            layer_area_m2=layer_area_m2,

            history=history,

            smokehouse_volume_m3=smokehouse_volume_m3,

            rain_condition=rain_condition,

        )

    except FeatureBuildError as exc:

        raise SmokehouseValidationError(

            f"Feature construction failed: {exc}"

        ) from exc

    X = feature_result.features

    # ========================================================

    # 2. LOAD FINALIZED MODELS

    # ========================================================

    try:

        models = get_models()

    except ModelLoadError as exc:

        raise SmokehouseServiceError(

            "Finalized Component 3 models could not be loaded."

        ) from exc

    # ========================================================

    # 3. REGRESSION

    # ========================================================

    try:

        drying_prediction = (

            models.drying_time.predict(X)

        )

    except Exception as exc:

        raise SmokehouseServiceError(

            "Drying-time prediction failed."

        ) from exc

    if len(drying_prediction) != 1:

        raise SmokehouseServiceError(

            "Unexpected drying-time prediction shape."

        )

    remaining_drying_time_hours = float(

        drying_prediction[0]

    )

    if not np.isfinite(

        remaining_drying_time_hours

    ):

        raise SmokehouseServiceError(

            "Drying-time model returned a non-finite value."

        )

    # IMPORTANT:

    #

    # Preserve the finalized model's raw regression output.

    # Do not silently clamp negative values here.

    # ========================================================

    # 4. FIRE-RISK CLASSIFICATION

    # ========================================================

    try:

        fire_labels = (

            models.fire_risk.predict(X)

        )

        fire_probabilities = (

            models.fire_risk.predict_proba(X)

        )

    except Exception as exc:

        raise SmokehouseServiceError(

            "Fire-risk prediction failed."

        ) from exc

    if len(fire_labels) != 1:

        raise SmokehouseServiceError(

            "Unexpected fire-risk prediction shape."

        )

    if fire_probabilities.shape != (

        1,

        3,

    ):

        raise SmokehouseServiceError(

            "Unexpected fire-risk probability shape."

        )

    fire_risk_label = str(

        fire_labels[0]

    )

    allowed_labels = {

        "Normal",

        "Warning",

        "Critical",

    }

    if fire_risk_label not in allowed_labels:

        raise SmokehouseServiceError(

            "Fire-risk model returned an unknown label."

        )

    guidance = build_fire_risk_guidance(
        fire_risk_label
    )

    normal_probability = float(

        fire_probabilities[0][0]

    )

    warning_probability = float(

        fire_probabilities[0][1]

    )

    critical_probability = float(

        fire_probabilities[0][2]

    )

    probabilities = np.array(

        [

            normal_probability,

            warning_probability,

            critical_probability,

        ],

        dtype=float,

    )

    if not np.all(

        np.isfinite(

            probabilities

        )

    ):

        raise SmokehouseServiceError(

            "Fire-risk model returned non-finite probabilities."

        )

    if (

        np.any(probabilities < 0)

        or np.any(probabilities > 1)

    ):

        raise SmokehouseServiceError(

            "Fire-risk probabilities are outside [0, 1]."

        )

    if not np.isclose(

        float(probabilities.sum()),

        1.0,

        atol=1e-6,

    ):

        raise SmokehouseServiceError(

            "Fire-risk probabilities do not sum to 1."

        )

    # ========================================================

    # 5. RETURN RESULT

    # ========================================================

    return SmokehouseInferenceResult(

        remaining_drying_time_hours=(

            remaining_drying_time_hours

        ),

        fire_risk_label=(

            fire_risk_label

        ),

        normal_probability=(

            normal_probability

        ),

        warning_probability=(

            warning_probability

        ),

        critical_probability=(

            critical_probability

        ),

        missing_numeric_features=(

            feature_result.missing_numeric_features

        ),

        historical_reading_count=(

            feature_result.historical_reading_count

        ),

        regression_model_version=(

            models.metadata.regression_model_version

        ),

        classification_model_version=(

            models.metadata.classification_model_version

        ),

        guidance=guidance,

        feature_row=X.copy(),

    )

# ============================================================

# DATABASE — CREATE READING + RUN + SAVE PREDICTION

# ============================================================


def create_reading_and_prediction(

    db: Session,

    request: SmokehouseReadingCreate,

    *,

    device_id: int | None = None,

    commit: bool = True,

) -> SmokehouseReadingPredictionResult:
    """

    Store one new layer reading and automatically generate the

    finalized Component 3 ML prediction.

    Runtime sequence:

        1. Find batch

        2. Find layer

        3. Resolve current reading timestamp

        4. Check duplicate timestamp

        5. Reject stale/out-of-order reading

        6. Load ONLY previous readings

        7. Build exact finalized ML features

        8. Run both finalized models

        9. Save current reading

        10. Save prediction

    The current reading is NOT included inside its own history.

    No future observations are used.

    """

    batch_code = request.batch_code.strip()

    layer_code = str(request.layer_code).strip()

    # ========================================================

    # 1. FIND BATCH + LAYERS

    # ========================================================

    try:

        batch = db.scalar(

            select(

                SmokehouseBatch

            )

            .options(

                selectinload(

                    SmokehouseBatch.layers

                ),

                selectinload(

                    SmokehouseBatch.measurement

                ),

            )

            .where(

                SmokehouseBatch.batch_code

                == batch_code

            )

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving smokehouse batch."

        ) from exc

    if batch is None:

        raise SmokehouseNotFoundError(

            f"Batch '{batch_code}' was not found."

        )

    if batch.status != "active":

        raise SmokehouseConflictError(

            f"Batch '{batch_code}' is not active."

        )

    # ========================================================

    # 2. FIND REQUESTED LAYER

    # ========================================================

    layer = next(

        (

            item

            for item in batch.layers

            if item.layer_code == layer_code

        ),

        None,

    )

    if layer is None:

        raise SmokehouseNotFoundError(

            f"Layer '{layer_code}' was not found "

            f"for batch '{batch_code}'."

        )

    # ========================================================

    # 3. RESOLVE READING TIMESTAMP

    # ========================================================

    recorded_at = (

        request.recorded_at

        if request.recorded_at is not None

        else datetime.now(timezone.utc)

    )

    # A future timestamp would become the layer's "latest" reading
    # and cause every later genuine reading to be rejected as
    # out-of-order, so it is refused before anything is stored.
    # A small allowance covers ordinary device clock drift.

    if recorded_at > datetime.now(timezone.utc) + MAX_FUTURE_CLOCK_SKEW:

        raise SmokehouseValidationError(

            "recorded_at is in the future. Check the device or phone "

            "clock; readings must not be timestamped ahead of the "

            "server time."

        )

    # ========================================================

    # 4. CHECK DUPLICATE LAYER + TIMESTAMP

    # ========================================================

    try:

        existing_reading = db.scalar(

            select(

                SmokehouseReading

            ).where(

                SmokehouseReading.layer_id

                == layer.id,

                SmokehouseReading.recorded_at

                == recorded_at,

            )

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while checking sensor reading."

        ) from exc

    if existing_reading is not None:

        raise SmokehouseConflictError(

            "A reading already exists for "

            f"{batch_code}/{layer_code} "

            f"at {recorded_at.isoformat()}."

        )

    # ========================================================

    # 5. REJECT STALE / OUT-OF-ORDER READINGS

    # ========================================================

    #

    # Runtime readings are append-only per layer.

    #

    # Example:

    #

    #     existing:

    #         00:10

    #         00:30

    #

    #     incoming:

    #         00:20  -> reject

    #

    # Accepting 00:20 after the 00:30 prediction already

    # exists would make the stored temporal history

    # inconsistent because that 00:30 prediction was created

    # without knowledge of the late 00:20 observation.

    #

    # Ordering is checked independently for each layer.

    try:

        latest_existing_reading = db.scalar(

            select(

                SmokehouseReading

            )

            .where(

                SmokehouseReading.layer_id

                == layer.id

            )

            .order_by(

                SmokehouseReading.recorded_at.desc(),

                SmokehouseReading.id.desc(),

            )

            .limit(1)

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while checking the latest "

            "smokehouse reading."

        ) from exc

    if (

        latest_existing_reading is not None

        and recorded_at

        < latest_existing_reading.recorded_at

    ):

        raise SmokehouseConflictError(

            "Reading timestamp is older than the latest "

            f"stored reading for layer '{layer_code}'. "

            "Readings must be submitted in chronological "

            "order for each layer."

        )

    # ========================================================

    # 6. LOAD STRICTLY EARLIER READINGS

    # ========================================================

    try:

        historical_rows = db.scalars(

            select(

                SmokehouseReading

            )

            .where(

                SmokehouseReading.layer_id

                == layer.id,

                SmokehouseReading.recorded_at

                < recorded_at,

            )

            .order_by(

                SmokehouseReading.recorded_at.asc()

            )

        ).all()

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while loading historical readings."

        ) from exc

    history = [

        HistoricalReading(

            recorded_at=row.recorded_at,

            temperature_c=row.temperature_c,

            humidity_pct=row.humidity_pct,

        )

        for row in historical_rows

    ]

    # ========================================================

    # 7. RUN FINALIZED ML WORKFLOW

    # ========================================================

    inference = predict_smokehouse_state(

        smokehouse_id=batch.smokehouse_id,

        layer_id=layer.layer_code,

        temperature_c=request.temperature_c,

        humidity_pct=request.humidity_pct,

        recorded_at=recorded_at,

        batch_started_at=batch.started_at,

        number_of_sheets=layer.number_of_sheets,

        layer_area_m2=layer.layer_area_m2,

        history=history,

        smokehouse_volume_m3=(

            float(batch.measurement.volume_m3)

            if batch.measurement is not None

            else None

        ),

        rain_condition=request.rain_condition,

    )

    # ========================================================

    # 8. CREATE READING ORM OBJECT

    # ========================================================

    reading = SmokehouseReading(

        layer_id=layer.id,

        recorded_at=recorded_at,

        temperature_c=request.temperature_c,

        humidity_pct=request.humidity_pct,

        source=request.source,

        rain_condition=request.rain_condition,

        # Internal only: set by the authenticated device path, never
        # taken from a public request.
        device_id=device_id,
    )

    # ========================================================

    # 9. SAVE READING + PREDICTION IN ONE TRANSACTION

    # ========================================================

    def _build_prediction() -> SmokehousePrediction:

        return SmokehousePrediction(
            reading_id=reading.id,
            predicted_at=datetime.now(timezone.utc),
            remaining_drying_time_hours=inference.remaining_drying_time_hours,
            fire_risk_label=inference.fire_risk_label,
            normal_probability=inference.normal_probability,
            warning_probability=inference.warning_probability,
            critical_probability=inference.critical_probability,
            regression_model_version=inference.regression_model_version,
            classification_model_version=inference.classification_model_version,
            guidance=inference.guidance,
        )

    if not commit:

        # Caller-owned unit of work (device telemetry): reading and
        # prediction are flushed inside a SAVEPOINT, so a failure
        # undoes only this reading and leaves the caller's
        # transaction usable. The caller commits.
        try:

            with db.begin_nested():

                db.add(reading)

                db.flush()

                prediction = _build_prediction()

                db.add(prediction)

                db.flush()

        except IntegrityError as exc:

            raise SmokehouseConflictError(
                "The sensor reading or prediction conflicts "
                "with an existing database record."
            ) from exc

        except SQLAlchemyError as exc:

            raise SmokehouseServiceError(
                "Database error while saving the reading "
                "and prediction."
            ) from exc

        return SmokehouseReadingPredictionResult(
            reading=reading,
            prediction=prediction,
            inference=inference,
        )

    try:
        db.add(reading)
        # Flush gives us reading.id without committing yet.
        db.flush()
        prediction = _build_prediction()
        db.add(prediction)
        db.commit()
        db.refresh(reading)
        db.refresh(prediction)
    except IntegrityError as exc:
        db.rollback()
        raise SmokehouseConflictError(
            "The sensor reading or prediction conflicts "
            "with an existing database record."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise SmokehouseServiceError(
            "Database error while saving the reading "
            "and prediction."
        ) from exc

    # ========================================================

    # 10. RETURN COMPLETE SAVED RESULT

    # ========================================================

    return SmokehouseReadingPredictionResult(

        reading=reading,

        prediction=prediction,

        inference=inference,

    )

# ============================================================

# LATEST / HISTORY RESULT OBJECTS

# ============================================================


@dataclass(frozen=True)
class SmokehouseLatestStatusResult:

    """

    Latest persisted reading and prediction for one layer.

    """

    batch_code: str

    smokehouse_id: str

    layer_code: str

    latest_reading: SmokehouseReading

    latest_prediction: SmokehousePrediction | None


@dataclass(frozen=True)
class SmokehouseHistoryItemResult:

    """

    One stored reading together with its latest persisted

    prediction.

    """

    reading: SmokehouseReading

    prediction: SmokehousePrediction | None


@dataclass(frozen=True)
class SmokehouseLayerHistoryResult:

    """

    Complete stored history for one layer in one batch.

    """

    batch_code: str

    smokehouse_id: str

    layer_code: str

    items: tuple[

        SmokehouseHistoryItemResult,

        ...,

    ]

# ============================================================

# INTERNAL — FIND LAYER

# ============================================================


def _find_batch_layer(

    batch: SmokehouseBatch,

    layer_code: str,

) -> SmokehouseLayer:
    """

    Find one configured layer inside a loaded batch.

    """

    normalized_layer_code = str(

        layer_code

    ).strip()

    if normalized_layer_code not in {

        "L1",

        "L2",

        "L3",

    }:

        raise SmokehouseNotFoundError(

            f"Unknown layer '{normalized_layer_code}'."

        )

    layer = next(

        (

            item

            for item in batch.layers

            if item.layer_code

            == normalized_layer_code

        ),

        None,

    )

    if layer is None:

        raise SmokehouseNotFoundError(

            f"Layer '{normalized_layer_code}' "

            f"was not found for batch "

            f"'{batch.batch_code}'."

        )

    return layer

# ============================================================

# DATABASE — GET LATEST LAYER STATUS

# ============================================================


def get_latest_layer_status(

    db: Session,

    batch_code: str,

    layer_code: str,

) -> SmokehouseLatestStatusResult:
    """

    Retrieve the latest stored reading for one layer together

    with its latest persisted prediction.

    No ML inference is performed here.

    This function only reads data that has already been stored

    in PostgreSQL.

    """

    # --------------------------------------------------------

    # 1. Load batch

    # --------------------------------------------------------

    batch = get_smokehouse_batch_by_code(

        db,

        batch_code,

    )

    # --------------------------------------------------------

    # 2. Find requested layer

    # --------------------------------------------------------

    layer = _find_batch_layer(

        batch,

        layer_code,

    )

    # --------------------------------------------------------

    # 3. Find latest reading

    # --------------------------------------------------------

    try:

        latest_reading = db.scalar(

            select(

                SmokehouseReading

            )

            .where(

                SmokehouseReading.layer_id

                == layer.id

            )

            .order_by(

                SmokehouseReading.recorded_at.desc(),

                SmokehouseReading.id.desc(),

            )

            .limit(1)

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving "

            "the latest layer reading."

        ) from exc

    if latest_reading is None:

        raise SmokehouseNotFoundError(

            f"No readings were found for "

            f"{batch.batch_code}/{layer.layer_code}."

        )

    # --------------------------------------------------------

    # 4. Find latest prediction for that reading

    # --------------------------------------------------------

    try:

        latest_prediction = db.scalar(

            select(

                SmokehousePrediction

            )

            .where(

                SmokehousePrediction.reading_id

                == latest_reading.id

            )

            .order_by(

                SmokehousePrediction.predicted_at.desc(),

                SmokehousePrediction.id.desc(),

            )

            .limit(1)

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving "

            "the latest prediction."

        ) from exc

    # --------------------------------------------------------

    # 5. Return result

    # --------------------------------------------------------

    return SmokehouseLatestStatusResult(

        batch_code=batch.batch_code,

        smokehouse_id=batch.smokehouse_id,

        layer_code=layer.layer_code,

        latest_reading=latest_reading,

        latest_prediction=latest_prediction,

    )

# ============================================================

# DATABASE — GET LAYER HISTORY

# ============================================================


def get_layer_history(

    db: Session,

    batch_code: str,

    layer_code: str,

) -> SmokehouseLayerHistoryResult:
    """

    Retrieve all stored readings for one layer in chronological

    order together with each reading's latest persisted

    prediction.

    No feature engineering or ML inference is performed here.

    """

    # --------------------------------------------------------

    # 1. Load batch

    # --------------------------------------------------------

    batch = get_smokehouse_batch_by_code(

        db,

        batch_code,

    )

    # --------------------------------------------------------

    # 2. Find requested layer

    # --------------------------------------------------------

    layer = _find_batch_layer(

        batch,

        layer_code,

    )

    # --------------------------------------------------------

    # 3. Load readings chronologically

    # --------------------------------------------------------

    try:

        readings = db.scalars(

            select(

                SmokehouseReading

            )

            .where(

                SmokehouseReading.layer_id

                == layer.id

            )

            .order_by(

                SmokehouseReading.recorded_at.asc(),

                SmokehouseReading.id.asc(),

            )

        ).all()

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving "

            "layer history."

        ) from exc

    # --------------------------------------------------------

    # 4. Empty history is valid

    # --------------------------------------------------------

    if not readings:

        return SmokehouseLayerHistoryResult(

            batch_code=batch.batch_code,

            smokehouse_id=batch.smokehouse_id,

            layer_code=layer.layer_code,

            items=(),

        )

    # --------------------------------------------------------

    # 5. Load predictions for those readings

    # --------------------------------------------------------

    reading_ids = [

        reading.id

        for reading in readings

    ]

    try:

        predictions = db.scalars(

            select(

                SmokehousePrediction

            )

            .where(

                SmokehousePrediction.reading_id.in_(

                    reading_ids

                )

            )

            .order_by(

                SmokehousePrediction.reading_id.asc(),

                SmokehousePrediction.predicted_at.desc(),

                SmokehousePrediction.id.desc(),

            )

        ).all()

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving "

            "historical predictions."

        ) from exc

    # --------------------------------------------------------

    # 6. Keep latest prediction for each reading

    #

    # Normally each reading currently has one prediction.

    # This also safely supports future model re-runs.

    # --------------------------------------------------------

    latest_prediction_by_reading: dict[

        int,

        SmokehousePrediction,

    ] = {}

    for prediction in predictions:

        latest_prediction_by_reading.setdefault(

            prediction.reading_id,

            prediction,

        )

    # --------------------------------------------------------

    # 7. Combine reading + prediction

    # --------------------------------------------------------

    items = tuple(

        SmokehouseHistoryItemResult(

            reading=reading,

            prediction=(

                latest_prediction_by_reading.get(

                    reading.id

                )

            ),

        )

        for reading in readings

    )

    return SmokehouseLayerHistoryResult(

        batch_code=batch.batch_code,

        smokehouse_id=batch.smokehouse_id,

        layer_code=layer.layer_code,

        items=items,

    )

# ============================================================

# DATABASE — COMPLETE / CANCEL BATCH

# ============================================================


def update_smokehouse_batch_status(

    db: Session,

    batch_code: str,

    request: SmokehouseBatchStatusUpdate,

) -> SmokehouseBatch:
    """

    Close an active drying batch.

    Allowed transitions:

        active -> completed

        active -> cancelled

    Once a batch is completed or cancelled, it cannot be

    reopened or moved to another final state.

    If ended_at is not supplied, the current UTC time is used.

    """

    normalized_batch_code = str(

        batch_code

    ).strip()

    if not normalized_batch_code:

        raise SmokehouseServiceError(

            "batch_code must not be empty."

        )

    # ========================================================

    # 1. LOAD BATCH

    # ========================================================

    try:

        batch = db.scalar(

            select(

                SmokehouseBatch

            )

            .options(

                selectinload(SmokehouseBatch.layers),
                selectinload(SmokehouseBatch.measurement),
                selectinload(SmokehouseBatch.device_assignments)

            )

            .where(

                SmokehouseBatch.batch_code

                == normalized_batch_code

            )

        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError(

            "Database error while retrieving smokehouse batch."

        ) from exc

    if batch is None:

        raise SmokehouseNotFoundError(

            f"Batch '{normalized_batch_code}' was not found."

        )

    # ========================================================

    # 2. REQUIRE ACTIVE STATE

    # ========================================================

    if batch.status != "active":

        raise SmokehouseConflictError(

            f"Batch '{normalized_batch_code}' is already "

            f"'{batch.status}' and cannot be changed."

        )

    # ========================================================

    # 3. RESOLVE END TIME

    # ========================================================

    ended_at = (

        request.ended_at

        if request.ended_at is not None

        else datetime.now(timezone.utc)

    )

    # Batch end cannot occur before batch start.

    try:

        ends_before_start = (

            ended_at < batch.started_at

        )

    except TypeError as exc:

        raise SmokehouseServiceError(

            "Batch timestamps must use compatible timezone "

            "information."

        ) from exc

    if ends_before_start:

        raise SmokehouseConflictError(

            "Batch end time cannot be earlier than "

            "the batch start time."

        )

    # ========================================================

    # 4. UPDATE BATCH

    # ========================================================

    batch.status = request.status

    batch.ended_at = ended_at

    # Release only THIS batch's open device assignment, in the same
    # transaction. Release time is when the server releases it.

    released_at = datetime.now(timezone.utc)

    for assignment in batch.device_assignments:

        if assignment.released_at is None:

            assignment.released_at = released_at

    # ========================================================

    # 5. COMMIT

    # ========================================================

    try:

        db.commit()

        db.refresh(batch)

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError(

            "Database error while updating smokehouse "

            "batch status."

        ) from exc

    # ========================================================

    # 6. RETURN UPDATED BATCH

    # ========================================================

    return batch


# ============================================================

# DELETE CLOSED BATCHES / A WHOLE SMOKEHOUSE

# ============================================================


def _delete_closed_batches(db: Session, batches: list[SmokehouseBatch]) -> None:
    """
    Delete the given batches inside the caller's transaction. Database
    foreign keys cascade to layers, readings, predictions and device
    assignments. A measurement is removed once no batch uses it.
    """

    batch_ids = [batch.id for batch in batches]

    measurement_ids = {batch.measurement_id for batch in batches if batch.measurement_id is not None}

    db.execute(
        delete(SmokehouseBatch)
        .where(SmokehouseBatch.id.in_(batch_ids))
        .execution_options(synchronize_session=False)
    )

    if measurement_ids:

        db.execute(
            delete(SmokehouseMeasurement)
            .where(
                SmokehouseMeasurement.id.in_(measurement_ids),
                ~select(SmokehouseBatch.id)
                .where(SmokehouseBatch.measurement_id == SmokehouseMeasurement.id)
                .exists(),
            )
            .execution_options(synchronize_session=False)
        )


def delete_smokehouse_batch(db: Session, batch_code: str) -> list[str]:
    """
    Permanently delete one completed (or cancelled) batch with all its
    readings and predictions. A running batch is never deleted.
    """

    code = str(batch_code).strip()

    try:

        batch = db.scalar(
            select(SmokehouseBatch).where(SmokehouseBatch.batch_code == code).with_for_update()
        )

        if batch is None:

            raise SmokehouseNotFoundError(f"Batch '{code}' was not found.")

        if batch.status == "active":

            raise SmokehouseConflictError(
                f"Batch '{code}' is still running. Complete it before deleting it."
            )

        _delete_closed_batches(db, [batch])

        db.commit()

    except SmokehouseServiceError:

        db.rollback()

        raise

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError("Database error while deleting the batch.") from exc

    return [code]


def delete_smokehouse(db: Session, smokehouse_id: str) -> list[str]:
    """
    Permanently delete one smokehouse: all its batches (with readings and
    predictions) and measurements. Refused while a batch is running. A
    registered ESP32 is separate hardware and stays registered.
    Returns the deleted batch codes.
    """

    shed = str(smokehouse_id).strip()

    try:

        batches = list(
            db.scalars(
                select(SmokehouseBatch)
                .where(SmokehouseBatch.smokehouse_id == shed)
                .order_by(SmokehouseBatch.id)
                .with_for_update()
            ).all()
        )

        if not batches:

            raise SmokehouseNotFoundError(f"Smokehouse '{shed}' was not found.")

        running = [batch.batch_code for batch in batches if batch.status == "active"]

        if running:

            raise SmokehouseConflictError(
                f"Smokehouse '{shed}' has a running batch ({', '.join(running)}). "
                "Complete it before deleting the smokehouse."
            )

        codes = [batch.batch_code for batch in batches]

        _delete_closed_batches(db, batches)

        db.execute(
            delete(SmokehouseMeasurement)
            .where(SmokehouseMeasurement.smokehouse_id == shed)
            .execution_options(synchronize_session=False)
        )

        db.commit()

    except SmokehouseServiceError:

        db.rollback()

        raise

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError("Database error while deleting the smokehouse.") from exc

    return codes


# ============================================================

# AUTHENTICATED DEVICE TELEMETRY (Phase 6)

# ============================================================
#
# The only ingestion path for sensor ('iot') readings.
#
# Policy (documented for firmware, see iot/component_3_smokehouse):
#
#   * Authentication: "Authorization: Bearer <device token>". The
#     device is found by the SHA-256 hash of its token; it must be
#     active, provisioned, hold an issued and unrevoked credential,
#     and the payload device_id must equal its device_uid. Every
#     failure is the same generic error.
#   * Batch: resolved ONLY from the device's single open assignment;
#     the batch must be active and in automatic mode. The batch row is
#     locked for the message so it cannot be completed mid-message.
#   * sent_at is the time of THIS transmission attempt: it may be at
#     most MAX_FUTURE_CLOCK_SKEW ahead of and TELEMETRY_SENT_AT_MAX_AGE
#     behind server time. Retries must reuse the message_id.
#   * recorded_at is the acquisition time and is never replaced by the
#     receipt time. Buffered readings are accepted back to
#     TELEMETRY_MAX_BUFFERED_READING_AGE and from batch start onward;
#     per-layer chronological order is enforced as for manual readings.
#   * Idempotency: (device, message_id) is reserved first, under the
#     database unique constraint. A duplicate returns only the stored
#     outcome (status + reading count); per-reading details are not
#     stored and are not reconstructed.
#   * Partial processing: each reading is stored (reading + prediction
#     together) or rejected on its own; the message status records
#     processed / partially_processed / rejected, and reading_count is
#     the number stored. One commit covers the whole message.

logger = logging.getLogger(__name__)

TELEMETRY_SENT_AT_MAX_AGE = timedelta(minutes=15)

TELEMETRY_MAX_BUFFERED_READING_AGE = timedelta(hours=24)

# Readings from devices are sampled on 10-minute UTC slots (USB relay and firmware).
TELEMETRY_SLOT = timedelta(minutes=10)


def telemetry_slot_start(moment: datetime) -> datetime:
    moment = moment.astimezone(timezone.utc)
    return moment.replace(minute=moment.minute - moment.minute % 10, second=0, microsecond=0)

# Plausibility bounds for a temperature/humidity sensor reading in a
# smokehouse (common digital sensor operating range).
TELEMETRY_TEMPERATURE_RANGE_C = (-40.0, 125.0)

MAX_DEVICE_TOKEN_LENGTH = 256

_DEVICE_TOKEN_CHARACTERS = re.compile(r"^[A-Za-z0-9_-]+$")

_UNUSED_HASH = "0" * 64


class SmokehouseDeviceAuthenticationError(SmokehouseServiceError):
    """Generic device authentication failure; carries no detail."""


class SmokehouseTelemetryTimingError(SmokehouseValidationError):
    """
    sent_at outside the accepted window. Correctable by the device
    (resynchronise the clock, retry with a fresh sent_at), unlike a
    malformed payload.
    """


@dataclass(frozen=True)
class SmokehouseTelemetryReadingOutcome:

    layer_code: str
    recorded_at: datetime
    outcome: str
    reason: str | None = None
    reading_id: int | None = None
    prediction_id: int | None = None


@dataclass(frozen=True)
class SmokehouseTelemetryResult:

    message_id: str
    duplicate: bool
    processing_status: str
    reading_count: int
    received_at: datetime
    results: tuple[SmokehouseTelemetryReadingOutcome, ...] = ()


def authenticate_device_token(
    db: Session,
    token: str | None,
) -> SmokehouseDevice:
    """
    Resolve the device that owns this bearer token.

    Hash verification alone is not authorisation: a revoked device's
    old token still matches its stored hash, so status, issue and
    revocation state and provisioning are all checked explicitly.
    """

    failure = SmokehouseDeviceAuthenticationError("Invalid device credentials.")

    if (
        not token
        or len(token) < MIN_DEVICE_TOKEN_LENGTH
        or len(token) > MAX_DEVICE_TOKEN_LENGTH
        or not _DEVICE_TOKEN_CHARACTERS.fullmatch(token)
    ):

        raise failure

    try:

        token_hash = hash_device_token(token)

    except SmokehouseValidationError as exc:

        raise failure from exc

    try:

        device = db.scalar(
            select(SmokehouseDevice).where(SmokehouseDevice.token_hash == token_hash)
        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while authenticating device.") from exc

    # Constant-time comparison; also performed when no device matched.
    matches = verify_device_token(
        token,
        device.token_hash if device is not None else _UNUSED_HASH,
    )

    if (
        device is None
        or not matches
        or device.status != "active"
        or device.token_issued_at is None
        or device.token_revoked_at is not None
        or device.provisioning_status != "provisioned"
    ):

        raise failure

    return device


def _find_telemetry_message(
    db: Session,
    device_id: int,
    message_id: str,
) -> SmokehouseTelemetryMessage | None:

    try:

        return db.scalar(
            select(SmokehouseTelemetryMessage).where(
                SmokehouseTelemetryMessage.device_id == device_id,
                SmokehouseTelemetryMessage.message_id == message_id,
            )
        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while checking telemetry message.") from exc


def _duplicate_result(message: SmokehouseTelemetryMessage) -> SmokehouseTelemetryResult:

    return SmokehouseTelemetryResult(
        message_id=message.message_id,
        duplicate=True,
        processing_status=message.processing_status,
        reading_count=message.reading_count,
        received_at=message.received_at,
    )


def _resolve_telemetry_batch(
    db: Session,
    device: SmokehouseDevice,
) -> tuple[SmokehouseBatch, SmokehouseDeviceAssignment]:
    """
    The device's single open assignment decides the batch. The batch
    row is locked until the message commits or rolls back.
    """

    try:

        assignments = db.scalars(
            select(SmokehouseDeviceAssignment).where(
                SmokehouseDeviceAssignment.device_id == device.id,
                SmokehouseDeviceAssignment.released_at.is_(None),
            )
        ).all()

        if len(assignments) != 1:

            raise SmokehouseConflictError(
                "Device is not assigned to an active automatic batch."
                if not assignments
                else "Device has conflicting open assignments."
            )

        batch = db.scalar(
            select(SmokehouseBatch)
            .options(selectinload(SmokehouseBatch.layers))
            .where(SmokehouseBatch.id == assignments[0].batch_id)
            .with_for_update()
        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while resolving the device's batch.") from exc

    if batch is None:

        raise SmokehouseConflictError("Device is not assigned to an active automatic batch.")

    if batch.status != "active":

        raise SmokehouseConflictError(
            f"The device's batch is {batch.status} and no longer accepts readings."
        )

    if batch.reading_mode != "automatic":

        raise SmokehouseConflictError("The device's batch is not an automatic batch.")

    return batch, assignments[0]


def _process_telemetry_reading(
    db: Session,
    device: SmokehouseDevice,
    batch: SmokehouseBatch,
    sensors: dict[str, SmokehouseDeviceSensor],
    reading,
    sent_at: datetime,
    now: datetime,
    assigned_at: datetime,
) -> SmokehouseTelemetryReadingOutcome:

    layer_code = str(reading.layer_code)

    recorded_at = reading.recorded_at

    def rejected(reason: str) -> SmokehouseTelemetryReadingOutcome:

        return SmokehouseTelemetryReadingOutcome(layer_code, recorded_at, "rejected", reason)

    # A faulted sensor sends no values (enforced by the schema); no
    # value is substituted and no inference is run.
    if reading.sensor_status != "ok":

        return SmokehouseTelemetryReadingOutcome(
            layer_code, recorded_at, "sensor_fault", reading.sensor_status
        )

    if not any(item.layer_code == layer_code for item in batch.layers):

        return rejected("layer_not_configured")

    sensor = sensors.get(layer_code)

    if sensor is None:

        return rejected("no_enabled_sensor_for_layer")

    if not (sensor.measures_temperature and sensor.measures_humidity):

        return rejected("sensor_capability_mismatch")

    low, high = TELEMETRY_TEMPERATURE_RANGE_C

    if not low <= reading.temperature_c <= high:

        return rejected("temperature_out_of_range")

    if recorded_at < batch.started_at:

        return rejected("before_batch_start")

    # A buffered sample taken before this device was assigned to the
    # batch (e.g. while unassigned, or during a previous assignment)
    # does not belong to it. The allowance covers ordinary clock skew.
    if recorded_at < assigned_at - MAX_FUTURE_CLOCK_SKEW:

        return rejected("before_device_assignment")

    if recorded_at > sent_at + MAX_FUTURE_CLOCK_SKEW:

        return rejected("recorded_after_sent_at")

    if recorded_at < now - TELEMETRY_MAX_BUFFERED_READING_AGE:

        return rejected("reading_too_old")

    # One device reading per layer per 10-minute UTC slot. USB relay and
    # Wi-Fi firmware both sample on these slots, so a second source (or a
    # duplicate job) for the same slot is rejected instead of stored twice.
    # The batch row is locked for this message, so the check is race-free.
    slot_start = telemetry_slot_start(recorded_at)
    layer = next(item for item in batch.layers if item.layer_code == layer_code)
    try:
        slot_taken = db.scalar(
            select(SmokehouseReading.id).where(
                SmokehouseReading.layer_id == layer.id,
                SmokehouseReading.source == "iot",
                SmokehouseReading.recorded_at >= slot_start,
                SmokehouseReading.recorded_at < slot_start + TELEMETRY_SLOT,
            ).limit(1)
        )
    except SQLAlchemyError as exc:
        raise SmokehouseServiceError("Database error while checking the reading slot.") from exc

    if slot_taken is not None:

        return rejected("duplicate_slot")

    request = SmokehouseReadingCreate(
        batch_code=batch.batch_code,
        layer_code=layer_code,
        temperature_c=reading.temperature_c,
        humidity_pct=reading.humidity_pct,
        recorded_at=recorded_at,
        source="iot",
    )

    try:

        result = create_reading_and_prediction(
            db,
            request,
            device_id=device.id,
            commit=False,
        )

    except SmokehouseConflictError as exc:

        message = str(exc)

        return rejected(
            "duplicate_timestamp" if "already exists" in message
            else "out_of_order" if "older than" in message
            else "conflict"
        )

    except SmokehouseNotFoundError:

        return rejected("layer_not_configured")

    except SmokehouseValidationError as exc:

        return rejected("future_timestamp" if "future" in str(exc) else "invalid_reading")

    except SmokehouseServiceError:

        # Inference or storage failed; nothing was stored for it.
        logger.warning(
            "Smokehouse telemetry reading not processed (device %s, layer %s)",
            device.id,
            layer_code,
        )

        return rejected("prediction_unavailable")

    return SmokehouseTelemetryReadingOutcome(
        layer_code,
        recorded_at,
        "stored",
        None,
        result.reading.id,
        result.prediction.id,
    )


def _summarise_outcomes(outcomes: list[SmokehouseTelemetryReadingOutcome]) -> str | None:

    problems = [
        f"{item.layer_code}@{item.recorded_at.isoformat()}:{item.outcome}:{item.reason}"
        for item in outcomes
        if item.outcome != "stored"
    ]

    if not problems:

        return None

    summary = "; ".join(problems)

    return summary if len(summary) <= 500 else summary[:497] + "..."


def ingest_device_telemetry(
    db: Session,
    device: SmokehouseDevice,
    payload,
) -> SmokehouseTelemetryResult:
    """
    Process one authenticated telemetry message (see policy above).
    The caller must have authenticated `device` already.
    """

    now = datetime.now(timezone.utc)

    if payload.device_id != device.device_uid:

        raise SmokehouseDeviceAuthenticationError("Invalid device credentials.")

    # Idempotent retry: a known message returns its stored outcome,
    # whatever its sent_at; nothing is stored or re-run.
    existing = _find_telemetry_message(db, device.id, payload.message_id)

    if existing is not None:

        return _duplicate_result(existing)

    if payload.sent_at > now + MAX_FUTURE_CLOCK_SKEW:

        raise SmokehouseTelemetryTimingError(
            "sent_at is in the future. Synchronise the device clock (UTC)."
        )

    if payload.sent_at < now - TELEMETRY_SENT_AT_MAX_AGE:

        raise SmokehouseTelemetryTimingError(
            "sent_at is too old. Set sent_at to the time of each transmission "
            "attempt and reuse the message_id when retrying."
        )

    batch, assignment = _resolve_telemetry_batch(db, device)

    try:

        sensors = {
            sensor.layer_code: sensor
            for sensor in db.scalars(
                select(SmokehouseDeviceSensor).where(
                    SmokehouseDeviceSensor.device_id == device.id,
                    SmokehouseDeviceSensor.enabled.is_(True),
                )
            ).all()
        }

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError("Database error while loading device sensors.") from exc

    # Reserve the message identity. The unique constraint is the
    # authority: a concurrent request with the same message_id either
    # waits here and then fails, or fails because it committed first.
    message = SmokehouseTelemetryMessage(
        device_id=device.id,
        message_id=payload.message_id,
        protocol_version=payload.protocol_version,
        firmware_version=payload.firmware_version,
        sent_at=payload.sent_at,
        processing_status="received",
        reading_count=0,
    )

    try:

        with db.begin_nested():

            db.add(message)

            db.flush()

    except IntegrityError:

        concurrent = _find_telemetry_message(db, device.id, payload.message_id)

        if concurrent is None:

            db.rollback()

            raise SmokehouseConflictError("Telemetry message could not be reserved.")

        result = _duplicate_result(concurrent)

        db.rollback()

        return result

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError("Database error while recording telemetry message.") from exc

    # Chronological processing (buffered readings), results reported in
    # the order they were sent.
    order = sorted(
        range(len(payload.readings)),
        key=lambda index: (payload.readings[index].recorded_at, payload.readings[index].layer_code),
    )

    outcomes: list[SmokehouseTelemetryReadingOutcome | None] = [None] * len(payload.readings)

    for index in order:

        outcomes[index] = _process_telemetry_reading(
            db, device, batch, sensors, payload.readings[index], payload.sent_at, now,
            assigned_at=assignment.assigned_at,
        )

    final = [item for item in outcomes if item is not None]

    stored = sum(1 for item in final if item.outcome == "stored")

    message.reading_count = stored

    message.processing_status = (
        "processed" if stored == len(final)
        else "partially_processed" if stored > 0
        else "rejected"
    )

    message.error_detail = _summarise_outcomes(final)

    # Evidence of contact from an authenticated device. Telemetry time
    # advances only when at least one real reading was stored.
    device.last_heartbeat_at = now

    if stored:

        device.last_telemetry_at = now

    if payload.firmware_version:

        device.firmware_version = payload.firmware_version

    try:

        db.commit()

    except SQLAlchemyError as exc:

        db.rollback()

        raise SmokehouseServiceError("Database error while saving telemetry.") from exc

    return SmokehouseTelemetryResult(
        message_id=message.message_id,
        duplicate=False,
        processing_status=message.processing_status,
        reading_count=message.reading_count,
        received_at=message.received_at,
        results=tuple(final),
    )


def get_device_assignment_state(
    db: Session,
    device: SmokehouseDevice,
) -> str:
    """
    For the device's own connection test (no writes): "active" when its
    open assignment is an active automatic batch, "inactive" when the
    assigned batch cannot accept telemetry, "none" otherwise.
    """

    try:

        assignment = db.scalar(
            select(SmokehouseDeviceAssignment).where(
                SmokehouseDeviceAssignment.device_id == device.id,
                SmokehouseDeviceAssignment.released_at.is_(None),
            )
        )

        if assignment is None:

            return "none"

        batch = db.get(SmokehouseBatch, assignment.batch_id)

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while checking device assignment.") from exc

    if batch is not None and batch.status == "active" and batch.reading_mode == "automatic":

        return "active"

    return "inactive"


# ============================================================

# AUTOMATIC FIRE-RISK ALERTS (derived from stored predictions)

# ============================================================
#
# No extra tables: each layer's stored prediction sequence is immutable
# and timestamped, so alert episodes are derived deterministically.
#
#   Normal  -> Warning/Critical : episode "started"   (notify)
#   Warning -> Critical         : "escalated"         (notify)
#   Critical-> Warning          : "deescalated"       (no notification)
#   repeated Warning/Critical   : no event            (no duplicate)
#   Warning/Critical -> Normal  : "resolved" by that newer prediction
#
# Missed readings create no prediction, so they never resolve an alert;
# an episode still open when the batch ends is "unresolved_batch_closed",
# never safe. Ids are stable (one per triggering prediction), so clients
# can de-duplicate notifications. The model is experimental and drives no
# physical alarm.

ALERT_LEVELS = ("Warning", "Critical")

MONITORING_STALE_AFTER = timedelta(minutes=30)

ALERT_EVENT_WINDOW = timedelta(hours=24)


@dataclass(frozen=True)
class FireRiskPredictionPoint:

    prediction_id: int
    label: str
    recorded_at: datetime
    predicted_at: datetime


@dataclass(frozen=True)
class FireRiskAlertEvent:

    event_id: str
    kind: str
    level: str
    prediction_id: int
    recorded_at: datetime
    predicted_at: datetime
    notify: bool


@dataclass(frozen=True)
class FireRiskAlertEpisode:

    alert_id: str
    batch_code: str
    smokehouse_id: str
    layer_code: str
    level: str
    peak_level: str
    status: str
    started_at: datetime
    last_prediction_at: datetime
    resolved_at: datetime | None
    events: tuple[FireRiskAlertEvent, ...]


@dataclass(frozen=True)
class MonitoringHealthAlert:

    alert_id: str
    kind: str
    batch_code: str
    smokehouse_id: str
    layer_code: str | None
    since: datetime
    detail: str


def derive_fire_risk_episodes(
    points: list[FireRiskPredictionPoint],
    *,
    batch_id: int,
    batch_code: str,
    smokehouse_id: str,
    batch_active: bool,
    layer_code: str,
) -> list[FireRiskAlertEpisode]:
    """Pure: one layer's prediction history -> alert episodes."""

    episodes: list[FireRiskAlertEpisode] = []

    current: dict | None = None

    def event(kind: str, point: FireRiskPredictionPoint, notify: bool) -> FireRiskAlertEvent:

        return FireRiskAlertEvent(
            event_id=f"{current['alert_id']}-{point.prediction_id}",
            kind=kind,
            level=point.label,
            prediction_id=point.prediction_id,
            recorded_at=point.recorded_at,
            predicted_at=point.predicted_at,
            notify=notify,
        )

    def close(status: str, resolved_at: datetime | None) -> None:

        episodes.append(
            FireRiskAlertEpisode(
                alert_id=current["alert_id"],
                batch_code=batch_code,
                smokehouse_id=smokehouse_id,
                layer_code=layer_code,
                level=current["level"],
                peak_level=current["peak"],
                status=status,
                started_at=current["started_at"],
                last_prediction_at=current["last"],
                resolved_at=resolved_at,
                events=tuple(current["events"]),
            )
        )

    for point in sorted(points, key=lambda item: (item.recorded_at, item.prediction_id)):

        if point.label in ALERT_LEVELS:

            if current is None:

                current = {
                    "alert_id": f"fr-{batch_id}-{layer_code}-{point.prediction_id}",
                    "level": point.label,
                    "peak": point.label,
                    "started_at": point.recorded_at,
                    "last": point.recorded_at,
                    "events": [],
                }

                current["events"].append(event("started", point, True))

            else:

                if point.label != current["level"]:

                    escalated = point.label == "Critical"

                    current["events"].append(event("escalated" if escalated else "deescalated", point, escalated))

                    current["level"] = point.label

                    if escalated:

                        current["peak"] = "Critical"

                current["last"] = point.recorded_at

        elif point.label == "Normal" and current is not None:

            current["events"].append(event("resolved", point, False))

            close("resolved", point.recorded_at)

            current = None

    if current is not None:

        close("active" if batch_active else "unresolved_batch_closed", None)

    return episodes


def _load_prediction_points(
    db: Session,
    batch_ids: list[int],
) -> dict[tuple[int, str], list[FireRiskPredictionPoint]]:

    if not batch_ids:

        return {}

    try:

        rows = db.execute(
            select(
                SmokehouseLayer.batch_id,
                SmokehouseLayer.layer_code,
                SmokehousePrediction.id,
                SmokehousePrediction.fire_risk_label,
                SmokehouseReading.recorded_at,
                SmokehousePrediction.predicted_at,
            )
            .join(SmokehouseReading, SmokehouseReading.layer_id == SmokehouseLayer.id)
            .join(SmokehousePrediction, SmokehousePrediction.reading_id == SmokehouseReading.id)
            .where(SmokehouseLayer.batch_id.in_(batch_ids))
        ).all()

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while loading fire-risk predictions.") from exc

    grouped: dict[tuple[int, str], list[FireRiskPredictionPoint]] = {}

    for batch_id, layer_code, prediction_id, label, recorded_at, predicted_at in rows:

        grouped.setdefault((batch_id, layer_code), []).append(
            FireRiskPredictionPoint(prediction_id, label, recorded_at, predicted_at)
        )

    return grouped


def _episodes_for_batches(db: Session, batches: list[SmokehouseBatch]) -> list[FireRiskAlertEpisode]:

    points = _load_prediction_points(db, [batch.id for batch in batches])

    episodes: list[FireRiskAlertEpisode] = []

    for batch in batches:

        for layer in sorted(batch.layers, key=lambda item: item.layer_code):

            episodes.extend(
                derive_fire_risk_episodes(
                    points.get((batch.id, layer.layer_code), []),
                    batch_id=batch.id,
                    batch_code=batch.batch_code,
                    smokehouse_id=batch.smokehouse_id,
                    batch_active=batch.status == "active",
                    layer_code=layer.layer_code,
                )
            )

    return episodes


def get_batch_alert_history(db: Session, batch_code: str) -> tuple[SmokehouseBatch, list[FireRiskAlertEpisode]]:

    try:

        batch = db.scalar(
            select(SmokehouseBatch)
            .options(selectinload(SmokehouseBatch.layers))
            .where(SmokehouseBatch.batch_code == batch_code.strip())
        )

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while loading the batch.") from exc

    if batch is None:

        raise SmokehouseNotFoundError(f"Batch '{batch_code}' was not found.")

    return batch, _episodes_for_batches(db, [batch])


def evaluate_prediction_alert(
    db: Session,
    batch_code: str,
    layer_code: str,
    prediction_id: int,
    label: str,
) -> dict:
    """
    Alert change caused by one just-stored prediction (always the newest
    for its layer): its own event if it triggered one; otherwise it either
    continues the open alert or there is no alert.
    """

    _, episodes = get_batch_alert_history(db, batch_code)

    layer_episodes = [episode for episode in episodes if episode.layer_code == layer_code]

    for episode in layer_episodes:

        for item in episode.events:

            if item.prediction_id == prediction_id:

                return {"kind": item.kind, "level": item.level, "alert_id": episode.alert_id, "notify": item.notify}

    if label in ALERT_LEVELS:

        open_episode = next((episode for episode in reversed(layer_episodes) if episode.status == "active"), None)

        return {
            "kind": "unchanged",
            "level": label,
            "alert_id": open_episode.alert_id if open_episode else None,
            "notify": False,
        }

    return {"kind": "none", "level": label, "alert_id": None, "notify": False}


def _parse_sensor_faults(error_detail: str | None) -> dict[str, str]:
    """'L2@<iso>:sensor_fault:read_error; ...' -> {'L2': 'read_error'}"""

    faults: dict[str, str] = {}

    for part in (error_detail or "").split("; "):

        pieces = part.rsplit(":", 2)

        if len(pieces) == 3 and pieces[1] == "sensor_fault" and "@" in pieces[0]:

            faults[pieces[0].split("@", 1)[0]] = pieces[2]

    return faults


def _monitoring_health(
    db: Session,
    batches: list[SmokehouseBatch],
    now: datetime,
) -> list[MonitoringHealthAlert]:
    """
    Health of automatic batches (manual batches have no fixed cadence).
    Missing readings are reported as missing — never as Normal.
    """

    alerts: list[MonitoringHealthAlert] = []

    def add(kind: str, batch: SmokehouseBatch, layer: str | None, since: datetime, detail: str) -> None:

        alerts.append(
            MonitoringHealthAlert(
                alert_id=f"health-{kind}-{batch.id}-{layer or 'all'}-{int(since.timestamp())}",
                kind=kind,
                batch_code=batch.batch_code,
                smokehouse_id=batch.smokehouse_id,
                layer_code=layer,
                since=since,
                detail=detail,
            )
        )

    for batch in batches:

        if batch.status != "active" or batch.reading_mode != "automatic":

            continue

        assignment = batch.open_device_assignment

        if assignment is None:

            try:

                # A deleted device leaves no assignment, only its readings.
                last_sensor_reading = db.scalar(
                    select(func.max(SmokehouseReading.recorded_at))
                    .join(SmokehouseLayer, SmokehouseReading.layer_id == SmokehouseLayer.id)
                    .where(SmokehouseLayer.batch_id == batch.id, SmokehouseReading.source == "iot")
                )

            except SQLAlchemyError as exc:

                raise SmokehouseServiceError("Database error while checking monitoring health.") from exc

            lost_at = max(
                [item.released_at for item in batch.device_assignments]
                + ([last_sensor_reading] if last_sensor_reading else []),
                default=None,
            )

            if lost_at is not None:

                add("no_device", batch, None, lost_at, "The ESP32 was disconnected from this batch, so predictions have stopped. Check your sensors and tap Reconnect Sensors.")

            elif now - batch.started_at > MONITORING_STALE_AFTER:

                add("no_device", batch, None, batch.started_at, "No ESP32 is connected to this batch, so no predictions are made. Check your sensors.")

            continue

        device = assignment.device

        reference = max(device.last_telemetry_at or assignment.assigned_at, assignment.assigned_at)

        if now - reference > MONITORING_STALE_AFTER:

            add("device_not_reporting", batch, None, reference, "No sensor readings from the ESP32 for over 30 minutes.")

            continue

        try:

            latest = dict(
                db.execute(
                    select(SmokehouseLayer.layer_code, func.max(SmokehouseReading.recorded_at))
                    .join(SmokehouseReading, SmokehouseReading.layer_id == SmokehouseLayer.id)
                    .where(SmokehouseLayer.batch_id == batch.id)
                    .group_by(SmokehouseLayer.layer_code)
                ).all()
            )

            message = db.scalar(
                select(SmokehouseTelemetryMessage)
                .where(
                    SmokehouseTelemetryMessage.device_id == device.id,
                    SmokehouseTelemetryMessage.received_at >= now - MONITORING_STALE_AFTER,
                )
                .order_by(SmokehouseTelemetryMessage.received_at.desc(), SmokehouseTelemetryMessage.id.desc())
                .limit(1)
            )

        except SQLAlchemyError as exc:

            raise SmokehouseServiceError("Database error while checking monitoring health.") from exc

        faults = _parse_sensor_faults(message.error_detail if message else None)

        for layer in sorted(batch.layers, key=lambda item: item.layer_code):

            if layer.layer_code in faults:

                add("sensor_fault", batch, layer.layer_code, message.received_at,
                    f"The {layer.layer_code} sensor reported '{faults[layer.layer_code]}'; no value was recorded.")

                continue

            last = latest.get(layer.layer_code)

            # Time without a device is not the new connection's fault.
            since = max(last or assignment.assigned_at, assignment.assigned_at)

            if now - since > MONITORING_STALE_AFTER:

                add("layer_readings_stale", batch, layer.layer_code, since,
                    f"No {layer.layer_code} reading for over 30 minutes.")

    return alerts


def get_alerts_overview(db: Session, now: datetime | None = None) -> dict:
    """Active alerts, recent notifiable events and health for active batches."""

    now = now or datetime.now(timezone.utc)

    try:

        batches = db.scalars(
            select(SmokehouseBatch)
            .options(
                selectinload(SmokehouseBatch.layers),
                selectinload(SmokehouseBatch.device_assignments).selectinload(SmokehouseDeviceAssignment.device),
            )
            .where(SmokehouseBatch.status == "active")
            .order_by(SmokehouseBatch.started_at.desc())
        ).all()

    except SQLAlchemyError as exc:

        raise SmokehouseServiceError("Database error while loading active batches.") from exc

    episodes = _episodes_for_batches(db, list(batches))

    recent = [
        (episode, item)
        for episode in episodes
        for item in episode.events
        if item.notify and now - item.recorded_at <= ALERT_EVENT_WINDOW
    ]

    return {
        "generated_at": now,
        "fire_risk": [episode for episode in episodes if episode.status == "active"],
        "recent_events": sorted(recent, key=lambda pair: pair[1].recorded_at),
        "health": _monitoring_health(db, list(batches), now),
    }
