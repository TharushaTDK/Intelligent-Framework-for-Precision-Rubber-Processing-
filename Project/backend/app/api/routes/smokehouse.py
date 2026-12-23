from __future__ import annotations

import logging

from typing import Callable

from fastapi import (

    APIRouter,

    Depends,
    Header,
    HTTPException,

    Request,

    WebSocket,

    status,

)

from fastapi.exceptions import RequestValidationError

from fastapi.responses import JSONResponse

from fastapi.routing import APIRoute

from starlette.responses import Response

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import SmokehousePrediction

from backend.app.database.session import get_db

from backend.app.ml.component_3_smokehouse.feature_builder import (

    HistoricalReading,

)

from backend.app.schemas.smokehouse import (

    FireRiskProbabilities,

    LayerCode,

    SmokehouseBatchCreate,

    SmokehouseBatchListResponse,

    SmokehouseBatchResponse,

    SmokehouseBatchStatusUpdate,

    SmokehouseBatchSummary,

    SmokehouseDeleteResponse,

    SmokehouseDashboardBatch,

    SmokehouseDashboardPrediction,

    SmokehouseDashboardReading,

    SmokehouseDashboardResponse,

    SmokehouseHistoryItemResponse,

    SmokehouseLatestStatusResponse,

    SmokehouseLayerHistoryResponse,

    SmokehousePredictionPreviewRequest,

    SmokehousePredictionPreviewResponse,

    SmokehousePredictionResponse,

    SmokehouseReadingCreate,

    SmokehouseReadingPredictionResponse,

    SmokehouseReadingResponse,
    SmokehouseTelemetryPayload,
    SmokehouseTelemetryReadingResult,
    SmokehouseTelemetryResponse,
    SmokehouseDeviceSelfResponse,
    SmokehouseAlertsOverview,
    SmokehouseBatchAlertHistory,
    SmokehouseDeviceAssign,
    SmokehouseDeviceAssigned,
    SmokehouseDeviceConnect,
    SmokehouseDeviceConnected,
    SmokehouseDeviceDeleted,
    SmokehouseDeviceCredential,
    SmokehouseDeviceCredentialRequest,
    SmokehouseDeviceEnroll,
    SmokehouseDeviceList,
    SmokehouseDeviceStatus,
    SmokehouseBatchRecommendations,
    SmokehouseDryingRecommendation,
    SmokehouseLayerRecommendationInputs,
    SmokehouseLayerRecommendations,
    SmokehouseFireRiskAlert,
    SmokehouseFireRiskAlertEvent,
    SmokehouseFireRiskTransition,
    SmokehouseMonitoringHealthAlert,
    SmokehouseNotifiableAlertEvent,
)

from backend.app.database.models.smokehouse import SmokehouseBatch, SmokehouseDevice
from backend.app.services.smokehouse_devices import (
    assign_owned_device,
    connect_device,
    delete_device,
    device_status,
    enroll_device,
    get_owned_device,
    list_owned_devices,
    release_device,
    revoke_device,
    rotate_credential,
    SENSOR_LAYOUT,
)

from backend.app.services.smokehouse_alert_stream import serve_alert_stream
from backend.app.services.smokehouse_push import dispatch_prediction_push
from backend.app.services.smokehouse_recommendations import get_batch_recommendations

_push_logger = logging.getLogger(__name__)
from backend.app.services.smokehouse_service import (
    SmokehouseConflictError,
    SmokehouseDeviceAuthenticationError,

    SmokehouseNotFoundError,

    SmokehouseServiceError,
    SmokehouseTelemetryTimingError,

    SmokehouseValidationError,
    authenticate_device_token,
    create_reading_and_prediction,

    create_smokehouse_batch,

    get_layer_history,

    get_latest_layer_status,

    get_smokehouse_batch_by_code,
    get_device_assignment_state,
    evaluate_prediction_alert,
    get_alerts_overview,
    get_batch_alert_history,
    ingest_device_telemetry,

    list_batches_by_smokehouse,

    list_dashboard_batches,

    predict_smokehouse_state,

    update_smokehouse_batch_status,
    delete_smokehouse,
    delete_smokehouse_batch,

)

# ============================================================

# ROUTER
#
# NaN/Infinity payload values pass pydantic's allow_inf_nan=False
# check correctly, but FastAPI's default 422 handler echoes the
# rejected input back into the error response, and Starlette's
# JSONResponse serializes with allow_nan=False. That makes
# *building* the 422 body itself raise, which surfaces as a 500.
# This route class strips the unserializable fields before the
# response is built, scoped to Component 3 only.

# ============================================================


class _SmokehouseAPIRoute(APIRoute):
    def get_route_handler(self) -> Callable:
        original_route_handler = super().get_route_handler()

        async def safe_route_handler(
            request: Request,
        ) -> Response:
            try:
                return await original_route_handler(request)
            except RequestValidationError as exc:
                errors = [
                    {
                        key: value
                        for key, value in error.items()
                        if key not in ("input", "ctx")
                    }
                    for error in exc.errors()
                ]

                return JSONResponse(
                    status_code=(
                        status.HTTP_422_UNPROCESSABLE_CONTENT
                    ),
                    content={"detail": errors},
                )

        return safe_route_handler


router = APIRouter(

    prefix="/api/v1/smokehouse",

    tags=["Component 3 - Smokehouse"],

    route_class=_SmokehouseAPIRoute,

)

# ============================================================

# INTERNAL RESPONSE HELPER

# ============================================================


def _build_prediction_response(

    prediction: SmokehousePrediction | None,

) -> SmokehousePredictionResponse | None:
    """

    Convert a persisted prediction ORM object into the

    public API response format.

    """

    if prediction is None:

        return None

    return SmokehousePredictionResponse(

        prediction_id=prediction.id,

        reading_id=prediction.reading_id,

        predicted_at=prediction.predicted_at,

        remaining_drying_time_hours=(

            prediction.remaining_drying_time_hours

        ),

        fire_risk_label=prediction.fire_risk_label,

        probabilities=FireRiskProbabilities(

            normal=prediction.normal_probability,

            warning=prediction.warning_probability,

            critical=prediction.critical_probability,

        ),

        guidance=prediction.guidance,

        regression_model_version=(

            prediction.regression_model_version

        ),

        classification_model_version=(

            prediction.classification_model_version

        ),

    )

# ============================================================

# CREATE SMOKEHOUSE BATCH

# ============================================================


@router.post(

    "/batches",

    response_model=SmokehouseBatchResponse,

    status_code=status.HTTP_201_CREATED,

)
def create_batch(

    request: SmokehouseBatchCreate,

    db: Session = Depends(get_db),

) -> SmokehouseBatchResponse:
    """

    Create one new smokehouse drying batch.

    The request must contain exactly:

        L1

        L2

        L3

    """

    try:

        batch = create_smokehouse_batch(

            db,

            request,

        )

    except SmokehouseConflictError as exc:

        raise HTTPException(

            status_code=status.HTTP_409_CONFLICT,

            detail=str(exc),

        ) from exc

    except SmokehouseValidationError as exc:

        raise HTTPException(

            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    return SmokehouseBatchResponse.model_validate(

        batch

    )

# ============================================================

# GET SMOKEHOUSE BATCH

# ============================================================


@router.get(

    "/batches/{batch_code}",

    response_model=SmokehouseBatchResponse,

    status_code=status.HTTP_200_OK,

)
def get_batch(

    batch_code: str,

    db: Session = Depends(get_db),

) -> SmokehouseBatchResponse:
    """

    Retrieve one drying batch and its configured layers.

    """

    try:

        batch = get_smokehouse_batch_by_code(

            db,

            batch_code,

        )

    except SmokehouseNotFoundError as exc:

        raise HTTPException(

            status_code=status.HTTP_404_NOT_FOUND,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    return SmokehouseBatchResponse.model_validate(

        batch

    )

# ============================================================

# DASHBOARD: ALL BATCHES

# ============================================================


@router.get(

    "/batches",

    response_model=SmokehouseDashboardResponse,

    status_code=status.HTTP_200_OK,

)
def list_dashboard(

    status_filter: str | None = None,

    db: Session = Depends(get_db),

) -> SmokehouseDashboardResponse:
    """

    Component 3 home dashboard: every batch with its stored
    reading count, reading sources, last reading time and most
    recent stored prediction. Running batches are listed first.

    Optional query parameter 'status_filter' = active | completed
    | cancelled. Counts always cover all batches.

    Read-only. Values come from stored rows only; a batch with no
    stored prediction reports latest_prediction = null.

    """

    try:

        all_batches = list_dashboard_batches(db)

    except SmokehouseValidationError as exc:

        raise HTTPException(

            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    if status_filter is not None and status_filter not in (

        "active",

        "completed",

        "cancelled",

    ):

        raise HTTPException(

            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,

            detail="status_filter must be one of active, completed, cancelled.",

        )

    selected = [

        item

        for item in all_batches

        if status_filter is None or item.status == status_filter

    ]

    return SmokehouseDashboardResponse(

        active_count=sum(1 for item in all_batches if item.status == "active"),

        completed_count=sum(1 for item in all_batches if item.status == "completed"),

        cancelled_count=sum(1 for item in all_batches if item.status == "cancelled"),

        batches=[

            SmokehouseDashboardBatch(

                batch_code=item.batch_code,

                smokehouse_id=item.smokehouse_id,

                status=item.status,

                reading_mode=item.reading_mode,

                started_at=item.started_at,

                ended_at=item.ended_at,

                layer_count=item.layer_count,

                total_sheets=item.total_sheets,

                reading_count=item.reading_count,

                reading_sources=list(item.reading_sources),

                last_reading_at=item.last_reading_at,

                latest_prediction=(

                    SmokehouseDashboardPrediction(

                        layer_code=item.latest_prediction.layer_code,

                        predicted_at=item.latest_prediction.predicted_at,

                        reading_recorded_at=item.latest_prediction.reading_recorded_at,

                        remaining_drying_time_hours=item.latest_prediction.remaining_drying_time_hours,

                        fire_risk_label=item.latest_prediction.fire_risk_label,

                    )

                    if item.latest_prediction is not None

                    else None

                ),

                latest_reading=(

                    SmokehouseDashboardReading(

                        layer_code=item.latest_reading.layer_code,

                        recorded_at=item.latest_reading.recorded_at,

                        temperature_c=item.latest_reading.temperature_c,

                        humidity_pct=item.latest_reading.humidity_pct,

                        source=item.latest_reading.source,

                    )

                    if item.latest_reading is not None

                    else None

                ),

            )

            for item in selected

        ],

    )

# ============================================================

# LIST BATCHES FOR A SMOKEHOUSE

# ============================================================


@router.get(

    "/smokehouses/{smokehouse_id}/batches",

    response_model=SmokehouseBatchListResponse,

    status_code=status.HTTP_200_OK,

)
def list_smokehouse_batches(

    smokehouse_id: str,

    db: Session = Depends(get_db),

) -> SmokehouseBatchListResponse:
    """

    List every drying batch recorded for one smokehouse_id,
    most recently started first.

    An empty 'batches' array means no batches have been
    recorded for that smokehouse_id yet — this is a listing
    query, not a lookup by primary identifier, so it is not
    a 404.

    """

    try:

        batches = list_batches_by_smokehouse(

            db,

            smokehouse_id,

        )

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    return SmokehouseBatchListResponse(

        smokehouse_id=smokehouse_id.strip(),

        batches=[

            SmokehouseBatchSummary.model_validate(batch)

            for batch in batches

        ],

    )

# ============================================================

# UPDATE BATCH STATUS

# ============================================================


@router.patch(

    "/batches/{batch_code}/status",

    response_model=SmokehouseBatchResponse,

    status_code=status.HTTP_200_OK,

)
def update_batch_status(

    batch_code: str,

    request: SmokehouseBatchStatusUpdate,

    db: Session = Depends(get_db),

) -> SmokehouseBatchResponse:
    """

    Close an active drying batch.

    Allowed transitions:

        active -> completed

        active -> cancelled

    Once a batch is completed or cancelled, it cannot be

    reopened or changed to another terminal state.

    """

    try:

        batch = update_smokehouse_batch_status(

            db,

            batch_code,

            request,

        )

    except SmokehouseNotFoundError as exc:

        raise HTTPException(

            status_code=status.HTTP_404_NOT_FOUND,

            detail=str(exc),

        ) from exc

    except SmokehouseConflictError as exc:

        raise HTTPException(

            status_code=status.HTTP_409_CONFLICT,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    return SmokehouseBatchResponse.model_validate(

        batch

    )

# ============================================================

# DELETE CLOSED BATCHES / A WHOLE SMOKEHOUSE

# ============================================================


def _delete_http_error(exc: SmokehouseServiceError) -> HTTPException:

    if isinstance(exc, SmokehouseNotFoundError):

        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    if isinstance(exc, SmokehouseConflictError):

        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@router.delete("/batches/{batch_code}", response_model=SmokehouseDeleteResponse)
def delete_batch(batch_code: str, db: Session = Depends(get_db)) -> SmokehouseDeleteResponse:
    """Permanently delete one completed or cancelled batch and its data."""

    try:

        return SmokehouseDeleteResponse(deleted_batches=delete_smokehouse_batch(db, batch_code))

    except SmokehouseServiceError as exc:

        raise _delete_http_error(exc) from exc


@router.delete("/smokehouses/{smokehouse_id}", response_model=SmokehouseDeleteResponse)
def delete_whole_smokehouse(smokehouse_id: str, db: Session = Depends(get_db)) -> SmokehouseDeleteResponse:
    """Permanently delete a smokehouse without a running batch, and all its data."""

    try:

        return SmokehouseDeleteResponse(deleted_batches=delete_smokehouse(db, smokehouse_id))

    except SmokehouseServiceError as exc:

        raise _delete_http_error(exc) from exc


# ============================================================

# GET LATEST LAYER STATUS

# ============================================================


@router.get(

    "/batches/{batch_code}/layers/{layer_code}/latest",

    response_model=SmokehouseLatestStatusResponse,

    status_code=status.HTTP_200_OK,

)
def get_latest_status(

    batch_code: str,

    layer_code: LayerCode,

    db: Session = Depends(get_db),

) -> SmokehouseLatestStatusResponse:
    """

    Retrieve the latest stored reading and persisted prediction

    for one layer.

    This endpoint does NOT rerun the ML models.

    """

    try:

        result = get_latest_layer_status(

            db,

            batch_code,

            layer_code,

        )

    except SmokehouseNotFoundError as exc:

        raise HTTPException(

            status_code=status.HTTP_404_NOT_FOUND,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    return SmokehouseLatestStatusResponse(

        batch_code=result.batch_code,

        smokehouse_id=result.smokehouse_id,

        layer_code=result.layer_code,

        latest_reading=(

            SmokehouseReadingResponse.model_validate(

                result.latest_reading

            )

        ),

        latest_prediction=(

            _build_prediction_response(

                result.latest_prediction

            )

        ),

    )

# ============================================================

# GET LAYER HISTORY

# ============================================================


@router.get(

    "/batches/{batch_code}/layers/{layer_code}/history",

    response_model=SmokehouseLayerHistoryResponse,

    status_code=status.HTTP_200_OK,

)
def get_history(

    batch_code: str,

    layer_code: LayerCode,

    db: Session = Depends(get_db),

) -> SmokehouseLayerHistoryResponse:
    """

    Retrieve stored reading/prediction history for one layer.

    Readings are returned in chronological order.

    This endpoint does NOT perform feature engineering

    or rerun ML inference.

    """

    try:

        result = get_layer_history(

            db,

            batch_code,

            layer_code,

        )

    except SmokehouseNotFoundError as exc:

        raise HTTPException(

            status_code=status.HTTP_404_NOT_FOUND,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    items = [

        SmokehouseHistoryItemResponse(

            reading=(

                SmokehouseReadingResponse.model_validate(

                    item.reading

                )

            ),

            prediction=(

                _build_prediction_response(

                    item.prediction

                )

            ),

        )

        for item in result.items

    ]

    return SmokehouseLayerHistoryResponse(

        batch_code=result.batch_code,

        smokehouse_id=result.smokehouse_id,

        layer_code=result.layer_code,

        items=items,

    )

# ============================================================

# CREATE READING + AUTOMATIC ML PREDICTION

# ============================================================


@router.post(

    "/readings",

    response_model=SmokehouseReadingPredictionResponse,

    status_code=status.HTTP_201_CREATED,

)
def create_reading(

    request: SmokehouseReadingCreate,

    db: Session = Depends(get_db),

) -> SmokehouseReadingPredictionResponse:
    """

    Save one raw smokehouse temperature/humidity reading and

    automatically run both finalized Component 3 ML models.

    The backend automatically:

        1. finds the batch

        2. finds the requested layer

        3. loads strictly earlier readings

        4. constructs the exact 17 ML features

        5. runs the drying-time model

        6. runs the fire-risk model

        7. stores the raw reading

        8. stores the resulting prediction

    No engineered ML features are supplied by the client.

    Only manual readings are accepted here. Sensor ('iot') readings
    must arrive through an authenticated device path, which does not
    exist yet; accepting them on this unauthenticated route would let
    anyone store readings that look like ESP32 data.

    """

    if request.source != "manual":

        raise HTTPException(

            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,

            detail=(

                "This endpoint accepts manual readings only. Sensor "

                "readings must be sent by an authenticated device."

            ),

        )

    try:

        result = create_reading_and_prediction(

            db,

            request,

        )

    except SmokehouseNotFoundError as exc:

        raise HTTPException(

            status_code=status.HTTP_404_NOT_FOUND,

            detail=str(exc),

        ) from exc

    except SmokehouseConflictError as exc:

        raise HTTPException(

            status_code=status.HTTP_409_CONFLICT,

            detail=str(exc),

        ) from exc

    except SmokehouseValidationError as exc:

        # Client-side input problems (e.g. a reading timestamped
        # before the batch started or in the future) are not
        # server failures.

        raise HTTPException(

            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    prediction_response = _build_prediction_response(

        result.prediction

    )

    if prediction_response is None:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail="Persisted prediction could not be returned.",

        )


    # Evaluate the fire-risk alert for this newly stored prediction now,
    # not on the next refresh. A failure here never undoes the reading.
    try:
        transition = SmokehouseFireRiskTransition(
            **evaluate_prediction_alert(
                db,
                request.batch_code,
                str(request.layer_code),
                result.prediction.id,
                result.prediction.fire_risk_label,
            )
        )
    except SmokehouseServiceError:
        transition = None

    _dispatch_fire_risk_push(db, [result.prediction.id])

    return SmokehouseReadingPredictionResponse(
        fire_risk_alert=transition,

        reading=SmokehouseReadingResponse.model_validate(

            result.reading

        ),

        prediction=prediction_response,

        missing_numeric_features=list(

            result.inference.missing_numeric_features

        ),

        historical_reading_count=(

            result.inference.historical_reading_count

        ),

    )

# ============================================================

# TEMPORARY STATELESS ML PREDICTION ENDPOINT

# ============================================================


@router.post(

    "/predict-preview",

    response_model=SmokehousePredictionPreviewResponse,

    status_code=status.HTTP_200_OK,

)
def predict_preview(

    request: SmokehousePredictionPreviewRequest,

) -> SmokehousePredictionPreviewResponse:
    """

    Temporary stateless Component 3 prediction endpoint.

    Unlike POST /readings:

    - nothing is persisted

    - historical readings are supplied by the client

    This remains useful for controlled backend/model validation.

    """

    history = [

        HistoricalReading(

            recorded_at=reading.recorded_at,

            temperature_c=reading.temperature_c,

            humidity_pct=reading.humidity_pct,

        )

        for reading in request.history

    ]

    try:

        result = predict_smokehouse_state(

            smokehouse_id=request.smokehouse_id,

            layer_id=request.layer_id,

            temperature_c=request.temperature_c,

            humidity_pct=request.humidity_pct,

            recorded_at=request.recorded_at,

            batch_started_at=request.batch_started_at,

            number_of_sheets=request.number_of_sheets,

            layer_area_m2=request.layer_area_m2,

            history=history,

            smokehouse_volume_m3=request.smokehouse_volume_m3,

            rain_condition=request.rain_condition,

        )

    except SmokehouseValidationError as exc:

        raise HTTPException(

            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,

            detail=str(exc),

        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(

            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,

            detail=str(exc),

        ) from exc

    return SmokehousePredictionPreviewResponse(

        remaining_drying_time_hours=(

            result.remaining_drying_time_hours

        ),

        fire_risk_label=result.fire_risk_label,

        probabilities=FireRiskProbabilities(

            normal=result.normal_probability,

            warning=result.warning_probability,

            critical=result.critical_probability,

        ),

        guidance=result.guidance,

        missing_numeric_features=list(

            result.missing_numeric_features

        ),

        historical_reading_count=(

            result.historical_reading_count

        ),

    )


# ============================================================
# AUTHENTICATED ESP32 TELEMETRY
# ============================================================
#
# The only route that accepts sensor ('iot') readings. Device
# enrolment and assignment are NOT routed: they need administrator
# authentication, which the application does not have yet.

_DEVICE_AUTH_FAILURE = "Invalid or missing device credentials."


def _device_unauthorized() -> HTTPException:

    # One response for every failure: it never reveals whether the
    # device exists, the token matched, or the device was revoked.
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=_DEVICE_AUTH_FAILURE,
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_authenticated_device(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> SmokehouseDevice:
    """
    Resolve the device from "Authorization: Bearer <token>".

    Runs before the request body is validated, so an unauthenticated
    caller learns nothing about the telemetry contract and nothing is
    written.
    """

    scheme, _, token = (authorization or "").partition(" ")

    if scheme.lower() != "bearer" or not token:

        raise _device_unauthorized()

    try:

        return authenticate_device_token(db, token)

    except SmokehouseDeviceAuthenticationError:

        raise _device_unauthorized() from None

    except SmokehouseServiceError as exc:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Device authentication is temporarily unavailable.",
        ) from exc


def _dispatch_fire_risk_push(db: Session, prediction_ids: list[int]) -> None:
    """
    Publish alert events from newly stored predictions to the live alert
    stream (services/smokehouse_push.py). Runs after the data is committed;
    any failure is logged and never changes the API response.
    """

    for prediction_id in prediction_ids:

        try:
            dispatch_prediction_push(db, prediction_id)
        except Exception:
            _push_logger.warning("Fire-risk alert publish failed for prediction %s.", prediction_id, exc_info=True)


@router.post(
    "/device/telemetry",
    response_model=SmokehouseTelemetryResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"description": "Duplicate message: stored outcome returned, nothing re-processed."},
        401: {"description": "Missing, invalid, revoked or unprovisioned device credential."},
        409: {"description": "Device has no open assignment to an active automatic batch."},
    },
)
def receive_device_telemetry(
    payload: SmokehouseTelemetryPayload,
    response: Response,
    device: SmokehouseDevice = Depends(require_authenticated_device),
    db: Session = Depends(get_db),
) -> SmokehouseTelemetryResponse:
    """
    Accept one authenticated ESP32 telemetry message.

    The batch is resolved only from the device's open assignment; the
    payload cannot name one. Each 'ok' reading runs the existing
    compatible inference and is stored with its prediction; faulted
    sensors are recorded without values or inference. Retrying the
    same message_id returns the stored outcome (HTTP 200).
    """

    try:

        result = ingest_device_telemetry(db, device, payload)

    except SmokehouseDeviceAuthenticationError as exc:

        raise _device_unauthorized() from exc

    except SmokehouseConflictError as exc:

        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    except SmokehouseTelemetryTimingError as exc:

        # Stable code: the device can resynchronise its clock and retry
        # with the same message_id. Schema errors (a list) are permanent.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "sent_at_out_of_window", "message": str(exc)},
        ) from exc

    except SmokehouseValidationError as exc:

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "invalid_telemetry", "message": str(exc)},
        ) from exc

    except SmokehouseServiceError as exc:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Telemetry could not be processed; retry with the same message_id.",
        ) from exc

    if result.duplicate:

        response.status_code = status.HTTP_200_OK

    else:

        _dispatch_fire_risk_push(db, [item.prediction_id for item in result.results if item.prediction_id is not None])

    return SmokehouseTelemetryResponse(
        message_id=result.message_id,
        duplicate=result.duplicate,
        processing_status=result.processing_status,
        reading_count=result.reading_count,
        received_at=result.received_at,
        results=[
            SmokehouseTelemetryReadingResult(
                layer_code=item.layer_code,
                recorded_at=item.recorded_at,
                outcome=item.outcome,
                reason=item.reason,
                reading_id=item.reading_id,
                prediction_id=item.prediction_id,
            )
            for item in result.results
        ],
    )


@router.get(
    "/device/self",
    response_model=SmokehouseDeviceSelfResponse,
    responses={401: {"description": "Missing, invalid, revoked or unprovisioned device credential."}},
)
def get_device_self(
    device: SmokehouseDevice = Depends(require_authenticated_device),
    db: Session = Depends(get_db),
) -> SmokehouseDeviceSelfResponse:
    """
    Read-only credential check used by the ESP32 connection test. Writes
    nothing (no heartbeat): only telemetry counts as device activity.
    """

    try:

        assignment = get_device_assignment_state(db, device)

    except SmokehouseServiceError as exc:

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Device status is temporarily unavailable.",
        ) from exc

    return SmokehouseDeviceSelfResponse(device_uid=device.device_uid, assignment=assignment)


# ============================================================
# DEVELOPMENT-ONLY DEVICE REGISTRATION (local laptop testing)
# ============================================================
#
# Not part of the production API. The routes answer 404 unless the
# backend is started with C3_DEV_DEVICE_REGISTRATION=1 and a
# C3_DEV_REGISTRATION_KEY of at least 16 characters; they accept only
# loopback callers (this laptop, or the emulator through adb reverse)
# that send the same key. They stand in for the installer enrolment
# flow, which needs user authentication that does not exist yet.



# ============================================================
# ESP32 DEVICE MANAGEMENT
# ============================================================


def _device_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SmokehouseNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, SmokehouseConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, SmokehouseValidationError):
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Device request failed.")


def _status_schema(db: Session, device: SmokehouseDevice) -> SmokehouseDeviceStatus:
    return SmokehouseDeviceStatus(**device_status(db, device))


@router.get("/devices", response_model=SmokehouseDeviceList)
def list_devices(
    db: Session = Depends(get_db),
) -> SmokehouseDeviceList:
    """Registered ESP32 devices with status derived from real telemetry."""

    try:
        return SmokehouseDeviceList(devices=[_status_schema(db, d) for d in list_owned_devices(db)])
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc


@router.post("/devices", response_model=SmokehouseDeviceCredential, status_code=status.HTTP_201_CREATED)
def enroll_smokehouse_device(
    payload: SmokehouseDeviceEnroll,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceCredential:
    """Register (or re-enrol) an ESP32 for a smokehouse and issue a new credential, shown once."""

    try:
        device, token = enroll_device(
            db,
            smokehouse_id=payload.smokehouse_id,
            device_uid=payload.device_uid,
            hardware_model=payload.hardware_model,
            firmware_version=payload.firmware_version,
        )
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc
    return SmokehouseDeviceCredential(
        device_uid=device.device_uid, smokehouse_id=device.smokehouse_id, token=token, sensor_layers=[c for c, _ in SENSOR_LAYOUT]
    )


@router.get("/devices/{device_uid}", response_model=SmokehouseDeviceStatus)
def get_device(
    device_uid: str,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceStatus:
    try:
        return _status_schema(db, get_owned_device(db, device_uid))
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc


@router.post("/devices/{device_uid}/credential", response_model=SmokehouseDeviceCredential)
def rotate_device_credential(
    device_uid: str,
    payload: SmokehouseDeviceCredentialRequest,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceCredential:
    """
    Switch connection method: a new credential for the USB relay or for the
    ESP32's own Wi-Fi telemetry. The previous credential (the other path)
    stops working immediately, so only one path can send readings.
    """

    try:
        device = get_owned_device(db, device_uid)
        token = rotate_credential(db, device)
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc
    return SmokehouseDeviceCredential(
        device_uid=device.device_uid,
        smokehouse_id=device.smokehouse_id,
        method=payload.method,
        token=token,
        sensor_layers=[c for c, _ in SENSOR_LAYOUT],
    )


@router.post("/devices/{device_uid}/revoke", response_model=SmokehouseDeviceStatus)
def revoke_smokehouse_device(
    device_uid: str,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceStatus:
    """Revoke the device credential (telemetry rejected) and release it from its batch."""

    try:
        device = get_owned_device(db, device_uid)
        revoke_device(db, device)
        return _status_schema(db, device)
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc


@router.post("/devices/{device_uid}/connect", response_model=SmokehouseDeviceConnected)
def connect_smokehouse_device(
    device_uid: str,
    payload: SmokehouseDeviceConnect,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceConnected:
    """Connect or reconnect (also after a revoke) the device to a running automatic batch."""

    try:
        device, batch, token = connect_device(
            db, device_uid, payload.batch_code, new_credential=payload.new_credential
        )
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc
    return SmokehouseDeviceConnected(
        device_uid=device.device_uid, batch_code=batch.batch_code, smokehouse_id=batch.smokehouse_id, token=token
    )


@router.delete("/devices/{device_uid}", response_model=SmokehouseDeviceDeleted)
def delete_smokehouse_device(
    device_uid: str,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceDeleted:
    """Delete the device from the database. Stored readings and predictions are kept."""

    try:
        delete_device(db, device_uid)
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc
    return SmokehouseDeviceDeleted(device_uid=device_uid)


@router.post("/devices/{device_uid}/assign", response_model=SmokehouseDeviceAssigned)
def assign_smokehouse_device(
    device_uid: str,
    payload: SmokehouseDeviceAssign,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceAssigned:
    """Assign the device to an active automatic batch of its own smokehouse."""

    try:
        device = get_owned_device(db, device_uid)
        batch = assign_owned_device(db, device, payload.batch_code)
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc
    return SmokehouseDeviceAssigned(device_uid=device.device_uid, batch_code=batch.batch_code, monitoring_status=batch.monitoring_status)


@router.post("/devices/{device_uid}/release", response_model=SmokehouseDeviceStatus)
def release_smokehouse_device(
    device_uid: str,
    db: Session = Depends(get_db),
) -> SmokehouseDeviceStatus:
    """End the device's current batch assignment (history is kept)."""

    try:
        device = get_owned_device(db, device_uid)
        release_device(db, device)
        return _status_schema(db, device)
    except SmokehouseServiceError as exc:
        raise _device_http_error(exc) from exc


def _alert_to_schema(episode, include_events: bool) -> SmokehouseFireRiskAlert:
    return SmokehouseFireRiskAlert(
        alert_id=episode.alert_id,
        batch_code=episode.batch_code,
        smokehouse_id=episode.smokehouse_id,
        layer_code=episode.layer_code,
        level=episode.level,
        peak_level=episode.peak_level,
        status=episode.status,
        started_at=episode.started_at,
        last_prediction_at=episode.last_prediction_at,
        resolved_at=episode.resolved_at,
        events=[SmokehouseFireRiskAlertEvent(**item.__dict__) for item in episode.events] if include_events else [],
    )


@router.get("/alerts", response_model=SmokehouseAlertsOverview)
def list_active_alerts(db: Session = Depends(get_db)) -> SmokehouseAlertsOverview:
    """
    Active experimental fire-risk alerts, recent notifiable events (24 h)
    and monitoring-health warnings for all active batches. Read-only.
    """

    try:
        overview = get_alerts_overview(db)
    except SmokehouseServiceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Alerts are temporarily unavailable.") from exc
    return SmokehouseAlertsOverview(
        generated_at=overview["generated_at"],
        fire_risk=[_alert_to_schema(episode, False) for episode in overview["fire_risk"]],
        recent_events=[
            SmokehouseNotifiableAlertEvent(
                **item.__dict__,
                alert_id=episode.alert_id,
                batch_code=episode.batch_code,
                smokehouse_id=episode.smokehouse_id,
                layer_code=episode.layer_code,
            )
            for episode, item in overview["recent_events"]
        ],
        health=[SmokehouseMonitoringHealthAlert(**item.__dict__) for item in overview["health"]],
    )


@router.get("/batches/{batch_code}/alerts", response_model=SmokehouseBatchAlertHistory)
def get_batch_alerts(batch_code: str, db: Session = Depends(get_db)) -> SmokehouseBatchAlertHistory:
    """Full experimental fire-risk alert history of one batch. Read-only."""

    try:
        batch, episodes = get_batch_alert_history(db, batch_code)
    except SmokehouseNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SmokehouseServiceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Alert history is temporarily unavailable.") from exc
    return SmokehouseBatchAlertHistory(
        batch_code=batch.batch_code,
        smokehouse_id=batch.smokehouse_id,
        batch_status=batch.status,
        alerts=[_alert_to_schema(episode, True) for episode in episodes],
    )


@router.get("/batches/{batch_code}/recommendations", response_model=SmokehouseBatchRecommendations)
def get_drying_recommendations(batch_code: str, db: Session = Depends(get_db)) -> SmokehouseBatchRecommendations:
    """
    Advisory layer-wise drying recommendations from the stored readings and
    predictions (read-only). They never control the fire and never name
    temperature or humidity targets.
    """

    try:
        result = get_batch_recommendations(db, batch_code)
    except SmokehouseNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch not found.") from exc
    except SmokehouseServiceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Recommendations are temporarily unavailable.") from exc
    return SmokehouseBatchRecommendations(
        batch_code=result["batch_code"],
        smokehouse_id=result["smokehouse_id"],
        generated_at=result["generated_at"],
        guidance_note=result["guidance_note"],
        advisory_note=result["advisory_note"],
        layers=[
            SmokehouseLayerRecommendations(
                layer_code=layer.layer_code,
                status=layer.status,
                age_minutes=round(layer.age_minutes, 1) if layer.age_minutes is not None else None,
                latest=SmokehouseLayerRecommendationInputs(
                    recorded_at=layer.latest.recorded_at,
                    temperature_c=layer.latest.temperature_c,
                    humidity_pct=layer.latest.humidity_pct,
                    remaining_drying_time_hours=layer.latest.remaining_hours,
                    fire_risk_label=layer.latest.fire_risk,
                ) if layer.latest else None,
                recommendations=[
                    SmokehouseDryingRecommendation(code=r.code, severity=r.severity, title=r.title, message=r.message, reasons=list(r.reasons))
                    for r in layer.recommendations
                ],
            )
            for layer in result["layers"]
        ],
    )


@router.websocket("/ws/alerts")
async def smokehouse_alert_stream(websocket: WebSocket) -> None:
    """
    Live experimental fire-risk alert events (development-gated; see
    services/smokehouse_alert_stream.py). Authentication is the first
    message, never the URL. Not listed in the OpenAPI schema.
    """

    await serve_alert_stream(websocket)
