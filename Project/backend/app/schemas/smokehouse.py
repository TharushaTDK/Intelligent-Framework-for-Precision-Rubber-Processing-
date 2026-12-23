from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

LayerCode = Literal["L1", "L2", "L3"]
ReadingSource = Literal["manual", "iot"]

# Optional outdoor rain condition entered with a reading (Component 3).
RainCondition = Literal["No Rain", "Light Rain", "Moderate Rain", "Heavy Rain"]
BatchStatus = Literal["active", "completed", "cancelled"]
FireRiskLabel = Literal["Normal", "Warning", "Critical"]
ReadingMode = Literal["manual", "automatic"]
RoofShape = Literal["flat", "gable"]
MonitoringStatus = Literal[
    "manual",
    "awaiting_device",
    "device_assigned_unverified",
    "receiving_telemetry",
    "telemetry_stale",
    "ended",
]

# Database precision policy (migration d3c7f1a9b2e4): dimensions are
# stored to 1 mm, volume to 1 litre, rounded half-up.
MILLIMETRE = Decimal("0.001")

# ============================================================
# SHARED VALIDATION HELPERS
# ============================================================


def _require_timezone_aware_datetime(
    value: datetime | None,
    field_name: str,
) -> datetime | None:
    """
    Require all client-supplied timestamps to contain explicit
    timezone information.

    Valid examples:

        2026-10-15T05:00:00Z
        2026-10-15T10:30:00+05:30

    Invalid example:

        2026-10-15T10:30:00
    """

    if value is None:
        return None

    if (
        value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(
            f"{field_name} must include timezone information. "
            "Use an explicit UTC offset or 'Z'."
        )

    return value


def _strip_non_empty_identifier(
    value: object,
    field_name: str,
) -> object:
    """
    Trim surrounding whitespace from string identifiers and
    reject identifiers that contain only whitespace.

    Non-string values are returned unchanged so normal Pydantic
    type validation can handle them.
    """

    if not isinstance(value, str):
        return value

    normalized = value.strip()

    if not normalized:
        raise ValueError(
            f"{field_name} must not be empty or whitespace-only."
        )

    return normalized

# ============================================================
# LAYER SCHEMAS
# ============================================================


class SmokehouseLayerCreate(BaseModel):
    """
    Configuration for one smokehouse layer.

    These values are configured once when a drying batch begins.
    """

    layer_code: LayerCode

    number_of_sheets: int = Field(
        gt=0,
        description="Number of rubber sheets placed on this layer.",
    )

    layer_area_m2: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Usable layer area in square metres.",
    )


class SmokehouseLayerResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    layer_code: LayerCode

    number_of_sheets: int

    layer_area_m2: float = Field(
        allow_inf_nan=False,
    )

# ============================================================
# SMOKEHOUSE MEASUREMENT SCHEMAS
# ============================================================


class SmokehouseMeasurementCreate(BaseModel):
    """
    Smokehouse dimensions entered by the user, in metres.

    The server calculates the volume and always stores the record as
    user-entered and unverified; clients cannot send a volume or a
    verification status (unknown fields are rejected).
    """

    model_config = ConfigDict(extra="forbid")

    roof_shape: RoofShape

    length_m: Decimal = Field(gt=0, le=100, allow_inf_nan=False)

    width_m: Decimal = Field(gt=0, le=100, allow_inf_nan=False)

    wall_height_m: Decimal = Field(
        gt=0,
        le=30,
        allow_inf_nan=False,
        description="Height for a flat roof; wall (eave) height for a gable roof.",
    )

    ridge_height_m: Decimal | None = Field(
        default=None,
        gt=0,
        le=30,
        allow_inf_nan=False,
        description="Required for a gable roof; must be omitted for a flat roof.",
    )

    measured_at: datetime | None = Field(
        default=None,
        description="When the dimensions were measured; defaults to now.",
    )

    @field_validator("length_m", "width_m", "wall_height_m", "ridge_height_m")
    @classmethod
    def quantize_to_millimetre(
        cls,
        value: Decimal | None,
        info: ValidationInfo,
    ) -> Decimal | None:
        if value is None:
            return None
        rounded = value.quantize(MILLIMETRE, rounding=ROUND_HALF_UP)
        if rounded <= 0:
            raise ValueError(f"{info.field_name} must be at least 0.001 m.")
        return rounded

    @field_validator("measured_at")
    @classmethod
    def validate_measured_at_timezone(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        return _require_timezone_aware_datetime(value, "measured_at")

    @model_validator(mode="after")
    def validate_roof_geometry(self) -> "SmokehouseMeasurementCreate":
        if self.roof_shape == "flat" and self.ridge_height_m is not None:
            raise ValueError("A flat roof must not have a ridge height.")
        if self.roof_shape == "gable":
            if self.ridge_height_m is None:
                raise ValueError("A gable roof requires ridge_height_m.")
            if self.ridge_height_m <= self.wall_height_m:
                raise ValueError("ridge_height_m must be greater than wall_height_m.")
        return self


class SmokehouseMeasurementResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int
    roof_shape: RoofShape
    length_m: float
    width_m: float
    wall_height_m: float
    ridge_height_m: float | None
    volume_m3: float
    unit: str
    measurement_source: Literal["user_entered", "surveyed"]
    verification_status: Literal["unverified", "verified"]
    measured_at: datetime

# ============================================================
# BATCH SCHEMAS
# ============================================================


class SmokehouseBatchCreate(BaseModel):
    """
    Request used to create/start a smokehouse drying batch.
    """

    batch_code: str = Field(
        min_length=1,
        max_length=50,
        examples=["SH01_B01"],
    )

    smokehouse_id: str = Field(
        min_length=1,
        max_length=50,
        examples=["SH01"],
    )

    started_at: datetime | None = Field(
        default=None,
        description=(
            "Optional batch start timestamp. "
            "If omitted, the backend will assign "
            "the current UTC time."
        ),
    )

    layers: list[SmokehouseLayerCreate] = Field(
        min_length=3,
        max_length=3,
    )

    # Additive fields; existing clients may omit both.
    reading_mode: ReadingMode = "manual"

    measurement: SmokehouseMeasurementCreate | None = None

    @field_validator(
        "batch_code",
        "smokehouse_id",
        mode="before",
    )
    @classmethod
    def normalize_identifiers(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        return _strip_non_empty_identifier(
            value,
            info.field_name,
        )

    @field_validator("started_at")
    @classmethod
    def validate_started_at_timezone(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        return _require_timezone_aware_datetime(
            value,
            "started_at",
        )

    @model_validator(mode="after")
    def validate_three_layers(self):
        """
        Ensure the batch contains exactly:

        L1
        L2
        L3
        """

        layer_codes = [
            layer.layer_code
            for layer in self.layers
        ]

        if set(layer_codes) != {
            "L1",
            "L2",
            "L3",
        }:
            raise ValueError(
                "A smokehouse batch must contain exactly "
                "L1, L2 and L3."
            )

        return self


class SmokehouseBatchResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True
    )

    id: int

    batch_code: str
    smokehouse_id: str

    started_at: datetime
    ended_at: datetime | None

    status: BatchStatus

    layers: list[
        SmokehouseLayerResponse
    ]

    reading_mode: ReadingMode = "manual"

    measurement: SmokehouseMeasurementResponse | None = None

    # Truthful state; an assigned device is never reported as verified.
    monitoring_status: MonitoringStatus = "manual"


class SmokehouseBatchStatusUpdate(BaseModel):
    """
    Request used to close an active drying batch.

    Allowed transitions:

        active -> completed
        active -> cancelled

    ended_at is optional.

    If ended_at is omitted, the backend will assign
    the current UTC time.
    """

    status: Literal[
        "completed",
        "cancelled",
    ]

    ended_at: datetime | None = Field(
        default=None,
        description=(
            "Optional batch end timestamp. "
            "If omitted, the backend assigns "
            "the current UTC time."
        ),
    )

    @field_validator("ended_at")
    @classmethod
    def validate_ended_at_timezone(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        return _require_timezone_aware_datetime(
            value,
            "ended_at",
        )


class SmokehouseDeleteResponse(BaseModel):
    """Codes of the batches permanently deleted by one request."""

    deleted_batches: list[str]


class SmokehouseBatchSummary(BaseModel):
    """
    Lightweight batch summary used when listing every batch
    recorded for one smokehouse_id. Omits layer configuration,
    which callers can fetch via GET /batches/{batch_code} once
    a batch is selected.
    """

    model_config = ConfigDict(
        from_attributes=True
    )

    batch_code: str
    smokehouse_id: str

    started_at: datetime
    ended_at: datetime | None

    status: BatchStatus


class SmokehouseBatchListResponse(BaseModel):
    """
    Every drying batch recorded for one smokehouse_id, most
    recently started first.
    """

    smokehouse_id: str

    batches: list[SmokehouseBatchSummary]


# ============================================================
# DASHBOARD (ALL BATCHES) SCHEMAS
# ============================================================


class SmokehouseDashboardPrediction(BaseModel):
    """
    The most recent stored prediction for a batch, across all of
    its layers. Only real persisted predictions are reported;
    the fire-risk label is an experimental research output and is
    not an operational alarm state.
    """

    layer_code: LayerCode
    predicted_at: datetime
    reading_recorded_at: datetime
    remaining_drying_time_hours: float
    fire_risk_label: FireRiskLabel


class SmokehouseDashboardReading(BaseModel):
    """
    The most recent stored reading for a batch, across all of its
    layers. Values are exactly as stored; nothing is estimated.
    """

    layer_code: LayerCode
    recorded_at: datetime
    temperature_c: float
    humidity_pct: float
    source: ReadingSource


class SmokehouseDashboardBatch(BaseModel):
    """
    One batch as shown on the Component 3 home dashboard.

    reading_sources lists the sources of the readings actually
    stored for the batch ("manual" and/or "iot"). It is derived
    from stored data: the reading mode chosen when the batch was
    started is not persisted by the current database schema.
    """

    batch_code: str
    smokehouse_id: str

    status: BatchStatus

    reading_mode: ReadingMode = "manual"

    started_at: datetime
    ended_at: datetime | None

    layer_count: int
    total_sheets: int

    reading_count: int
    reading_sources: list[ReadingSource]
    last_reading_at: datetime | None

    latest_prediction: SmokehouseDashboardPrediction | None

    latest_reading: SmokehouseDashboardReading | None = None


class SmokehouseDashboardResponse(BaseModel):
    """
    Batches for the Component 3 dashboard, running batches first,
    then most recently started.
    """

    active_count: int
    completed_count: int
    cancelled_count: int

    batches: list[SmokehouseDashboardBatch]

# ============================================================
# SENSOR / MANUAL READING SCHEMAS
# ============================================================


class SmokehouseReadingCreate(BaseModel):
    """
    Raw smokehouse observation received from either:

    - temporary manual web interface
    - future ESP32/DHT22 device

    The client does NOT send engineered ML features.

    The backend automatically constructs the finalized
    19-feature model input using:

    - current sensor values
    - batch configuration
    - layer configuration
    - previous readings from PostgreSQL
    """

    batch_code: str = Field(
        min_length=1,
        max_length=50,
        examples=["SH01_B01"],
    )

    layer_code: LayerCode

    temperature_c: float = Field(
        allow_inf_nan=False,
        description=(
            "Current DHT22 temperature reading "
            "in degrees Celsius."
        ),
    )

    humidity_pct: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False,
        description=(
            "Current relative humidity percentage."
        ),
    )

    recorded_at: datetime | None = Field(
        default=None,
        description=(
            "Observation timestamp. "
            "If omitted, the backend assigns "
            "the current UTC time."
        ),
    )

    source: ReadingSource = "manual"

    rain_condition: RainCondition | None = Field(
        default=None,
        description=(
            "Optional outdoor rain condition at the time of the reading. "
            "Leave empty when unknown; the models then treat it as unknown. "
            "The month of the year is taken from recorded_at automatically."
        ),
    )

    @field_validator(
        "batch_code",
        mode="before",
    )
    @classmethod
    def normalize_batch_code(
        cls,
        value: object,
    ) -> object:
        return _strip_non_empty_identifier(
            value,
            "batch_code",
        )

    @field_validator("recorded_at")
    @classmethod
    def validate_recorded_at_timezone(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        return _require_timezone_aware_datetime(
            value,
            "recorded_at",
        )


class SmokehouseReadingResponse(BaseModel):
    """
    Stored smokehouse sensor/manual reading.
    """

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    layer_id: int

    recorded_at: datetime

    temperature_c: float = Field(
        allow_inf_nan=False,
    )

    humidity_pct: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False,
    )

    source: ReadingSource

    rain_condition: RainCondition | None = None

# ============================================================
# FIRE-RISK PROBABILITY SCHEMA
# ============================================================


class FireRiskProbabilities(BaseModel):
    """
    Final probability distribution produced by the
    ordinal fire-risk classification pipeline.
    """

    normal: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    warning: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    critical: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

# ============================================================
# PREDICTION RESPONSE
# ============================================================


class SmokehousePredictionResponse(BaseModel):
    """
    Prediction returned by the finalized Component 3 ML system.

    remaining_drying_time_hours intentionally has no >= 0
    constraint.

    The backend preserves the raw output produced by the
    finalized regression model.

    Any future UI-only clamping rule must remain separate
    from the research prediction itself.
    """

    prediction_id: int
    reading_id: int

    predicted_at: datetime

    remaining_drying_time_hours: float = Field(
        allow_inf_nan=False,
    )

    fire_risk_label: FireRiskLabel

    probabilities: FireRiskProbabilities

    guidance: str | None = None

    regression_model_version: str
    classification_model_version: str

# ============================================================
# READING + PREDICTION RESPONSE
# ============================================================


class SmokehouseReadingPredictionResponse(BaseModel):
    """
    Response returned after one raw temperature/humidity
    observation has been stored and both finalized models
    have been executed.

    Contains:

    - persisted raw reading
    - persisted ML prediction
    - historical reading count
    - unavailable history-derived numeric features
    """

    reading: SmokehouseReadingResponse

    prediction: SmokehousePredictionResponse

    missing_numeric_features: list[str]

    historical_reading_count: int = Field(
        ge=0,
    )

    # Alert change caused by this prediction (additive field).
    fire_risk_alert: "SmokehouseFireRiskTransition | None" = None

# ============================================================
# LATEST LAYER STATUS
# ============================================================


class SmokehouseLatestStatusResponse(BaseModel):
    """
    Latest known state for one layer of one drying batch.

    Intended for:

    - temporary validation dashboard
    - future React Native application
    """

    batch_code: str
    smokehouse_id: str
    layer_code: LayerCode

    latest_reading: SmokehouseReadingResponse

    latest_prediction: (
        SmokehousePredictionResponse | None
    ) = None

# ============================================================
# LAYER HISTORY
# ============================================================


class SmokehouseHistoryItemResponse(BaseModel):
    """
    One historical sensor reading together with its persisted
    Component 3 prediction.

    prediction may be None if a reading exists without an
    associated prediction.
    """

    reading: SmokehouseReadingResponse

    prediction: (
        SmokehousePredictionResponse | None
    ) = None


class SmokehouseLayerHistoryResponse(BaseModel):
    """
    Historical readings and predictions for one smokehouse
    layer within one drying batch.
    """

    batch_code: str
    smokehouse_id: str
    layer_code: LayerCode

    items: list[
        SmokehouseHistoryItemResponse
    ]

# ============================================================
# TEMPORARY BACKEND VALIDATION / PREVIEW SCHEMAS
# ============================================================
#
# These schemas support the temporary stateless prediction
# endpoint:
#
# POST /api/v1/smokehouse/predict-preview
#
# Unlike the persistent POST /readings endpoint, the caller
# explicitly supplies historical readings here.
#
# The client still NEVER supplies engineered ML features.
#
# The backend constructs the exact finalized 19-feature input.
# ============================================================


class SmokehouseHistoryReadingInput(BaseModel):
    """
    One historical raw sensor observation supplied to the
    temporary stateless prediction endpoint.
    """

    recorded_at: datetime

    temperature_c: float = Field(
        allow_inf_nan=False,
    )

    humidity_pct: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False,
    )

    @field_validator("recorded_at")
    @classmethod
    def validate_recorded_at_timezone(
        cls,
        value: datetime,
    ) -> datetime:
        validated = _require_timezone_aware_datetime(
            value,
            "recorded_at",
        )

        assert validated is not None

        return validated


class SmokehousePredictionPreviewRequest(BaseModel):
    """
    Temporary stateless prediction request.

    This endpoint is useful for controlled ML/backend
    validation without writing the supplied observation
    to PostgreSQL.
    """

    smokehouse_id: str = Field(
        min_length=1,
        max_length=50,
        examples=["SH01"],
    )

    layer_id: LayerCode

    temperature_c: float = Field(
        allow_inf_nan=False,
    )

    humidity_pct: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False,
    )

    recorded_at: datetime

    batch_started_at: datetime

    number_of_sheets: int = Field(
        gt=0,
    )

    layer_area_m2: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    smokehouse_volume_m3: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Optional smokehouse internal volume (m3).",
    )

    rain_condition: RainCondition | None = Field(
        default=None,
        description="Optional outdoor rain condition.",
    )

    history: list[
        SmokehouseHistoryReadingInput
    ] = Field(
        default_factory=list,
    )

    @field_validator(
        "smokehouse_id",
        mode="before",
    )
    @classmethod
    def normalize_smokehouse_id(
        cls,
        value: object,
    ) -> object:
        return _strip_non_empty_identifier(
            value,
            "smokehouse_id",
        )

    @field_validator(
        "recorded_at",
        "batch_started_at",
    )
    @classmethod
    def validate_preview_timestamp_timezone(
        cls,
        value: datetime,
        info: ValidationInfo,
    ) -> datetime:
        validated = _require_timezone_aware_datetime(
            value,
            info.field_name,
        )

        assert validated is not None

        return validated


class SmokehousePredictionPreviewResponse(BaseModel):
    """
    Temporary stateless prediction response.

    Nothing supplied to this endpoint is persisted
    to PostgreSQL.
    """

    remaining_drying_time_hours: float = Field(
        allow_inf_nan=False,
    )

    fire_risk_label: FireRiskLabel

    probabilities: FireRiskProbabilities

    guidance: str

    missing_numeric_features: list[str]

    historical_reading_count: int = Field(
        ge=0,
    )


# ============================================================
# ESP32 TELEMETRY CONTRACT (protocol version 1)
# ============================================================
#
# Validation-only contract for iot/component_3_smokehouse/README.md
# section 4. NO route uses these models yet: the telemetry endpoint
# requires the device tables (migration d3c7f1a9b2e4, not yet applied)
# and device authentication. The device never names a batch; unknown
# fields such as batch_code are rejected.

SensorStatus = Literal["ok", "read_error", "out_of_range", "not_present"]

DEVICE_IDENTIFIER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"

MAX_TELEMETRY_READINGS = 500


class SmokehouseTelemetryReading(BaseModel):
    """
    One layer sample. An 'ok' sample must carry both values; a fault
    must carry neither, so no substitute value can be stored.
    """

    model_config = ConfigDict(extra="forbid")

    layer_code: LayerCode

    recorded_at: datetime

    temperature_c: float | None = Field(default=None, allow_inf_nan=False)

    humidity_pct: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
    )

    sensor_status: SensorStatus

    @field_validator("recorded_at")
    @classmethod
    def validate_recorded_at_timezone(cls, value: datetime) -> datetime:
        validated = _require_timezone_aware_datetime(value, "recorded_at")
        assert validated is not None
        return validated

    @model_validator(mode="after")
    def validate_values_match_status(self) -> "SmokehouseTelemetryReading":
        has_values = self.temperature_c is not None and self.humidity_pct is not None
        has_any_value = self.temperature_c is not None or self.humidity_pct is not None
        if self.sensor_status == "ok" and not has_values:
            raise ValueError("An 'ok' reading must include temperature_c and humidity_pct.")
        if self.sensor_status != "ok" and has_any_value:
            raise ValueError("A faulted reading must not include temperature or humidity values.")
        return self


class SmokehouseTelemetryDeviceStatus(BaseModel):

    model_config = ConfigDict(extra="forbid")

    uptime_s: int | None = Field(default=None, ge=0)

    wifi_rssi_dbm: int | None = Field(default=None, ge=-127, le=0)

    buffered_count: int | None = Field(default=None, ge=0)


class SmokehouseTelemetryPayload(BaseModel):

    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal[1]

    device_id: str = Field(pattern=DEVICE_IDENTIFIER_PATTERN)

    message_id: str = Field(pattern=DEVICE_IDENTIFIER_PATTERN)

    firmware_version: str | None = Field(default=None, min_length=1, max_length=50)

    sent_at: datetime

    readings: list[SmokehouseTelemetryReading] = Field(
        min_length=1,
        max_length=MAX_TELEMETRY_READINGS,
    )

    device_status: SmokehouseTelemetryDeviceStatus | None = None

    @field_validator("sent_at")
    @classmethod
    def validate_sent_at_timezone(cls, value: datetime) -> datetime:
        validated = _require_timezone_aware_datetime(value, "sent_at")
        assert validated is not None
        return validated

    @model_validator(mode="after")
    def validate_unique_layer_times(self) -> "SmokehouseTelemetryPayload":
        seen: set[tuple[str, datetime]] = set()
        for reading in self.readings:
            key = (reading.layer_code, reading.recorded_at)
            if key in seen:
                raise ValueError(
                    "Duplicate layer_code and recorded_at within one message."
                )
            seen.add(key)
        return self


TelemetryReadingOutcome = Literal["stored", "sensor_fault", "rejected"]

TelemetryProcessingStatus = Literal[
    "received",
    "processed",
    "partially_processed",
    "rejected",
]


class SmokehouseTelemetryReadingResult(BaseModel):
    """
    Outcome for one reading of a NEW message. Predictions are not
    returned to the device: firmware must never drive alarms from the
    experimental model output.
    """

    layer_code: LayerCode
    recorded_at: datetime
    outcome: TelemetryReadingOutcome
    reason: str | None = None
    reading_id: int | None = None
    prediction_id: int | None = None


class SmokehouseTelemetryResponse(BaseModel):
    """
    duplicate=True: the message was already received; only its stored
    status and reading count are returned and `results` is empty.
    """

    message_id: str
    duplicate: bool
    processing_status: TelemetryProcessingStatus
    reading_count: int
    received_at: datetime
    results: list[SmokehouseTelemetryReadingResult] = Field(default_factory=list)


class SmokehouseDeviceSelfResponse(BaseModel):
    """
    Read-only credential check for an authenticated device. Reveals no
    batch, smokehouse or credential detail.
    """

    device_uid: str
    assignment: Literal["active", "none", "inactive"]


# ------------------------------------------------------------
# DEVELOPMENT-ONLY device registration (local laptop testing)
# ------------------------------------------------------------


class SmokehouseDeviceEnroll(BaseModel):
    """
    Register the customer's ESP32 for one of their smokehouses. The
    device_uid comes from the device's verified USB hello.
    """

    model_config = ConfigDict(extra="forbid")

    smokehouse_id: str = Field(min_length=1, max_length=50)
    device_uid: str = Field(pattern=DEVICE_IDENTIFIER_PATTERN)
    hardware_model: str | None = Field(default=None, max_length=100)
    firmware_version: str | None = Field(default=None, max_length=50)


ConnectionMethod = Literal["usb", "wifi"]


class SmokehouseDeviceCredentialRequest(BaseModel):
    """Issue a new device credential for the connection method being switched to."""

    model_config = ConfigDict(extra="forbid")

    method: ConnectionMethod


class SmokehouseDeviceCredential(BaseModel):
    device_uid: str
    smokehouse_id: str
    method: ConnectionMethod | None = None
    # Returned once; only its hash is stored. Any previous credential stops working.
    token: str
    sensor_layers: list[LayerCode]


class SmokehouseDeviceAssign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_code: str = Field(min_length=1, max_length=50)


class SmokehouseDeviceAssigned(BaseModel):
    device_uid: str
    batch_code: str
    monitoring_status: MonitoringStatus


class SmokehouseDeviceConnect(BaseModel):
    """Connect (or reconnect) this device to a running automatic batch."""

    model_config = ConfigDict(extra="forbid")

    batch_code: str = Field(min_length=1, max_length=50)
    # False keeps the credential of a device that already sends over Wi-Fi.
    new_credential: bool = True


class SmokehouseDeviceConnected(BaseModel):
    device_uid: str
    batch_code: str
    smokehouse_id: str
    # Returned once, only when a new credential was issued.
    token: str | None = None


class SmokehouseDeviceDeleted(BaseModel):
    device_uid: str


class SmokehouseDeviceSensorState(BaseModel):
    layer_code: LayerCode
    state: Literal["ok", "fault", "no_recent_reading", "not_configured"]
    fault: str | None = None
    last_reading_at: datetime | None = None


class SmokehouseDeviceStatus(BaseModel):
    """Derived from stored telemetry; 'receiving' only after real recent telemetry."""

    device_uid: str
    smokehouse_id: str | None
    hardware_model: str | None
    firmware_version: str | None
    status: Literal["pending", "active", "revoked"]
    credential_issued_at: datetime | None
    connection: Literal["revoked", "never_connected", "awaiting_first_reading", "receiving", "not_reporting"]
    connection_method: ConnectionMethod | Literal["other"] | None
    last_method: ConnectionMethod | Literal["other"] | None
    last_telemetry_at: datetime | None
    last_reading_at: datetime | None
    next_expected_reading_at: datetime | None
    assigned_batch_code: str | None
    assigned_batch_status: str | None
    # Running batch the device was last on and that still waits for a device.
    reconnect_batch_code: str | None = None
    sensors: list[SmokehouseDeviceSensorState]


class SmokehouseDeviceList(BaseModel):
    devices: list[SmokehouseDeviceStatus]


# ------------------------------------------------------------
# AUTOMATIC FIRE-RISK ALERTS (derived from stored predictions)
# ------------------------------------------------------------

FIRE_RISK_ALERT_DISCLAIMER = (
    "Experimental fire-risk prediction from a machine-learning model. It does not "
    "detect or confirm a fire and must never replace a certified fire alarm."
)

AlertEventKind = Literal["started", "escalated", "deescalated", "resolved"]


class SmokehouseFireRiskAlertEvent(BaseModel):
    event_id: str
    kind: AlertEventKind
    level: FireRiskLabel
    prediction_id: int
    recorded_at: datetime
    predicted_at: datetime
    # True only for Normal->Warning/Critical and Warning->Critical.
    notify: bool


class SmokehouseFireRiskAlert(BaseModel):
    alert_id: str
    alert_type: Literal["experimental_fire_risk_prediction"] = "experimental_fire_risk_prediction"
    batch_code: str
    smokehouse_id: str
    layer_code: LayerCode
    level: FireRiskLabel
    peak_level: FireRiskLabel
    # unresolved_batch_closed: the batch ended without a Normal prediction;
    # it is never treated as safe.
    status: Literal["active", "resolved", "unresolved_batch_closed"]
    started_at: datetime
    last_prediction_at: datetime
    resolved_at: datetime | None
    events: list[SmokehouseFireRiskAlertEvent] = Field(default_factory=list)


class SmokehouseNotifiableAlertEvent(SmokehouseFireRiskAlertEvent):
    alert_id: str
    batch_code: str
    smokehouse_id: str
    layer_code: LayerCode


class SmokehouseMonitoringHealthAlert(BaseModel):
    alert_id: str
    kind: Literal["no_device", "device_not_reporting", "layer_readings_stale", "sensor_fault"]
    batch_code: str
    smokehouse_id: str
    layer_code: LayerCode | None
    since: datetime
    detail: str


class SmokehouseAlertsOverview(BaseModel):
    generated_at: datetime
    disclaimer: str = FIRE_RISK_ALERT_DISCLAIMER
    fire_risk: list[SmokehouseFireRiskAlert]
    recent_events: list[SmokehouseNotifiableAlertEvent]
    health: list[SmokehouseMonitoringHealthAlert]


class SmokehouseBatchAlertHistory(BaseModel):
    batch_code: str
    smokehouse_id: str
    batch_status: BatchStatus
    disclaimer: str = FIRE_RISK_ALERT_DISCLAIMER
    alerts: list[SmokehouseFireRiskAlert]


class SmokehouseFireRiskTransition(BaseModel):
    """What the just-stored prediction did to its layer's alert."""

    kind: Literal["started", "escalated", "deescalated", "resolved", "unchanged", "none"]
    level: FireRiskLabel
    alert_id: str | None
    notify: bool


# Resolve the forward reference to SmokehouseFireRiskTransition.
SmokehouseReadingPredictionResponse.model_rebuild()


# ------------------------------------------------- smart drying recommendations


class SmokehouseDryingRecommendation(BaseModel):
    """One advisory recommendation with the reasons behind it."""

    code: str
    severity: Literal["critical", "warning", "advisory", "info"]
    title: str
    message: str
    reasons: list[str]


class SmokehouseLayerRecommendationInputs(BaseModel):
    recorded_at: datetime
    temperature_c: float
    humidity_pct: float
    remaining_drying_time_hours: float  # raw model value (may be below zero)
    fire_risk_label: FireRiskLabel


class SmokehouseLayerRecommendations(BaseModel):
    layer_code: str
    status: Literal["ok", "stale", "no_data", "inactive"]
    age_minutes: float | None
    latest: SmokehouseLayerRecommendationInputs | None
    recommendations: list[SmokehouseDryingRecommendation]


class SmokehouseBatchRecommendations(BaseModel):
    """Advisory, layer-wise drying recommendations. Never controls the fire."""

    batch_code: str
    smokehouse_id: str
    generated_at: datetime
    guidance_note: str
    advisory_note: str
    layers: list[SmokehouseLayerRecommendations]

