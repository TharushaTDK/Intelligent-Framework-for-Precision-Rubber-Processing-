from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import Base

# Authenticated telemetry older than this (three missed 10-minute
# cycles) is reported as stale rather than live.
TELEMETRY_STALE_AFTER = timedelta(minutes=30)


# ============================================================
# SMOKEHOUSE BATCH
# ============================================================


class SmokehouseBatch(Base):
    """
    One rubber-sheet drying batch inside a smokehouse.

    A batch contains exactly the three logical smokehouse layers:

        L1
        L2
        L3

    The application/Pydantic layer validates that all three layers
    are created for a batch.
    """

    __tablename__ = "smokehouse_batches"

    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'completed', 'cancelled')",
            name="ck_smokehouse_batches_status",
        ),
        CheckConstraint(
            "reading_mode IN ('manual', 'automatic')",
            name="ck_smokehouse_batches_reading_mode",
        ),
        # Migration d3c7f1a9b2e4: a batch may only reference a
        # measurement of its own smokehouse.
        ForeignKeyConstraint(
            ["measurement_id", "smokehouse_id"],
            ["smokehouse_measurements.id", "smokehouse_measurements.smokehouse_id"],
            name="fk_smokehouse_batches_measurement",
            ondelete="RESTRICT",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    batch_code: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        unique=True,
        index=True,
    )

    smokehouse_id: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
    )

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    ended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="active",
    )

    # Persisted configuration; never inferred from readings.
    reading_mode: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="manual",
        server_default="manual",
    )

    measurement_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        index=True,
    )

    layers: Mapped[list["SmokehouseLayer"]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
    )

    # View-only: the composite foreign key also covers smokehouse_id,
    # so the ORM must not try to synchronise it. Set measurement_id.
    measurement: Mapped["SmokehouseMeasurement | None"] = relationship(
        viewonly=True,
    )

    device_assignments: Mapped[list["SmokehouseDeviceAssignment"]] = relationship(
        back_populates="batch",
        passive_deletes=True,
    )

    @property
    def open_device_assignment(self) -> "SmokehouseDeviceAssignment | None":
        return next(
            (item for item in self.device_assignments if item.released_at is None),
            None,
        )

    @property
    def monitoring_status(self) -> str:
        """
        Truthful monitoring state. An assigned device is never reported
        as verified: no authenticated telemetry exists yet.
        """
        if self.reading_mode != "automatic":
            return "manual"
        if self.status != "active":
            # A closed batch is no longer monitored or waiting for one.
            return "ended"
        assignment = self.open_device_assignment
        if assignment is None:
            return "awaiting_device"
        # Only stored readings from authenticated telemetry since the
        # assignment count as evidence; a registered or assigned device
        # alone proves nothing.
        last = assignment.device.last_telemetry_at if assignment.device else None
        if last is None or last < assignment.assigned_at:
            return "device_assigned_unverified"
        if datetime.now(timezone.utc) - last <= TELEMETRY_STALE_AFTER:
            return "receiving_telemetry"
        return "telemetry_stale"


# ============================================================
# SMOKEHOUSE LAYER
# ============================================================


class SmokehouseLayer(Base):
    """
    One physical layer belonging to a drying batch.

    Component 3 uses exactly:

        L1 = bottom layer
        L2 = middle layer
        L3 = top layer
    """

    __tablename__ = "smokehouse_layers"

    __table_args__ = (
        UniqueConstraint(
            "batch_id",
            "layer_code",
            name="uq_smokehouse_layer_per_batch",
        ),
        CheckConstraint(
            "number_of_sheets > 0",
            name="ck_smokehouse_layers_sheet_count_positive",
        ),
        CheckConstraint(
            "layer_area_m2 > 0",
            name="ck_smokehouse_layers_area_positive",
        ),
        CheckConstraint(
            "layer_code IN ('L1', 'L2', 'L3')",
            name="ck_smokehouse_layers_layer_code",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    batch_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_batches.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    layer_code: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    number_of_sheets: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    layer_area_m2: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    batch: Mapped["SmokehouseBatch"] = relationship(
        back_populates="layers",
    )

    readings: Mapped[list["SmokehouseReading"]] = relationship(
        back_populates="layer",
        cascade="all, delete-orphan",
    )


# ============================================================
# SMOKEHOUSE SENSOR READING
# ============================================================


class SmokehouseReading(Base):
    """
    One timestamped temperature/humidity observation from one layer.

    source:
        manual = temporary validation/testing interface
        iot    = future ESP32/DHT22 sensor input
    """

    __tablename__ = "smokehouse_readings"

    __table_args__ = (
        UniqueConstraint(
            "layer_id",
            "recorded_at",
            name="uq_smokehouse_reading_layer_time",
        ),
        CheckConstraint(
            "humidity_pct >= 0 AND humidity_pct <= 100",
            name="ck_smokehouse_readings_humidity_range",
        ),
        CheckConstraint(
            "source IN ('manual', 'iot')",
            name="ck_smokehouse_readings_source",
        ),
        CheckConstraint(
            "device_id IS NULL OR source = 'iot'",
            name="ck_smokehouse_readings_device_source",
        ),
        # Migration b8e2d4f6a1c3: optional outdoor rain condition.
        CheckConstraint(
            "rain_condition IS NULL OR rain_condition IN "
            "('No Rain', 'Light Rain', 'Moderate Rain', 'Heavy Rain')",
            name="ck_smokehouse_readings_rain_condition",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    layer_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_layers.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    temperature_c: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    humidity_pct: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="manual",
    )

    # Outdoor rain condition entered by the user with the reading
    # (optional external context for the models); NULL = not entered.
    rain_condition: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    # Physical source of an 'iot' reading; NULL for manual readings.
    device_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "smokehouse_devices.id",
            ondelete="RESTRICT",
            name="fk_smokehouse_readings_device",
        ),
        nullable=True,
        index=True,
    )

    layer: Mapped["SmokehouseLayer"] = relationship(
        back_populates="readings",
    )

    predictions: Mapped[list["SmokehousePrediction"]] = relationship(
        back_populates="reading",
        cascade="all, delete-orphan",
    )


# ============================================================
# SMOKEHOUSE ML PREDICTION
# ============================================================


class SmokehousePrediction(Base):
    """
    Stores the output produced by both finalized Component 3
    machine-learning pipelines for a sensor reading.

    IMPORTANT:

    remaining_drying_time_hours is intentionally NOT constrained
    to >= 0 at the database layer.

    The finalized regression model output is preserved exactly.
    If UI-level clamping is later introduced, it must remain
    separate and explicitly documented.
    """

    __tablename__ = "smokehouse_predictions"

    __table_args__ = (
        CheckConstraint(
            "fire_risk_label IN ('Normal', 'Warning', 'Critical')",
            name="ck_smokehouse_predictions_fire_risk",
        ),
        CheckConstraint(
            "normal_probability >= 0 "
            "AND normal_probability <= 1",
            name="ck_smokehouse_predictions_normal_probability",
        ),
        CheckConstraint(
            "warning_probability >= 0 "
            "AND warning_probability <= 1",
            name="ck_smokehouse_predictions_warning_probability",
        ),
        CheckConstraint(
            "critical_probability >= 0 "
            "AND critical_probability <= 1",
            name="ck_smokehouse_predictions_critical_probability",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    reading_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_readings.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    remaining_drying_time_hours: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    fire_risk_label: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    normal_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    warning_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    critical_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    regression_model_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    classification_model_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    guidance: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    reading: Mapped["SmokehouseReading"] = relationship(
        back_populates="predictions",
    )


# ============================================================
# AUTOMATIC-MONITORING TABLES (migration d3c7f1a9b2e4)
# ============================================================
#
# These mappings mirror the applied migration exactly. Tables are
# created only by Alembic; never call create_all() for them.

IDENTIFIER_PATTERN = "^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"


class SmokehouseMeasurement(Base):
    """
    Smokehouse dimensions and calculated internal volume (metres, m3).
    User-entered measurements are 'unverified' by default.
    """

    __tablename__ = "smokehouse_measurements"

    __table_args__ = (
        UniqueConstraint(
            "id",
            "smokehouse_id",
            name="uq_smokehouse_measurements_id_smokehouse",
        ),
        CheckConstraint(
            "char_length(btrim(smokehouse_id)) > 0",
            name="ck_smokehouse_measurements_smokehouse_id",
        ),
        CheckConstraint(
            "roof_shape IN ('flat', 'gable')",
            name="ck_smokehouse_measurements_roof_shape",
        ),
        CheckConstraint(
            "length_m > 0 AND length_m <= 100 "
            "AND width_m > 0 AND width_m <= 100 "
            "AND wall_height_m > 0 AND wall_height_m <= 30",
            name="ck_smokehouse_measurements_dimensions",
        ),
        CheckConstraint(
            "(roof_shape = 'flat' AND ridge_height_m IS NULL) "
            "OR (roof_shape = 'gable' AND ridge_height_m IS NOT NULL "
            "AND ridge_height_m > wall_height_m AND ridge_height_m <= 30)",
            name="ck_smokehouse_measurements_ridge_height",
        ),
        CheckConstraint(
            "volume_m3 > 0 AND volume_m3 <= 1000000",
            name="ck_smokehouse_measurements_volume_range",
        ),
        CheckConstraint(
            "abs(volume_m3 - (width_m * length_m * wall_height_m "
            "+ CASE WHEN roof_shape = 'gable' "
            "THEN 0.5 * width_m * length_m * "
            "(COALESCE(ridge_height_m, wall_height_m) - wall_height_m) "
            "ELSE 0 END)) <= 0.001",
            name="ck_smokehouse_measurements_volume_geometry",
        ),
        CheckConstraint("unit = 'm'", name="ck_smokehouse_measurements_unit"),
        CheckConstraint(
            "measurement_source IN ('user_entered', 'surveyed')",
            name="ck_smokehouse_measurements_source",
        ),
        CheckConstraint(
            "(verification_status = 'unverified' "
            "AND verified_at IS NULL AND verified_by IS NULL) "
            "OR (verification_status = 'verified' "
            "AND verified_at IS NOT NULL AND verified_by IS NOT NULL)",
            name="ck_smokehouse_measurements_verification",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    smokehouse_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    roof_shape: Mapped[str] = mapped_column(String(20), nullable=False)
    length_m: Mapped[Decimal] = mapped_column(Numeric(7, 3), nullable=False)
    width_m: Mapped[Decimal] = mapped_column(Numeric(7, 3), nullable=False)
    wall_height_m: Mapped[Decimal] = mapped_column(Numeric(7, 3), nullable=False)
    ridge_height_m: Mapped[Decimal | None] = mapped_column(Numeric(7, 3), nullable=True)
    volume_m3: Mapped[Decimal] = mapped_column(Numeric(10, 3), nullable=False)
    unit: Mapped[str] = mapped_column(String(10), nullable=False, default="m", server_default="m")
    measurement_source: Mapped[str] = mapped_column(
        String(20), nullable=False, default="user_entered", server_default="user_entered"
    )
    verification_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="unverified", server_default="unverified"
    )
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    verified_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )


class SmokehouseDevice(Base):
    """
    Registered ESP32 unit. Only a hash of its credential is stored.
    """

    __tablename__ = "smokehouse_devices"

    __table_args__ = (
        UniqueConstraint("device_uid", name="uq_smokehouse_devices_device_uid"),
        CheckConstraint(
            "smokehouse_id IS NULL OR char_length(btrim(smokehouse_id)) > 0",
            name="ck_smokehouse_devices_smokehouse_id",
        ),
        CheckConstraint(
            f"device_uid ~ '{IDENTIFIER_PATTERN}'",
            name="ck_smokehouse_devices_device_uid",
        ),
        CheckConstraint(
            "status IN ('pending', 'active', 'revoked')",
            name="ck_smokehouse_devices_status",
        ),
        CheckConstraint(
            "provisioning_status IN ('not_provisioned', 'provisioned', 'failed')",
            name="ck_smokehouse_devices_provisioning_status",
        ),
        CheckConstraint(
            "token_hash IS NULL OR char_length(token_hash) >= 32",
            name="ck_smokehouse_devices_token_hash_length",
        ),
        CheckConstraint(
            "token_hash IS NULL OR token_issued_at IS NOT NULL",
            name="ck_smokehouse_devices_token_issued",
        ),
        CheckConstraint(
            "token_revoked_at IS NULL OR "
            "(token_issued_at IS NOT NULL AND token_revoked_at >= token_issued_at)",
            name="ck_smokehouse_devices_token_revocation",
        ),
        CheckConstraint(
            "status <> 'active' OR "
            "(token_hash IS NOT NULL AND token_revoked_at IS NULL)",
            name="ck_smokehouse_devices_active_credential",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_uid: Mapped[str] = mapped_column(String(64), nullable=False)
    hardware_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    firmware_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", server_default="pending"
    )
    provisioning_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="not_provisioned", server_default="not_provisioned"
    )
    token_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    token_issued_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    token_revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_telemetry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Owning smokehouse (exact ID); NULL until enrolled by an authorised customer or set by an admin.
    smokehouse_id: Mapped[str | None] = mapped_column(String(50), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    sensors: Mapped[list["SmokehouseDeviceSensor"]] = relationship(back_populates="device")
    assignments: Mapped[list["SmokehouseDeviceAssignment"]] = relationship(back_populates="device")


class SmokehouseDeviceSensor(Base):
    """
    A sensor of a device and the layer it serves. A record does not
    mean the sensor is physically connected; only real telemetry
    can show that.
    """

    __tablename__ = "smokehouse_device_sensors"

    __table_args__ = (
        UniqueConstraint(
            "device_id",
            "sensor_uid",
            name="uq_smokehouse_device_sensors_device_sensor",
        ),
        CheckConstraint(
            "layer_code IN ('L1', 'L2', 'L3')",
            name="ck_smokehouse_device_sensors_layer_code",
        ),
        CheckConstraint(
            f"sensor_uid ~ '{IDENTIFIER_PATTERN}'",
            name="ck_smokehouse_device_sensors_sensor_uid",
        ),
        CheckConstraint(
            "NOT enabled OR (measures_temperature AND measures_humidity)",
            name="ck_smokehouse_device_sensors_capabilities",
        ),
        Index(
            "uq_smokehouse_device_sensors_enabled_layer",
            "device_id",
            "layer_code",
            unique=True,
            postgresql_where=text("enabled"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_devices.id",
            ondelete="RESTRICT",
            name="fk_smokehouse_device_sensors_device",
        ),
        nullable=False,
    )
    layer_code: Mapped[str] = mapped_column(String(20), nullable=False)
    sensor_uid: Mapped[str] = mapped_column(String(64), nullable=False)
    sensor_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    measures_temperature: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    measures_humidity: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    interface_details: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    device: Mapped["SmokehouseDevice"] = relationship(back_populates="sensors")


class SmokehouseDeviceAssignment(Base):
    """
    Device-to-batch assignment. At most one open (released_at IS NULL)
    assignment per device and per batch; released rows stay as history.
    """

    __tablename__ = "smokehouse_device_assignments"

    __table_args__ = (
        CheckConstraint(
            "released_at IS NULL OR released_at >= assigned_at",
            name="ck_smokehouse_device_assignments_release_order",
        ),
        Index(
            "uq_smokehouse_device_assignments_open_device",
            "device_id",
            unique=True,
            postgresql_where=text("released_at IS NULL"),
        ),
        Index(
            "uq_smokehouse_device_assignments_open_batch",
            "batch_id",
            unique=True,
            postgresql_where=text("released_at IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_devices.id",
            ondelete="RESTRICT",
            name="fk_smokehouse_device_assignments_device",
        ),
        nullable=False,
    )
    batch_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_batches.id",
            ondelete="CASCADE",
            name="fk_smokehouse_device_assignments_batch",
        ),
        nullable=False,
        index=True,
    )
    assigned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    device: Mapped["SmokehouseDevice"] = relationship(back_populates="assignments")
    batch: Mapped["SmokehouseBatch"] = relationship(back_populates="device_assignments")


class SmokehouseTelemetryMessage(Base):
    """
    One received telemetry message, unique per device and message id
    (idempotency / replay detection). No payload or credential stored.
    """

    __tablename__ = "smokehouse_telemetry_messages"

    __table_args__ = (
        UniqueConstraint(
            "device_id",
            "message_id",
            name="uq_smokehouse_telemetry_device_message",
        ),
        CheckConstraint(
            f"message_id ~ '{IDENTIFIER_PATTERN}'",
            name="ck_smokehouse_telemetry_message_id",
        ),
        CheckConstraint(
            "protocol_version > 0",
            name="ck_smokehouse_telemetry_protocol_version",
        ),
        CheckConstraint(
            "reading_count >= 0",
            name="ck_smokehouse_telemetry_reading_count",
        ),
        CheckConstraint(
            "processing_status IN "
            "('received', 'processed', 'partially_processed', 'rejected')",
            name="ck_smokehouse_telemetry_processing_status",
        ),
        CheckConstraint(
            "processing_status <> 'rejected' OR error_detail IS NOT NULL",
            name="ck_smokehouse_telemetry_rejection_reason",
        ),
        Index(
            "ix_smokehouse_telemetry_device_received",
            "device_id",
            "received_at",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[int] = mapped_column(
        ForeignKey(
            "smokehouse_devices.id",
            ondelete="RESTRICT",
            name="fk_smokehouse_telemetry_messages_device",
        ),
        nullable=False,
    )
    message_id: Mapped[str] = mapped_column(String(64), nullable=False)
    protocol_version: Mapped[int] = mapped_column(Integer, nullable=False)
    firmware_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    processing_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="received", server_default="received"
    )
    reading_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    error_detail: Mapped[str | None] = mapped_column(String(500), nullable=True)


class SmokehouseAccessKey(Base):
    """UNUSED since access keys were removed (the table stays; dropping it needs a migration)."""

    __tablename__ = "smokehouse_access_keys"
    __table_args__ = (
        UniqueConstraint("key_hash", name="uq_smokehouse_access_keys_key_hash"),
        CheckConstraint("char_length(btrim(smokehouse_id)) > 0", name="ck_smokehouse_access_keys_smokehouse_id"),
        CheckConstraint("key_hash ~ '^[0-9a-f]{64}$'", name="ck_smokehouse_access_keys_key_hash_hex"),
        CheckConstraint("revoked_at IS NULL OR revoked_at >= created_at", name="ck_smokehouse_access_keys_revoked_after_created"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    smokehouse_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    key_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False)
    label: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=text("now()"), nullable=False)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

