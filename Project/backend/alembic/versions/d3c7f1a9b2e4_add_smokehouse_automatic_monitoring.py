"""add smokehouse automatic monitoring foundation (Component 3)

Revision ID: d3c7f1a9b2e4
Revises: c4a1d7e9f2b6
Create Date: 2026-11-28 12:00:00.000000

Component 3 only. Adds persistence for:
  - batch reading mode (manual / automatic)
  - smokehouse measurements and a per-batch measurement snapshot
  - ESP32 device registry (credential HASH only)
  - per-layer sensor registration
  - device-to-batch assignments (one open assignment per device and per batch)
  - telemetry message tracking (idempotency / replay detection)
  - device provenance for readings

No rows are inserted, no credentials are generated, no existing row is
updated, and no pre-existing table is dropped. Fire-alarm tables are
deliberately deferred until the alarm controller is identified.

Numeric policy
--------------
Dimensions are NUMERIC(7,3) metres (1 mm resolution) and volume is
NUMERIC(10,3) cubic metres (1 litre resolution). The writing service must
compute the volume from the stored, already-rounded dimensions using exact
decimal arithmetic and round half-up to 3 decimal places:

    flat:  width * length * wall_height
    gable: width * length * wall_height
           + 0.5 * width * length * (ridge_height - wall_height)

The geometry CHECK accepts a difference of at most 0.001 m3 from that
expression. Upper bounds on every dimension and on volume also reject
NaN and Infinity (PostgreSQL orders NaN above all numbers).

Every composite CHECK below is written so that it cannot evaluate to
NULL (UNKNOWN) for a row that violates the rule.

WARNING (downgrade): downgrading drops every device, sensor, assignment,
telemetry and measurement record and every batch's reading_mode. Once real
automatic-monitoring data exists, never downgrade without a verified backup.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d3c7f1a9b2e4"
down_revision: Union[str, Sequence[str], None] = "c4a1d7e9f2b6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


TIMESTAMP = sa.DateTime(timezone=True)
METRES = sa.Numeric(7, 3)
CUBIC_METRES = sa.Numeric(10, 3)
IDENTIFIER_PATTERN = "^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"


def upgrade() -> None:
    """Upgrade schema."""

    # --------------------------------------------------------------
    # 1. Batch reading mode
    # --------------------------------------------------------------
    # The server default keeps every existing batch (all readings are
    # manual) and every current API insert (which does not yet send a
    # reading_mode) valid until the ORM and API are updated.
    op.add_column(
        "smokehouse_batches",
        sa.Column(
            "reading_mode",
            sa.String(length=20),
            nullable=False,
            server_default="manual",
        ),
    )
    op.create_check_constraint(
        "ck_smokehouse_batches_reading_mode",
        "smokehouse_batches",
        "reading_mode IN ('manual', 'automatic')",
    )

    # --------------------------------------------------------------
    # 2. Smokehouse measurements
    # --------------------------------------------------------------
    op.create_table(
        "smokehouse_measurements",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("smokehouse_id", sa.String(length=50), nullable=False),
        sa.Column("roof_shape", sa.String(length=20), nullable=False),
        sa.Column("length_m", METRES, nullable=False),
        sa.Column("width_m", METRES, nullable=False),
        sa.Column("wall_height_m", METRES, nullable=False),
        sa.Column("ridge_height_m", METRES, nullable=True),
        sa.Column("volume_m3", CUBIC_METRES, nullable=False),
        sa.Column("unit", sa.String(length=10), nullable=False, server_default="m"),
        sa.Column(
            "measurement_source",
            sa.String(length=20),
            nullable=False,
            server_default="user_entered",
        ),
        sa.Column(
            "verification_status",
            sa.String(length=20),
            nullable=False,
            server_default="unverified",
        ),
        sa.Column("verified_at", TIMESTAMP, nullable=True),
        sa.Column("verified_by", sa.String(length=100), nullable=True),
        sa.Column("measured_at", TIMESTAMP, nullable=False),
        sa.Column(
            "created_at",
            TIMESTAMP,
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id"),
        # Target of the batch snapshot composite foreign key.
        sa.UniqueConstraint(
            "id",
            "smokehouse_id",
            name="uq_smokehouse_measurements_id_smokehouse",
        ),
        sa.CheckConstraint(
            "char_length(btrim(smokehouse_id)) > 0",
            name="ck_smokehouse_measurements_smokehouse_id",
        ),
        sa.CheckConstraint(
            "roof_shape IN ('flat', 'gable')",
            name="ck_smokehouse_measurements_roof_shape",
        ),
        sa.CheckConstraint(
            "length_m > 0 AND length_m <= 100 "
            "AND width_m > 0 AND width_m <= 100 "
            "AND wall_height_m > 0 AND wall_height_m <= 30",
            name="ck_smokehouse_measurements_dimensions",
        ),
        sa.CheckConstraint(
            "(roof_shape = 'flat' AND ridge_height_m IS NULL) "
            "OR (roof_shape = 'gable' AND ridge_height_m IS NOT NULL "
            "AND ridge_height_m > wall_height_m AND ridge_height_m <= 30)",
            name="ck_smokehouse_measurements_ridge_height",
        ),
        sa.CheckConstraint(
            "volume_m3 > 0 AND volume_m3 <= 1000000",
            name="ck_smokehouse_measurements_volume_range",
        ),
        sa.CheckConstraint(
            "abs(volume_m3 - (width_m * length_m * wall_height_m "
            "+ CASE WHEN roof_shape = 'gable' "
            "THEN 0.5 * width_m * length_m * "
            "(COALESCE(ridge_height_m, wall_height_m) - wall_height_m) "
            "ELSE 0 END)) <= 0.001",
            name="ck_smokehouse_measurements_volume_geometry",
        ),
        sa.CheckConstraint(
            "unit = 'm'",
            name="ck_smokehouse_measurements_unit",
        ),
        sa.CheckConstraint(
            "measurement_source IN ('user_entered', 'surveyed')",
            name="ck_smokehouse_measurements_source",
        ),
        sa.CheckConstraint(
            "(verification_status = 'unverified' "
            "AND verified_at IS NULL AND verified_by IS NULL) "
            "OR (verification_status = 'verified' "
            "AND verified_at IS NOT NULL AND verified_by IS NOT NULL)",
            name="ck_smokehouse_measurements_verification",
        ),
    )
    op.create_index(
        "ix_smokehouse_measurements_smokehouse_id",
        "smokehouse_measurements",
        ["smokehouse_id"],
    )

    # --------------------------------------------------------------
    # 3. Batch measurement snapshot
    # --------------------------------------------------------------
    # Composite FK: a batch may only reference a measurement of its own
    # smokehouse. MATCH SIMPLE leaves existing batches (NULL) unchecked.
    op.add_column(
        "smokehouse_batches",
        sa.Column("measurement_id", sa.Integer(), nullable=True),
    )
    op.create_foreign_key(
        "fk_smokehouse_batches_measurement",
        "smokehouse_batches",
        "smokehouse_measurements",
        ["measurement_id", "smokehouse_id"],
        ["id", "smokehouse_id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ix_smokehouse_batches_measurement_id",
        "smokehouse_batches",
        ["measurement_id"],
    )

    # --------------------------------------------------------------
    # 4. ESP32 device registry (no devices or credentials created here)
    # --------------------------------------------------------------
    op.create_table(
        "smokehouse_devices",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("device_uid", sa.String(length=64), nullable=False),
        sa.Column("hardware_model", sa.String(length=100), nullable=True),
        sa.Column("firmware_version", sa.String(length=50), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="pending"),
        sa.Column(
            "provisioning_status",
            sa.String(length=20),
            nullable=False,
            server_default="not_provisioned",
        ),
        sa.Column("token_hash", sa.String(length=128), nullable=True),
        sa.Column("token_issued_at", TIMESTAMP, nullable=True),
        sa.Column("token_revoked_at", TIMESTAMP, nullable=True),
        sa.Column("last_heartbeat_at", TIMESTAMP, nullable=True),
        sa.Column("last_telemetry_at", TIMESTAMP, nullable=True),
        sa.Column(
            "created_at",
            TIMESTAMP,
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("device_uid", name="uq_smokehouse_devices_device_uid"),
        sa.CheckConstraint(
            f"device_uid ~ '{IDENTIFIER_PATTERN}'",
            name="ck_smokehouse_devices_device_uid",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'active', 'revoked')",
            name="ck_smokehouse_devices_status",
        ),
        sa.CheckConstraint(
            "provisioning_status IN ('not_provisioned', 'provisioned', 'failed')",
            name="ck_smokehouse_devices_provisioning_status",
        ),
        sa.CheckConstraint(
            "token_hash IS NULL OR char_length(token_hash) >= 32",
            name="ck_smokehouse_devices_token_hash_length",
        ),
        sa.CheckConstraint(
            "token_hash IS NULL OR token_issued_at IS NOT NULL",
            name="ck_smokehouse_devices_token_issued",
        ),
        sa.CheckConstraint(
            "token_revoked_at IS NULL OR "
            "(token_issued_at IS NOT NULL AND token_revoked_at >= token_issued_at)",
            name="ck_smokehouse_devices_token_revocation",
        ),
        sa.CheckConstraint(
            "status <> 'active' OR "
            "(token_hash IS NOT NULL AND token_revoked_at IS NULL)",
            name="ck_smokehouse_devices_active_credential",
        ),
    )

    # --------------------------------------------------------------
    # 5. Per-layer sensor registration
    # --------------------------------------------------------------
    op.create_table(
        "smokehouse_device_sensors",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("layer_code", sa.String(length=20), nullable=False),
        sa.Column("sensor_uid", sa.String(length=64), nullable=False),
        sa.Column("sensor_model", sa.String(length=100), nullable=True),
        sa.Column(
            "measures_temperature",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
        sa.Column(
            "measures_humidity",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("interface_details", sa.String(length=200), nullable=True),
        sa.Column(
            "created_at",
            TIMESTAMP,
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["device_id"],
            ["smokehouse_devices.id"],
            name="fk_smokehouse_device_sensors_device",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "device_id",
            "sensor_uid",
            name="uq_smokehouse_device_sensors_device_sensor",
        ),
        sa.CheckConstraint(
            "layer_code IN ('L1', 'L2', 'L3')",
            name="ck_smokehouse_device_sensors_layer_code",
        ),
        sa.CheckConstraint(
            f"sensor_uid ~ '{IDENTIFIER_PATTERN}'",
            name="ck_smokehouse_device_sensors_sensor_uid",
        ),
        # A reading always needs both values, so an enabled sensor must
        # provide both.
        sa.CheckConstraint(
            "NOT enabled OR (measures_temperature AND measures_humidity)",
            name="ck_smokehouse_device_sensors_capabilities",
        ),
    )
    # At most one enabled sensor per layer per device.
    op.create_index(
        "uq_smokehouse_device_sensors_enabled_layer",
        "smokehouse_device_sensors",
        ["device_id", "layer_code"],
        unique=True,
        postgresql_where=sa.text("enabled"),
    )

    # --------------------------------------------------------------
    # 6. Device-to-batch assignments
    # --------------------------------------------------------------
    op.create_table(
        "smokehouse_device_assignments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("batch_id", sa.Integer(), nullable=False),
        sa.Column(
            "assigned_at",
            TIMESTAMP,
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("released_at", TIMESTAMP, nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["device_id"],
            ["smokehouse_devices.id"],
            name="fk_smokehouse_device_assignments_device",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["batch_id"],
            ["smokehouse_batches.id"],
            name="fk_smokehouse_device_assignments_batch",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "released_at IS NULL OR released_at >= assigned_at",
            name="ck_smokehouse_device_assignments_release_order",
        ),
    )
    op.create_index(
        "uq_smokehouse_device_assignments_open_device",
        "smokehouse_device_assignments",
        ["device_id"],
        unique=True,
        postgresql_where=sa.text("released_at IS NULL"),
    )
    op.create_index(
        "uq_smokehouse_device_assignments_open_batch",
        "smokehouse_device_assignments",
        ["batch_id"],
        unique=True,
        postgresql_where=sa.text("released_at IS NULL"),
    )
    op.create_index(
        "ix_smokehouse_device_assignments_batch_id",
        "smokehouse_device_assignments",
        ["batch_id"],
    )

    # --------------------------------------------------------------
    # 7. Telemetry message tracking (no payload or credentials stored)
    # --------------------------------------------------------------
    op.create_table(
        "smokehouse_telemetry_messages",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("message_id", sa.String(length=64), nullable=False),
        sa.Column("protocol_version", sa.Integer(), nullable=False),
        sa.Column("firmware_version", sa.String(length=50), nullable=True),
        sa.Column("sent_at", TIMESTAMP, nullable=False),
        sa.Column(
            "received_at",
            TIMESTAMP,
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "processing_status",
            sa.String(length=30),
            nullable=False,
            server_default="received",
        ),
        sa.Column("reading_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("error_detail", sa.String(length=500), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["device_id"],
            ["smokehouse_devices.id"],
            name="fk_smokehouse_telemetry_messages_device",
            ondelete="RESTRICT",
        ),
        # Idempotency / replay detection.
        sa.UniqueConstraint(
            "device_id",
            "message_id",
            name="uq_smokehouse_telemetry_device_message",
        ),
        sa.CheckConstraint(
            f"message_id ~ '{IDENTIFIER_PATTERN}'",
            name="ck_smokehouse_telemetry_message_id",
        ),
        sa.CheckConstraint(
            "protocol_version > 0",
            name="ck_smokehouse_telemetry_protocol_version",
        ),
        sa.CheckConstraint(
            "reading_count >= 0",
            name="ck_smokehouse_telemetry_reading_count",
        ),
        sa.CheckConstraint(
            "processing_status IN "
            "('received', 'processed', 'partially_processed', 'rejected')",
            name="ck_smokehouse_telemetry_processing_status",
        ),
        sa.CheckConstraint(
            "processing_status <> 'rejected' OR error_detail IS NOT NULL",
            name="ck_smokehouse_telemetry_rejection_reason",
        ),
    )
    op.create_index(
        "ix_smokehouse_telemetry_device_received",
        "smokehouse_telemetry_messages",
        ["device_id", "received_at"],
    )

    # --------------------------------------------------------------
    # 8. Reading provenance
    # --------------------------------------------------------------
    # Nullable: manual readings (all existing rows) have no device.
    # RESTRICT: a device that produced readings cannot be deleted, so
    # provenance is never silently lost; devices are revoked instead.
    op.add_column(
        "smokehouse_readings",
        sa.Column("device_id", sa.Integer(), nullable=True),
    )
    op.create_foreign_key(
        "fk_smokehouse_readings_device",
        "smokehouse_readings",
        "smokehouse_devices",
        ["device_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ix_smokehouse_readings_device_id",
        "smokehouse_readings",
        ["device_id"],
    )
    op.create_check_constraint(
        "ck_smokehouse_readings_device_source",
        "smokehouse_readings",
        "device_id IS NULL OR source = 'iot'",
    )


def downgrade() -> None:
    """Downgrade schema.

    WARNING: drops all device, sensor, assignment, telemetry and
    measurement records and every batch's reading_mode. Pre-existing
    smokehouse tables and their original columns are not dropped.
    """

    # 8. Reading provenance
    op.drop_constraint(
        "ck_smokehouse_readings_device_source",
        "smokehouse_readings",
        type_="check",
    )
    op.drop_index("ix_smokehouse_readings_device_id", table_name="smokehouse_readings")
    op.drop_constraint(
        "fk_smokehouse_readings_device",
        "smokehouse_readings",
        type_="foreignkey",
    )
    op.drop_column("smokehouse_readings", "device_id")

    # 7. Telemetry
    op.drop_index(
        "ix_smokehouse_telemetry_device_received",
        table_name="smokehouse_telemetry_messages",
    )
    op.drop_table("smokehouse_telemetry_messages")

    # 6. Assignments
    op.drop_index(
        "ix_smokehouse_device_assignments_batch_id",
        table_name="smokehouse_device_assignments",
    )
    op.drop_index(
        "uq_smokehouse_device_assignments_open_batch",
        table_name="smokehouse_device_assignments",
    )
    op.drop_index(
        "uq_smokehouse_device_assignments_open_device",
        table_name="smokehouse_device_assignments",
    )
    op.drop_table("smokehouse_device_assignments")

    # 5. Sensors
    op.drop_index(
        "uq_smokehouse_device_sensors_enabled_layer",
        table_name="smokehouse_device_sensors",
    )
    op.drop_table("smokehouse_device_sensors")

    # 4. Devices
    op.drop_table("smokehouse_devices")

    # 3. Batch measurement snapshot
    op.drop_index("ix_smokehouse_batches_measurement_id", table_name="smokehouse_batches")
    op.drop_constraint(
        "fk_smokehouse_batches_measurement",
        "smokehouse_batches",
        type_="foreignkey",
    )
    op.drop_column("smokehouse_batches", "measurement_id")

    # 2. Measurements
    op.drop_index(
        "ix_smokehouse_measurements_smokehouse_id",
        table_name="smokehouse_measurements",
    )
    op.drop_table("smokehouse_measurements")

    # 1. Batch reading mode
    op.drop_constraint(
        "ck_smokehouse_batches_reading_mode",
        "smokehouse_batches",
        type_="check",
    )
    op.drop_column("smokehouse_batches", "reading_mode")
