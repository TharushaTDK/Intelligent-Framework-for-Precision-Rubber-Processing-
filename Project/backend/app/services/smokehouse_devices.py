"""
Component 3: customer device management (enrolment, credentials, assignment,
status) for ESP32 smokehouse monitors.

A device belongs to one smokehouse at a time (smokehouse_devices.smokehouse_id,
exact ID). There are no access keys: any app user can manage devices.

Connection methods. The ESP32 reaches the backend in exactly one of two
ways, both through the authenticated /device/telemetry endpoint:
  * USB  - the phone (or laptop bridge + emulator) reads the sensors over
           USB and posts them as the device ("usb-<slot>" message ids);
  * Wi-Fi - the ESP32 firmware posts by itself over HTTPS ("m-<n>" ids).
Only the holder of the device's CURRENT credential can post. Switching
method rotates the credential and hands the new one to the new path only,
so the old path is rejected by the server (401): both paths can never be
authoritative at the same time. A slot guard additionally stores at most
one device reading per layer per 10-minute slot.

Status values are derived from stored telemetry; nothing is reported as
connected without a real, recent telemetry message.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models.smokehouse import (
    SmokehouseBatch,
    SmokehouseDevice,
    SmokehouseDeviceAssignment,
    SmokehouseDeviceSensor,
    SmokehouseLayer,
    SmokehouseReading,
    SmokehouseTelemetryMessage,
)
from backend.app.services.smokehouse_service import (
    MONITORING_STALE_AFTER,
    TELEMETRY_SLOT,
    SmokehouseConflictError,
    SmokehouseNotFoundError,
    SmokehouseServiceError,
    SmokehouseValidationError,
    _parse_sensor_faults,
    assign_device_to_batch,
    issue_device_credential,
    revoke_device_credential,
    telemetry_slot_start,
)

DEVICE_UID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{3,64}$")

# Two-bus SHT31 layout of the Component 3 firmware (include/config.h).
SENSOR_LAYOUT = (
    ("L1", "bus1 0x44"),
    ("L2", "bus1 0x45"),
    ("L3", "bus2 0x44"),
)


def _method_of(message_id: str | None) -> str | None:
    if not message_id:
        return None
    if message_id.startswith("usb-"):
        return "usb"
    if message_id.startswith("m-"):
        return "wifi"
    return "other"


# ------------------------------------------------------------ lookup


def get_owned_device(db: Session, device_uid: str) -> SmokehouseDevice:
    """The registered device (else 'not found')."""

    try:
        device = db.scalar(
            select(SmokehouseDevice)
            .options(selectinload(SmokehouseDevice.sensors))
            .where(SmokehouseDevice.device_uid == device_uid)
        )
    except SQLAlchemyError as exc:
        raise SmokehouseServiceError("Database error while loading the device.") from exc
    if device is None:
        raise SmokehouseNotFoundError("Device not found.")
    return device


def list_owned_devices(db: Session) -> list[SmokehouseDevice]:
    try:
        return list(
            db.scalars(
                select(SmokehouseDevice)
                .options(selectinload(SmokehouseDevice.sensors))
                .order_by(SmokehouseDevice.smokehouse_id, SmokehouseDevice.device_uid)
            )
        )
    except SQLAlchemyError as exc:
        raise SmokehouseServiceError("Database error while listing devices.") from exc


# ------------------------------------------------------------ enrolment / credentials


def enroll_device(
    db: Session,
    *,
    smokehouse_id: str,
    device_uid: str,
    hardware_model: str | None,
    firmware_version: str | None,
) -> tuple[SmokehouseDevice, str]:
    """Register the ESP32 for a smokehouse (or re-enrol / move it) and issue a
    NEW credential. Any previous credential of the device stops working. A
    device that is monitoring a running batch cannot be moved to another
    smokehouse until that batch ends or the device is released."""

    smokehouse_id = (smokehouse_id or "").strip()
    if not smokehouse_id or len(smokehouse_id) > 50:
        raise SmokehouseValidationError("Smokehouse ID must be 1-50 characters.")
    if not DEVICE_UID_PATTERN.match(device_uid or ""):
        raise SmokehouseValidationError("device_uid must be 3-64 characters: letters, digits, '.', '_', ':' or '-'.")
    try:
        device = db.scalar(select(SmokehouseDevice).where(SmokehouseDevice.device_uid == device_uid))
        if device is not None and device.smokehouse_id != smokehouse_id:
            if _open_assignment(db, device) is not None:
                raise SmokehouseConflictError("This ESP32 is monitoring a running batch of another smokehouse. Complete that batch or release the device first.")
            device.smokehouse_id = smokehouse_id
        if device is None:
            device = SmokehouseDevice(device_uid=device_uid, smokehouse_id=smokehouse_id)
            db.add(device)
        device.hardware_model = (hardware_model or "").strip()[:100] or device.hardware_model
        device.firmware_version = (firmware_version or "").strip()[:50] or device.firmware_version
        token = issue_device_credential(device)
        device.status = "active"
        device.provisioning_status = "provisioned"
        db.flush()
        enabled = set(
            db.scalars(
                select(SmokehouseDeviceSensor.layer_code).where(
                    SmokehouseDeviceSensor.device_id == device.id, SmokehouseDeviceSensor.enabled.is_(True)
                )
            )
        )
        for layer_code, interface in SENSOR_LAYOUT:
            if layer_code not in enabled:
                db.add(
                    SmokehouseDeviceSensor(
                        device_id=device.id,
                        layer_code=layer_code,
                        sensor_uid=f"{device_uid[:50]}-sht31-{layer_code.lower()}",
                        sensor_model="SHT31",
                        interface_details=interface,
                    )
                )
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise SmokehouseConflictError("The device registration conflicts with existing records.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise SmokehouseServiceError("Database error while registering the device.") from exc
    db.refresh(device)
    return device, token


def rotate_credential(db: Session, device: SmokehouseDevice) -> str:
    """New credential for the path the customer switches to; the old one stops working at once."""

    if device.status != "active":
        raise SmokehouseConflictError("The device is revoked; enrol it again first.")
    try:
        token = issue_device_credential(device)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise SmokehouseServiceError("Database error while issuing a new device credential.") from exc
    return token


def _open_assignment(db: Session, device: SmokehouseDevice) -> SmokehouseDeviceAssignment | None:
    return db.scalar(
        select(SmokehouseDeviceAssignment).where(
            SmokehouseDeviceAssignment.device_id == device.id,
            SmokehouseDeviceAssignment.released_at.is_(None),
        )
    )


def release_device(db: Session, device: SmokehouseDevice) -> bool:
    try:
        assignment = _open_assignment(db, device)
        if assignment is None:
            return False
        assignment.released_at = max(datetime.now(timezone.utc), assignment.assigned_at)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise SmokehouseServiceError("Database error while releasing the device.") from exc
    return True


def revoke_device(db: Session, device: SmokehouseDevice) -> None:
    """Credential revoked (telemetry rejected) and the device released from its batch."""

    try:
        assignment = _open_assignment(db, device)
        if assignment is not None:
            assignment.released_at = max(datetime.now(timezone.utc), assignment.assigned_at)
        revoke_device_credential(device)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise SmokehouseServiceError("Database error while revoking the device.") from exc


def assign_owned_device(db: Session, device: SmokehouseDevice, batch_code: str) -> SmokehouseBatch:
    """Assign to an active automatic batch of the SAME smokehouse."""

    try:
        batch = db.scalar(
            select(SmokehouseBatch)
            .options(selectinload(SmokehouseBatch.layers), selectinload(SmokehouseBatch.device_assignments))
            .where(SmokehouseBatch.batch_code == (batch_code or "").strip())
        )
    except SQLAlchemyError as exc:
        raise SmokehouseServiceError("Database error while loading the batch.") from exc
    if batch is None or batch.smokehouse_id != device.smokehouse_id:
        raise SmokehouseNotFoundError("Batch not found for this device's smokehouse.")
    assign_device_to_batch(db, device, batch)
    db.refresh(batch)
    return batch


# ------------------------------------------------------------ status


def device_status(db: Session, device: SmokehouseDevice, now: datetime | None = None) -> dict:
    """Connection and sensor status from stored telemetry (never assumed)."""

    now = now or datetime.now(timezone.utc)
    try:
        assignment = _open_assignment(db, device)
        batch = db.get(SmokehouseBatch, assignment.batch_id) if assignment else None
        last_message = db.scalar(
            select(SmokehouseTelemetryMessage)
            .where(SmokehouseTelemetryMessage.device_id == device.id)
            .order_by(SmokehouseTelemetryMessage.received_at.desc(), SmokehouseTelemetryMessage.id.desc())
            .limit(1)
        )
        # Telemetry accepted with the CURRENT credential: both timestamps come
        # from the application clock (never compared with the database clock).
        on_current_credential = (
            device.token_issued_at is not None
            and device.last_telemetry_at is not None
            and device.last_telemetry_at >= device.token_issued_at
        )
        per_layer = dict(
            db.execute(
                select(SmokehouseLayer.layer_code, func.max(SmokehouseReading.recorded_at))
                .join(SmokehouseLayer, SmokehouseReading.layer_id == SmokehouseLayer.id)
                .where(SmokehouseReading.device_id == device.id)
                .group_by(SmokehouseLayer.layer_code)
            ).all()
        )
    except SQLAlchemyError as exc:
        raise SmokehouseServiceError("Database error while loading device status.") from exc

    last_reading_at = max(per_layer.values()) if per_layer else None
    fresh = device.last_telemetry_at is not None and now - device.last_telemetry_at <= MONITORING_STALE_AFTER
    if device.status != "active":
        connection = "revoked"
    elif device.last_telemetry_at is None:
        connection = "never_connected"
    elif not on_current_credential:
        connection = "awaiting_first_reading"  # credential just issued/rotated
    else:
        connection = "receiving" if fresh else "not_reporting"

    faults = _parse_sensor_faults(last_message.error_detail) if last_message is not None else {}
    configured = {s.layer_code for s in device.sensors if s.enabled}
    sensors = []
    for layer_code, _ in SENSOR_LAYOUT:
        last = per_layer.get(layer_code)
        if layer_code not in configured:
            state = "not_configured"
        elif layer_code in faults:
            state = "fault"
        elif last is not None and now - last <= MONITORING_STALE_AFTER:
            state = "ok"
        else:
            state = "no_recent_reading"
        sensors.append({"layer_code": layer_code, "state": state, "fault": faults.get(layer_code), "last_reading_at": last})

    next_expected = None
    if last_reading_at is not None and fresh and batch is not None and batch.status == "active":
        next_expected = telemetry_slot_start(last_reading_at) + TELEMETRY_SLOT

    return {
        "device_uid": device.device_uid,
        "smokehouse_id": device.smokehouse_id,
        "hardware_model": device.hardware_model,
        "firmware_version": device.firmware_version,
        "status": device.status,
        "credential_issued_at": device.token_issued_at,
        "connection": connection,
        "connection_method": _method_of(last_message.message_id) if on_current_credential and last_message else None,
        "last_method": _method_of(last_message.message_id) if last_message else None,
        "last_telemetry_at": device.last_telemetry_at,
        "last_reading_at": last_reading_at,
        "next_expected_reading_at": next_expected,
        "assigned_batch_code": batch.batch_code if batch else None,
        "assigned_batch_status": batch.status if batch else None,
        "sensors": sensors,
    }
