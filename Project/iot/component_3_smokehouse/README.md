# Component 3 — Smokehouse ESP32 Integration Specification

Status: The Component 3 dataset was collected using a physical standard ESP32 Dev Module connected to DHT22 temperature and humidity sensors installed in the rubber smokehouse environment. Do not attribute this dataset collection to the ESP32-S3 firmware: the S3 firmware path described in this document is a separate implementation and supports SHT31 sensors. The S3 `config.h` wiring configuration is dated 2026-11-29, after the dataset collection period ended on 2026-09-10, so it is not evidence of the hardware or wiring used to collect the dataset. Backend, device-management, firmware and Android USB components are present in the project; implementation or compilation status must not be presented as proof of completed physical validation unless dated test evidence is recorded. The firmware is built with PlatformIO, and the Android USB module has a compile task; the full Android debug APK build remains unresolved on the current computer due to a CMake/Ninja failure involving the third-party `react-native-worklets` native library and the project path.

This document records what the existing backend already provides, what the ESP32
side must do, and the database, security and provisioning work still required.

---

## 1. What already exists (backend)

| Capability | Where | Behaviour |
|---|---|---|
| Batches, layers L1–L3, readings, predictions | `backend/app/database/models/smokehouse.py`, migration `e9b8f382dfa1` | Batches are isolated by `batch_id`; layers are unique per batch |
| Reading source | `smokehouse_readings.source` | `manual` or `iot` (CHECK constraint) |
| One reading per layer and timestamp | `uq_smokehouse_reading_layer_time` | A duplicate returns HTTP 409 and creates no second prediction |
| Reading + prediction in one transaction | `create_reading_and_prediction()` in `backend/app/services/smokehouse_service.py` | Inference runs first; reading and prediction are committed together or not at all |
| Rejections | same function | Batch not active → 409; duplicate timestamp → 409; older than the layer's latest reading → 409; earlier than batch start → 422; more than 5 minutes in the future → 422 |
| Missing history | `backend/app/ml/component_3_smokehouse/feature_builder.py` | Gaps become missing values handled by the trained imputer; nothing is backfilled |

Device telemetry is authenticated per device (section 4). The rest of the backend
still has **no user authentication**: batch creation, completion and the manual
reading route are open to anyone who can reach the server.

## 1A. Component 3 dataset profile

The `Component3_Dataset.csv` dataset contains readings from two smokehouses over
the period **2026-08-10 to 2026-09-10**. It covers 12 batches (six per smokehouse),
with three monitored layers per batch.

| Dataset item | Recorded details |
|---|---:|
| Smokehouses | 2 (`SH01`, `SH02`) |
| Batches | 12 (6 per smokehouse) |
| Layers | 3 per batch |
| Data period | 2026-08-10 to 2026-09-10 |
| Reading rows | 24,463 |
| Normal fire-risk labels | 23,371 |
| Warning fire-risk labels | 936 |
| Critical fire-risk labels | 156 |
| Rows with missing sensor values | 16 |

The fire-risk label counts total 24,463 rows: 23,371 Normal, 936 Warning and
156 Critical. The dataset includes 16 rows with missing sensor values; these
should remain identifiable as missing data rather than being silently replaced
with fabricated readings. The dataset profile describes the supplied CSV and
should be kept distinct from live telemetry counts collected by the deployed
ESP32 system.

## 2. Hardware configuration and data-collection setup

The physical setup used to collect the Component 3 dataset was a standard ESP32 Dev
Module connected to DHT22 (AM2302) temperature and humidity sensors. This is the
hardware configuration to cite when describing the dataset collection.

The ESP32-S3 firmware is a separate code path. Its sensor implementation supports
SHT31; it does not establish that an ESP32-S3 with DHT22 sensors collected the dataset.
The S3 `config.h` wiring entry is dated 2026-11-29, which is later than the dataset
period (2026-08-10 to 2026-09-10). Therefore, that configuration must not be used as
historical evidence for the dataset's sensor wiring. Keep the two board/sensor
configurations clearly distinguished in this document and in project reporting.

### Smokehouse environment and sensor suitability

The dataset readings were collected in the rubber smokehouse environment using the
standard ESP32 Dev Module and connected DHT22 sensors. The DHT22 is the sensor used
for that physical data-collection setup. The SHT31 references elsewhere describe the
separate ESP32-S3 firmware implementation, not the dataset collection hardware.

The backend accepts −40…125 °C and 0…100 % RH. These are API validation ranges; they
should not be presented as measured operating limits or as proof of a particular
sensor's suitability. Record any future probe housing, cable, connector or enclosure
changes together with the corresponding test evidence.

### Smokehouse environment and sensor suitability

The dataset readings were collected in the rubber smokehouse environment using the
standard ESP32 Dev Module and connected DHT22 sensors. The DHT22 is the sensor used
for that physical data-collection setup. The SHT31 references elsewhere describe the
separate ESP32-S3 firmware implementation, not the dataset collection hardware.

The backend accepts −40…125 °C and 0…100 % RH. These are API validation ranges; they
should not be presented as measured operating limits or as proof of a particular
sensor's suitability. Record any future probe housing, cable, connector or enclosure
changes together with the corresponding test evidence.

## 3. Firmware responsibilities

(Summary. The detailed design is in section 8.)

- Read each configured layer sensor every **10 minutes**, on boundaries counted from
  the device's assignment to a batch.
- Obtain time from NTP before reporting; send `recorded_at` in UTC as the moment the
  sample was **acquired**, never the moment it was sent.
- Report sensor faults explicitly; never send a substitute or last-known value as a
  new reading.
- Buffer unsent readings in non-volatile storage across Wi-Fi loss and restarts, and
  send them **oldest first per layer** (the backend rejects a reading older than the
  layer's latest stored reading).
- Give every message a unique `message_id` and **reuse it on every retry**; set
  `sent_at` to the time of each transmission attempt. A retry of a known message gets
  HTTP 200 `duplicate: true` and is never processed twice.
- Never store Wi-Fi passwords or the device token in logs; store them in encrypted NVS.
- Never use the server response to drive an alarm: predictions are not returned to
  the device, and the experimental fire-risk model is not an alarm.

## 4. Telemetry contract (implemented in Phase 6)

`POST /api/v1/smokehouse/device/telemetry` over **HTTPS**, with
`Authorization: Bearer <device token>`.

```json
{
  "protocol_version": 1,
  "device_id": "esp32-<factory MAC-derived identifier>",
  "message_id": "<boot_count>-<sequence>",
  "firmware_version": "x.y.z",
  "sent_at": "2026-11-28T10:00:05Z",
  "readings": [
    {
      "layer_code": "L1",
      "recorded_at": "2026-11-28T10:00:00Z",
      "temperature_c": 52.4,
      "humidity_pct": 41.0,
      "sensor_status": "ok"
    }
  ],
  "device_status": { "uptime_s": 86400, "wifi_rssi_dbm": -61, "buffered_count": 0 }
}
```

- The device **does not choose the batch**. The backend resolves the batch from the
  device's active assignment, so a device can never write into an unrelated batch.
- `sensor_status` values: `ok`, `read_error`, `out_of_range`, `not_present`. Only `ok`
  readings become `smokehouse_readings` rows (`source = "iot"`); faults are recorded
  as device health, not as readings.
- Each `ok` reading is passed to the existing `create_reading_and_prediction()` as a
  `SmokehouseReadingCreate` with `source="iot"`. A 409 duplicate is reported back as
  "already stored"; other rejections are returned per reading with their reason.
- Replay protection: `(device_id, message_id)` is unique and is reserved before any
  reading is processed (safe under concurrent retries).

**Implementation:** `require_authenticated_device` and `receive_device_telemetry` in
`backend/app/api/routes/smokehouse.py`; `authenticate_device_token` and
`ingest_device_telemetry` in `backend/app/services/smokehouse_service.py`.

| Rule | Behaviour |
|---|---|
| Authentication | `Authorization: Bearer <token>` (scheme case-insensitive). The device is found by the token's SHA-256 hash and must be `active`, `provisioned`, with an issued and unrevoked credential; payload `device_id` must equal its `device_uid`. Every failure is the same HTTP 401 with `WWW-Authenticate: Bearer`, checked before the body is validated. |
| Batch | Only from the device's single open assignment; the batch must be `active` and `automatic`, and is locked for the message. Otherwise HTTP 409 and nothing is stored. |
| `sent_at` | Time of this attempt; at most 5 min ahead of and 15 min behind server time, otherwise HTTP 422 with `detail = {"code": "sent_at_out_of_window", "message": …}` (correctable: resync, retry with the same `message_id`; nothing was reserved). A schema error returns `detail` as a **list** (permanent). Not checked for a known `message_id`. |
| `recorded_at` | Acquisition time, kept as sent. Rejected per reading if before batch start, more than 5 min after `sent_at`, more than 24 h old, duplicate, or older than the layer's latest reading. |
| Assignment time | A reading acquired more than 5 min before the device's current assignment is rejected (`before_device_assignment`), so buffered samples from an earlier assignment are never attributed to a new batch. |
| Sensors | Each `ok` reading needs an enabled sensor registered for that layer; temperature must be −40…125 °C. |
| Faults | `read_error` / `out_of_range` / `not_present` are reported as `sensor_fault`, carry no values, run no inference and are summarised in the message's `error_detail`. |
| Inference | Each eligible reading runs the existing `create_reading_and_prediction()` (`source="iot"`, internal `device_id`, layer area — not volume) and is stored together with its prediction in a SAVEPOINT; a failure stores neither and is reported as `prediction_unavailable`. |
| Outcome | One commit per message: `processed`, `partially_processed` or `rejected`; `reading_count` = readings stored. New message → HTTP 201 with per-reading `results` (`stored` / `sensor_fault` / `rejected` + `reason`). Known message → HTTP 200, `duplicate: true`, stored status and count only (per-reading details are not stored). Server error → HTTP 500, nothing stored, retry with the same `message_id`. |
| Device status | Each accepted message sets `last_heartbeat_at`; `last_telemetry_at` only when a reading was stored; `firmware_version` is updated. `device_status` fields are validated but not stored (no columns). |

Batch `monitoring_status`: `device_assigned_unverified` until authenticated readings
are stored after the assignment, then `receiving_telemetry`, or `telemetry_stale`
after 30 minutes without one.

**Delayed (buffered) readings:** send them oldest first. A reading older than the
layer's latest stored reading is reported as `rejected` / `out_of_order`, never as
stored. Keeping late readings for history without predictions would need a separate,
approved change.

## 5. Database additions (applied: migration `d3c7f1a9b2e4`)

Applied to `rubber_research`. The tables are named `smokehouse_measurements`,
`smokehouse_devices`, `smokehouse_device_sensors`, `smokehouse_device_assignments` and
`smokehouse_telemetry_messages`; the table below records the original design (the two
alarm tables were **not** created and remain future work).

| Table / column | Key fields | Rules |
|---|---|---|
| `smokehouse_batches.reading_mode` | `manual` / `automatic` | NOT NULL, default `manual`; existing rows backfilled as `manual` (all stored readings are manual) |
| `smokehouse_measurements` | smokehouse code, width_m, length_m, wall_height_m, ridge_height_m (nullable), roof_shape (`flat`/`gable`), volume_m3, unit (`m`), measurement_source (`user_entered`/`surveyed`), verification_status (`unverified`/`verified`), measured_at | All dimensions > 0; ridge > wall for gable; `layer_area_m2` is not changed |
| `smokehouse_batches.measurement_id` | FK → `smokehouse_measurements` (nullable) | Snapshot of the dimensions used for that batch |
| `iot_devices` | device_uid (unique), hardware_model, firmware_version, token_hash, status (`pending`/`active`/`revoked`), provisioning_status, last_heartbeat_at, last_telemetry_at, created_at, revoked_at | Only a hash of the token is stored |
| `iot_device_sensors` | device_id, layer_code, sensor_model, interface/address | Unique (device_id, layer_code) |
| `iot_device_batch_assignments` | device_id, batch_id, assigned_at, released_at | Partial unique index: one open assignment per device and per batch; released when the batch completes or is cancelled |
| `iot_telemetry_messages` | device_id, message_id, sent_at, received_at, protocol_version, result | Unique (device_id, message_id) |
| `smokehouse_readings.device_id` | FK → `iot_devices` (nullable) | Traceability of `iot` readings |
| `alarm_controllers` | controller_uid, smokehouse code, token_hash, status, last_heartbeat_at | Separate from ML |
| `alarm_events` | controller_id, event_id (unique per controller), event_type (`alarm_active`/`alarm_cleared`/`fault`/`fault_cleared`/`connectivity_lost`), occurred_at, received_at, zone, acknowledged_at | Acknowledging in the app records that a person saw the event; it never resets hardware |

## 6. Provisioning options (Expo SDK 57 app, `apps/mobile`)

| Method | Mobile requirements | Notes |
|---|---|---|
| USB serial (Android only) | A USB-host serial native module, USB device filters/permissions via a config plugin, and a **development build** (Expo Go cannot load it) | Depends on the board's USB chip (USB-UART bridge vs native USB CDC). Not available on iOS |
| BLE provisioning | A BLE native module or an ESP-IDF provisioning library, Bluetooth permissions, development build | Works on Android and iOS; firmware uses ESP-IDF Wi-Fi provisioning over BLE |
| SoftAP provisioning | No native module if the ESP32 exposes a local HTTP provisioning endpoint | Phone joins the ESP32's own access point; Android may route requests to mobile data when that network has no internet, which must be tested |

The requested method is USB from an Android phone (section 8.9); it is feasible on
ESP32 boards with a USB-UART bridge or native USB, but needs a native module and a
development build. BLE or SoftAP are fallbacks only if the chosen board or phone
cannot support USB host serial. Either way, the app must
only show "ESP32 connected" after the device itself confirms its identity, and only
show sensors as working after real `ok` readings have been stored.

## 6b. Automatic experimental fire-risk alerts

Alerts are derived on the server from each layer's stored predictions (no extra
tables): Normal→Warning/Critical starts an alert and notifies, Warning→Critical
escalates and notifies, Critical→Warning de-escalates silently, a repeated level adds
nothing, and only a newer Normal prediction resolves it. Missed readings never resolve
an alert; an alert open when the batch ends stays "unresolved", never safe. Separate
monitoring warnings report automatic batches with no device, no readings for 30
minutes, a silent layer or a sensor fault.

- API: `GET /api/v1/smokehouse/alerts` (active alerts, notifiable events of the last
  24 h, monitoring warnings) and `GET /api/v1/smokehouse/batches/{code}/alerts`
  (history); a manual reading's response includes `fire_risk_alert`.
- App: alerts on the dashboard and batch screen, history on the batch screen,
  refreshed every 30 s and right after each manual or USB-relay reading; one local
  notification per event (Critical: high-importance channel with vibration).
  Acknowledgement is stored on the device and does not clear an alert.
- The in-app checks run only while the app is in the **foreground** (Android pauses
  the app's timers in the background). Background alerts come from the native
  listener below. The 10-minute USB relay uses the same timers, so keep the app open
  on screen during a USB batch.

### 6c. Background alert listener (WebSocket + Android foreground service)

No Firebase or other third-party push service is used.

    stored prediction (manual or ESP32 telemetry)
      -> existing alert evaluation (no new alert logic)
      -> WebSocket /api/v1/smokehouse/ws/alerts  (only to clients of that smokehouse)
      -> Android foreground service (modules/c3-alert-monitor, Kotlin, OkHttp)
      -> local notification on the existing Component 3 channels

- **Events**: one per change: `started` (Warning/Critical, notifies), `escalated`
  (notifies), `deescalated` (silent update), `resolved` (silent update). A repeated
  level sends nothing. `event_id` = alert id + the prediction that caused it (stable).
  Telemetry retries and duplicate messages publish nothing.
- **Recovery**: live events are best-effort. After every (re)connection, and every
  60 s, the server sends a `sync` rebuilt from stored history (active alerts with
  their latest event, 24 h of notifiable events, monitoring-health warnings). The
  phone shows each alert's current state once; a missed reading never invents a
  prediction; an alert that disappears (resolved or batch ended) is shown as
  "no longer active", never as safe.
- **Duplicates**: the phone stores notified ids (500, survives restarts) shared by
  the service and the in-app notifier; one notification per alert (tag = alert id).
- **Server limits**: authentication in the first message (never the URL), 5 s
  timeout, 4 KB frames, 16 clients, 10 smokehouses per client, 64 queued messages
  per client (a slower client is disconnected and resyncs), ping every 20 s,
  disconnect after 60 s of silence. **One worker only**: the hub is in-process; the
  stream refuses to start when `WEB_CONCURRENCY` > 1. Multi-worker delivery would need
  shared pub/sub (e.g. PostgreSQL LISTEN/NOTIFY or Redis) and is not implemented.
- **Access**: the stream is OFF unless `C3_ALERT_STREAM=1`. Clients name the exact
  smokehouse IDs they want in the first message (no wildcard, no key). Run with one
  worker and limit frames:

      $env:C3_ALERT_STREAM = "1"
      .venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 65536

  Keep the backend on a private network; use `wss://` (TLS) on a network.
- **Android**: started only by the user (batch screen, "Start listening"). Type
  `specialUse` (no predefined type fits live safety alerts; `dataSync` is limited to
  6 h per 24 h on Android 15+). Persistent notification with a Stop action. Reconnects
  with backoff (2 s to 60 s) and immediately when the network returns. Android can
  still stop it (memory pressure, battery restrictions); a **force-stopped** app
  receives nothing until it is opened again; after a reboot it is off until started.
  No battery-optimisation exemption is requested.
- Background alert listening does **not** read sensors. In USB mode the phone reads the
  ESP32, so readings stop when the app leaves the screen; unattended monitoring needs
  the ESP32 to send telemetry over Wi-Fi (Sections 4 and 6; implementation is described here, but dated hardware-test evidence is not recorded in this document).
- Acknowledgement stays on the device and never resolves an alert. Server-side
  acknowledgement and delivery history would need new tables (not created).

### 6d. Smart drying recommendations (advisory only)

`GET /api/v1/smokehouse/batches/{code}/recommendations` returns, per layer, recommendations
with their reasons. They are computed on request from the stored readings and predictions
(no extra tables), so they follow every new 10-minute prediction; the batch screen shows
them and refreshes every 60 s, and the dashboard shows the most important one per batch.

- Inputs: latest temperature, humidity, remaining drying time (raw model value) and
  experimental fire-risk level; their last hour; reading freshness and monitoring
  problems; differences between layers.
- Rules: Critical -> "Do not add fuel or increase heat", inspect, follow the fire-safety
  procedure; Warning -> do not increase heat; stale (> 30 min) or faulty data -> no
  heat-related advice until fresh readings arrive; model estimate <= 0 h -> check the
  sheets before removing; humidity up >= 10 %RH in an hour -> check vents/spacing;
  predicted remaining time not falling for an hour -> check smoke/heat supply, vents and
  spacing are as usual (only when every layer is Normal and data is fresh); a layer
  predicted >= 2 h and >= 25 % later than another -> check heat and smoke reach it
  evenly (same conditions). These numbers are change-detection sensitivities.
- Never: temperature/humidity targets (no validated operating range exists in this
  project; `VALIDATED_OPERATING_RANGE` in `services/smokehouse_recommendations.py` stays
  empty until a cited source is supplied), promised drying-time reductions, advice to
  increase heat, or any control of the fire or alarm.

### 6e. ESP32 devices and USB / Wi-Fi monitoring (Phases 10-11)

**No access keys.** Access keys were removed at the project owner's request so farmers can
use everything without setup. Any app user can see and change Component 3 data, so run
the backend only on a private network. (The empty `smokehouse_access_keys` table from
migration `a7f3c2d91b45` is unused; dropping it would need a new migration.) The ESP32
still uses its own device credential, handled automatically by the app.

**Devices** (Smokehouse → ESP32 Devices; `GET/POST /devices`, `/devices/{uid}`,
`/credential`, `/assign`, `/release`, `/revoke`). Register the ESP32 found over USB by typing
its Smokehouse ID (exact, case-sensitive). It can be moved to another smokehouse while it
is not monitoring a running batch. Status comes only from real
telemetry: "Device Connected" means a reading arrived in the last 30 minutes; after a new
credential it shows "Waiting for first reading". Per-layer sensor state, last and next
reading, the running batch and the active connection method are shown separately from the
USB cable/bridge link.

**Choose Your ESP32 Connection Method**
- *USB*: the phone (or laptop bridge + emulator) reads the ESP32 every 10 minutes and sends
  the readings as the device. No Wi-Fi needed, but the phone/laptop and the app must keep
  running.
- *Wi-Fi*: set up once over USB. The app sends the network, the backend `https://` URL and
  its CA certificate, issues a Wi-Fi credential, stores it on the ESP32 and then requires the
  ESP32's **own** HTTPS test to pass. The ESP32 then samples every 10 minutes, buffers
  offline and retries by itself, also with the app closed. Over the laptop bridge this
  needs `usb_bridge.py --allow-provisioning`.

**One authoritative source.** Switching method issues a new device credential for the new
path only. The old path is rejected (401) at once, so USB and Wi-Fi can never both send.
The backend also stores at most one device reading per layer per 10-minute UTC slot
(`duplicate_slot`), so a retry, a second job or an overlap never duplicates readings or
predictions. If a switch fails after the old credential was replaced, the app says that
monitoring is interrupted and offers to retry or switch back; nothing switches silently.
Both methods feed the same readings, predictions, fire-risk alerts, recommendations and
history.

## 7. Fire alarm separation

A commissioned fire-alarm system must work on its own, without Wi-Fi, the backend or
the app. The backend may only display events reported by a trusted controller. The
experimental ML fire-risk result never creates, clears or overrides an alarm state,
and no temperature or humidity threshold in this software stands in for engineered
fire detection.

---

## 8. Firmware implementation and design (Phase 7)

**Firmware is implemented.** The ESP32-S3 firmware source is present in the project.
The S3 sensor implementation supports SHT31. This is separate from the standard
ESP32 Dev Module + DHT22 setup used to collect the dataset. Firmware implementation
and successful compilation do not, by themselves, establish physical test completion.
No dated S3 hardware-test results are recorded in this document; see Section 9.

### 8.1 Tasks

| Task | Responsibility | Never blocks on |
|---|---|---|
| Sampler | Wakes on the 10-minute slot, reads L1–L3, writes one record to the outbox | Wi-Fi, TLS, HTTP |
| Uplink | Wi-Fi/SNTP state, sends outbox records oldest first, applies the response policy | Sensor reads |
| Provisioning | USB serial console, only in provisioning mode (8.8) | — |
| Watchdog | Task watchdog on Sampler and Uplink; a hung task reboots the device | — |

### 8.2 Ten-minute scheduler

- Slots are aligned to UTC: `slot = floor(utc / 600 s)`; a sample is due when the
  current slot is greater than the last sampled slot.
- The wait uses the monotonic timer (`esp_timer` or an equivalent tick), not a long
  blocking delay, so Wi-Fi reconnection, watchdog feeding and the uplink keep running.
- The last sampled slot is stored in non-volatile memory, so a restart inside a slot
  does not take a second sample and does not create history.
- A missed slot (power cut, reboot) is simply missing. Nothing is backfilled or
  interpolated; the backend treats gaps as missing history.
- Transmission retries never trigger a new acquisition.

### 8.3 Time

- SNTP (UTC) must be synchronised before any sample is timestamped. Each record keeps
  the UTC `recorded_at` of its acquisition, as ISO 8601 with `Z`.
- Before the first sync after boot, no sample is taken (no fabricated timestamp).
- Resync periodically (for example every 6 h) and after every Wi-Fi reconnection.
- `sent_at` is set to the current UTC time at every transmission attempt. On HTTP 422
  `sent_at_out_of_window`, resync, then retry the same record.
- Backend limits the firmware must respect: `sent_at` within +5 / −15 min of server
  time; `recorded_at` no more than 5 min after `sent_at`, not before batch start or the
  device's assignment, and no older than **24 h** when received.

### 8.4 Sensor states (per layer, per sample)

| Firmware state | Sent as | Values |
|---|---|---|
| Valid reading within the sensor's specified range | `sensor_status: "ok"` | both `temperature_c` and `humidity_pct` |
| Read failed / CRC error / timeout | `"read_error"` | none |
| Sensor not detected on the bus at init or now | `"not_present"` | none |
| Value outside the sensor's or backend's range | `"out_of_range"` | none |
| Initialisation failure | `"not_present"` (and logged locally) | none |

The last known value is never re-sent as a new reading. A layer that is faulted is
reported with a status every slot, so the backend can tell a broken sensor (faults
arrive) from a layer with no data yet (nothing arrives).

### 8.5 Message identity and outbox

- One message per slot containing up to three readings (about 0.5 kB of JSON), far
  below the backend's 500-reading limit.
- `message_id = "m-" + <persistent counter>`, matching `^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$`.
  The counter is reserved in blocks (for example 16) in non-volatile memory, so it never
  repeats after a restart (gaps are harmless) and flash is written rarely.
- The record (message_id, recorded_at, per-layer status and values) is written to the
  outbox **once, at acquisition time**. Retries reuse it unchanged except `sent_at`.
- Outbox: bounded ring of 144 records (24 h of slots), about 30 bytes each in compact
  binary form. When full, the oldest record is dropped; records older than 23 h 50 min
  are expired locally because the backend would reject them. Dropped and expired
  counts are kept locally for diagnosis.
- Records are sent strictly oldest first; the next one is sent only after the current
  one reaches a final state.

### 8.6 Response policy

| HTTP | Meaning | Device action | Record state |
|---|---|---|---|
| 201 | New message processed | Inspect `processing_status` and every `results[i].outcome`/`reason`; log rejections | `delivered` (`processed`) or `delivered_partial` |
| 200 + `duplicate: true` | Already received earlier (lost response) | Accept the stored summary; per-reading detail is not available | `delivered` / `delivered_partial` from `processing_status` |
| 401 | Credential invalid or revoked, or device not active/provisioned | Stop sending; keep sampling into the outbox; signal "re-provisioning required"; probe at most once per hour | `pending` |
| 409 | No open assignment, or the batch is completed, cancelled or manual | Keep record; retry no more often than once per slot; it expires after 24 h | `pending`, then `expired` |
| 422 with `detail.code = "sent_at_out_of_window"` | Clock problem | Resync SNTP, retry same record | `pending` |
| 422 with list `detail` | Payload violates the schema (firmware bug) | Do not retry; quarantine and log | `rejected` |
| 500, timeout, DNS/TLS/connection error | Server or network failure | Exponential backoff (30 s doubling to 10 min) with jitter; same record and `message_id` | `pending` |

Per-reading rejections inside a 201 (`duplicate_timestamp`, `out_of_order`,
`before_batch_start`, `before_device_assignment`, `reading_too_old`,
`recorded_after_sent_at`, `temperature_out_of_range`, `no_enabled_sensor_for_layer`,
`sensor_capability_mismatch`, `layer_not_configured`, `future_timestamp`,
`invalid_reading`, `conflict`) are final for that reading. `prediction_unavailable` means a server-side inference
problem; the reading was **not** stored, and it is reported, not silently retried.

### 8.7 Wi-Fi, network path and TLS

- Wi-Fi events drive reconnection with backoff; DHCP, DNS, TLS and HTTP failures are
  distinguished in local diagnostics. A Wi-Fi connection is not treated as backend
  reachability; only an HTTP response is.
- The server URL must be a name or address the ESP32 can reach. `localhost` and
  `127.0.0.1` on the ESP32 mean the ESP32 itself. The development computer currently
  has only a DHCP Wi-Fi address, and the backend is served over plain HTTP on
  `127.0.0.1:8000` (the phone reaches it through `adb reverse`), so **no endpoint an
  ESP32 could use exists today.**
- Required before any device test: a TLS endpoint with a certificate whose subject
  alternative name matches the URL used by the device (a fixed DHCP reservation or a
  local DNS name), and the issuing CA certificate built into the firmware. TLS
  verification is never disabled.
- Because the rest of the API has no user authentication, the device network path
  must expose **only** `POST /api/v1/smokehouse/device/telemetry` (for example through
  a reverse proxy that forwards that path alone) on an isolated network. The full
  backend must not be exposed on a shared network.

### 8.8 Credentials and security

- The device token is delivered once during authorised provisioning (8.9), stored in
  encrypted non-volatile storage, and never printed, logged or returned over the
  console. Wi-Fi passwords are treated the same way.
- No production token, Wi-Fi password or server credential is ever committed to the
  repository.
- ESP32-family chips offer flash encryption, NVS encryption and secure boot; whether
  they are available depends on the exact chip and revision, and **none is enabled or
  verified** until it has been configured and tested on the chosen board.
- On 401 the device keeps the token (an operator may have paused it) but stops
  sending; a new token replaces it only through provisioning.

### 8.9 USB provisioning (Android), as requested

Feasibility depends on the board, which is unknown:

| Board type | USB path | Android requirement |
|---|---|---|
| ESP32 / ESP32-S2 module with a USB-UART bridge (CP210x, CH34x, FTDI) | Bridge chip serial | USB host (OTG) plus a serial driver for that bridge chip |
| ESP32-S3 / ESP32-C3 / C6 with native USB Serial/JTAG | USB CDC-ACM | USB host (OTG) plus CDC-ACM support |

App side (not installed; needs separate authorisation): an Android USB serial native
module, USB device filter and permission handling through a config plugin, and an Expo
**development build** (Expo Go cannot load native modules; the app currently runs in
Expo Go). USB provisioning is Android-only.

Proposed console protocol (newline-delimited JSON, 115200 baud), active only after a
physical action on the device (for example holding a button at power-up) or on first
boot:

| Command | Device reply | Notes |
|---|---|---|
| `{"cmd":"hello"}` | `device_uid`, firmware version, chip model, provisioning state | Never includes secrets |
| `{"cmd":"set_wifi","ssid":…,"psk":…}` | `ok` / error | Password stored encrypted, never echoed |
| `{"cmd":"set_server","url":…,"ca_pem":…}` | `ok` / error | HTTPS only; rejected if not `https://` |
| `{"cmd":"set_token","token":…}` | `ok` / error | Only a token issued by the authorised enrolment flow |
| `{"cmd":"test"}` | Wi-Fi, SNTP, TLS and HTTP results | The app may say "connected" only after this succeeds |
| `{"cmd":"exit"}` | `ok`, reboots into normal mode | Console closed in normal mode |

Enrolment: real ESP32 devices have been enrolled and assigned through the implemented
device-management workflow. Device credentials are issued for the device and used by
the authenticated telemetry endpoint. The wider application still has no user
authentication, as noted in Section 1; therefore the backend must remain on a private
network and device-management access must be treated as an operational security
boundary.

## 8b. Windows USB bridge for the Android emulator (development only)

`bridge/usb_bridge.py` forwards the ESP32's USB serial bytes between a Windows COM
port and the app in the Android emulator (`ws://10.0.2.2:8765` = host loopback). It is
a transparent pipe: replies come only from the real firmware, and "ESP32 Connected"
still requires the app's hello handshake. It listens on 127.0.0.1 only, needs a
session token, accepts one client, and forwards only read-only commands (`hello`,
`get_status`, `get_capabilities`, `get_sensor_status`, `test_connection`); Wi-Fi,
server and token commands are refused. The app uses it only in a development build
on an emulator started with `EXPO_PUBLIC_C3_USB_BRIDGE=1`; phones and release builds
use the direct Android USB module.

### Automatic monitoring over laptop USB (every 10 minutes, saved with predictions)

Sensor wiring (firmware `include/config.h`, dated 2026-11-29): SHT31 sensors connected directly to the ESP32-S3; no TCA9548A multiplexer is part of the current wiring —
L1 bus 1 (SDA GPIO 8, SCL GPIO 9, ADDR→GND, 0x44); L2 bus 1 (same pins, ADDR→3.3 V,
0x45); L3 bus 2 (SDA GPIO 4, SCL GPIO 5, ADDR→GND, 0x44); all on 3.3 V.

Flow: the app verifies the ESP32 (hello handshake) → "Check sensors" must show all
three layers → Start Automatic Monitoring (method: USB) registers the ESP32 to your
smokehouse with a new credential, creates the automatic batch,
assigns the ESP32, then every
10 minutes reads the sensors over USB and sends them to the authenticated telemetry
endpoint as that ESP32. The backend stores them as sensor readings (`source = iot`) with
predictions. A slot without a connected ESP32 or sensor answer is skipped, never
invented. Keep the app open and the ESP32 plugged in.

Run from `Project\` in PowerShell (one bridge token per session):

```powershell
# One-time: bridge dependencies, and flash the firmware (ESP32 plugged in)
py -3 -m venv iot\component_3_smokehouse\bridge\.venv
iot\component_3_smokehouse\bridge\.venv\Scripts\python.exe -m pip install -r iot\component_3_smokehouse\bridge\requirements.txt
py -3 -m pip install platformio
cd iot\component_3_smokehouse\firmware; py -3 -m platformio run -t upload; cd ..\..\..

# Session value
$env:C3_BRIDGE_TOKEN = [guid]::NewGuid().ToString('N'); $env:C3_BRIDGE_TOKEN

# Terminal 1 — backend (alert stream optional, single worker)
$env:C3_ALERT_STREAM = '1'
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 65536

# Terminal 2 — bridge (find the port with --list; use the [USB ...] one)
$env:C3_BRIDGE_TOKEN = '<bridge token>'
iot\component_3_smokehouse\bridge\.venv\Scripts\python.exe iot\component_3_smokehouse\bridge\usb_bridge.py --list
iot\component_3_smokehouse\bridge\.venv\Scripts\python.exe iot\component_3_smokehouse\bridge\usb_bridge.py --port COM9
#   add --allow-provisioning only while setting up Wi-Fi monitoring

# Terminal 3 — Metro from the original app folder
cd apps\mobile
$env:EXPO_PUBLIC_C3_USB_BRIDGE = '1'
$env:EXPO_PUBLIC_C3_BRIDGE_TOKEN = '<bridge token>'
npx expo start --clear

# Terminal 4 — emulator + app (software GPU avoids a black screen)
E:\Android\SDK\emulator\emulator.exe -avd Pixel_7_API_36_Play_E -gpu swiftshader_indirect
E:\Android\SDK\platform-tools\adb.exe install -r C:\rb\mobile\android\app\build\outputs\apk\debug\app-debug.apk
E:\Android\SDK\platform-tools\adb.exe reverse tcp:8081 tcp:8081
E:\Android\SDK\platform-tools\adb.exe reverse tcp:8000 tcp:8000
```

In the app: Component 3 → Start New Batch → Automatic Reading → wait for
"ESP32 Connected" → Check sensors (L1–L3 must show values) → fill in batch code,
smokehouse, floor size and sheets → Review & Start Automatic Monitoring. The batch screen
then shows "Automatic readings: Every 10 minutes", next/last reading and stored count;
predictions appear per layer as readings arrive. Completing the batch stops the readings.
Unplugging the ESP32 shows "ESP32 Disconnected"; readings resume after it is plugged
back in and verified again. To move to Wi-Fi later, use ESP32 Devices → Choose connection
method (Section 6e).

Rebuilding the native shell after native changes: copy `apps\mobile` to `C:\rb\mobile`
(without `node_modules`), run `npm ci`, then
`cd C:\rb\mobile\android; .\gradlew.bat :app:assembleDebug -PreactNativeArchitectures=x86_64`.

## 9. Bench-test checklist and evidence status

The items below define the verification work and expected outcomes. The source
material available for this README does not include dated execution records, measured
results, logs or pass/fail evidence for these tests. Therefore, this checklist must not
be described as fully completed. In particular, the 24-hour cadence test and the
25-hour Wi-Fi-loss test require their full observation periods and recorded results.

| # | Test | Evidence status |
|---:|---|---|
| 1 | Sensor readings at room conditions compared with a reference instrument | Result/date not recorded here |
| 2 | Unplug, short and bad-CRC fault handling | Result/date not recorded here |
| 3 | 10-minute cadence over 24 hours (144 slots), duplicates and drift | Result/date not recorded here; 24-hour run required |
| 4 | Reboot within a slot and reboot before SNTP | Result/date not recorded here |
| 5 | Wi-Fi loss for 1 hour and 25 hours; ordered delivery and expiry | Result/date not recorded here; 25-hour run required |
| 6 | Lost response and duplicate retry behaviour | Result/date not recorded here |
| 7 | Token revocation and continued sampling | Result/date not recorded here |
| 8 | Batch completion and prevention of old-sample delivery after reassignment | Result/date not recorded here |
| 9 | Clock offset over 15 minutes, resynchronisation and delivery | Result/date not recorded here |
| 10 | TLS rejection of wrong host name and untrusted certificate | Result/date not recorded here |
| 11 | USB provisioning from an Android phone using a development build | Result/date not recorded here |
| 12 | Probe and cable exposure to heat, humidity and smoke | Result/date not recorded here |

## 10. Firmware and USB implementation (implementation status; hardware verification not documented)

Implemented layout (supersedes the earlier proposal kept below):

```
firmware/platformio.ini, include/config.h, src/main.cpp, src/shared.h
firmware/src/usb_protocol.{h,cpp}   USB protocol v1 (both USB ports)
firmware/src/device_store.{h,cpp}   NVS settings (NVS encryption NOT enabled)
firmware/src/provisioning.{h,cpp}   10-min setup window (BOOT button / factory state)
firmware/src/sensors.{h,cpp}        SHT31 sensor support (ESP32-S3; no TCA9548A in current wiring)
firmware/src/net.{h,cpp}            Wi-Fi, SNTP, HTTPS with CA verification, test
firmware/src/telemetry.{h,cpp}      10-min sampler, NVS outbox, response policy
```

USB protocol v1: newline-terminated JSON, max 4096 bytes, 115200 baud; app side
`apps/mobile/src/features/smokehouseUsb/protocol.ts`. The hello nonce proves only a
fresh reply, not device identity. Build output is kept outside the repository with
`PLATFORMIO_BUILD_DIR`; flashing needs explicit approval.

Original proposal (for reference):

```
iot/component_3_smokehouse/firmware/platformio.ini
iot/component_3_smokehouse/firmware/partitions.csv
iot/component_3_smokehouse/firmware/include/config.h          (no secrets)
iot/component_3_smokehouse/firmware/src/main.cpp
iot/component_3_smokehouse/firmware/src/sampler.{h,cpp}
iot/component_3_smokehouse/firmware/src/sensors.{h,cpp}        (board/sensor specific)
iot/component_3_smokehouse/firmware/src/outbox.{h,cpp}
iot/component_3_smokehouse/firmware/src/uplink.{h,cpp}
iot/component_3_smokehouse/firmware/src/time_sync.{h,cpp}
iot/component_3_smokehouse/firmware/src/provisioning.{h,cpp}
iot/component_3_smokehouse/firmware/test/test_protocol/test_main.cpp   (host-side unit tests)
```
