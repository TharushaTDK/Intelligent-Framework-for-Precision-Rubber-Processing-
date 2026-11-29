#include "telemetry.h"

#include <ArduinoJson.h>
#include <Preferences.h>
#include <time.h>

#include "device_store.h"
#include "net.h"
#include "sensors.h"

namespace {
// One record per 10-minute slot, written once at acquisition time.
struct OutboxRecord {
  uint32_t counter;
  uint32_t recordedAt;  // UTC seconds
  uint8_t status[3];
  int16_t temperatureCenti[3];
  uint16_t humidityCenti[3];
};

Preferences outbox;
uint32_t head = 0;
uint32_t count = 0;
uint32_t lastSlot = 0;
uint32_t nextCounter = 0;
uint32_t reservedLimit = 0;
uint32_t nextAttemptMs = 0;
uint32_t backoffS = 30;
volatile TelemetryState state = TelemetryState::Disabled;
volatile int lastHttpStatus = -1;

const char *kLayers[3] = {"L1", "L2", "L3"};

String recordKey(uint32_t index) { return String("r") + index; }

void saveIndexes() {
  outbox.putUInt("head", head);
  outbox.putUInt("count", count);
}

uint32_t takeMessageCounter() {
  // Reserve counters in blocks of 16, so a restart never repeats one and
  // flash is written once per 16 messages.
  if (nextCounter >= reservedLimit) {
    reservedLimit = nextCounter + 16;
    outbox.putUInt("ctr", reservedLimit);
  }
  return nextCounter++;
}

void push(const OutboxRecord &record) {
  if (count == C3_OUTBOX_CAPACITY) {  // full: the oldest is dropped
    head = (head + 1) % C3_OUTBOX_CAPACITY;
    count--;
  }
  outbox.putBytes(recordKey((head + count) % C3_OUTBOX_CAPACITY).c_str(), &record, sizeof(record));
  count++;
  saveIndexes();
}

bool peek(OutboxRecord &record) {
  return count > 0 && outbox.getBytes(recordKey(head).c_str(), &record, sizeof(record)) == sizeof(record);
}

void pop() {
  if (count == 0) return;
  head = (head + 1) % C3_OUTBOX_CAPACITY;
  count--;
  saveIndexes();
}

String iso8601(uint32_t epoch) {
  time_t value = static_cast<time_t>(epoch);
  struct tm utc;
  gmtime_r(&value, &utc);
  char text[24];
  strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return String(text);
}

bool ready() { return sensorsConfigured() && storeHasServer() && storeHasToken(); }

void sampleIfDue(uint32_t now) {
  uint32_t slot = now / C3_SAMPLE_INTERVAL_S;
  if (slot <= lastSlot) return;  // also prevents a second sample after reboot
  OutboxRecord record{};
  record.counter = takeMessageCounter();
  record.recordedAt = now;
  for (uint8_t layer = 0; layer < 3; ++layer) {
    SensorSample sample = sensorsRead(layer);
    record.status[layer] = sample.status;
    if (sample.status == SENSOR_OK) {
      record.temperatureCenti[layer] = static_cast<int16_t>(lroundf(sample.temperatureC * 100.0f));
      record.humidityCenti[layer] = static_cast<uint16_t>(lroundf(sample.humidityPct * 100.0f));
    }
  }
  push(record);
  lastSlot = slot;
  outbox.putUInt("slot", lastSlot);
}

String buildMessage(const OutboxRecord &record, uint32_t now) {
  JsonDocument doc;
  doc["protocol_version"] = 1;
  doc["device_id"] = deviceUid();
  doc["message_id"] = String("m-") + record.counter;
  doc["firmware_version"] = C3_FIRMWARE_VERSION;
  doc["sent_at"] = iso8601(now);  // this attempt; recorded_at never changes
  JsonArray readings = doc["readings"].to<JsonArray>();
  for (uint8_t layer = 0; layer < 3; ++layer) {
    if (record.status[layer] == SENSOR_NOT_CONFIGURED) continue;
    JsonObject reading = readings.add<JsonObject>();
    reading["layer_code"] = kLayers[layer];
    reading["recorded_at"] = iso8601(record.recordedAt);
    reading["sensor_status"] = sensorStatusName(record.status[layer]);
    if (record.status[layer] == SENSOR_OK) {
      reading["temperature_c"] = record.temperatureCenti[layer] / 100.0;
      reading["humidity_pct"] = record.humidityCenti[layer] / 100.0;
    }
  }
  JsonObject status = doc["device_status"].to<JsonObject>();
  status["uptime_s"] = millis() / 1000;
  int rssi;
  if (netRssi(rssi)) status["wifi_rssi_dbm"] = rssi;
  status["buffered_count"] = count > 0 ? count - 1 : 0;
  if (readings.size() == 0) return String();
  String body;
  serializeJson(doc, body);
  return body;
}

void retryIn(uint32_t seconds) { nextAttemptMs = millis() + seconds * 1000UL; }

void sendOldest(uint32_t now) {
  OutboxRecord record;
  if (!peek(record)) return;
  if (now - record.recordedAt > C3_OUTBOX_EXPIRY_S) {  // backend would reject it
    pop();
    return;
  }
  String body = buildMessage(record, now);
  if (body.length() == 0) {
    pop();
    return;
  }
  state = TelemetryState::Sending;
  String response;
  int status = netHttpsRequest("POST", C3_TELEMETRY_PATH, body, response);
  lastHttpStatus = status;
  if (status == 201 || status == 200) {
    // Delivered (200 = already received). Per-reading rejections in the
    // response are final for those readings.
    pop();
    backoffS = 30;
    state = TelemetryState::Ok;
    nextAttemptMs = millis();
  } else if (status == 401) {
    state = TelemetryState::AuthFailed;  // keep sampling; re-provisioning needed
    retryIn(3600);
  } else if (status == 409) {
    state = TelemetryState::Unassigned;  // kept until it expires
    retryIn(C3_SAMPLE_INTERVAL_S);
  } else if (status == 422 && response.indexOf("sent_at_out_of_window") >= 0) {
    netResyncTime();
    state = TelemetryState::Waiting;
    retryIn(30);
  } else if (status == 422) {
    pop();  // schema rejected: a firmware defect, never retried
    state = TelemetryState::Error;
  } else {
    state = TelemetryState::Error;  // 5xx or network: same message later
    retryIn(backoffS + (esp_random() % 10));
    backoffS = min<uint32_t>(backoffS * 2, 600);
  }
}
}  // namespace

void telemetryBegin() {
  outbox.begin("c3obx", false);
  head = outbox.getUInt("head", 0) % C3_OUTBOX_CAPACITY;
  count = min<uint32_t>(outbox.getUInt("count", 0), C3_OUTBOX_CAPACITY);
  lastSlot = outbox.getUInt("slot", 0);
  reservedLimit = outbox.getUInt("ctr", 0);
  nextCounter = reservedLimit;  // skip anything possibly used before reboot
}

void telemetryPoll() {
  if (!ready()) {
    state = TelemetryState::Disabled;
    return;
  }
  if (!netTimeSynced()) {
    state = TelemetryState::Waiting;  // no sample without a real UTC time
    return;
  }
  uint32_t now = static_cast<uint32_t>(time(nullptr));
  sampleIfDue(now);
  if (count == 0) {
    if (state == TelemetryState::Disabled || state == TelemetryState::Sending) state = TelemetryState::Waiting;
    return;
  }
  if (netWifiState() != WifiState::Connected || static_cast<int32_t>(millis() - nextAttemptMs) < 0) return;
  sendOldest(now);
}

TelemetryState telemetryState() { return state; }
uint32_t telemetryPending() { return count; }
int telemetryLastHttpStatus() { return lastHttpStatus; }
