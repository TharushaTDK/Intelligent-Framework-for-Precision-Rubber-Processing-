// Component 3 — smokehouse ESP32 firmware.
//
// Loop task: USB provisioning protocol (always responsive).
// Uplink task: Wi-Fi, SNTP, connection test, 10-minute sampling and
// authenticated HTTPS telemetry. Nothing here drives an alarm: the
// experimental fire-risk model is not a fire alarm.
#include <Arduino.h>
#include <esp_task_wdt.h>

#include "device_store.h"
#include "net.h"
#include "provisioning.h"
#include "sensors.h"
#include "shared.h"
#include "telemetry.h"
#include "usb_protocol.h"

char g_bootId[9] = {0};

const char *wifiStateName(WifiState state) {
  switch (state) {
    case WifiState::Connecting: return "connecting";
    case WifiState::Connected: return "connected";
    case WifiState::Failed: return "failed";
    default: return "not_configured";
  }
}

const char *telemetryStateName(TelemetryState state) {
  switch (state) {
    case TelemetryState::Waiting: return "waiting";
    case TelemetryState::Sending: return "sending";
    case TelemetryState::Ok: return "ok";
    case TelemetryState::AuthFailed: return "auth_failed";
    case TelemetryState::Unassigned: return "unassigned";
    case TelemetryState::Error: return "error";
    default: return "disabled";
  }
}

const char *sensorStatusName(uint8_t status) {
  switch (status) {
    case SENSOR_OK: return "ok";
    case SENSOR_READ_ERROR: return "read_error";
    case SENSOR_NOT_PRESENT: return "not_present";
    case SENSOR_OUT_OF_RANGE: return "out_of_range";
    default: return "not_configured";
  }
}

namespace {
void uplinkTask(void *) {
  esp_task_wdt_add(nullptr);
  for (;;) {
    esp_task_wdt_reset();
    netPoll();
    if (protocolTestRequested()) protocolCompleteTest(netRunConnectionTest());
    telemetryPoll();
    vTaskDelay(pdMS_TO_TICKS(200));
  }
}
}  // namespace

void setup() {
  Serial.setTxTimeoutMs(0);  // never block when no USB host is listening
  Serial.begin(115200);
  Serial0.begin(115200);
  snprintf(g_bootId, sizeof(g_bootId), "%08lx", static_cast<unsigned long>(esp_random()));

  storeBegin();
  sensorsBegin();
  provisioningBegin(!storeHasWifi() && !storeHasToken());
  protocolBegin();
  netBegin();
  telemetryBegin();

  // Long HTTPS exchanges stay well inside this limit.
  esp_task_wdt_init(60, true);
  esp_task_wdt_add(nullptr);
  xTaskCreatePinnedToCore(uplinkTask, "c3_uplink", 12288, nullptr, 1, nullptr, 1);

  protocolSendBoot();
}

void loop() {
  esp_task_wdt_reset();
  provisioningPoll();
  protocolPoll();
  delay(2);
}
