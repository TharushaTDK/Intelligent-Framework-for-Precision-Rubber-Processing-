#include "usb_protocol.h"

#include <ArduinoJson.h>

#include "device_store.h"
#include "net.h"
#include "provisioning.h"
#include "sensors.h"
#include "telemetry.h"

namespace {
struct Channel {
  Stream *stream;
  char buffer[C3_MAX_FRAME_BYTES + 1];
  size_t length;
  bool discarding;
};

Channel usbChannel{&Serial, {0}, 0, false};    // native USB Serial/JTAG
Channel uartChannel{&Serial0, {0}, 0, false};  // UART0 (USB-UART bridge port)

volatile bool testPending = false;
QueueHandle_t testResults = nullptr;
Channel *testChannel = nullptr;
char testRequestId[41] = {0};

const char *kLayers[3] = {"L1", "L2", "L3"};
const char *kCapabilities[] = {"usb_serial", "wifi", "telemetry_v1"};

void send(Channel &channel, JsonDocument &doc) {
  serializeJson(doc, *channel.stream);
  channel.stream->write('\n');
}

void base(JsonDocument &doc, const char *type, const char *requestId, bool ok) {
  doc["protocol"] = C3_PROTOCOL_VERSION;
  doc["type"] = type;
  if (requestId) {
    doc["request_id"] = requestId;
  } else {
    doc["request_id"] = nullptr;
  }
  doc["ok"] = ok;
}

void sendError(Channel &channel, const char *requestId, const char *error) {
  JsonDocument doc;
  base(doc, "error_response", requestId, false);
  doc["error"] = error;
  send(channel, doc);
}

void sendAck(Channel &channel, const char *type, const char *requestId, const char *error) {
  JsonDocument doc;
  base(doc, type, requestId, error == nullptr);
  if (error) doc["error"] = error;
  send(channel, doc);
}

bool matches(const char *text, size_t minLength, size_t maxLength, const char *allowedExtra, bool hexOnly) {
  if (!text) return false;
  size_t length = strlen(text);
  if (length < minLength || length > maxLength) return false;
  for (size_t i = 0; i < length; ++i) {
    char c = text[i];
    bool ok = hexOnly ? ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))
                      : (isalnum(static_cast<unsigned char>(c)) || (allowedExtra && strchr(allowedExtra, c)));
    if (!ok) return false;
  }
  return true;
}

void handleHello(Channel &channel, const char *requestId, JsonDocument &request) {
  const char *nonce = request["nonce"];
  if (!matches(nonce, 32, 32, nullptr, true)) return sendAck(channel, "hello_response", requestId, "invalid_argument");
  JsonDocument doc;
  base(doc, "hello_response", requestId, true);
  doc["nonce"] = nonce;  // freshness only; not authentication
  doc["device_type"] = C3_DEVICE_TYPE;
  doc["device_uid"] = deviceUid();
  doc["firmware_version"] = C3_FIRMWARE_VERSION;
  doc["board"] = C3_BOARD_NAME;
  doc["boot_id"] = g_bootId;
  JsonArray capabilities = doc["capabilities"].to<JsonArray>();
  for (const char *capability : kCapabilities) capabilities.add(capability);
  doc["provisioning_open"] = provisioningOpen();
  send(channel, doc);
}

void handleStatus(Channel &channel, const char *requestId) {
  JsonDocument doc;
  base(doc, "get_status_response", requestId, true);
  doc["boot_id"] = g_bootId;
  doc["uptime_s"] = millis() / 1000;
  JsonObject wifi = doc["wifi"].to<JsonObject>();
  wifi["state"] = wifiStateName(netWifiState());
  wifi["ssid_configured"] = storeHasWifi();  // never the SSID or password
  int rssi;
  if (netRssi(rssi)) {
    wifi["rssi_dbm"] = rssi;
  } else {
    wifi["rssi_dbm"] = nullptr;
  }
  doc["server_configured"] = storeHasServer();
  doc["credential_present"] = storeHasToken();  // never the token
  doc["time_synced"] = netTimeSynced();
  doc["provisioning_open"] = provisioningOpen();
  doc["provisioning_remaining_s"] = provisioningRemainingS();
  JsonObject telemetry = doc["telemetry"].to<JsonObject>();
  telemetry["state"] = telemetryStateName(telemetryState());
  telemetry["pending"] = telemetryPending();
  int last = telemetryLastHttpStatus();
  if (last > 0) {
    telemetry["last_http_status"] = last;
  } else {
    telemetry["last_http_status"] = nullptr;
  }
  send(channel, doc);
}

void handleCapabilities(Channel &channel, const char *requestId) {
  JsonDocument doc;
  base(doc, "get_capabilities_response", requestId, true);
  JsonArray capabilities = doc["capabilities"].to<JsonArray>();
  for (const char *capability : kCapabilities) capabilities.add(capability);
  doc["max_frame_bytes"] = C3_MAX_FRAME_BYTES;
  send(channel, doc);
}

void handleSensors(Channel &channel, const char *requestId) {
  JsonDocument doc;
  base(doc, "get_sensor_status_response", requestId, true);
  doc["bus"] = sensorsBusState();
  JsonArray sensors = doc["sensors"].to<JsonArray>();
  for (uint8_t layer = 0; layer < 3; ++layer) {
    SensorSample sample = sensorsRead(layer);  // live read, nothing stored
    JsonObject item = sensors.add<JsonObject>();
    item["layer_code"] = kLayers[layer];
    item["status"] = sensorStatusName(sample.status);
    if (sample.status == SENSOR_OK) {
      item["temperature_c"] = roundf(sample.temperatureC * 100.0f) / 100.0f;
      item["humidity_pct"] = roundf(sample.humidityPct * 100.0f) / 100.0f;
    } else {
      item["temperature_c"] = nullptr;
      item["humidity_pct"] = nullptr;
    }
  }
  // Bus state is known only after the reads above.
  doc["bus"] = sensorsBusState();
  send(channel, doc);
}

void handleSetWifi(Channel &channel, const char *requestId, JsonDocument &request) {
  if (!provisioningOpen()) return sendAck(channel, "set_wifi_response", requestId, "provisioning_locked");
  const char *ssid = request["ssid"];
  const char *password = request["password"];
  size_t ssidLength = ssid ? strlen(ssid) : 0;
  size_t passwordLength = password ? strlen(password) : 0;
  if (!ssid || !password || ssidLength < 1 || ssidLength > 32 || (passwordLength != 0 && (passwordLength < 8 || passwordLength > 63))) {
    return sendAck(channel, "set_wifi_response", requestId, "invalid_argument");
  }
  sendAck(channel, "set_wifi_response", requestId, storeSetWifi(ssid, password) ? nullptr : "storage_failed");
}

void handleSetServer(Channel &channel, const char *requestId, JsonDocument &request) {
  if (!provisioningOpen()) return sendAck(channel, "set_server_response", requestId, "provisioning_locked");
  const char *url = request["url"];
  const char *ca = request["ca_pem"];
  if (!url || !ca || strncmp(url, "https://", 8) != 0 || strlen(url) > 200 || strstr(ca, "-----BEGIN CERTIFICATE-----") == nullptr ||
      strlen(ca) > 3000) {
    return sendAck(channel, "set_server_response", requestId, "invalid_argument");
  }
  sendAck(channel, "set_server_response", requestId, storeSetServer(url, ca) ? nullptr : "storage_failed");
}

void handleSetToken(Channel &channel, const char *requestId, JsonDocument &request) {
  // For the future authorised enrolment flow; the app does not send it yet.
  if (!provisioningOpen()) return sendAck(channel, "set_token_response", requestId, "provisioning_locked");
  const char *token = request["token"];
  if (!matches(token, 32, 256, "_-", false)) return sendAck(channel, "set_token_response", requestId, "invalid_argument");
  sendAck(channel, "set_token_response", requestId, storeSetToken(token) ? nullptr : "storage_failed");
}

void handleTest(Channel &channel, const char *requestId) {
  if (testPending || testChannel != nullptr) return sendAck(channel, "test_connection_response", requestId, "busy");
  strncpy(testRequestId, requestId, sizeof(testRequestId) - 1);
  testChannel = &channel;
  testPending = true;  // picked up by the uplink task
}

void dispatch(Channel &channel, const char *line, size_t length) {
  JsonDocument request;
  if (deserializeJson(request, line, length) || !request.is<JsonObject>()) return sendError(channel, nullptr, "malformed_frame");
  const char *requestId = request["request_id"];
  if (!matches(requestId, 8, 40, "-", false)) return sendError(channel, nullptr, "malformed_frame");
  int protocol = request["protocol"] | -1;
  if (protocol != C3_PROTOCOL_VERSION) return sendError(channel, requestId, "unsupported_protocol");
  const char *command = request["command"] | "";
  if (strcmp(command, "hello") == 0) return handleHello(channel, requestId, request);
  if (strcmp(command, "get_status") == 0) return handleStatus(channel, requestId);
  if (strcmp(command, "get_capabilities") == 0) return handleCapabilities(channel, requestId);
  if (strcmp(command, "get_sensor_status") == 0) return handleSensors(channel, requestId);
  if (strcmp(command, "set_wifi") == 0) return handleSetWifi(channel, requestId, request);
  if (strcmp(command, "set_server") == 0) return handleSetServer(channel, requestId, request);
  if (strcmp(command, "set_token") == 0) return handleSetToken(channel, requestId, request);
  if (strcmp(command, "test_connection") == 0) return handleTest(channel, requestId);
  if (strcmp(command, "exit_provisioning") == 0) {
    provisioningClose();
    return sendAck(channel, "exit_provisioning_response", requestId, nullptr);
  }
  sendError(channel, requestId, "unknown_command");
}

void pollChannel(Channel &channel) {
  while (channel.stream->available() > 0) {
    int value = channel.stream->read();
    if (value < 0) break;
    char c = static_cast<char>(value);
    if (c == '\n') {
      if (!channel.discarding && channel.length > 0) {
        if (channel.buffer[channel.length - 1] == '\r') channel.length--;
        channel.buffer[channel.length] = '\0';
        dispatch(channel, channel.buffer, channel.length);
      } else if (channel.discarding) {
        sendError(channel, nullptr, "frame_too_large");
      }
      channel.length = 0;
      channel.discarding = false;
    } else if (!channel.discarding) {
      if (channel.length >= C3_MAX_FRAME_BYTES) {
        channel.discarding = true;  // never parse a truncated frame
        channel.length = 0;
      } else {
        channel.buffer[channel.length++] = c;
      }
    }
  }
}

void sendTestResult(const ConnectionTestResult &result) {
  if (!testChannel) return;
  JsonDocument doc;
  base(doc, "test_connection_response", testRequestId, true);
  doc["wifi"] = wifiStateName(result.wifi);
  doc["dns"] = result.dns;
  doc["tls"] = result.tls;
  doc["backend"] = result.backend;
  if (result.httpStatus > 0) {
    doc["http_status"] = result.httpStatus;
  } else {
    doc["http_status"] = nullptr;
  }
  doc["assignment"] = result.assignment;
  send(*testChannel, doc);
  testChannel = nullptr;
}
}  // namespace

void protocolBegin() { testResults = xQueueCreate(1, sizeof(ConnectionTestResult)); }

void protocolSendBoot() {
  for (Channel *channel : {&usbChannel, &uartChannel}) {
    JsonDocument doc;
    doc["protocol"] = C3_PROTOCOL_VERSION;
    doc["type"] = "boot";
    doc["device_type"] = C3_DEVICE_TYPE;
    doc["boot_id"] = g_bootId;
    send(*channel, doc);
  }
}

void protocolPoll() {
  pollChannel(usbChannel);
  pollChannel(uartChannel);
  ConnectionTestResult result;
  if (testResults && xQueueReceive(testResults, &result, 0) == pdTRUE) sendTestResult(result);
}

bool protocolTestRequested() { return testPending; }

void protocolCompleteTest(const ConnectionTestResult &result) {
  xQueueOverwrite(testResults, &result);
  testPending = false;
}
