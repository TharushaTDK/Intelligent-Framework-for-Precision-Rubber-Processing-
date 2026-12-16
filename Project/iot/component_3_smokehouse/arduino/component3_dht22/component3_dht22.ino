/*
  Component 3 - smokehouse ESP32 (ESP32 Dev Module) with 3x DHT22, DS3231
  clock and HW-125 microSD module.

  - Answers the Component 3 app over USB (protocol v1, see
    ../../firmware/src/usb_protocol.cpp and
    apps/mobile/src/features/smokehouseUsb/protocol.ts).
  - Logs all three sensors to /datalog.csv every 10 minutes.
  - The app corrects the DS3231 over USB ("set_time").
  A missing clock or SD card never stops the live USB readings, and a
  failed sensor is reported as a fault, never as a value.

  Libraries: RTClib, DHT sensor library, Adafruit Unified Sensor, ArduinoJson 7.
*/
#include <ArduinoJson.h>
#include <DHT.h>
#include <RTClib.h>
#include <SD.h>
#include <SPI.h>
#include <Wire.h>

// ---------- Wiring ----------
const uint8_t DHT_PINS[3] = {4, 25, 26};  // L1 lower, L2 middle, L3 upper
const uint8_t SD_CS = 5;                  // SCK 18, MISO 19, MOSI 23
const uint8_t I2C_SDA = 21;
const uint8_t I2C_SCL = 22;

// ---------- Settings ----------
const uint32_t LOG_INTERVAL_S = 600;
const int32_t UTC_OFFSET_S = 19800;  // the DS3231 keeps Sri Lanka time (UTC+5:30)
const char *CSV_FILE = "/datalog.csv";
const char *FIRMWARE_VERSION = "0.2.0-dht22";
const size_t MAX_FRAME_BYTES = 4096;

const char *LAYERS[3] = {"L1", "L2", "L3"};
DHT dht[3] = {DHT(DHT_PINS[0], DHT22), DHT(DHT_PINS[1], DHT22), DHT(DHT_PINS[2], DHT22)};
RTC_DS3231 rtc;
bool rtcFound = false;
bool sdReady = false;
bool timeSynced = false;  // set by the app since this start
uint32_t lastLoggedSlot = 0;
char bootId[9];
char deviceUid[20];
char frame[MAX_FRAME_BYTES + 1];
size_t frameLength = 0;
bool discarding = false;

// ---------- Sensors ----------
struct Sample {
  const char *status;
  float temperature;
  float humidity;
};

void readAll(Sample (&samples)[3]) {
  bool failed = false;
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {
      if (!failed) return;
      delay(2100);  // a DHT22 needs 2 s between reads
    }
    for (int i = 0; i < 3; i++) {
      if (pass == 1 && strcmp(samples[i].status, "read_error") != 0) continue;
      float t = dht[i].readTemperature();
      float h = dht[i].readHumidity();
      if (isnan(t) || isnan(h)) {
        samples[i] = {"read_error", NAN, NAN};
        failed = true;
      } else if (t < -40 || t > 80 || h < 0 || h > 100) {
        samples[i] = {"out_of_range", NAN, NAN};
      } else {
        samples[i] = {"ok", t, h};
      }
    }
  }
}

// ---------- SD card log ----------
bool clockUsable() { return rtcFound && !rtc.lostPower(); }

bool prepareCard() {
  if (!SD.begin(SD_CS)) return false;
  if (SD.exists(CSV_FILE)) return true;
  File f = SD.open(CSV_FILE, FILE_WRITE);
  if (!f) return false;
  f.println("timestamp,temp1_C,hum1_pct,temp2_C,hum2_pct,temp3_C,hum3_pct");
  f.close();
  return true;
}

void logIfDue() {
  static uint32_t lastCheck = 0;
  if (millis() - lastCheck < 1000) return;
  lastCheck = millis();
  if (!clockUsable()) return;
  DateTime now = rtc.now();
  uint32_t slot = now.unixtime() / LOG_INTERVAL_S;
  if (slot == lastLoggedSlot) return;
  lastLoggedSlot = slot;

  Sample samples[3];
  readAll(samples);
  char stamp[20];
  snprintf(stamp, sizeof(stamp), "%04d-%02d-%02d %02d:%02d:%02d", now.year(), now.month(), now.day(), now.hour(),
           now.minute(), now.second());
  String line = stamp;
  for (const Sample &s : samples) {
    line += strcmp(s.status, "ok") == 0 ? "," + String(s.temperature, 1) + "," + String(s.humidity, 1) : String(",,");
  }
  if (!sdReady) sdReady = prepareCard();
  File f;
  if (sdReady) f = SD.open(CSV_FILE, FILE_APPEND);
  size_t written = f ? f.println(line) : 0;
  if (f) f.close();
  if (written == 0) {
    SD.end();
    sdReady = false;  // try the card again at the next reading
  }
  Serial.println((written ? "Logged: " : "NOT SAVED (SD card problem): ") + line);
}

// ---------- USB protocol ----------
void send(JsonDocument &doc) {
  serializeJson(doc, Serial);
  Serial.write('\n');
}

void begin(JsonDocument &doc, const String &type, const char *requestId, bool ok) {
  doc["protocol"] = 1;
  doc["type"] = type;
  doc["request_id"] = requestId;
  doc["ok"] = ok;
}

void sendError(const String &type, const char *requestId, const char *error) {
  JsonDocument doc;
  begin(doc, type, requestId, false);
  doc["error"] = error;
  send(doc);
}

void addCapabilities(JsonDocument &doc) {
  JsonArray list = doc["capabilities"].to<JsonArray>();
  list.add("usb_serial");
  if (rtcFound) list.add("set_time");
}

void setTime(const char *requestId, JsonDocument &request) {
  uint32_t utc = request["unix_utc"] | 0UL;
  if (!rtcFound) return sendError("set_time_response", requestId, "clock_not_found");
  if (utc < 1767225600UL || utc > 4000000000UL) return sendError("set_time_response", requestId, "invalid_argument");
  uint32_t local = utc + UTC_OFFSET_S;
  int64_t difference = static_cast<int64_t>(rtc.now().unixtime()) - local;
  if (rtc.lostPower() || difference > 2 || difference < -2) rtc.adjust(DateTime(local));
  difference = static_cast<int64_t>(rtc.now().unixtime()) - local;
  if (rtc.lostPower() || difference > 2 || difference < -2) {
    return sendError("set_time_response", requestId, "clock_write_failed");
  }
  timeSynced = true;
  JsonDocument doc;
  begin(doc, "set_time_response", requestId, true);
  doc["clock_local"] = rtc.now().timestamp();
  send(doc);
}

void handleFrame() {
  JsonDocument request;
  if (deserializeJson(request, frame, frameLength) || !request.is<JsonObject>()) {
    return sendError("error_response", nullptr, "malformed_frame");
  }
  const char *id = request["request_id"];
  if (!id || strlen(id) < 8 || strlen(id) > 40) return sendError("error_response", nullptr, "malformed_frame");
  if ((request["protocol"] | -1) != 1) return sendError("error_response", id, "unsupported_protocol");
  String command = request["command"] | "";

  if (command == "set_time") return setTime(id, request);

  JsonDocument doc;
  begin(doc, command + "_response", id, true);
  if (command == "hello") {
    const char *nonce = request["nonce"];
    if (!nonce || strlen(nonce) != 32) return sendError("hello_response", id, "invalid_argument");
    doc["nonce"] = nonce;
    doc["device_type"] = "component3_smokehouse";
    doc["device_uid"] = deviceUid;
    doc["firmware_version"] = FIRMWARE_VERSION;
    doc["board"] = "esp32-dev-module-dht22";
    doc["boot_id"] = bootId;
    addCapabilities(doc);
    doc["provisioning_open"] = false;
  } else if (command == "get_status") {
    doc["boot_id"] = bootId;
    doc["uptime_s"] = millis() / 1000;
    doc["wifi"]["state"] = "not_configured";  // this sketch is USB only
    doc["wifi"]["ssid_configured"] = false;
    doc["wifi"]["rssi_dbm"] = nullptr;
    doc["server_configured"] = false;
    doc["credential_present"] = false;
    doc["time_synced"] = timeSynced;
    doc["provisioning_open"] = false;
    doc["provisioning_remaining_s"] = 0;
    doc["telemetry"]["state"] = "disabled";
    doc["telemetry"]["pending"] = 0;
    doc["telemetry"]["last_http_status"] = nullptr;
  } else if (command == "get_capabilities") {
    addCapabilities(doc);
    doc["max_frame_bytes"] = MAX_FRAME_BYTES;
  } else if (command == "get_sensor_status") {
    Sample samples[3];
    readAll(samples);
    bool anyOk = false;
    JsonArray sensors = doc["sensors"].to<JsonArray>();
    for (int i = 0; i < 3; i++) {
      bool ok = strcmp(samples[i].status, "ok") == 0;
      anyOk |= ok;
      JsonObject item = sensors.add<JsonObject>();
      item["layer_code"] = LAYERS[i];
      item["status"] = samples[i].status;
      if (ok) {
        item["temperature_c"] = roundf(samples[i].temperature * 10) / 10.0;
        item["humidity_pct"] = roundf(samples[i].humidity * 10) / 10.0;
      } else {
        item["temperature_c"] = nullptr;
        item["humidity_pct"] = nullptr;
      }
    }
    doc["bus"] = anyOk ? "ok" : "error";
  } else if (command == "test_connection") {
    doc["wifi"] = "not_configured";
    doc["dns"] = "skipped";
    doc["tls"] = "skipped";
    doc["backend"] = "skipped";
    doc["http_status"] = nullptr;
    doc["assignment"] = "unknown";
  } else if (command == "set_wifi" || command == "set_server" || command == "set_token" || command == "exit_provisioning") {
    return sendError(command + "_response", id, "not_supported");
  } else {
    return sendError("error_response", id, "unknown_command");
  }
  send(doc);
}

void pollUsb() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n') {
      if (discarding) {
        sendError("error_response", nullptr, "frame_too_large");
      } else if (frameLength > 0) {
        handleFrame();
      }
      frameLength = 0;
      discarding = false;
    } else if (!discarding) {
      if (frameLength >= MAX_FRAME_BYTES) {
        discarding = true;
      } else {
        frame[frameLength++] = c;
      }
    }
  }
}

// ---------- Arduino ----------
void setup() {
  Serial.setRxBufferSize(MAX_FRAME_BYTES);
  Serial.begin(115200);
  snprintf(bootId, sizeof(bootId), "%08lx", static_cast<unsigned long>(esp_random()));
  snprintf(deviceUid, sizeof(deviceUid), "esp32-%012llx",
           static_cast<unsigned long long>(ESP.getEfuseMac() & 0xFFFFFFFFFFFFULL));

  Wire.begin(I2C_SDA, I2C_SCL);
  rtcFound = rtc.begin();
  for (DHT &sensor : dht) sensor.begin();
  sdReady = prepareCard();
  delay(1000);

  Serial.println();
  if (!rtcFound) {
    Serial.println("DS3231 not found: USB readings work, SD logging is off.");
  } else if (rtc.lostPower()) {
    Serial.println("DS3231 lost power: SD logging starts after the app sets the time.");
  } else {
    Serial.println("Logger ready. Time now: " + rtc.now().timestamp());
  }
  if (!sdReady) Serial.println("SD card not ready: USB readings work, nothing is saved to the card.");

  JsonDocument boot;
  boot["protocol"] = 1;
  boot["type"] = "boot";
  boot["device_type"] = "component3_smokehouse";
  boot["boot_id"] = bootId;
  send(boot);
}

void loop() {
  pollUsb();
  logIfDue();
  delay(2);
}
