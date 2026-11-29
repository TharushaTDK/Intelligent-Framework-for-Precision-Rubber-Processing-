#pragma once
#include <Arduino.h>

#include "config.h"

enum class WifiState : uint8_t { NotConfigured, Connecting, Connected, Failed };
enum class TelemetryState : uint8_t { Disabled, Waiting, Sending, Ok, AuthFailed, Unassigned, Error };

enum SensorStatus : uint8_t {
  SENSOR_OK = 0,
  SENSOR_READ_ERROR = 1,
  SENSOR_NOT_PRESENT = 2,
  SENSOR_OUT_OF_RANGE = 3,
  SENSOR_NOT_CONFIGURED = 4,
};

struct SensorSample {
  uint8_t status;
  float temperatureC;
  float humidityPct;
};

struct ConnectionTestResult {
  WifiState wifi;
  const char *dns;         // ok | failed | skipped
  const char *tls;         // ok | failed | skipped
  const char *backend;     // authenticated | auth_failed | not_enrolled | unreachable | error | skipped
  int httpStatus;          // -1 = none
  const char *assignment;  // active | none | inactive | unknown
};

struct DeviceConfig {
  String ssid;
  String password;
  String serverUrl;
  String caPem;
  String token;
};

const char *wifiStateName(WifiState state);
const char *telemetryStateName(TelemetryState state);
const char *sensorStatusName(uint8_t status);

// Random per boot: lets the app notice a reset with the cable still in.
extern char g_bootId[9];
