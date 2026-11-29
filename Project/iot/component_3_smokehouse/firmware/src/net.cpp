#include "net.h"

#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <esp_sntp.h>

#include "device_store.h"

namespace {
volatile WifiState wifiState = WifiState::NotConfigured;
volatile bool timeSynced = false;
uint32_t appliedVersion = UINT32_MAX;
uint32_t connectStartedMs = 0;
bool sntpStarted = false;

struct Endpoint {
  bool valid = false;
  String host;
  uint16_t port = 443;
  String basePath;
};

void onTimeSync(struct timeval *) { timeSynced = true; }

Endpoint parseUrl(const String &url) {
  Endpoint endpoint;
  if (!url.startsWith("https://")) return endpoint;  // TLS only
  String rest = url.substring(8);
  int slash = rest.indexOf('/');
  String authority = slash < 0 ? rest : rest.substring(0, slash);
  endpoint.basePath = slash < 0 ? "" : rest.substring(slash);
  while (endpoint.basePath.endsWith("/")) endpoint.basePath.remove(endpoint.basePath.length() - 1);
  int colon = authority.indexOf(':');
  endpoint.host = colon < 0 ? authority : authority.substring(0, colon);
  if (colon >= 0) {
    long port = authority.substring(colon + 1).toInt();
    if (port <= 0 || port > 65535) return endpoint;
    endpoint.port = static_cast<uint16_t>(port);
  }
  endpoint.valid = endpoint.host.length() > 0;
  return endpoint;
}

void applyWifiConfig() {
  DeviceConfig config = storeSnapshot();
  WiFi.disconnect(true, false);
  if (config.ssid.length() == 0) {
    wifiState = WifiState::NotConfigured;
    return;
  }
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(config.ssid.c_str(), config.password.length() ? config.password.c_str() : nullptr);
  wifiState = WifiState::Connecting;
  connectStartedMs = millis();
}
}  // namespace

void netBegin() {
  WiFi.persistent(false);  // credentials live in our own NVS namespace
  sntp_set_time_sync_notification_cb(onTimeSync);
}

void netPoll() {
  if (storeVersion() != appliedVersion) {
    appliedVersion = storeVersion();
    applyWifiConfig();
  }
  if (wifiState == WifiState::NotConfigured) return;
  if (WiFi.status() == WL_CONNECTED) {
    wifiState = WifiState::Connected;
    if (!sntpStarted) {
      configTime(0, 0, "pool.ntp.org", "time.google.com");
      sntpStarted = true;
    }
  } else if (wifiState == WifiState::Connected) {
    wifiState = WifiState::Connecting;  // auto-reconnect in progress
    connectStartedMs = millis();
  } else if (wifiState == WifiState::Connecting && millis() - connectStartedMs > 30000) {
    wifiState = WifiState::Failed;  // keeps retrying in the background
  } else if (wifiState == WifiState::Failed && WiFi.status() == WL_CONNECTED) {
    wifiState = WifiState::Connected;
  }
}

WifiState netWifiState() { return wifiState; }

bool netRssi(int &rssiDbm) {
  if (wifiState != WifiState::Connected) return false;
  rssiDbm = WiFi.RSSI();
  return true;
}

bool netTimeSynced() { return timeSynced; }

void netResyncTime() {
  timeSynced = false;
  sntpStarted = false;  // configTime() runs again on the next poll
}

int netHttpsRequest(const char *method, const char *path, const String &body, String &responseBody) {
  DeviceConfig config = storeSnapshot();
  Endpoint endpoint = parseUrl(config.serverUrl);
  if (!endpoint.valid || config.caPem.length() == 0 || wifiState != WifiState::Connected) return -100;
  WiFiClientSecure client;
  client.setCACert(config.caPem.c_str());  // verification is mandatory
  HTTPClient http;
  http.setConnectTimeout(10000);
  http.setTimeout(15000);
  if (!http.begin(client, endpoint.host, endpoint.port, endpoint.basePath + path, true)) return -101;
  http.addHeader("Authorization", String("Bearer ") + config.token);
  http.addHeader("Content-Type", "application/json");
  int status = strcmp(method, "POST") == 0 ? http.POST(body) : http.GET();
  responseBody = status > 0 ? http.getString() : String();
  http.end();
  return status;
}

ConnectionTestResult netRunConnectionTest() {
  ConnectionTestResult result{wifiState, "skipped", "skipped", "skipped", -1, "unknown"};
  if (wifiState != WifiState::Connected) return result;
  DeviceConfig config = storeSnapshot();
  Endpoint endpoint = parseUrl(config.serverUrl);
  if (!endpoint.valid || config.caPem.length() == 0) return result;

  IPAddress address;
  if (WiFi.hostByName(endpoint.host.c_str(), address) != 1) {
    result.dns = "failed";
    result.backend = "unreachable";
    return result;
  }
  result.dns = "ok";

  WiFiClientSecure probe;
  probe.setCACert(config.caPem.c_str());
  bool tlsOk = probe.connect(endpoint.host.c_str(), endpoint.port, 10000) == 1;
  probe.stop();
  result.tls = tlsOk ? "ok" : "failed";
  if (!tlsOk) {
    result.backend = "unreachable";
    return result;
  }
  if (config.token.length() == 0) {
    result.backend = "not_enrolled";
    return result;
  }

  String response;
  int status = netHttpsRequest("GET", C3_DEVICE_SELF_PATH, String(), response);
  result.httpStatus = status > 0 ? status : -1;
  if (status == 200) {
    JsonDocument doc;
    result.backend = "authenticated";
    if (!deserializeJson(doc, response)) {
      const char *assignment = doc["assignment"] | "unknown";
      result.assignment = strcmp(assignment, "active") == 0 ? "active"
                          : strcmp(assignment, "none") == 0 ? "none"
                          : strcmp(assignment, "inactive") == 0 ? "inactive"
                                                                : "unknown";
    }
  } else if (status == 401) {
    result.backend = "auth_failed";
  } else if (status < 0) {
    result.backend = "unreachable";
  } else {
    result.backend = "error";
  }
  return result;
}
