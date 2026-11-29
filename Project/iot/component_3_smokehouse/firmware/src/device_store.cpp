#include "device_store.h"

#include <Preferences.h>

namespace {
Preferences prefs;
SemaphoreHandle_t mutex = nullptr;
DeviceConfig config;
volatile uint32_t version = 0;

struct Lock {
  Lock() { xSemaphoreTake(mutex, portMAX_DELAY); }
  ~Lock() { xSemaphoreGive(mutex); }
};

bool save(const char *key, const String &value) {
  return value.length() == 0 ? (prefs.remove(key) || !prefs.isKey(key)) : prefs.putString(key, value) == value.length();
}
}  // namespace

void storeBegin() {
  mutex = xSemaphoreCreateMutex();
  prefs.begin("c3cfg", false);
  config.ssid = prefs.getString("ssid", "");
  config.password = prefs.getString("pass", "");
  config.serverUrl = prefs.getString("url", "");
  config.caPem = prefs.getString("ca", "");
  config.token = prefs.getString("token", "");
}

DeviceConfig storeSnapshot() {
  Lock lock;
  return config;
}

bool storeSetWifi(const String &ssid, const String &password) {
  Lock lock;
  bool ok = save("ssid", ssid) && save("pass", password);
  if (ok) {
    config.ssid = ssid;
    config.password = password;
    version = version + 1;
  }
  return ok;
}

bool storeSetServer(const String &url, const String &caPem) {
  Lock lock;
  bool ok = save("url", url) && save("ca", caPem);
  if (ok) {
    config.serverUrl = url;
    config.caPem = caPem;
    version = version + 1;
  }
  return ok;
}

bool storeSetToken(const String &token) {
  Lock lock;
  bool ok = save("token", token);
  if (ok) {
    config.token = token;
    version = version + 1;
  }
  return ok;
}

bool storeHasWifi() {
  Lock lock;
  return config.ssid.length() > 0;
}

bool storeHasServer() {
  Lock lock;
  return config.serverUrl.length() > 0 && config.caPem.length() > 0;
}

bool storeHasToken() {
  Lock lock;
  return config.token.length() > 0;
}

uint32_t storeVersion() { return version; }

String deviceUid() {
  // Factory MAC from eFuse; matches the backend device_uid pattern.
  uint64_t mac = ESP.getEfuseMac();
  char uid[20];
  snprintf(uid, sizeof(uid), "esp32-%012llx", static_cast<unsigned long long>(mac & 0xFFFFFFFFFFFFULL));
  return String(uid);
}
