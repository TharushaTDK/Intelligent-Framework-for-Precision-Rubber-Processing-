#pragma once
#include "shared.h"

// Persistent configuration in NVS. NVS encryption is NOT enabled in this
// build; secrets are protected only by physical access to the board.
void storeBegin();
DeviceConfig storeSnapshot();
bool storeSetWifi(const String &ssid, const String &password);
bool storeSetServer(const String &url, const String &caPem);
bool storeSetToken(const String &token);
bool storeHasWifi();
bool storeHasServer();
bool storeHasToken();
uint32_t storeVersion();  // increments on every change

String deviceUid();
