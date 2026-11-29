#pragma once
#include "shared.h"

// Runs on the uplink task only.
void netBegin();
void netPoll();
WifiState netWifiState();
bool netRssi(int &rssiDbm);
bool netTimeSynced();
void netResyncTime();

// HTTPS with CA verification (never insecure). Returns the HTTP status,
// or a negative value for DNS/TLS/connection failures.
int netHttpsRequest(const char *method, const char *path, const String &body, String &responseBody);

ConnectionTestResult netRunConnectionTest();
