#pragma once
#include "shared.h"

// Ten-minute sampler + persistent outbox + uplink (uplink task only).
// Samples are taken only when sensors are wired, the clock is synced and
// a server and device credential are installed.
void telemetryBegin();
void telemetryPoll();
TelemetryState telemetryState();
uint32_t telemetryPending();
int telemetryLastHttpStatus();
