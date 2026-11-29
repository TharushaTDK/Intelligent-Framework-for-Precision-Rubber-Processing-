#pragma once
#include "shared.h"

// SHT31 per layer behind a TCA9548A multiplexer (see config.h).
void sensorsBegin();
bool sensorsConfigured();
const char *sensorsBusState();  // not_configured | ok | error
SensorSample sensorsRead(uint8_t layerIndex);  // 0 = L1, 1 = L2, 2 = L3
