#pragma once
#include "shared.h"

// Component 3 USB provisioning protocol v1 (device side). The app side is
// apps/mobile/src/features/smokehouseUsb/protocol.ts — change both together.
void protocolBegin();
void protocolSendBoot();
void protocolPoll();  // loop task

// test_connection is performed on the uplink task, the reply is sent by
// protocolPoll().
bool protocolTestRequested();
void protocolCompleteTest(const ConnectionTestResult &result);
