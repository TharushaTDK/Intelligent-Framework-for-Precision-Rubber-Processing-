#pragma once
#include "shared.h"

// Setup commands that change settings (set_wifi, set_server, set_token)
// are accepted only while this physically opened window is open.
void provisioningBegin(bool unconfigured);
void provisioningPoll();
bool provisioningOpen();
uint32_t provisioningRemainingS();
void provisioningClose();
