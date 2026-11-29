#include "provisioning.h"

namespace {
uint32_t openUntilMs = 0;
bool lastButtonDown = false;
uint32_t buttonChangedMs = 0;

void openWindow() { openUntilMs = millis() + C3_PROVISION_WINDOW_S * 1000UL; }
}  // namespace

void provisioningBegin(bool unconfigured) {
  pinMode(C3_PROVISION_BUTTON_PIN, INPUT_PULLUP);
  // Holding BOOT during reset enters the ROM bootloader, so the button is
  // only read after start-up. A factory-fresh board opens setup itself.
  lastButtonDown = digitalRead(C3_PROVISION_BUTTON_PIN) == LOW;
  if (unconfigured) openWindow();
}

void provisioningPoll() {
  bool down = digitalRead(C3_PROVISION_BUTTON_PIN) == LOW;
  uint32_t now = millis();
  if (down != lastButtonDown && now - buttonChangedMs > 50) {  // debounce
    buttonChangedMs = now;
    lastButtonDown = down;
    if (down) openWindow();
  }
}

bool provisioningOpen() { return openUntilMs != 0 && static_cast<int32_t>(openUntilMs - millis()) > 0; }

uint32_t provisioningRemainingS() { return provisioningOpen() ? (openUntilMs - millis()) / 1000UL : 0; }

void provisioningClose() { openUntilMs = 0; }
