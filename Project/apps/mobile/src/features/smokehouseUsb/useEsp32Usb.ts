/**
 * Shared ESP32 USB connection and USB telemetry relay for Component 3.
 *
 * One controller per app process. It runs while a screen uses it OR while
 * the 10-minute relay is active, and stops (port closed, native listeners
 * removed) when neither needs it. Connection state is never persisted; the
 * relay configuration is, so monitoring resumes after an app restart once
 * the same ESP32 is connected and verified again.
 */
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useEffect, useSyncExternalStore } from 'react';
import { AppState } from 'react-native';

import { secretStorage } from '../smokehouse/secrets';
import { postDeviceTelemetry } from '../../services/smokehouseApi';
import { getFireRiskAlertMonitor, showSensorProblem } from '../smokehouseAlerts/useFireRiskAlerts';
import { bridgeConfig } from './bridgeConfig';
import { createBridgeTransport, type WebSocketLike } from './bridgeTransport';
import { Esp32UsbController, type Esp32UsbState, type Scheduler } from './connection';
import { createNativeUsbTransport } from './nativeTransport';
import { type RelayConfig, type RelayStatus, UsbTelemetryRelay } from './usbTelemetryRelay';

let controller: Esp32UsbController | null = null;
let relay: UsbTelemetryRelay | null = null;
let users = 0;

// Development only: holds the dev device token issued by the local backend.
const RELAY_STORAGE_KEY = 'component3.usbRelay.v1';

const scheduler: Scheduler = {
  setTimeout: (callback, ms) => setTimeout(callback, ms),
  clearTimeout: (handle) => clearTimeout(handle as ReturnType<typeof setTimeout>),
};

export function getEsp32Controller(): Esp32UsbController {
  if (!controller) {
    // Development emulator only; real phones use the direct USB module.
    const transport = bridgeConfig.enabled
      ? createBridgeTransport({
          url: bridgeConfig.url,
          token: bridgeConfig.token,
          createSocket: (url) => new WebSocket(url) as unknown as WebSocketLike,
          scheduler,
        })
      : createNativeUsbTransport();
    controller = new Esp32UsbController(transport, scheduler);
  }
  return controller;
}

function retain() {
  users += 1;
  getEsp32Controller().start();
}

function release() {
  users -= 1;
  if (users === 0) getEsp32Controller().stop();
}

const RELAY_SECRET_ENTRY = 'c3.usbRelay';

export function getUsbRelay(): UsbTelemetryRelay {
  if (!relay) {
    relay = new UsbTelemetryRelay({
      controller: getEsp32Controller(),
      post: postDeviceTelemetry,
      scheduler,
      now: () => Date.now(),
      // The relay config holds the device credential: Keystore-encrypted only.
      // Older builds kept it in AsyncStorage; that plain copy is removed.
      storage: {
        load: async () => {
          await AsyncStorage.removeItem(RELAY_STORAGE_KEY).catch(() => undefined);
          const raw = secretStorage?.get(RELAY_SECRET_ENTRY) ?? null;
          return raw ? (JSON.parse(raw) as RelayConfig) : null;
        },
        save: async (config) => {
          // Without secure storage the relay runs for this session only.
          secretStorage?.set(RELAY_SECRET_ENTRY, JSON.stringify(config));
        },
        clear: async () => {
          secretStorage?.delete(RELAY_SECRET_ENTRY);
        },
      },
      // An active relay keeps the USB connection open between screens.
      onActiveChange: (active) => (active ? retain() : release()),
      // New predictions were stored: evaluate alerts now, not on the next poll.
      onSent: () => {
        const alerts = getFireRiskAlertMonitor();
        alerts.start();
        void alerts.refreshNow();
      },
    });
    void relay.restore();
    watchUnplugged(relay);
  }
  return relay;
}

const UNPLUGGED_AFTER_MS = 20_000;

/** One notification when the ESP32 of a running batch stays unplugged. */
function watchUnplugged(active: UsbTelemetryRelay): void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let wasConnected = false;
  getEsp32Controller().subscribe((state) => {
    if (state.phase === 'connected') {
      wasConnected = true;
      if (timer) clearTimeout(timer);
      timer = null;
      return;
    }
    if (!wasConnected || timer) return;
    wasConnected = false;
    timer = setTimeout(() => {
      timer = null;
      const { batchCode } = active.getStatus();
      if (!batchCode || !active.isActiveFor(batchCode)) return;
      void showSensorProblem({
        id: `usb-unplugged-${batchCode}`,
        tag: `usb-unplugged-${batchCode}`,
        severity: 'monitoring',
        title: `Check your sensors! — ${batchCode}`,
        body: 'The ESP32 is unplugged. No new predictions until it is connected again.',
      });
    }, UNPLUGGED_AFTER_MS);
  });
}

export function useEsp32Usb(): { state: Esp32UsbState; controller: Esp32UsbController } {
  const instance = getEsp32Controller();
  const state = useSyncExternalStore(
    (listener) => instance.subscribe(listener),
    () => instance.getState(),
  );

  useEffect(() => {
    retain();
    getUsbRelay();
    const appState = AppState.addEventListener('change', (next) => {
      if (next === 'active') instance.appResumed();
    });
    return () => {
      appState.remove();
      release();
    };
  }, [instance]);

  return { state, controller: instance };
}

export function useUsbRelayStatus(): RelayStatus {
  const instance = getUsbRelay();
  return useSyncExternalStore(
    (listener) => instance.subscribe(listener),
    () => instance.getStatus(),
  );
}
