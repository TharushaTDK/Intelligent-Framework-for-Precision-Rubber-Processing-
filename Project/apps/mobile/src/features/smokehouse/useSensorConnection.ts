import { useCallback, useEffect, useState } from 'react';

import { connectDevice, listDevices } from '../../services/smokehouseApi';
import type { DeviceStatus } from '../../types/smokehouse';
import { getFireRiskAlertMonitor } from '../smokehouseAlerts/useFireRiskAlerts';
import type { Esp32UsbState } from '../smokehouseUsb/connection';
import { getEsp32Controller, getUsbRelay, useEsp32Usb, useUsbRelayStatus } from '../smokehouseUsb/useEsp32Usb';
import { batchSensorState, type BatchSensorState, type ReconnectDeps, type ReconnectOutcome, reconnectSensors } from './reconnectSensors';

const FIND_USB_MS = 12_000;
const REFRESH_MS = 15_000;

/** Searches for the ESP32 again unless it is already verified (max 12 s). */
async function findUsb(): Promise<Esp32UsbState> {
  const controller = getEsp32Controller();
  const phase = controller.getState().phase;
  if (phase === 'connected') return controller.getState();
  if (phase !== 'opening_port' && phase !== 'verifying_device') controller.retry();
  return new Promise((resolve) => {
    const finish = () => {
      clearTimeout(timer);
      unsubscribe();
      resolve(controller.getState());
    };
    const timer = setTimeout(finish, FIND_USB_MS);
    const unsubscribe = controller.subscribe((state) => {
      if (state.phase === 'connected') finish();
    });
  });
}

export const reconnectDeps: ReconnectDeps = {
  findUsb,
  checkSensors: () => getEsp32Controller().checkSensors(),
  connect: connectDevice,
  stopRelay: async (deviceUid, batchCode) => {
    const relay = getUsbRelay();
    if (relay.isActiveFor(batchCode) || relay.isActiveForDevice(deviceUid)) await relay.stop(null);
  },
  startRelay: (config) => getUsbRelay().start(config),
};

/** Re-checks alerts now, so "check your sensors" appears or clears at once. */
export function refreshAlerts(): void {
  const monitor = getFireRiskAlertMonitor();
  monitor.start();
  void monitor.refreshNow();
}

export async function connectSensors(device: DeviceStatus, batchCode: string): Promise<ReconnectOutcome> {
  const outcome = await reconnectSensors(reconnectDeps, device, batchCode);
  refreshAlerts();
  return outcome;
}

export interface BatchSensors {
  devices: DeviceStatus[] | null;
  /** null while unknown (loading, or not a running automatic batch). */
  state: BatchSensorState | null;
  usb: Esp32UsbState;
  reload(): Promise<void>;
}

/** Live sensor connection of a running automatic batch (null: not applicable). */
export function useBatchSensors(batchCode: string | null): BatchSensors {
  const { state: usb } = useEsp32Usb();
  const relay = useUsbRelayStatus();
  const [loaded, setLoaded] = useState<{ devices: DeviceStatus[]; at: number } | null>(null);

  const reload = useCallback(async () => {
    try {
      const { devices } = await listDevices();
      setLoaded({ devices, at: Date.now() });
    } catch {
      // Keep the last known devices; the page shows backend errors itself.
    }
  }, []);

  // Also after every sent reading and every stop of the relay.
  useEffect(() => {
    if (!batchCode) return undefined;
    const first = setTimeout(() => void reload(), 0);
    const timer = setInterval(() => void reload(), REFRESH_MS);
    return () => {
      clearTimeout(first);
      clearInterval(timer);
    };
  }, [batchCode, reload, relay.lastSentAt, relay.stopReason]);

  return {
    devices: loaded?.devices ?? null,
    state: batchCode && loaded ? batchSensorState(batchCode, loaded.devices, usb, relay, loaded.at) : null,
    usb,
    reload,
  };
}
