/**
 * Component 3 — which registered ESP32 can start a new automatic batch, in
 * plain words. "Connected" always needs real evidence: the ESP32 is plugged in
 * and all three layer sensors answered. A Wi-Fi ESP32 only sends readings once
 * it has a batch, so before that it is "ready", never "connected".
 *
 * Pure TypeScript (testable in node).
 */
import type { DeviceStatus, LayerCode } from '../../types/smokehouse';
import type { Esp32UsbState } from '../smokehouseUsb/connection';

/**
 * The backend needs a smokehouse for every device, but the farmer registers it
 * without one. Starting a batch moves the device to the batch's smokehouse.
 */
export const NO_SMOKEHOUSE_YET = 'UNASSIGNED';

export function smokehouseLabel(smokehouseId: string | null): string {
  return !smokehouseId || smokehouseId === NO_SMOKEHOUSE_YET ? 'Set when you start a batch' : smokehouseId;
}

/** device_uid -> ISO time when its Wi-Fi setup passed the ESP32's own backend test. */
export type WifiSetups = Record<string, string>;

export function isWifiReady(device: DeviceStatus, setups: WifiSetups): boolean {
  const passedAt = setups[device.device_uid];
  if (!passedAt) return false;
  return !device.credential_issued_at || new Date(passedAt) >= new Date(device.credential_issued_at);
}

export interface SensorCheck {
  kind: 'ok' | 'checking' | 'problem';
  title: string;
  detail: string;
  /** Layers whose sensor answered. */
  working: LayerCode[];
}

/** 'failed': the last check got no answer from the ESP32. */
export type CheckProgress = 'idle' | 'checking' | 'failed';

/** Sensors of the ESP32 that is plugged in now. */
export function sensorCheck(usb: Esp32UsbState, progress: CheckProgress): SensorCheck {
  const sensors = usb.phase === 'connected' ? usb.sensorReport?.sensors : undefined;
  if (progress !== 'idle' || !sensors) {
    return progress === 'failed'
      ? { kind: 'problem', title: 'Sensors not connected', detail: 'No sensor reading is coming. Check the wires, then check again.', working: [] }
      : { kind: 'checking', title: 'Checking sensors…', detail: 'This takes a few seconds.', working: [] };
  }
  const working = sensors.filter((sensor) => sensor.status === 'ok').map((sensor) => sensor.layerCode);
  const silent = sensors.filter((sensor) => sensor.status !== 'ok').map((sensor) => sensor.layerCode);
  if (working.length > 0 && silent.length === 0) {
    return { kind: 'ok', title: 'Sensors connected successfully', detail: 'All 3 layers are sending readings.', working };
  }
  return {
    kind: 'problem',
    title: 'Sensors not connected',
    detail: working.length === 0 ? 'No sensor reading is coming. Check the wires, then check again.' : `No reading from ${silent.join(', ')}. Check that sensor's wire, then check again.`,
    working,
  };
}

export interface DeviceChoice {
  device: DeviceStatus;
  kind: 'connected' | 'wifi_ready' | 'checking' | 'sensor_problem' | 'unplugged' | 'busy' | 'off';
  title: string;
  detail: string;
  /** Can start a batch now. */
  ready: boolean;
  method: 'usb' | 'wifi';
  working: LayerCode[];
}

export function deviceChoice(device: DeviceStatus, usb: Esp32UsbState, progress: CheckProgress, setups: WifiSetups): DeviceChoice {
  const base = { device, ready: false, method: 'usb' as const, working: [] as LayerCode[] };
  if (device.status !== 'active') {
    return { ...base, kind: 'off', title: 'Switched off', detail: 'Open Devices and tap Reconnect Sensors to use it again.' };
  }
  if (device.assigned_batch_status === 'active') {
    return { ...base, kind: 'busy', title: 'In use', detail: `Working with batch ${device.assigned_batch_code}.` };
  }
  if (isWifiReady(device, setups)) {
    return { ...base, kind: 'wifi_ready', method: 'wifi', ready: true, title: 'Ready over Wi-Fi', detail: 'The first reading comes within 10 minutes after you start.' };
  }
  if (usb.phase !== 'connected' || usb.device?.deviceUid !== device.device_uid) {
    const other = usb.phase === 'connected';
    return {
      ...base,
      kind: 'unplugged',
      title: 'Not connected',
      detail: other ? 'A different device is plugged in. Plug in this one, or add the other device.' : 'Plug this device in with its USB cable.',
    };
  }
  const check = sensorCheck(usb, progress);
  return {
    ...base,
    kind: check.kind === 'ok' ? 'connected' : check.kind === 'checking' ? 'checking' : 'sensor_problem',
    ready: check.kind === 'ok',
    title: check.title,
    detail: check.detail,
    working: check.working,
  };
}
