/**
 * Component 3 — connect or reconnect an ESP32 to a running automatic batch.
 *
 * Used by "Reconnect Sensors" and by the device choice of a batch. The USB
 * link and the sensors are checked BEFORE anything changes on the server, so
 * a loose cable never costs a batch its working device.
 *
 * Pure TypeScript with injected dependencies (testable in node).
 */
import type { DeviceConnected, DeviceStatus } from '../../types/smokehouse';
import type { CommandResult, Esp32UsbState } from '../smokehouseUsb/connection';
import type { SensorReport } from '../smokehouseUsb/protocol';
import type { RelayConfig, RelayStatus } from '../smokehouseUsb/usbTelemetryRelay';

/** Readings come every 10 minutes; after this long at least one was missed. */
export const MISSED_READING_MS = 15 * 60 * 1000;

export interface ReconnectDeps {
  /** Looks for the ESP32 again if needed and returns the final USB state. */
  findUsb(): Promise<Esp32UsbState>;
  checkSensors(): Promise<CommandResult<SensorReport>>;
  connect(deviceUid: string, batchCode: string, newCredential: boolean): Promise<DeviceConnected>;
  /** Stops USB readings this app sends for the batch or by the device. */
  stopRelay(deviceUid: string, batchCode: string): Promise<void>;
  startRelay(config: RelayConfig): Promise<void>;
}

export interface ReconnectOutcome {
  ok: boolean;
  message: string;
}

type ReconnectDevice = Pick<DeviceStatus, 'device_uid' | 'status' | 'connection_method'>;

export async function reconnectSensors(deps: ReconnectDeps, device: ReconnectDevice, batchCode: string): Promise<ReconnectOutcome> {
  const uid = device.device_uid;
  try {
    // A working Wi-Fi ESP32 keeps its own credential; only the batch changes.
    if (device.status === 'active' && device.connection_method === 'wifi') {
      await deps.connect(uid, batchCode, false);
      await deps.stopRelay(uid, batchCode);
      return { ok: true, message: `ESP32 connected to ${batchCode}. It sends its next reading over Wi-Fi within 10 minutes.` };
    }

    const ready = await checkUsbSensors(deps, uid);
    if (!ready.ok) return ready;
    const connected = await deps.connect(uid, batchCode, true);
    if (!connected.token) return { ok: false, message: 'The backend did not return a device credential. Try again.' };
    await deps.stopRelay(uid, batchCode);
    await deps.startRelay({ batchCode, deviceUid: uid, token: connected.token, firmwareVersion: ready.firmwareVersion });
    return { ok: true, message: `Sensors connected to ${batchCode}. Predictions continue every 10 minutes.${ready.message}` };
  } catch (error) {
    return { ok: false, message: error instanceof Error && error.name === 'SmokehouseApiError' ? error.message : 'The backend could not be reached. Try again.' };
  }
}

/** The right ESP32 is plugged in and at least one of its sensors answers. */
export async function checkUsbSensors(
  deps: Pick<ReconnectDeps, 'findUsb' | 'checkSensors'>,
  deviceUid: string,
): Promise<{ ok: false; message: string } | { ok: true; message: string; firmwareVersion: string | null }> {
  const usb = await deps.findUsb();
  if (usb.phase !== 'connected' || !usb.device) {
    return { ok: false, message: 'ESP32 not found. Check the USB cable, then tap Reconnect Sensors again.' };
  }
  if (usb.device.deviceUid !== deviceUid) {
    return { ok: false, message: `A different ESP32 (${usb.device.deviceUid}) is plugged in. Plug in ${deviceUid}, or choose the other one for this batch.` };
  }
  const report = await deps.checkSensors();
  if (!report.ok) return { ok: false, message: `The sensors could not be read: ${report.message} Check the wires and try again.` };
  const silent = report.value.sensors.filter((sensor) => sensor.status !== 'ok').map((sensor) => sensor.layerCode);
  if (silent.length === report.value.sensors.length) {
    return { ok: false, message: 'The ESP32 is connected, but no sensor answered. Check the sensor wires and try again.' };
  }
  return {
    ok: true,
    message: silent.length ? ` No answer from ${silent.join(', ')}: check that sensor.` : '',
    firmwareVersion: usb.device.firmwareVersion,
  };
}

// ------------------------------------------------------------------ status

export interface BatchSensorState {
  kind: 'ok' | 'waiting' | 'problem';
  title: string;
  detail: string;
  /** The device "Reconnect Sensors" should use; null when none is known. */
  device: DeviceStatus | null;
}

/** Is this running automatic batch really getting sensor readings? */
export function batchSensorState(
  batchCode: string,
  devices: DeviceStatus[],
  usb: Esp32UsbState,
  relay: Pick<RelayStatus, 'phase' | 'batchCode'>,
  now: number,
): BatchSensorState {
  const problem = (device: DeviceStatus | null, detail: string): BatchSensorState => ({ kind: 'problem', title: 'Check your sensors!', detail, device });
  const assigned = devices.find((item) => item.assigned_batch_code === batchCode);
  if (!assigned) {
    const last = devices.find((item) => item.reconnect_batch_code === batchCode);
    if (last) {
      return problem(last, `ESP32 ${last.device_uid} was ${last.status === 'revoked' ? 'revoked' : 'disconnected from this batch'}. Predictions have stopped.`);
    }
    const plugged = devices.find((item) => item.device_uid === usb.device?.deviceUid && !item.assigned_batch_code);
    return problem(plugged ?? null, 'No ESP32 is connected to this batch. Predictions have stopped.');
  }

  const relaying = relay.batchCode === batchCode && relay.phase !== 'inactive' && relay.phase !== 'stopped';
  const linked = usb.phase === 'connected' && usb.device?.deviceUid === assigned.device_uid;
  const verifying = usb.phase === 'opening_port' || usb.phase === 'verifying_device';
  if (relaying && !linked && !verifying) {
    return problem(assigned, 'The ESP32 is unplugged. No new predictions until it is connected again.');
  }
  if (assigned.connection === 'not_reporting') return problem(assigned, 'No sensor reading for over 30 minutes. Predictions have stopped.');

  const since = assigned.connection === 'receiving' ? assigned.last_reading_at : assigned.credential_issued_at;
  const late = since === null || now - new Date(since).getTime() > MISSED_READING_MS;
  if (late && !relaying) return problem(assigned, 'The last sensor reading was missed. Predictions have stopped.');
  if (assigned.connection === 'receiving') {
    return { kind: 'ok', title: 'Sensors connected', detail: 'A new prediction is made every 10 minutes.', device: assigned };
  }
  return { kind: 'waiting', title: 'Waiting for the first reading', detail: 'The ESP32 is connected to this batch. The next reading comes within 10 minutes.', device: assigned };
}
