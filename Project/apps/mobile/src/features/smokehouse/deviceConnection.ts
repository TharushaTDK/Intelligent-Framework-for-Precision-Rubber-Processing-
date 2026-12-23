/**
 * Component 3 — ESP32 connection method (USB or Wi-Fi): display and switching.
 *
 * Only the holder of the device's CURRENT credential can send readings, so
 * switching issues a new credential for the new path only and the server
 * rejects the old one. The app never reports "connected" from saved settings:
 * the backend's status comes from real telemetry, and the Wi-Fi setup only
 * succeeds when the ESP32 itself reaches the backend with its new credential.
 *
 * Pure TypeScript with injected dependencies (testable in node).
 */
import type { DeviceStatus } from '../../types/smokehouse';
import type { ConnectionTest } from '../smokehouseUsb/protocol';

/** AsyncStorage: device_uid -> ISO time when its Wi-Fi setup passed the ESP32's own backend test (no secrets). */
export const WIFI_SETUP_KEY = 'component3.wifiSetup.v1';

export type Tone = 'ok' | 'pending' | 'problem' | 'idle';

export interface DeviceView {
  connectionLabel: string;
  tone: Tone;
  methodLabel: string;
  explanation: string;
}

const METHOD = { usb: 'USB', wifi: 'Wi-Fi', other: 'Other' } as const;

export function describeDevice(status: DeviceStatus): DeviceView {
  const method = status.connection_method ? METHOD[status.connection_method] : status.last_method ? `${METHOD[status.last_method]} (before the last switch)` : 'Not chosen yet';
  switch (status.connection) {
    case 'receiving':
      return {
        connectionLabel: 'Device Connected',
        tone: 'ok',
        methodLabel: method,
        explanation:
          status.connection_method === 'usb'
            ? 'Readings arrive over USB. This needs the phone (or laptop bridge and emulator) and this app to stay running.'
            : 'The ESP32 sends readings itself over Wi-Fi, also when this app is closed.',
      };
    case 'awaiting_first_reading':
      return {
        connectionLabel: 'Waiting for first reading',
        tone: 'pending',
        methodLabel: method,
        explanation: 'A new credential was issued. The device counts as connected only after the backend receives a reading with it.',
      };
    case 'not_reporting':
      return {
        connectionLabel: 'Device Disconnected',
        tone: 'problem',
        methodLabel: method,
        explanation: 'No reading for over 30 minutes. Fire-risk status cannot be updated until readings resume.',
      };
    case 'revoked':
      return { connectionLabel: 'Revoked', tone: 'idle', methodLabel: '—', explanation: 'This device can no longer send readings, so predictions have stopped. Tap Reconnect Sensors to use it again.' };
    default:
      return { connectionLabel: 'Device Disconnected', tone: 'idle', methodLabel: method, explanation: 'No reading has been received from this device yet.' };
  }
}

export function sensorSummary(status: DeviceStatus): string {
  return status.sensors
    .map((s) => `${s.layer_code} ${s.state === 'ok' ? 'OK' : s.state === 'fault' ? `fault (${s.fault ?? 'error'})` : s.state === 'not_configured' ? 'not set up' : 'no recent reading'}`)
    .join(' · ');
}

// ------------------------------------------------------------------ switching

export interface WifiSettings {
  ssid: string;
  password: string;
  serverUrl: string;
  caPem: string;
}

export interface CommandOutcome {
  ok: boolean;
  message?: string;
}

/** What the Wi-Fi setup needs; implemented by the USB controller, the API and the relay. */
export interface WifiSetupDeps {
  setWifi(ssid: string, password: string): Promise<CommandOutcome>;
  setServer(url: string, caPem: string): Promise<CommandOutcome>;
  issueCredential(method: 'wifi'): Promise<string>;
  setToken(token: string): Promise<CommandOutcome>;
  /** The ESP32's own HTTPS check with its new credential. */
  testConnection(): Promise<CommandOutcome>;
  exitProvisioning(): Promise<CommandOutcome>;
  stopUsbRelay(): Promise<void>;
}

export type SetupStep = 'wifi' | 'server' | 'stop_usb' | 'credential' | 'token' | 'test' | 'finish';

export const STEP_LABEL: Record<SetupStep, string> = {
  wifi: 'Send Wi-Fi network',
  server: 'Send backend address and certificate',
  stop_usb: 'Stop USB readings',
  credential: 'Issue Wi-Fi credential',
  token: 'Store credential on the ESP32',
  test: 'ESP32 connects to the backend',
  finish: 'Lock settings',
};

export interface SetupResult {
  ok: boolean;
  completed: SetupStep[];
  failedStep: SetupStep | null;
  message: string;
  /** True when the old path was already cut off but Wi-Fi did not take over. */
  monitoringInterrupted: boolean;
}

/**
 * USB -> Wi-Fi. Steps that change nothing on the server (Wi-Fi, server) run
 * first; the credential is rotated only after they succeed. A failure after
 * rotation is reported as an interruption, never hidden.
 */
export async function runWifiSetup(deps: WifiSetupDeps, settings: WifiSettings): Promise<SetupResult> {
  const completed: SetupStep[] = [];
  let rotated = false;
  const fail = (step: SetupStep, message: string): SetupResult => ({
    ok: false,
    completed,
    failedStep: step,
    monitoringInterrupted: rotated,
    message: rotated
      ? `${STEP_LABEL[step]} failed: ${message} The previous connection was already switched off, so no readings arrive until you retry Wi-Fi setup or switch back to USB.`
      : `${STEP_LABEL[step]} failed: ${message} Nothing was changed; the current connection keeps working.`,
  });
  const run = async (step: SetupStep, action: () => Promise<CommandOutcome>): Promise<SetupResult | null> => {
    let outcome: CommandOutcome;
    try {
      outcome = await action();
    } catch (error) {
      outcome = { ok: false, message: error instanceof Error ? error.message : 'Unexpected error.' };
    }
    if (!outcome.ok) return fail(step, outcome.message ?? 'No answer.');
    completed.push(step);
    return null;
  };

  let failure = (await run('wifi', () => deps.setWifi(settings.ssid, settings.password))) ?? (await run('server', () => deps.setServer(settings.serverUrl, settings.caPem)));
  if (failure) return failure;
  failure = await run('stop_usb', async () => {
    await deps.stopUsbRelay();
    return { ok: true };
  });
  if (failure) return failure;
  let token = '';
  failure = await run('credential', async () => {
    token = await deps.issueCredential('wifi');
    rotated = true;
    return { ok: true };
  });
  if (failure) return failure;
  failure =
    (await run('token', () => deps.setToken(token))) ??
    (await run('test', () => deps.testConnection())) ??
    (await run('finish', () => deps.exitProvisioning()));
  if (failure) return failure;
  return {
    ok: true,
    completed,
    failedStep: null,
    monitoringInterrupted: false,
    message: 'Wi-Fi setup finished. The ESP32 now sends readings itself; the device shows as connected once the backend receives its first Wi-Fi reading.',
  };
}

export interface UsbSwitchDeps {
  issueCredential(method: 'usb'): Promise<string>;
  /** Starts (or restarts) the 10-minute USB relay for the device's running batch, if any. */
  startUsbRelay(token: string): Promise<'started' | 'no_running_batch'>;
}

/** Wi-Fi -> USB (or a fresh USB credential). The ESP32's Wi-Fi credential stops working at once. */
export async function runUsbSwitch(deps: UsbSwitchDeps): Promise<{ ok: boolean; message: string }> {
  let token: string;
  try {
    token = await deps.issueCredential('usb');
  } catch (error) {
    return { ok: false, message: `${error instanceof Error ? error.message : 'The backend could not be reached.'} Nothing was changed.` };
  }
  try {
    const relay = await deps.startUsbRelay(token);
    return {
      ok: true,
      message:
        relay === 'started'
          ? 'Switched to USB. Readings are taken over USB every 10 minutes while the ESP32 stays connected and this app is open.'
          : 'Switched to USB. Start an automatic batch to begin readings over USB.',
    };
  } catch (error) {
    return {
      ok: false,
      message: `The new USB credential was issued but USB readings could not start (${error instanceof Error ? error.message : 'error'}). The Wi-Fi connection is already off; reconnect the ESP32 by USB and try again.`,
    };
  }
}

/** The ESP32's own check counts only when the backend accepted its credential. */
export function connectionTestOutcome(test: ConnectionTest): CommandOutcome {
  if (test.backend === 'authenticated') return { ok: true };
  if (test.wifi !== 'connected') return { ok: false, message: `the ESP32 could not join the Wi-Fi network (${test.wifi}). Check the network name and password.` };
  if (test.dns === 'failed') return { ok: false, message: 'the ESP32 could not resolve the backend address.' };
  if (test.tls === 'failed') return { ok: false, message: 'the secure (HTTPS) connection failed. Check the certificate.' };
  if (test.backend === 'auth_failed' || test.backend === 'not_enrolled') return { ok: false, message: 'the backend did not accept the new credential.' };
  return { ok: false, message: `the backend could not be reached (${test.backend}${test.httpStatus ? `, HTTP ${test.httpStatus}` : ''}).` };
}
