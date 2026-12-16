/**
 * Component 3 ESP32 USB provisioning protocol, version 1 (app side).
 *
 * Transport: newline-terminated UTF-8 JSON objects, at most
 * MAX_FRAME_BYTES per line, 115200 baud. The firmware implementation is
 * iot/component_3_smokehouse/firmware/src/usb_protocol.cpp; both sides
 * must change together.
 *
 * The hello nonce only proves that a FRESH reply came from whatever is
 * on the serial line. It is not authentication: device identity for the
 * backend is the separate, enrolled bearer token.
 *
 * Pure TypeScript (no React Native imports) so it runs under node:test.
 */

export const PROTOCOL_VERSION = 1;
export const MAX_FRAME_BYTES = 4096;
export const DEVICE_TYPE = 'component3_smokehouse';
export const BAUD_RATE = 115200;

// Same pattern the backend applies to device_uid.
const DEVICE_UID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
const REQUEST_ID_PATTERN = /^[A-Za-z0-9-]{8,40}$/;
const NONCE_PATTERN = /^[0-9a-f]{32}$/;
const BOOT_ID_PATTERN = /^[0-9a-f]{8}$/;
const FIRMWARE_VERSION_PATTERN = /^[0-9A-Za-z.+-]{1,32}$/;

export type Command =
  | 'hello'
  | 'get_status'
  | 'get_capabilities'
  | 'set_wifi'
  | 'set_server'
  | 'set_token'
  | 'test_connection'
  | 'get_sensor_status'
  | 'set_time'
  | 'exit_provisioning';

export type WifiState = 'not_configured' | 'connecting' | 'connected' | 'failed';
export type TelemetryState = 'disabled' | 'waiting' | 'sending' | 'ok' | 'auth_failed' | 'unassigned' | 'error';
export type SensorState = 'ok' | 'not_configured' | 'not_present' | 'read_error' | 'out_of_range';
export type LayerCode = 'L1' | 'L2' | 'L3';

export interface HelloInfo {
  deviceUid: string;
  firmwareVersion: string;
  board: string | null;
  bootId: string;
  capabilities: string[];
  provisioningOpen: boolean;
}

export interface DeviceStatus {
  bootId: string;
  uptimeS: number;
  wifi: { state: WifiState; ssidConfigured: boolean; rssiDbm: number | null };
  serverConfigured: boolean;
  credentialPresent: boolean;
  timeSynced: boolean;
  provisioningOpen: boolean;
  provisioningRemainingS: number;
  telemetry: { state: TelemetryState; pending: number; lastHttpStatus: number | null };
}

export interface ConnectionTest {
  wifi: WifiState;
  dns: 'ok' | 'failed' | 'skipped';
  tls: 'ok' | 'failed' | 'skipped';
  backend: 'authenticated' | 'auth_failed' | 'not_enrolled' | 'unreachable' | 'error' | 'skipped';
  httpStatus: number | null;
  assignment: 'active' | 'none' | 'inactive' | 'unknown';
}

export interface SensorReport {
  bus: 'not_configured' | 'ok' | 'error';
  sensors: { layerCode: LayerCode; status: SensorState; temperatureC: number | null; humidityPct: number | null }[];
}

export type CommandAck = { ok: true } | { ok: false; error: string };

export type Validation<T> = { ok: true; value: T } | { ok: false; reason: string };

// ------------------------------------------------------------------
// Encoding
// ------------------------------------------------------------------

export function encodeRequest(
  command: Command,
  requestId: string,
  fields: Record<string, unknown> = {},
): string {
  if (!REQUEST_ID_PATTERN.test(requestId)) throw new Error('Invalid request id.');
  const frame = JSON.stringify({ protocol: PROTOCOL_VERSION, command, request_id: requestId, ...fields });
  if (utf8Length(frame) + 1 > MAX_FRAME_BYTES) throw new Error('Request exceeds the frame limit.');
  return frame + '\n';
}

/** Input checks the firmware applies too; enforced before sending. */
export function validateWifiInput(ssid: string, password: string): string | null {
  const ssidBytes = utf8Length(ssid);
  if (ssidBytes < 1 || ssidBytes > 32) return 'The network name must be 1–32 bytes.';
  if (password.length !== 0 && (password.length < 8 || password.length > 63)) {
    return 'The Wi-Fi password must be empty (open network) or 8–63 characters.';
  }
  return null;
}

export function validateServerInput(url: string, caPem: string): string | null {
  if (!/^https:\/\/[A-Za-z0-9.-]+(:\d{1,5})?(\/[^\s]*)?$/.test(url) || url.length > 200) {
    return 'The server address must be an https:// URL (TLS verification is never disabled).';
  }
  if (!caPem.includes('-----BEGIN CERTIFICATE-----') || caPem.length > 3000) {
    return 'A PEM CA certificate (up to 3000 characters) is required.';
  }
  return null;
}

// ------------------------------------------------------------------
// Framing
// ------------------------------------------------------------------

/**
 * Splits a byte stream into lines. A line longer than the limit is
 * discarded up to its newline and counted, never parsed partially.
 */
export class LineFramer {
  private buffer: number[] = [];
  private discarding = false;
  oversizedFrames = 0;
  private readonly maxBytes: number;

  constructor(maxBytes: number = MAX_FRAME_BYTES) {
    this.maxBytes = maxBytes;
  }

  reset(): void {
    this.buffer = [];
    this.discarding = false;
  }

  push(bytes: Uint8Array): string[] {
    const lines: string[] = [];
    for (const byte of bytes) {
      if (byte === 0x0a) {
        if (!this.discarding && this.buffer.length > 0) {
          if (this.buffer[this.buffer.length - 1] === 0x0d) this.buffer.pop();
          lines.push(decodeUtf8(this.buffer));
        }
        this.buffer = [];
        this.discarding = false;
      } else if (!this.discarding) {
        this.buffer.push(byte);
        if (this.buffer.length > this.maxBytes) {
          this.buffer = [];
          this.discarding = true;
          this.oversizedFrames += 1;
        }
      }
    }
    return lines;
  }
}

/** Parses a line into a JSON object, or null for noise (boot logs etc.). */
export function parseFrame(line: string): Record<string, unknown> | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith('{')) return null;
  try {
    const value: unknown = JSON.parse(trimmed);
    return isRecord(value) ? value : null;
  } catch {
    return null;
  }
}

// ------------------------------------------------------------------
// Response validation
// ------------------------------------------------------------------

function header(frame: Record<string, unknown>, command: Command, requestId: string): string | null {
  if (frame.protocol !== PROTOCOL_VERSION) return 'unsupported_protocol';
  if (frame.type === 'error_response') return typeof frame.error === 'string' ? `device_error:${frame.error}` : 'device_error';
  if (frame.type !== `${command}_response`) return 'unexpected_type';
  if (frame.request_id !== requestId) return 'request_id_mismatch';
  return null;
}

export function validateHelloResponse(
  frame: Record<string, unknown>,
  requestId: string,
  nonce: string,
): Validation<HelloInfo> {
  const bad = header(frame, 'hello', requestId);
  if (bad) return { ok: false, reason: bad };
  if (frame.ok !== true) return { ok: false, reason: 'not_ok' };
  if (frame.nonce !== nonce) return { ok: false, reason: 'nonce_mismatch' };
  if (frame.device_type !== DEVICE_TYPE) return { ok: false, reason: 'wrong_device_type' };
  if (!isString(frame.device_uid) || !DEVICE_UID_PATTERN.test(frame.device_uid)) return { ok: false, reason: 'invalid_device_uid' };
  if (!isString(frame.firmware_version) || !FIRMWARE_VERSION_PATTERN.test(frame.firmware_version)) {
    return { ok: false, reason: 'invalid_firmware_version' };
  }
  if (!isString(frame.boot_id) || !BOOT_ID_PATTERN.test(frame.boot_id)) return { ok: false, reason: 'invalid_boot_id' };
  if (frame.board !== undefined && frame.board !== null && !(isString(frame.board) && frame.board.length <= 64)) {
    return { ok: false, reason: 'invalid_board' };
  }
  if (!Array.isArray(frame.capabilities) || !frame.capabilities.every((c) => isString(c) && c.length <= 32)) {
    return { ok: false, reason: 'invalid_capabilities' };
  }
  if (typeof frame.provisioning_open !== 'boolean') return { ok: false, reason: 'invalid_provisioning_flag' };
  return {
    ok: true,
    value: {
      deviceUid: frame.device_uid,
      firmwareVersion: frame.firmware_version,
      board: isString(frame.board) ? frame.board : null,
      bootId: frame.boot_id,
      capabilities: frame.capabilities as string[],
      provisioningOpen: frame.provisioning_open,
    },
  };
}

const WIFI_STATES: WifiState[] = ['not_configured', 'connecting', 'connected', 'failed'];
const TELEMETRY_STATES: TelemetryState[] = ['disabled', 'waiting', 'sending', 'ok', 'auth_failed', 'unassigned', 'error'];

export function validateStatusResponse(frame: Record<string, unknown>, requestId: string): Validation<DeviceStatus> {
  const bad = header(frame, 'get_status', requestId);
  if (bad) return { ok: false, reason: bad };
  const wifi = frame.wifi;
  const telemetry = frame.telemetry;
  if (
    frame.ok !== true ||
    !isString(frame.boot_id) || !BOOT_ID_PATTERN.test(frame.boot_id) ||
    !isNonNegInt(frame.uptime_s) ||
    !isRecord(wifi) || !oneOf(wifi.state, WIFI_STATES) || typeof wifi.ssid_configured !== 'boolean' ||
    !(wifi.rssi_dbm === null || (Number.isInteger(wifi.rssi_dbm) && (wifi.rssi_dbm as number) <= 0)) ||
    typeof frame.server_configured !== 'boolean' ||
    typeof frame.credential_present !== 'boolean' ||
    typeof frame.time_synced !== 'boolean' ||
    typeof frame.provisioning_open !== 'boolean' ||
    !isNonNegInt(frame.provisioning_remaining_s) ||
    !isRecord(telemetry) || !oneOf(telemetry.state, TELEMETRY_STATES) || !isNonNegInt(telemetry.pending) ||
    !(telemetry.last_http_status === null || Number.isInteger(telemetry.last_http_status))
  ) {
    return { ok: false, reason: 'invalid_status' };
  }
  return {
    ok: true,
    value: {
      bootId: frame.boot_id,
      uptimeS: frame.uptime_s as number,
      wifi: { state: wifi.state as WifiState, ssidConfigured: wifi.ssid_configured as boolean, rssiDbm: wifi.rssi_dbm as number | null },
      serverConfigured: frame.server_configured,
      credentialPresent: frame.credential_present,
      timeSynced: frame.time_synced,
      provisioningOpen: frame.provisioning_open,
      provisioningRemainingS: frame.provisioning_remaining_s as number,
      telemetry: {
        state: telemetry.state as TelemetryState,
        pending: telemetry.pending as number,
        lastHttpStatus: telemetry.last_http_status as number | null,
      },
    },
  };
}

export function validateConnectionTest(frame: Record<string, unknown>, requestId: string): Validation<ConnectionTest> {
  const bad = header(frame, 'test_connection', requestId);
  if (bad) return { ok: false, reason: bad };
  if (
    frame.ok !== true ||
    !oneOf(frame.wifi, WIFI_STATES) ||
    !oneOf(frame.dns, ['ok', 'failed', 'skipped']) ||
    !oneOf(frame.tls, ['ok', 'failed', 'skipped']) ||
    !oneOf(frame.backend, ['authenticated', 'auth_failed', 'not_enrolled', 'unreachable', 'error', 'skipped']) ||
    !(frame.http_status === null || Number.isInteger(frame.http_status)) ||
    !oneOf(frame.assignment, ['active', 'none', 'inactive', 'unknown'])
  ) {
    return { ok: false, reason: 'invalid_connection_test' };
  }
  // "authenticated" is only credible with an HTTP 200 behind it.
  if (frame.backend === 'authenticated' && frame.http_status !== 200) return { ok: false, reason: 'inconsistent_connection_test' };
  return {
    ok: true,
    value: {
      wifi: frame.wifi as WifiState,
      dns: frame.dns as ConnectionTest['dns'],
      tls: frame.tls as ConnectionTest['tls'],
      backend: frame.backend as ConnectionTest['backend'],
      httpStatus: frame.http_status as number | null,
      assignment: frame.assignment as ConnectionTest['assignment'],
    },
  };
}

const LAYERS: LayerCode[] = ['L1', 'L2', 'L3'];
const SENSOR_STATES: SensorState[] = ['ok', 'not_configured', 'not_present', 'read_error', 'out_of_range'];

export function validateSensorReport(frame: Record<string, unknown>, requestId: string): Validation<SensorReport> {
  const bad = header(frame, 'get_sensor_status', requestId);
  if (bad) return { ok: false, reason: bad };
  if (frame.ok !== true || !oneOf(frame.bus, ['not_configured', 'ok', 'error']) || !Array.isArray(frame.sensors) || frame.sensors.length !== 3) {
    return { ok: false, reason: 'invalid_sensor_report' };
  }
  const sensors: SensorReport['sensors'] = [];
  for (let i = 0; i < 3; i += 1) {
    const item: unknown = frame.sensors[i];
    if (!isRecord(item) || item.layer_code !== LAYERS[i] || !oneOf(item.status, SENSOR_STATES)) {
      return { ok: false, reason: 'invalid_sensor_report' };
    }
    const t = item.temperature_c;
    const h = item.humidity_pct;
    if (item.status === 'ok') {
      // A value is only accepted together with an "ok" status.
      if (!isFiniteNumber(t) || !isFiniteNumber(h) || t < -40 || t > 125 || h < 0 || h > 100) {
        return { ok: false, reason: 'invalid_sensor_value' };
      }
    } else if (t !== null || h !== null) {
      return { ok: false, reason: 'fault_with_value' };
    }
    sensors.push({ layerCode: LAYERS[i], status: item.status as SensorState, temperatureC: t as number | null, humidityPct: h as number | null });
  }
  return { ok: true, value: { bus: frame.bus as SensorReport['bus'], sensors } };
}

export function validateAck(frame: Record<string, unknown>, command: Command, requestId: string): Validation<CommandAck> {
  const bad = header(frame, command, requestId);
  if (bad) return { ok: false, reason: bad };
  if (frame.ok === true) return { ok: true, value: { ok: true } };
  if (frame.ok === false && isString(frame.error) && frame.error.length <= 40) return { ok: true, value: { ok: false, error: frame.error } };
  return { ok: false, reason: 'invalid_ack' };
}

/** Unsolicited frame sent by the firmware after every boot. */
export function parseBootFrame(frame: Record<string, unknown>): string | null {
  return frame.protocol === PROTOCOL_VERSION &&
    frame.type === 'boot' &&
    frame.device_type === DEVICE_TYPE &&
    isString(frame.boot_id) &&
    BOOT_ID_PATTERN.test(frame.boot_id)
    ? frame.boot_id
    : null;
}

// ------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
function isString(value: unknown): value is string {
  return typeof value === 'string';
}
function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}
function isNonNegInt(value: unknown): boolean {
  return Number.isInteger(value) && (value as number) >= 0;
}
function oneOf<T extends string>(value: unknown, allowed: readonly T[]): value is T {
  return typeof value === 'string' && (allowed as readonly string[]).includes(value);
}

export function utf8Length(text: string): number {
  let length = 0;
  for (const char of text) {
    const code = char.codePointAt(0) as number;
    length += code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
  }
  return length;
}

/** Minimal UTF-8 decoder (Hermes may lack TextDecoder). */
export function decodeUtf8(bytes: number[] | Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; ) {
    const b = bytes[i];
    let code = 0xfffd;
    let size = 1;
    if (b < 0x80) {
      code = b;
    } else if (b >= 0xc2 && b < 0xe0 && i + 1 < bytes.length && (bytes[i + 1] & 0xc0) === 0x80) {
      code = ((b & 0x1f) << 6) | (bytes[i + 1] & 0x3f);
      size = 2;
    } else if (b >= 0xe0 && b < 0xf0 && i + 2 < bytes.length && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80) {
      code = ((b & 0x0f) << 12) | ((bytes[i + 1] & 0x3f) << 6) | (bytes[i + 2] & 0x3f);
      size = 3;
    } else if (
      b >= 0xf0 && b < 0xf5 && i + 3 < bytes.length &&
      (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80 && (bytes[i + 3] & 0xc0) === 0x80
    ) {
      code = ((b & 0x07) << 18) | ((bytes[i + 1] & 0x3f) << 12) | ((bytes[i + 2] & 0x3f) << 6) | (bytes[i + 3] & 0x3f);
      size = 4;
    }
    out += String.fromCodePoint(code);
    i += size;
  }
  return out;
}

const BASE64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

/** Base64 to bytes (native module delivers serial data as base64). */
export function decodeBase64(text: string): Uint8Array {
  const clean = text.replace(/[^A-Za-z0-9+/]/g, '');
  const out = new Uint8Array(Math.floor((clean.length * 3) / 4));
  let bits = 0;
  let value = 0;
  let index = 0;
  for (const char of clean) {
    value = (value << 6) | BASE64.indexOf(char);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out[index++] = (value >> bits) & 0xff;
    }
  }
  return out.subarray(0, index);
}
