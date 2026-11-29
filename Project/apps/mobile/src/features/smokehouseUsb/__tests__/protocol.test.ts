/// <reference types="node" />
// Simulated protocol tests (no hardware). Run: npm run test:c3-usb
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  decodeBase64,
  encodeRequest,
  LineFramer,
  MAX_FRAME_BYTES,
  parseBootFrame,
  parseFrame,
  validateAck,
  validateConnectionTest,
  validateHelloResponse,
  validateSensorReport,
  validateServerInput,
  validateStatusResponse,
  validateWifiInput,
} from '../protocol';

const enc = (text: string) => new TextEncoder().encode(text);
const NONCE = '0123456789abcdef0123456789abcdef';
const hello = (over: Record<string, unknown> = {}) => ({
  protocol: 1,
  type: 'hello_response',
  request_id: 'r1-abcdefgh',
  ok: true,
  nonce: NONCE,
  device_type: 'component3_smokehouse',
  device_uid: 'esp32-a0b1c2d3e4f5',
  firmware_version: '0.1.0',
  board: 'esp32-s3-devkitc-1',
  boot_id: '1a2b3c4d',
  capabilities: ['usb_serial', 'wifi'],
  provisioning_open: false,
  ...over,
});

describe('framing', () => {
  it('joins frames split across chunks and strips CR', () => {
    const framer = new LineFramer();
    assert.deepEqual(framer.push(enc('{"a":')), []);
    assert.deepEqual(framer.push(enc('1}\r\n{"b":2}\n')), ['{"a":1}', '{"b":2}']);
  });

  it('keeps an incomplete frame buffered until its newline', () => {
    const framer = new LineFramer();
    assert.deepEqual(framer.push(enc('{"partial":true')), []);
    assert.deepEqual(framer.push(enc('}\n')), ['{"partial":true}']);
  });

  it('discards an oversized frame entirely and recovers on the next line', () => {
    const framer = new LineFramer(16);
    assert.deepEqual(framer.push(enc('x'.repeat(40) + '\n{"ok":1}\n')), ['{"ok":1}']);
    assert.equal(framer.oversizedFrames, 1);
  });

  it('decodes multi-byte UTF-8 split between chunks', () => {
    const framer = new LineFramer();
    const bytes = enc('{"ssid":"Café"}\n');
    assert.deepEqual([...framer.push(bytes.subarray(0, 13)), ...framer.push(bytes.subarray(13))], ['{"ssid":"Café"}']);
  });

  it('treats boot logs and malformed JSON as noise', () => {
    assert.equal(parseFrame('ESP-ROM:esp32s3-20210327'), null);
    assert.equal(parseFrame('{"broken":'), null);
    assert.equal(parseFrame('[1,2]'), null);
    assert.deepEqual(parseFrame(' {"a":1} '), { a: 1 });
  });

  it('decodes base64 delivered by the native module', () => {
    assert.equal(new TextDecoder().decode(decodeBase64('eyJhIjoxfQo=')), '{"a":1}\n');
  });
});

describe('requests', () => {
  it('encodes a protocol-1 frame with newline', () => {
    const line = encodeRequest('hello', 'r1-abcdefgh', { nonce: NONCE });
    assert.ok(line.endsWith('\n'));
    assert.deepEqual(JSON.parse(line), { protocol: 1, command: 'hello', request_id: 'r1-abcdefgh', nonce: NONCE });
  });

  it('refuses bad request ids and oversized frames', () => {
    assert.throws(() => encodeRequest('hello', 'x', {}));
    assert.throws(() => encodeRequest('set_server', 'r1-abcdefgh', { ca_pem: 'a'.repeat(MAX_FRAME_BYTES) }));
  });

  it('validates Wi-Fi and server input before sending', () => {
    assert.equal(validateWifiInput('Smokehouse', 'longenough'), null);
    assert.equal(validateWifiInput('Open', ''), null);
    assert.ok(validateWifiInput('', 'longenough'));
    assert.ok(validateWifiInput('x'.repeat(33), 'longenough'));
    assert.ok(validateWifiInput('Net', 'short'));
    assert.ok(validateServerInput('http://10.0.0.2:8000', '-----BEGIN CERTIFICATE-----'));
    assert.equal(validateServerInput('https://smokehouse.local:8443', '-----BEGIN CERTIFICATE-----\nAAA\n-----END CERTIFICATE-----'), null);
  });
});

describe('hello handshake validation', () => {
  it('accepts the exact contract', () => {
    const result = validateHelloResponse(hello(), 'r1-abcdefgh', NONCE);
    assert.ok(result.ok);
    if (result.ok) {
      assert.equal(result.value.deviceUid, 'esp32-a0b1c2d3e4f5');
      assert.equal(result.value.firmwareVersion, '0.1.0');
    }
  });

  const rejects: [string, Record<string, unknown>, string][] = [
    ['wrong protocol version', { protocol: 2 }, 'unsupported_protocol'],
    ['wrong device type', { device_type: 'generic_serial' }, 'wrong_device_type'],
    ['incorrect nonce', { nonce: 'f'.repeat(32) }, 'nonce_mismatch'],
    ['stale request id', { request_id: 'r0-zzzzzzzz' }, 'request_id_mismatch'],
    ['missing firmware version', { firmware_version: undefined }, 'invalid_firmware_version'],
    ['invalid device uid', { device_uid: 'bad uid!' }, 'invalid_device_uid'],
    ['wrong response type', { type: 'get_status_response' }, 'unexpected_type'],
    ['not ok', { ok: false }, 'not_ok'],
    ['bad boot id', { boot_id: 'xyz' }, 'invalid_boot_id'],
    ['device error frame', { type: 'error_response', error: 'unknown_command' }, 'device_error:unknown_command'],
  ];
  for (const [name, override, reason] of rejects) {
    it(`rejects ${name}`, () => {
      const result = validateHelloResponse(hello(override), 'r1-abcdefgh', NONCE);
      assert.deepEqual(result, { ok: false, reason });
    });
  }
});

describe('other responses', () => {
  const status = {
    protocol: 1, type: 'get_status_response', request_id: 'r2-abcdefgh', ok: true, boot_id: '1a2b3c4d', uptime_s: 12,
    wifi: { state: 'not_configured', ssid_configured: false, rssi_dbm: null }, server_configured: false,
    credential_present: false, time_synced: false, provisioning_open: true, provisioning_remaining_s: 590,
    telemetry: { state: 'disabled', pending: 0, last_http_status: null },
  };

  it('parses device status and rejects malformed status', () => {
    assert.ok(validateStatusResponse(status, 'r2-abcdefgh').ok);
    assert.equal(validateStatusResponse({ ...status, wifi: { state: 'great' } }, 'r2-abcdefgh').ok, false);
  });

  it('requires HTTP 200 behind "authenticated"', () => {
    const base = { protocol: 1, type: 'test_connection_response', request_id: 'r3-abcdefgh', ok: true, wifi: 'connected', dns: 'ok', tls: 'ok', assignment: 'active' };
    assert.ok(validateConnectionTest({ ...base, backend: 'authenticated', http_status: 200 }, 'r3-abcdefgh').ok);
    assert.equal(validateConnectionTest({ ...base, backend: 'authenticated', http_status: 401 }, 'r3-abcdefgh').ok, false);
  });

  it('never accepts a sensor value together with a fault', () => {
    const report = (sensors: unknown[]) => ({ protocol: 1, type: 'get_sensor_status_response', request_id: 'r4-abcdefgh', ok: true, bus: 'ok', sensors });
    const ok = { layer_code: 'L1', status: 'ok', temperature_c: 52.1, humidity_pct: 61.5 };
    const fault = (layer: string) => ({ layer_code: layer, status: 'read_error', temperature_c: null, humidity_pct: null });
    assert.ok(validateSensorReport(report([ok, fault('L2'), fault('L3')]), 'r4-abcdefgh').ok);
    assert.equal(validateSensorReport(report([ok, { ...fault('L2'), temperature_c: 50 }, fault('L3')]), 'r4-abcdefgh').ok, false);
    assert.equal(validateSensorReport(report([{ ...ok, temperature_c: 200 }, fault('L2'), fault('L3')]), 'r4-abcdefgh').ok, false);
    assert.equal(validateSensorReport(report([ok, fault('L2')]), 'r4-abcdefgh').ok, false);
  });

  it('parses acknowledgements and boot frames', () => {
    assert.deepEqual(validateAck({ protocol: 1, type: 'set_wifi_response', request_id: 'r5-abcdefgh', ok: false, error: 'provisioning_locked' }, 'set_wifi', 'r5-abcdefgh'), {
      ok: true,
      value: { ok: false, error: 'provisioning_locked' },
    });
    assert.equal(parseBootFrame({ protocol: 1, type: 'boot', device_type: 'component3_smokehouse', boot_id: '0badc0de' }), '0badc0de');
    assert.equal(parseBootFrame({ protocol: 1, type: 'boot', device_type: 'other', boot_id: '0badc0de' }), null);
  });
});
