/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import type { DeviceStatus } from '../../../types/smokehouse';
import { type Esp32UsbState, INITIAL_STATE } from '../../smokehouseUsb/connection';
import type { SensorReport } from '../../smokehouseUsb/protocol';
import { batchSensorState, reconnectSensors, type ReconnectDeps } from '../../smokehouse/reconnectSensors';

const NOW = Date.parse('2026-12-23T14:00:00Z');
const ago = (minutes: number) => new Date(NOW - minutes * 60_000).toISOString();
const device = (over: Partial<DeviceStatus> = {}): DeviceStatus => ({
  device_uid: 'esp32-1', smokehouse_id: 'SH01', hardware_model: null, firmware_version: null, status: 'active', credential_issued_at: ago(60),
  connection: 'receiving', connection_method: 'usb', last_method: 'usb', last_telemetry_at: ago(4), last_reading_at: ago(4), next_expected_reading_at: null,
  assigned_batch_code: 'B1', assigned_batch_status: 'active', sensors: [], ...over,
});
const plugged = (uid = 'esp32-1'): Esp32UsbState => ({
  ...INITIAL_STATE, phase: 'connected',
  device: { deviceUid: uid, firmwareVersion: '0.2.0', board: null, bootId: '1', capabilities: [], provisioningOpen: false },
});
const report = (...status: string[]) => ({ bus: 'ok', sensors: status.map((s, i) => ({ layerCode: `L${i + 1}`, status: s, temperatureC: 50, humidityPct: 60 })) }) as unknown as SensorReport;

function fake(usb: Esp32UsbState, sensors = report('ok', 'ok', 'ok')) {
  const calls: string[] = [];
  const deps: ReconnectDeps = {
    findUsb: async () => usb,
    checkSensors: async () => ({ ok: true, value: sensors }),
    connect: async (uid, batch, fresh) => {
      calls.push(`connect ${uid} ${batch} ${fresh}`);
      return { device_uid: uid, batch_code: batch, smokehouse_id: 'SH01', token: fresh ? 'secret' : null };
    },
    stopRelay: async () => void calls.push('stop'),
    startRelay: async (config) => void calls.push(`start ${config.batchCode} ${config.token}`),
  };
  return { calls, deps };
}

describe('Reconnect Sensors', () => {
  it('reconnects a revoked ESP32 and restarts the 10-minute readings', async () => {
    const { calls, deps } = fake(plugged());
    const outcome = await reconnectSensors(deps, device({ status: 'revoked' }), 'B1');
    assert.equal(outcome.ok, true);
    assert.deepEqual(calls, ['connect esp32-1 B1 true', 'stop', 'start B1 secret']);
  });

  it('changes nothing when the ESP32 is missing, is another one, or no sensor answers', async () => {
    for (const { calls, deps } of [fake(INITIAL_STATE), fake(plugged('esp32-2')), fake(plugged(), report('timeout', 'timeout', 'timeout'))]) {
      assert.equal((await reconnectSensors(deps, device(), 'B1')).ok, false);
      assert.deepEqual(calls, []);
    }
  });

  it('names a single silent sensor but still connects', async () => {
    const outcome = await reconnectSensors(fake(plugged(), report('ok', 'timeout', 'ok')).deps, device(), 'B1');
    assert.equal(outcome.ok, true);
    assert.match(outcome.message, /L2/);
  });

  it('keeps the credential of a working Wi-Fi ESP32, but not of a revoked one', async () => {
    const wifi = fake(INITIAL_STATE);
    assert.equal((await reconnectSensors(wifi.deps, device({ connection_method: 'wifi' }), 'B2')).ok, true);
    assert.deepEqual(wifi.calls, ['connect esp32-1 B2 false', 'stop']);
    assert.equal((await reconnectSensors(fake(INITIAL_STATE).deps, device({ connection_method: 'wifi', status: 'revoked' }), 'B2')).ok, false);
  });

  it('does not start readings when the backend refuses', async () => {
    const { calls, deps } = fake(plugged());
    deps.connect = async () => { throw Object.assign(new Error('Batch is not active.'), { name: 'SmokehouseApiError' }); };
    assert.deepEqual(await reconnectSensors(deps, device(), 'B1'), { ok: false, message: 'Batch is not active.' });
    assert.deepEqual(calls, []);
  });
});

describe('batch sensor state', () => {
  const running = { phase: 'running', batchCode: 'B1' } as const;
  const off = { phase: 'inactive', batchCode: null } as const;

  it('is ok only with recent readings', () => {
    assert.equal(batchSensorState('B1', [device()], plugged(), running, NOW).kind, 'ok');
    assert.equal(batchSensorState('B1', [device({ connection_method: 'wifi' })], INITIAL_STATE, off, NOW).kind, 'ok');
  });

  it('warns after a revoke and offers the same ESP32', () => {
    const revoked = device({ status: 'revoked', connection: 'revoked', assigned_batch_code: null, reconnect_batch_code: 'B1' });
    const state = batchSensorState('B1', [device({ device_uid: 'esp32-2', assigned_batch_code: 'B2' }), revoked], plugged(), off, NOW);
    assert.equal(state.kind, 'problem');
    assert.equal(state.device?.device_uid, 'esp32-1');
    assert.match(state.detail, /revoked/);
  });

  it('warns when the device is deleted, unplugged or silent', () => {
    const deleted = batchSensorState('B1', [], INITIAL_STATE, off, NOW);
    assert.equal(deleted.kind, 'problem');
    assert.equal(deleted.device, null);
    assert.match(batchSensorState('B1', [device()], INITIAL_STATE, running, NOW).detail, /unplugged/);
    assert.equal(batchSensorState('B1', [device({ connection: 'not_reporting' })], plugged(), running, NOW).kind, 'problem');
    assert.equal(batchSensorState('B1', [device({ last_reading_at: ago(16) })], plugged(), off, NOW).kind, 'problem');
  });

  it('waits after a new connection instead of warning', () => {
    const fresh = device({ connection: 'awaiting_first_reading', connection_method: null, credential_issued_at: ago(1) });
    assert.equal(batchSensorState('B1', [fresh], plugged(), running, NOW).kind, 'waiting');
  });
});
