/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import type { DeviceStatus } from '../../../types/smokehouse';
import { deviceChoice, NO_SMOKEHOUSE_YET, smokehouseLabel } from '../../smokehouse/deviceChoice';
import { type Esp32UsbState, INITIAL_STATE } from '../../smokehouseUsb/connection';

const device = (over: Partial<DeviceStatus> = {}): DeviceStatus => ({
  device_uid: 'esp32-1', smokehouse_id: NO_SMOKEHOUSE_YET, hardware_model: null, firmware_version: null, status: 'active',
  credential_issued_at: '2026-12-24T08:00:00Z', connection: 'never_connected', connection_method: null, last_method: null, last_telemetry_at: null,
  last_reading_at: null, next_expected_reading_at: null, assigned_batch_code: null, assigned_batch_status: null, sensors: [], ...over,
});

function plugged(statuses: string[] | null, uid = 'esp32-1'): Esp32UsbState {
  const sensors = statuses?.map((status, index) => ({ layerCode: `L${index + 1}`, status }));
  return { ...INITIAL_STATE, phase: 'connected', device: { deviceUid: uid }, sensorReport: sensors ? { sensors } : null } as unknown as Esp32UsbState;
}

describe('device choice for a new batch', () => {
  it('is connected only when all three sensors answered', () => {
    const ok = deviceChoice(device(), plugged(['ok', 'ok', 'ok']), 'idle', {});
    assert.deepEqual([ok.kind, ok.ready, ok.title], ['connected', true, 'Sensors connected successfully']);
    const partial = deviceChoice(device(), plugged(['ok', 'no_response', 'ok']), 'idle', {});
    assert.deepEqual([partial.kind, partial.ready, partial.working], ['sensor_problem', false, ['L1', 'L3']]);
    assert.match(partial.detail, /L2/);
  });

  it('is not ready while checking, after a failed check, or when another device is plugged in', () => {
    const good = plugged(['ok', 'ok', 'ok']);
    assert.equal(deviceChoice(device(), good, 'checking', {}).ready, false);
    assert.equal(deviceChoice(device(), good, 'failed', {}).kind, 'sensor_problem');
    assert.equal(deviceChoice(device(), plugged(null), 'idle', {}).kind, 'checking');
    assert.equal(deviceChoice(device(), plugged(['ok', 'ok', 'ok'], 'esp32-2'), 'idle', {}).kind, 'unplugged');
    assert.equal(deviceChoice(device(), INITIAL_STATE, 'idle', {}).kind, 'unplugged');
  });

  it('never offers a revoked device or one that feeds a running batch', () => {
    const good = plugged(['ok', 'ok', 'ok']);
    assert.equal(deviceChoice(device({ status: 'revoked' }), good, 'idle', {}).ready, false);
    assert.equal(deviceChoice(device({ assigned_batch_code: 'B1', assigned_batch_status: 'active' }), good, 'idle', {}).kind, 'busy');
    assert.equal(deviceChoice(device({ assigned_batch_code: 'B1', assigned_batch_status: 'completed' }), good, 'idle', {}).ready, true);
  });

  it('a Wi-Fi device is ready only if its setup passed after the current credential', () => {
    const fresh = deviceChoice(device(), INITIAL_STATE, 'idle', { 'esp32-1': '2026-12-24T09:00:00Z' });
    assert.deepEqual([fresh.kind, fresh.method, fresh.ready], ['wifi_ready', 'wifi', true]);
    assert.equal(deviceChoice(device(), INITIAL_STATE, 'idle', { 'esp32-1': '2026-12-24T07:00:00Z' }).ready, false);
  });

  it('never shows the placeholder smokehouse', () => {
    assert.equal(smokehouseLabel(NO_SMOKEHOUSE_YET), 'Set when you start a batch');
    assert.equal(smokehouseLabel('SH01'), 'SH01');
  });
});
