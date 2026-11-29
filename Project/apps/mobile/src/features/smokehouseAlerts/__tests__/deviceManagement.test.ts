/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { connectionTestOutcome, describeDevice, runUsbSwitch, runWifiSetup, type WifiSetupDeps } from '../../smokehouse/deviceConnection';
import type { DeviceStatus } from '../../../types/smokehouse';

const status = (over: Partial<DeviceStatus>): DeviceStatus => ({
  device_uid: 'esp32-1', smokehouse_id: 'SH01', hardware_model: null, firmware_version: '0.1.0', status: 'active',
  credential_issued_at: null, connection: 'never_connected', connection_method: null, last_method: null, last_telemetry_at: null,
  last_reading_at: null, next_expected_reading_at: null, assigned_batch_code: null, assigned_batch_status: null, sensors: [], ...over,
});

describe('device status display', () => {
  it('says "Device Connected" only for real recent telemetry', () => {
    assert.equal(describeDevice(status({ connection: 'receiving', connection_method: 'wifi' })).connectionLabel, 'Device Connected');
    for (const connection of ['never_connected', 'awaiting_first_reading', 'not_reporting', 'revoked'] as const) {
      assert.notEqual(describeDevice(status({ connection })).connectionLabel, 'Device Connected');
    }
  });

  it('explains what each method depends on', () => {
    assert.match(describeDevice(status({ connection: 'receiving', connection_method: 'usb' })).explanation, /must|stay running/);
    assert.match(describeDevice(status({ connection: 'receiving', connection_method: 'wifi' })).explanation, /app is closed/);
    assert.equal(describeDevice(status({ connection: 'awaiting_first_reading', connection_method: null, last_method: 'usb' })).methodLabel, 'USB (before the last switch)');
  });
});

function wifiDeps(fail: Partial<Record<keyof WifiSetupDeps, string>> = {}) {
  const calls: string[] = [];
  const step = (name: keyof WifiSetupDeps) => async () => {
    calls.push(name);
    return fail[name] ? { ok: false, message: fail[name] } : { ok: true };
  };
  const deps: WifiSetupDeps = {
    setWifi: step('setWifi'),
    setServer: step('setServer'),
    stopUsbRelay: async () => { calls.push('stopUsbRelay'); },
    issueCredential: async () => {
      calls.push('issueCredential');
      if (fail.issueCredential) throw new Error(fail.issueCredential);
      return 'T'.repeat(43);
    },
    setToken: step('setToken'),
    testConnection: step('testConnection'),
    exitProvisioning: step('exitProvisioning'),
  };
  return { deps, calls };
}

const SETTINGS = { ssid: 'Smokehouse', password: 'secret-pass-123', serverUrl: 'https://c3.example:8443', caPem: '-----BEGIN CERTIFICATE-----' };

describe('USB -> Wi-Fi setup', () => {
  it('runs every step in order and only rotates the credential after Wi-Fi and server settings were accepted', async () => {
    const { deps, calls } = wifiDeps();
    const result = await runWifiSetup(deps, SETTINGS);
    assert.equal(result.ok, true);
    assert.deepEqual(calls, ['setWifi', 'setServer', 'stopUsbRelay', 'issueCredential', 'setToken', 'testConnection', 'exitProvisioning']);
  });

  it('a failure before the credential change leaves the current connection working', async () => {
    const { deps, calls } = wifiDeps({ setServer: 'invalid certificate' });
    const result = await runWifiSetup(deps, SETTINGS);
    assert.equal(result.ok, false);
    assert.equal(result.monitoringInterrupted, false);
    assert.ok(!calls.includes('issueCredential') && !calls.includes('stopUsbRelay'));
    assert.match(result.message, /Nothing was changed/);
  });

  it('a failure after the credential change is reported as interrupted monitoring, never silently', async () => {
    const { deps } = wifiDeps({ testConnection: 'the ESP32 could not join the Wi-Fi network' });
    const result = await runWifiSetup(deps, SETTINGS);
    assert.equal(result.ok, false);
    assert.equal(result.failedStep, 'test');
    assert.equal(result.monitoringInterrupted, true);
    assert.match(result.message, /switch back to USB/);
  });
});

describe('Wi-Fi -> USB switch', () => {
  it('issues a USB credential and starts the relay for a running batch', async () => {
    const tokens: string[] = [];
    const result = await runUsbSwitch({ issueCredential: async () => 'U'.repeat(43), startUsbRelay: async (t) => { tokens.push(t); return 'started'; } });
    assert.equal(result.ok, true);
    assert.equal(tokens.length, 1);
  });

  it('nothing changes when the backend refuses the credential', async () => {
    let relayStarted = false;
    const result = await runUsbSwitch({ issueCredential: async () => { throw new Error('Device not found.'); }, startUsbRelay: async () => { relayStarted = true; return 'started'; } });
    assert.equal(result.ok, false);
    assert.equal(relayStarted, false);
    assert.match(result.message, /Nothing was changed/);
  });
});

describe("ESP32's own connection test", () => {
  const base = { wifi: 'connected', dns: 'ok', tls: 'ok', backend: 'authenticated', httpStatus: 200, assignment: 'none' } as const;
  it('passes only when the backend accepted the credential', () => {
    assert.equal(connectionTestOutcome(base).ok, true);
    assert.equal(connectionTestOutcome({ ...base, backend: 'auth_failed', httpStatus: 401 }).ok, false);
    assert.match(connectionTestOutcome({ ...base, wifi: 'failed', backend: 'skipped' }).message ?? '', /Wi-Fi network/);
    assert.match(connectionTestOutcome({ ...base, tls: 'failed', backend: 'skipped' }).message ?? '', /certificate/);
  });
});
