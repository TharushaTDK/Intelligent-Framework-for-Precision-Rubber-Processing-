/// <reference types="node" />
// Simulated UI-copy tests: the visible wording for each state.
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { type Esp32UsbState, INITIAL_STATE } from '../connection';
import { backendStatus, remoteMonitoringStatus, sensorStatus, usbStatus, wifiStatus } from '../statusText';

const state = (over: Partial<Esp32UsbState>): Esp32UsbState => ({ ...INITIAL_STATE, ...over });
const connected = state({
  phase: 'connected',
  device: { deviceUid: 'esp32-a0b1c2d3e4f5', firmwareVersion: '0.1.0', board: null, bootId: '1a2b3c4d', capabilities: [], provisioningOpen: false },
  status: {
    bootId: '1a2b3c4d', uptimeS: 1, wifi: { state: 'not_configured', ssidConfigured: false, rssiDbm: null }, serverConfigured: false,
    credentialPresent: false, timeSynced: false, provisioningOpen: false, provisioningRemainingS: 0, telemetry: { state: 'disabled', pending: 0, lastHttpStatus: null },
  },
});

describe('USB status text', () => {
  it('uses the required messages', () => {
    assert.deepEqual([usbStatus(state({ phase: 'disconnected' })).title, usbStatus(state({ phase: 'disconnected' })).detail], ['ESP32 Not Connected', 'Connect your ESP32 using a USB cable.']);
    assert.deepEqual([usbStatus(state({ phase: 'permission_required' })).title, usbStatus(state({ phase: 'permission_required' })).detail], ['USB Device Detected', 'Allow USB access to verify your ESP32.']);
    assert.deepEqual([usbStatus(connected).title, usbStatus(connected).detail], ['ESP32 Connected', 'Your ESP32 is connected through USB.']);
    const gone = usbStatus(state({ phase: 'disconnected_after_connection' }));
    assert.deepEqual([gone.title, gone.detail], ['ESP32 Disconnected', 'Reconnect the USB cable to continue setup.']);
  });

  it('only the verified phase says "ESP32 Connected"', () => {
    for (const phase of ['usb_detected', 'permission_required', 'opening_port', 'verifying_device', 'connection_error'] as const) {
      assert.notEqual(usbStatus(state({ phase })).title, 'ESP32 Connected');
    }
  });
});

describe('Windows bridge status text', () => {
  const bridged = (over: Partial<Esp32UsbState>) => state({ connectionKind: 'windows_bridge', ...over });
  const up = { link: 'connected' as const, port: 'no_port' as const, portName: 'COM9', message: null };
  it('uses the bridge messages', () => {
    assert.equal(usbStatus(bridged({ phase: 'disconnected' })).title, 'ESP32 Not Connected');
    assert.equal(usbStatus(bridged({ phase: 'disconnected', bridge: up })).title, 'Waiting for ESP32');
    assert.equal(usbStatus(bridged({ phase: 'verifying_device', bridge: up })).title, 'ESP32 Detected');
    assert.equal(usbStatus(bridged({ phase: 'disconnected_after_connection', bridge: up })).title, 'ESP32 Disconnected');
    assert.equal(usbStatus({ ...connected, connectionKind: 'windows_bridge', bridge: { ...up, port: 'open' } }).detail, 'Your ESP32 is connected through the Windows development bridge.');
  });
  it('a busy COM port is explained, not reported as a device', () => {
    const line = usbStatus(bridged({ phase: 'disconnected', bridge: { ...up, port: 'busy', message: 'COM9 is in use by another program.' } }));
    assert.equal(line.title, 'Waiting for ESP32');
    assert.match(line.detail, /in use by another program/);
  });
});

describe('independent statuses', () => {
  it('USB connected does not imply Wi-Fi, backend or sensors', () => {
    assert.equal(wifiStatus(connected).title, 'Wi-Fi Not Configured');
    assert.equal(backendStatus(connected).title, 'Backend Not Connected');
    assert.equal(sensorStatus(connected).title, 'Sensors Not Verified');
  });

  it('device-reported values drive each status', () => {
    const online = state({ ...connected, status: { ...connected.status!, wifi: { state: 'connected', ssidConfigured: true, rssiDbm: -61 } } });
    assert.equal(wifiStatus(online).title, 'Wi-Fi Connected');
    const authed = state({ ...connected, connectionTest: { wifi: 'connected', dns: 'ok', tls: 'ok', backend: 'authenticated', httpStatus: 200, assignment: 'none' } });
    assert.equal(backendStatus(authed).title, 'Backend Authenticated');
    const sensors = state({
      ...connected,
      sensorReport: { bus: 'ok', sensors: ['L1', 'L2', 'L3'].map((layerCode) => ({ layerCode: layerCode as 'L1', status: 'ok' as const, temperatureC: 50, humidityPct: 60 })) },
    });
    assert.equal(sensorStatus(sensors).title, 'Sensor Verification Complete');
  });

  it('remote monitoring comes only from backend telemetry, independent of USB', () => {
    assert.equal(remoteMonitoringStatus('receiving_telemetry', 'active').title, 'Automatic Monitoring Active');
    assert.equal(remoteMonitoringStatus('device_assigned_unverified', 'active').title, 'Waiting for First Readings');
    assert.equal(remoteMonitoringStatus('receiving_telemetry', 'completed').title, 'Automatic Monitoring Ended');
    assert.equal(usbStatus(state({ phase: 'disconnected_after_connection' })).title, 'ESP32 Disconnected');
  });
});
