/// <reference types="node" />
// SIMULATED connection tests: a mock USB transport, a fake clock and a
// scripted fake firmware. They verify app logic only — not a real ESP32.
import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';

import { Esp32UsbController, TIMING, type TransportHandlers, type UsbDeviceInfo, type UsbTransport } from '../connection';

const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
async function settle(rounds = 6) {
  for (let i = 0; i < rounds; i += 1) await flush();
}

class FakeClock {
  now = 0;
  private id = 0;
  private timers = new Map<number, { at: number; fn: () => void }>();
  setTimeout(fn: () => void, ms: number) {
    this.id += 1;
    this.timers.set(this.id, { at: this.now + ms, fn });
    return this.id;
  }
  clearTimeout(handle: unknown) {
    this.timers.delete(handle as number);
  }
  async advance(ms: number) {
    const target = this.now + ms;
    for (;;) {
      await settle();
      let next: [number, { at: number; fn: () => void }] | null = null;
      for (const entry of this.timers) if (entry[1].at <= target && (!next || entry[1].at < next[1].at)) next = entry;
      if (!next) break;
      this.timers.delete(next[0]);
      this.now = next[1].at;
      next[1].fn();
    }
    this.now = target;
    await settle();
  }
}

type Request = Record<string, unknown> & { command: string; request_id: string };
type Firmware = (request: Request) => string[];

const BOOT_ID = '1a2b3c4d';
function statusFrame(request: Request, over: Record<string, unknown> = {}) {
  return {
    protocol: 1, type: 'get_status_response', request_id: request.request_id, ok: true, boot_id: BOOT_ID, uptime_s: 5,
    wifi: { state: 'not_configured', ssid_configured: false, rssi_dbm: null }, server_configured: false, credential_present: false,
    time_synced: false, provisioning_open: true, provisioning_remaining_s: 600, telemetry: { state: 'disabled', pending: 0, last_http_status: null },
    ...over,
  };
}
function goodFirmware(over: { hello?: Record<string, unknown>; bootId?: () => string } = {}): Firmware {
  return (request) => {
    const bootId = over.bootId ? over.bootId() : BOOT_ID;
    switch (request.command) {
      case 'hello':
        return [JSON.stringify({
          protocol: 1, type: 'hello_response', request_id: request.request_id, ok: true, nonce: request.nonce,
          device_type: 'component3_smokehouse', device_uid: 'esp32-a0b1c2d3e4f5', firmware_version: '0.1.0',
          board: 'esp32-s3-devkitc-1', boot_id: bootId, capabilities: ['usb_serial', 'wifi'], provisioning_open: true, ...over.hello,
        })];
      case 'get_status':
        return [JSON.stringify(statusFrame(request, { boot_id: bootId }))];
      case 'set_wifi':
        return [JSON.stringify({ protocol: 1, type: 'set_wifi_response', request_id: request.request_id, ok: true })];
      case 'set_token':
        return [JSON.stringify({ protocol: 1, type: 'set_token_response', request_id: request.request_id, ok: true })];
      default:
        return [JSON.stringify({ protocol: 1, type: 'error_response', request_id: request.request_id, ok: false, error: 'unknown_command' })];
    }
  };
}

const ESP: UsbDeviceInfo = { deviceId: 7, vendorId: 0x303a, productId: 0x1001, deviceName: '/dev/bus/usb/001/007', manufacturerName: 'Espressif', productName: 'USB JTAG/serial debug unit', driver: 'cdc_acm', hasPermission: true };
const OTHER_SERIAL: UsbDeviceInfo = { ...ESP, deviceId: 9, vendorId: 0x10c4, productId: 0xea60, productName: 'CP2102 bridge', driver: 'cp21xx' };
const KEYBOARD: UsbDeviceInfo = { ...ESP, deviceId: 11, productName: 'Keyboard', driver: null };

class MockTransport implements UsbTransport {
  readonly kind = 'android_usb' as const;
  allowsProvisioning = true;
  platformSupported = true;
  nativeAvailable = true;
  usbHost = true;
  devices: UsbDeviceInfo[] = [];
  permissionAnswer: boolean | 'pending' = true;
  private permissionResolver: ((granted: boolean) => void) | null = null;
  openFails = false;
  openedSession: number | null = null;
  openedDevice: number | null = null;
  private sessionCounter = 0;
  handlers: TransportHandlers | null = null;
  subscriptions = 0;
  writes: string[] = [];
  firmware: Firmware | null = goodFirmware();
  replyDelayRounds = 0;
  openCalls = 0;
  closeCalls = 0;

  isUsbHostSupported() { return this.usbHost; }
  listDevices() { return this.devices.map((device) => ({ ...device })); }
  requestPermission(deviceId: number) {
    if (this.permissionAnswer === 'pending') return new Promise<boolean>((resolve) => { this.permissionResolver = resolve; });
    const granted = this.permissionAnswer;
    if (granted) this.devices = this.devices.map((d) => (d.deviceId === deviceId ? { ...d, hasPermission: true } : d));
    return Promise.resolve(granted);
  }
  answerPermission(granted: boolean) { this.permissionResolver?.(granted); this.permissionResolver = null; }
  async open(deviceId: number) {
    this.openCalls += 1;
    if (this.openFails) throw new Error('open failed');
    this.sessionCounter += 1;
    this.openedSession = this.sessionCounter;
    this.openedDevice = deviceId;
    return this.sessionCounter;
  }
  async write(text: string) {
    if (this.openedSession === null) throw new Error('not open');
    this.writes.push(text);
    const session = this.openedSession;
    const request = JSON.parse(text) as Request;
    const replies = this.firmware ? this.firmware(request) : [];
    void (async () => {
      for (let i = 0; i < this.replyDelayRounds; i += 1) await flush();
      for (const reply of replies) this.emit(reply + '\n', session);
    })();
  }
  async close() { this.closeCalls += 1; this.openedSession = null; this.openedDevice = null; }
  subscribe(handlers: TransportHandlers) {
    this.handlers = handlers;
    this.subscriptions += 1;
    return () => { this.subscriptions -= 1; this.handlers = null; };
  }
  emit(text: string, session = this.openedSession ?? -1) {
    this.handlers?.onData(session, new TextEncoder().encode(text));
  }
  attach(device: UsbDeviceInfo) { this.devices.push(device); this.handlers?.onAttached(device); }
  detach(deviceId: number) {
    this.devices = this.devices.filter((d) => d.deviceId !== deviceId);
    if (this.openedDevice === deviceId) {
      const session = this.openedSession as number;
      this.openedSession = null;
      this.openedDevice = null;
      this.handlers?.onClosed(session, 'detached'); // native order: closed, then detached
    }
    this.handlers?.onDetached(deviceId);
  }
}

let clock: FakeClock;
let transport: MockTransport;
let controller: Esp32UsbController;
let phases: string[];
let hexCounter: number;

beforeEach(() => {
  clock = new FakeClock();
  transport = new MockTransport();
  hexCounter = 0;
  controller = new Esp32UsbController(transport, clock, (bytes) => {
    hexCounter += 1;
    return hexCounter.toString(16).padStart(bytes * 2, '0');
  });
  phases = [];
  controller.subscribe((state) => {
    if (phases[phases.length - 1] !== state.phase) phases.push(state.phase);
  });
});

const phase = () => controller.getState().phase;

describe('platform', () => {
  it('reports a missing native module (Expo Go) and never subscribes', () => {
    transport.nativeAvailable = false;
    controller.start();
    assert.equal(phase(), 'native_module_unavailable');
    assert.equal(transport.subscriptions, 0);
  });
  it('reports non-Android platforms', () => {
    transport.platformSupported = false;
    controller.start();
    assert.equal(phase(), 'unsupported_platform');
  });
  it('reports phones without USB host mode', () => {
    transport.usbHost = false;
    controller.start();
    assert.equal(phase(), 'usb_host_unavailable');
  });
});

describe('discovery and handshake', () => {
  it('shows disconnected with no USB device', async () => {
    controller.start();
    await settle();
    assert.equal(phase(), 'disconnected');
    assert.equal(transport.openCalls, 0);
  });

  it('connects only after a valid hello (cable plugged in while the screen is open)', async () => {
    controller.start();
    transport.firmware = null; // silent until we check the intermediate state
    transport.attach({ ...ESP });
    await settle();
    assert.equal(phase(), 'verifying_device', 'an open port alone is not "connected"');
    transport.firmware = goodFirmware();
    await clock.advance(TIMING.helloTimeoutMs);
    assert.equal(phase(), 'connected');
    const state = controller.getState();
    assert.equal(state.device?.deviceUid, 'esp32-a0b1c2d3e4f5');
    assert.equal(state.device?.firmwareVersion, '0.1.0');
    assert.equal(state.status?.wifi.state, 'not_configured');
    assert.deepEqual(phases.slice(0, 3), ['disconnected', 'opening_port', 'verifying_device']);
  });

  it('connects when the cable was plugged in before the app started', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('rejects an unsupported USB device without opening it', async () => {
    transport.devices = [{ ...KEYBOARD }];
    controller.start();
    await settle();
    assert.equal(phase(), 'unsupported_device');
    assert.equal(transport.openCalls, 0);
  });

  it('never picks one of several serial devices silently', async () => {
    transport.devices = [{ ...ESP }, { ...OTHER_SERIAL }];
    controller.start();
    await settle();
    assert.equal(phase(), 'usb_detected');
    assert.equal(transport.openCalls, 0);
    controller.selectDevice(ESP.deviceId);
    await settle();
    assert.equal(transport.openedDevice, ESP.deviceId);
    assert.equal(phase(), 'connected');
  });

  it('a generic serial adapter (no reply) fails after 3 hello attempts', async () => {
    transport.firmware = null;
    transport.devices = [{ ...OTHER_SERIAL }];
    controller.start();
    await clock.advance(TIMING.helloTimeoutMs * TIMING.helloAttempts + 10);
    assert.equal(phase(), 'connection_error');
    assert.equal(transport.writes.filter((w) => w.includes('"hello"')).length, 3);
    assert.equal(transport.openedSession, null, 'port closed after failure');
    assert.ok(!phases.includes('connected'));
  });

  for (const [label, override, expected] of [
    ['wrong nonce', { nonce: 'f'.repeat(32) }, /handshake was invalid \(nonce_mismatch\)/],
    ['wrong device type', { device_type: 'other_product' }, /not a Component 3 smokehouse ESP32/],
    ['wrong protocol version', { protocol: 2 }, /unsupported protocol version/],
    ['missing firmware version', { firmware_version: undefined }, /invalid_firmware_version/],
  ] as const) {
    it(`fails the handshake on ${label}`, async () => {
      transport.firmware = goodFirmware({ hello: override as Record<string, unknown> });
      transport.devices = [{ ...ESP }];
      controller.start();
      await settle();
      assert.equal(phase(), 'connection_error');
      assert.match(controller.getState().message ?? '', expected);
      assert.ok(!phases.includes('connected'));
    });
  }

  it('ignores boot logs, malformed JSON, stale ids and oversized frames', async () => {
    const real = goodFirmware();
    transport.firmware = (request) =>
      request.command === 'hello'
        ? [
            'ESP-ROM:esp32s3-20210327 rst:0x1 (POWERON)',
            '{"broken":',
            'x'.repeat(5000),
            JSON.stringify({ protocol: 1, type: 'hello_response', request_id: 'r0-stale000', ok: true }),
            ...real(request),
          ]
        : real(request);
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('assembles a reply split across several USB chunks', async () => {
    const real = goodFirmware();
    transport.firmware = null;
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    const request = JSON.parse(transport.writes[0]) as Request;
    const reply = real(request)[0] + '\n';
    for (let i = 0; i < reply.length; i += 7) transport.emit(reply.slice(i, i + 7));
    transport.firmware = real;
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('ignores duplicate replies', async () => {
    const real = goodFirmware();
    transport.firmware = (request) => [...real(request), ...real(request)];
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    assert.equal(phase(), 'connected');
    await clock.advance(TIMING.statusIntervalMs);
    assert.equal(phase(), 'connected');
  });
});

describe('clock sync', () => {
  const sent = () => transport.writes.map((line) => JSON.parse(line) as Request).filter((r) => r.command === 'set_time');

  it('sends the current UTC time when the firmware supports set_time, and a refusal never breaks the connection', async () => {
    transport.firmware = goodFirmware({ hello: { capabilities: ['usb_serial', 'set_time'] } }); // answers set_time with an error
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle(12);
    assert.equal(sent().length, 1);
    assert.ok(Math.abs((sent()[0].unix_utc as number) - Date.now() / 1000) < 5);
    assert.equal(phase(), 'connected');
    assert.notEqual(controller.getState().status, null);
  });

  it('is not sent to firmware without the capability', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle(12);
    assert.equal(phase(), 'connected');
    assert.equal(sent().length, 0);
  });
});

describe('permissions', () => {
  it('asks automatically once, then connects when granted', async () => {
    transport.permissionAnswer = 'pending';
    transport.devices = [{ ...ESP, hasPermission: false }];
    controller.start();
    await settle();
    assert.equal(phase(), 'permission_required');
    transport.devices = [{ ...ESP, hasPermission: true }];
    transport.answerPermission(true);
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('shows denial, and connects when access is allowed later', async () => {
    transport.permissionAnswer = false;
    transport.devices = [{ ...ESP, hasPermission: false }];
    controller.start();
    await settle();
    assert.equal(phase(), 'permission_denied');
    assert.equal(transport.openCalls, 0);
    transport.permissionAnswer = true;
    await controller.requestPermission();
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('drops a permission answer that arrives after the cable was removed', async () => {
    transport.permissionAnswer = 'pending';
    transport.devices = [{ ...ESP, hasPermission: false }];
    controller.start();
    await settle();
    transport.detach(ESP.deviceId);
    transport.answerPermission(true);
    await settle();
    assert.equal(phase(), 'disconnected');
    assert.equal(transport.openCalls, 0);
  });
});

describe('detach, errors and recovery', () => {
  it('cable removed while connected -> ESP32 Disconnected, details cleared; reconnect works', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    assert.equal(phase(), 'connected');
    transport.detach(ESP.deviceId);
    await settle();
    assert.equal(phase(), 'disconnected_after_connection');
    assert.equal(controller.getState().device, null);
    assert.equal(controller.getState().status, null);
    transport.attach({ ...ESP, deviceId: 8 });
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('cable removed during the handshake: a late reply never sets connected', async () => {
    transport.replyDelayRounds = 3;
    transport.devices = [{ ...ESP }];
    controller.start();
    await flush();
    await flush();
    assert.equal(phase(), 'verifying_device');
    transport.detach(ESP.deviceId);
    await settle(10);
    assert.equal(phase(), 'disconnected');
    assert.ok(!phases.includes('connected'));
  });

  it('a firmware that stops answering is reported after two missed status checks', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    transport.firmware = null;
    await clock.advance((TIMING.statusIntervalMs + TIMING.statusTimeoutMs) * TIMING.statusMissLimit + 100);
    assert.equal(phase(), 'connection_error');
    assert.match(controller.getState().message ?? '', /stopped responding/);
  });

  it('a board reset with the cable inserted triggers a new handshake', async () => {
    let boot = BOOT_ID;
    transport.firmware = goodFirmware({ bootId: () => boot });
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    boot = '0badc0de';
    transport.emit(JSON.stringify({ protocol: 1, type: 'boot', device_type: 'component3_smokehouse', boot_id: boot }) + '\n');
    await settle();
    assert.equal(phase(), 'connected');
    assert.equal(controller.getState().device?.bootId, '0badc0de');
  });

  it('an unexpected port close is an error; retry reconnects', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    transport.handlers?.onClosed(transport.openedSession as number, 'io_error');
    await settle();
    assert.equal(phase(), 'connection_error');
    controller.retry();
    await settle();
    assert.equal(phase(), 'connected');
  });

  it('port open failure is reported', async () => {
    transport.openFails = true;
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    assert.equal(phase(), 'connection_error');
  });

  it('data from an old session is ignored', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    const before = controller.getState();
    transport.emit(JSON.stringify({ protocol: 1, type: 'boot', device_type: 'component3_smokehouse', boot_id: 'deadbeef' }) + '\n', 999);
    await settle();
    assert.equal(controller.getState().device?.bootId, before.device?.bootId);
  });

  it('stop() closes the port and removes native listeners; start() re-reads USB (nothing persisted)', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    controller.stop();
    assert.equal(transport.subscriptions, 0);
    assert.equal(transport.openedSession, null);
    assert.equal(phase(), 'disconnected');
    transport.devices = [];
    controller.start();
    await settle();
    assert.equal(phase(), 'disconnected');
    assert.equal(transport.subscriptions, 1, 'exactly one listener set');
  });

  it('app resume while connected checks the device again', async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
    const statusRequests = () => transport.writes.filter((w) => w.includes('"get_status"')).length;
    const before = statusRequests();
    controller.appResumed();
    await settle();
    assert.equal(statusRequests(), before + 1);
  });
});

describe('provisioning commands', () => {
  beforeEach(async () => {
    transport.devices = [{ ...ESP }];
    controller.start();
    await settle();
  });

  it('sends a well-formed device credential with set_token; rejects malformed ones locally', async () => {
    assert.equal((await controller.setToken('short')).ok, false);
    assert.ok(!transport.writes.some((w) => w.includes('set_token')));
    const result = await controller.setToken('A'.repeat(43));
    assert.equal(result.ok, true);
    assert.ok(transport.writes.some((w) => w.includes('"command":"set_token"')));
    assert.ok(!JSON.stringify(controller.getState()).includes('A'.repeat(43)));
  });

  it('refuses all provisioning commands when the transport does not allow them (bridge without --allow-provisioning)', async () => {
    transport.allowsProvisioning = false;
    for (const result of [await controller.setToken('A'.repeat(43)), await controller.setWifi('Smokehouse', 'secret-pass-123'), await controller.exitProvisioning()]) {
      assert.equal(result.ok, false);
      assert.match(result.ok ? '' : result.message, /--allow-provisioning/);
    }
    assert.ok(!transport.writes.some((w) => /set_token|set_wifi|exit_provisioning/.test(w)));
    transport.allowsProvisioning = true;
  });

  it('rejects invalid Wi-Fi input locally without sending it', async () => {
    const result = await controller.setWifi('Smokehouse', 'short');
    assert.equal(result.ok, false);
    assert.ok(!transport.writes.some((w) => w.includes('set_wifi')));
  });

  it('sends Wi-Fi settings; the password never enters controller state', async () => {
    const result = await controller.setWifi('Smokehouse', 'secret-pass-123');
    assert.equal(result.ok, true);
    assert.ok(!JSON.stringify(controller.getState()).includes('secret-pass-123'));
  });

  it('reports a locked provisioning window', async () => {
    transport.firmware = (request) =>
      request.command === 'set_wifi'
        ? [JSON.stringify({ protocol: 1, type: 'set_wifi_response', request_id: request.request_id, ok: false, error: 'provisioning_locked' })]
        : goodFirmware()(request);
    const result = await controller.setWifi('Smokehouse', 'secret-pass-123');
    assert.equal(result.ok, false);
    if (!result.ok) assert.match(result.message, /BOOT button/);
  });

  it('a missing reply is "unknown", never success', async () => {
    transport.firmware = (request) => (request.command === 'set_wifi' ? [] : goodFirmware()(request));
    const pending = controller.setWifi('Smokehouse', 'secret-pass-123');
    await clock.advance(TIMING.ackTimeoutMs + 10);
    const result = await pending;
    assert.equal(result.ok, false);
    if (!result.ok) assert.match(result.message, /unknown/);
  });

  it('commands are refused when not connected', async () => {
    transport.detach(ESP.deviceId);
    await settle();
    const result = await controller.testConnection();
    assert.equal(result.ok, false);
  });
});
