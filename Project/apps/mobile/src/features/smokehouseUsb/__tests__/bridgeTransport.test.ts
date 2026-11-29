/// <reference types="node" />
// SIMULATED tests: the real controller + real bridge transport against a fake
// WebSocket bridge and a scripted fake firmware. App logic only — no ESP32.
import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';

import { createBridgeTransport, type WebSocketLike } from '../bridgeTransport';
import { Esp32UsbController, TIMING } from '../connection';
import { usbStatus } from '../statusText';

const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
async function settle(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) await flush();
}

class FakeClock {
  now = 0;
  private id = 0;
  timers = new Map<number, { at: number; fn: () => void }>();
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

type Firmware = (request: Record<string, unknown>) => string[];
let bootId = '1a2b3c4d';
const goodFirmware: Firmware = (request) => {
  if (request.command === 'hello') {
    return [JSON.stringify({
      protocol: 1, type: 'hello_response', request_id: request.request_id, ok: true, nonce: request.nonce,
      device_type: 'component3_smokehouse', device_uid: 'esp32-a0b1c2d3e4f5', firmware_version: '0.1.0',
      board: 'esp32-s3-devkitc-1', boot_id: bootId, capabilities: ['usb_serial'], provisioning_open: false,
    })];
  }
  if (request.command === 'get_status') {
    return [JSON.stringify({
      protocol: 1, type: 'get_status_response', request_id: request.request_id, ok: true, boot_id: bootId, uptime_s: 3,
      wifi: { state: 'not_configured', ssid_configured: false, rssi_dbm: null }, server_configured: false, credential_present: false,
      time_synced: false, provisioning_open: false, provisioning_remaining_s: 0, telemetry: { state: 'disabled', pending: 0, last_http_status: null },
    })];
  }
  return [];
};

/** Mimics usb_bridge.py's WebSocket behaviour (simulated). */
class FakeBridge {
  running = true;
  token = 'session-token-0123456789abcdef';
  portOpen = false;
  session = 0;
  firmware: Firmware | null = goodFirmware;
  replyDelay = 0;
  socket: FakeSocket | null = null;
  writes: string[] = [];

  push(message: Record<string, unknown>) {
    const socket = this.socket;
    if (socket) setImmediate(() => socket.onmessage?.({ data: JSON.stringify(message) }));
  }
  status() {
    this.push({ type: 'port_status', state: this.portOpen ? 'open' : 'no_port', port: 'COM9', session: this.portOpen ? this.session : null, message: this.portOpen ? null : 'COM9 is not present.' });
  }
  receive(raw: string) {
    const message = JSON.parse(raw);
    if (message.type === 'auth') {
      if (message.token !== this.token) return this.socket?.closeFromServer(4401);
      this.push({ type: 'bridge_hello', bridge_protocol: 1, bridge_version: '0.1.0' });
      return this.status();
    }
    if (message.type === 'serial_write' && this.portOpen) {
      this.writes.push(message.line);
      const session = this.session;
      const replies = this.firmware ? this.firmware(JSON.parse(message.line)) : [];
      void (async () => {
        for (let i = 0; i < this.replyDelay; i += 1) await flush();
        for (const reply of replies) {
          if (this.portOpen && this.session === session) this.serial(reply + '\n');
        }
      })();
    }
  }
  serial(text: string, session = this.session) {
    this.push({ type: 'serial_data', session, data: Buffer.from(text).toString('base64') });
  }
  plug() {
    this.portOpen = true;
    this.session += 1;
    this.status();
  }
  unplug() {
    this.portOpen = false;
    this.status();
  }
  stop() {
    this.running = false;
    this.portOpen = false;
    this.socket?.closeFromServer(1006);
  }
}

class FakeSocket implements WebSocketLike {
  readyState = 0;
  onopen: ((event: unknown) => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onclose: ((event: { code?: number }) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  closedByClient = false;
  private readonly bridge: FakeBridge;
  constructor(bridge: FakeBridge) {
    this.bridge = bridge;
    setImmediate(() => {
      if (!bridge.running) return this.closeFromServer(1006);
      bridge.socket = this;
      this.readyState = 1;
      this.onopen?.({});
    });
  }
  send(data: string) {
    this.bridge.receive(data);
  }
  close() {
    this.closedByClient = true;
    this.readyState = 3;
    if (this.bridge.socket === this) this.bridge.socket = null;
  }
  closeFromServer(code: number) {
    this.readyState = 3;
    if (this.bridge.socket === this) this.bridge.socket = null;
    setImmediate(() => this.onclose?.({ code }));
  }
}

let clock: FakeClock;
let bridge: FakeBridge;
let sockets: FakeSocket[];
let controller: Esp32UsbController;
let titles: string[];

function make(token = 'session-token-0123456789abcdef') {
  const transport = createBridgeTransport({
    url: 'ws://10.0.2.2:8765',
    token,
    scheduler: clock,
    reconnectMs: 3000,
    createSocket: () => {
      const socket = new FakeSocket(bridge);
      sockets.push(socket);
      return socket;
    },
  });
  let counter = 0;
  controller = new Esp32UsbController(transport, clock, (bytes) => (++counter).toString(16).padStart(bytes * 2, '0'));
  controller.subscribe((state) => {
    const title = usbStatus(state).title;
    if (titles[titles.length - 1] !== title) titles.push(title);
  });
}

const status = () => usbStatus(controller.getState());

beforeEach(() => {
  clock = new FakeClock();
  bridge = new FakeBridge();
  sockets = [];
  titles = [];
  bootId = '1a2b3c4d';
});

describe('Windows bridge transport', () => {
  it('bridge not running -> "ESP32 Not Connected" with laptop instructions, and it keeps retrying', async () => {
    bridge.running = false;
    make();
    controller.start();
    await settle();
    assert.equal(status().title, 'ESP32 Not Connected');
    assert.match(status().detail, /laptop using a USB cable and start the local connection bridge/);
    assert.equal(controller.getState().connectionKind, 'windows_bridge');
    await clock.advance(3000);
    assert.equal(sockets.length, 2, 'reconnect attempted');
  });

  it('bridge running without an ESP32 -> "Waiting for ESP32" (an open WebSocket is not a device)', async () => {
    make();
    controller.start();
    await settle();
    assert.equal(controller.getState().bridge?.link, 'connected');
    assert.equal(status().title, 'Waiting for ESP32');
    assert.equal(status().detail, 'The development bridge is running, but no verified ESP32 is connected.');
    assert.equal(controller.getState().phase, 'disconnected');
  });

  it('port opens -> "ESP32 Detected" -> "ESP32 Connected" only after the real hello reply', async () => {
    bridge.firmware = null;
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    assert.equal(status().title, 'ESP32 Detected');
    assert.equal(status().detail, 'Verifying device communication...');
    bridge.firmware = goodFirmware;
    await clock.advance(TIMING.helloTimeoutMs);
    assert.equal(status().title, 'ESP32 Connected');
    assert.equal(status().detail, 'Your ESP32 is connected through the Windows development bridge.');
    assert.equal(controller.getState().device?.deviceUid, 'esp32-a0b1c2d3e4f5');
    assert.equal(controller.getState().device?.firmwareVersion, '0.1.0');
    assert.ok(bridge.writes.some((line) => JSON.parse(line).command === 'hello'));
  });

  it('a COM port with no Component 3 firmware (e.g. Bluetooth serial) never becomes connected', async () => {
    bridge.firmware = null;
    make();
    controller.start();
    await settle();
    bridge.plug();
    await clock.advance(TIMING.helloTimeoutMs * TIMING.helloAttempts + 50);
    assert.equal(status().title, 'ESP32 Not Verified');
    assert.ok(!titles.includes('ESP32 Connected'));
  });

  it('an invalid handshake (wrong device type) is rejected', async () => {
    bridge.firmware = (request) => goodFirmware(request).map((line) => line.replace('component3_smokehouse', 'other_product'));
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    assert.equal(status().title, 'ESP32 Not Verified');
    assert.match(status().detail, /not a Component 3/);
  });

  it('unplugging the ESP32 -> "ESP32 Disconnected", identity cleared; replug needs a fresh handshake', async () => {
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    assert.equal(status().title, 'ESP32 Connected');
    const hellos = () => bridge.writes.filter((line) => JSON.parse(line).command === 'hello').length;
    const before = hellos();
    bridge.unplug();
    await settle();
    assert.equal(status().title, 'ESP32 Disconnected');
    assert.equal(status().detail, 'Check the USB connection and reconnect your ESP32.');
    assert.equal(controller.getState().device, null);
    bridge.plug();
    await settle();
    assert.equal(status().title, 'ESP32 Connected');
    assert.equal(hellos(), before + 1, 'a new hello was required');
  });

  it('bridge process stopped while connected -> disconnected; restart reconnects and re-verifies', async () => {
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    bridge.stop();
    await settle();
    assert.equal(status().title, 'ESP32 Disconnected');
    assert.match(status().detail, /bridge stopped/);
    bridge.running = true;
    await clock.advance(3000);
    bridge.plug();
    await settle();
    assert.equal(status().title, 'ESP32 Connected');
  });

  it('a late reply after unplugging never sets connected', async () => {
    bridge.replyDelay = 4;
    make();
    controller.start();
    await settle();
    bridge.plug();
    await flush();
    await flush();
    bridge.unplug();
    await settle(12);
    assert.ok(!titles.includes('ESP32 Connected'));
  });

  it('bytes from an older bridge session are ignored', async () => {
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    bridge.serial(JSON.stringify({ protocol: 1, type: 'boot', device_type: 'component3_smokehouse', boot_id: 'deadbeef' }) + '\n', bridge.session - 1);
    await settle();
    assert.equal(controller.getState().device?.bootId, '1a2b3c4d');
  });

  it('a board reset with the port kept open (boot frame) triggers re-verification', async () => {
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    bootId = '0badc0de';
    bridge.serial(JSON.stringify({ protocol: 1, type: 'boot', device_type: 'component3_smokehouse', boot_id: bootId }) + '\n');
    await settle();
    assert.equal(controller.getState().device?.bootId, '0badc0de');
    assert.equal(status().title, 'ESP32 Connected');
  });

  it('a wrong session token is reported, never connected', async () => {
    make('wrong-token-xxxxxxxxxxxxxxxxx');
    controller.start();
    await settle();
    assert.equal(controller.getState().bridge?.link, 'unauthorized');
    assert.match(status().detail, /rejected the session token/);
  });

  it('Wi-Fi settings are refused locally over the bridge (nothing sent)', async () => {
    make();
    controller.start();
    await settle();
    bridge.plug();
    await settle();
    const result = await controller.setWifi('Smokehouse', 'secret-pass-123');
    assert.equal(result.ok, false);
    assert.ok(!bridge.writes.some((line) => line.includes('set_wifi')));
  });

  it('screen unmount (stop) closes the socket and stops reconnecting', async () => {
    make();
    controller.start();
    await settle();
    controller.stop();
    assert.ok(sockets[0].closedByClient);
    await clock.advance(10000);
    assert.equal(sockets.length, 1, 'no reconnect after stop');
    assert.equal(status().title, 'ESP32 Not Connected');
  });
});
