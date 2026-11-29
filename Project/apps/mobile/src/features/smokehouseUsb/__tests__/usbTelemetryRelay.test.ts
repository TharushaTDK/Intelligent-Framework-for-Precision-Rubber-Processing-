/// <reference types="node" />
// SIMULATED relay tests: fake controller, fake backend, fake clock. They
// verify the relay logic only — not a real ESP32 or the real backend.
import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';

import { type CommandResult, type Esp32UsbState, INITIAL_STATE } from '../connection';
import type { SensorReport } from '../protocol';
import { type RelayConfig, SAMPLE_INTERVAL_MS, UsbTelemetryRelay } from '../usbTelemetryRelay';

const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
async function settle(rounds = 6) {
  for (let i = 0; i < rounds; i += 1) await flush();
}

class FakeClock {
  now = Date.UTC(2026, 10, 29, 10, 3, 0); // 10:03:00Z, mid-slot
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

const UID = 'esp32-a0b1c2d3e4f5';
const CONFIG: RelayConfig = { batchCode: 'B1', deviceUid: UID, token: 'device-token-xyz', firmwareVersion: '0.1.0' };
const okReport = (): SensorReport => ({
  bus: 'ok',
  sensors: [
    { layerCode: 'L1', status: 'ok', temperatureC: 55.1, humidityPct: 61.2 },
    { layerCode: 'L2', status: 'ok', temperatureC: 54.3, humidityPct: 62.0 },
    { layerCode: 'L3', status: 'ok', temperatureC: 53.8, humidityPct: 63.4 },
  ],
});

let clock: FakeClock;
let usb: Esp32UsbState;
let sensorResult: () => CommandResult<SensorReport>;
let posts: { token: string; payload: any }[];
let responses: { status: number; body: unknown }[];
let stored: RelayConfig | null;
let activeChanges: boolean[];
let relay: UsbTelemetryRelay;
let sensorCalls: number;

function makeRelay() {
  return new UsbTelemetryRelay({
    controller: {
      getState: () => usb,
      checkSensors: async () => {
        sensorCalls += 1;
        return sensorResult();
      },
    },
    post: async (token, payload) => {
      posts.push({ token, payload });
      return responses.shift() ?? { status: 201, body: { processing_status: 'processed', reading_count: (payload as any).readings.length, duplicate: false } };
    },
    scheduler: clock,
    now: () => clock.now,
    storage: {
      load: async () => stored,
      save: async (config) => {
        stored = config;
      },
      clear: async () => {
        stored = null;
      },
    },
    onActiveChange: (active) => activeChanges.push(active),
  });
}

beforeEach(() => {
  clock = new FakeClock();
  usb = { ...INITIAL_STATE, phase: 'connected', device: { deviceUid: UID, firmwareVersion: '0.1.0', board: null, bootId: '1a2b3c4d', capabilities: [], provisioningOpen: false } };
  sensorResult = () => ({ ok: true, value: okReport() });
  posts = [];
  responses = [];
  stored = null;
  activeChanges = [];
  sensorCalls = 0;
  relay = makeRelay();
});

describe('USB telemetry relay', () => {
  it('reads immediately, then every 10 minutes, posting as the device', async () => {
    await relay.start(CONFIG);
    await settle();
    assert.equal(posts.length, 1);
    const { token, payload } = posts[0];
    assert.equal(token, 'device-token-xyz');
    assert.equal(payload.device_id, UID);
    assert.equal(payload.protocol_version, 1);
    assert.equal(payload.message_id, `usb-${Math.floor(clock.now / SAMPLE_INTERVAL_MS)}`);
    assert.equal(payload.batch_code, undefined, 'the device never names a batch');
    assert.deepEqual(payload.readings.map((r: any) => [r.layer_code, r.sensor_status, r.temperature_c, r.humidity_pct]), [
      ['L1', 'ok', 55.1, 61.2], ['L2', 'ok', 54.3, 62.0], ['L3', 'ok', 53.8, 63.4],
    ]);
    assert.equal(payload.readings[0].recorded_at, new Date(Date.UTC(2026, 10, 29, 10, 3, 0)).toISOString());
    assert.equal(relay.getStatus().storedReadings, 3);
    assert.deepEqual(activeChanges, [true], 'keeps the USB connection alive');
    await clock.advance(7 * 60 * 1000 + 1000); // 10:10:01 — not yet (boundary + 2 s)
    assert.equal(posts.length, 1);
    await clock.advance(2000); // 10:10:03
    assert.equal(posts.length, 2);
    assert.notEqual(posts[1].payload.message_id, posts[0].payload.message_id);
    await clock.advance(SAMPLE_INTERVAL_MS);
    assert.equal(posts.length, 3);
    assert.equal(relay.getStatus().storedReadings, 9);
  });

  it('skips (never invents) a reading when the ESP32 is not connected', async () => {
    usb = { ...INITIAL_STATE, phase: 'disconnected_after_connection' };
    await relay.start(CONFIG);
    await settle();
    assert.equal(posts.length, 0);
    assert.equal(sensorCalls, 0);
    assert.equal(relay.getStatus().skippedSlots, 1);
    assert.equal(relay.getStatus().phase, 'waiting_for_esp32');
  });

  it('skips when a different ESP32 is connected', async () => {
    usb = { ...usb, device: { ...usb.device!, deviceUid: 'esp32-ffffffffffff' } };
    await relay.start(CONFIG);
    await settle();
    assert.equal(posts.length, 0);
  });

  it('reports sensor faults without values and omits unwired layers', async () => {
    sensorResult = () => ({
      ok: true,
      value: {
        bus: 'ok',
        sensors: [
          { layerCode: 'L1', status: 'ok', temperatureC: 50, humidityPct: 60 },
          { layerCode: 'L2', status: 'not_present', temperatureC: null, humidityPct: null },
          { layerCode: 'L3', status: 'not_configured', temperatureC: null, humidityPct: null },
        ],
      },
    });
    await relay.start(CONFIG);
    await settle();
    assert.deepEqual(posts[0].payload.readings.map((r: any) => r.layer_code), ['L1', 'L2']);
    assert.deepEqual(posts[0].payload.readings[1], { layer_code: 'L2', recorded_at: posts[0].payload.readings[1].recorded_at, sensor_status: 'not_present' });
  });

  it('retries a failed sensor read once, then skips', async () => {
    sensorResult = () => ({ ok: false, message: 'No reply from the ESP32; the result is unknown.' });
    await relay.start(CONFIG);
    await settle();
    assert.equal(sensorCalls, 1);
    await clock.advance(5000);
    assert.equal(sensorCalls, 2);
    assert.equal(posts.length, 0);
    assert.equal(relay.getStatus().skippedSlots, 1);
    await clock.advance(SAMPLE_INTERVAL_MS);
    assert.equal(sensorCalls, 4, 'next slot still runs (its read + one retry)');
    assert.equal(relay.getStatus().skippedSlots, 2);
  });

  it('retries a server error with the SAME message_id', async () => {
    responses = [{ status: 500, body: null }, { status: 0, body: null }];
    await relay.start(CONFIG);
    await settle();
    await clock.advance(30_000);
    await clock.advance(30_000);
    assert.equal(posts.length, 3);
    assert.equal(new Set(posts.map((p) => p.payload.message_id)).size, 1);
    assert.equal(posts[2].payload.readings[0].recorded_at, posts[0].payload.readings[0].recorded_at, 'recorded_at never changes');
    assert.notEqual(posts[2].payload.sent_at, posts[0].payload.sent_at, 'sent_at is per attempt');
    assert.equal(relay.getStatus().storedReadings, 3);
  });

  it('gives up on a slot after the retry limit (reading not stored, reported)', async () => {
    responses = [0, 1, 2, 3].map(() => ({ status: 0, body: null }));
    await relay.start(CONFIG);
    await clock.advance(4 * 30_000);
    assert.equal(posts.length, 4);
    assert.equal(relay.getStatus().skippedSlots, 1);
    assert.match(relay.getStatus().lastError ?? '', /not reachable/);
  });

  it('stops when the batch is completed or the device unassigned (409)', async () => {
    responses = [{ status: 409, body: { detail: 'The device\'s batch is completed and no longer accepts readings.' } }];
    await relay.start(CONFIG);
    await settle();
    assert.equal(relay.getStatus().phase, 'stopped');
    assert.equal(stored, null, 'saved config cleared');
    assert.deepEqual(activeChanges, [true, false]);
    await clock.advance(3 * SAMPLE_INTERVAL_MS);
    assert.equal(posts.length, 1, 'no further readings');
  });

  it('stops when the credential is rejected (401)', async () => {
    responses = [{ status: 401, body: { detail: 'Invalid or missing device credentials.' } }];
    await relay.start(CONFIG);
    await settle();
    assert.equal(relay.getStatus().phase, 'stopped');
    assert.match(relay.getStatus().stopReason ?? '', /credential/);
  });

  it('422: retries a clock-window rejection, never a schema rejection', async () => {
    responses = [{ status: 422, body: { detail: { code: 'sent_at_out_of_window', message: 'x' } } }];
    await relay.start(CONFIG);
    await clock.advance(30_000);
    assert.equal(posts.length, 2);
    responses = [{ status: 422, body: { detail: [{ msg: 'bad' }] } }];
    await clock.advance(SAMPLE_INTERVAL_MS);
    const before = posts.length;
    await clock.advance(60_000);
    assert.equal(posts.length, before, 'schema rejection is not retried');
  });

  it('a duplicate (200) is accepted without double-counting', async () => {
    responses = [{ status: 200, body: { duplicate: true, processing_status: 'processed', reading_count: 3 } }];
    await relay.start(CONFIG);
    await settle();
    assert.equal(relay.getStatus().storedReadings, 0);
    assert.match(relay.getStatus().lastResult ?? '', /already received/);
  });

  it('restores after an app restart and resumes when the ESP32 is connected', async () => {
    stored = { ...CONFIG };
    await relay.restore();
    await settle();
    assert.equal(posts.length, 1);
    assert.equal(relay.isActiveFor('B1'), true);
    await relay.stop(null);
    assert.equal(relay.getStatus().phase, 'inactive');
    assert.equal(stored, null);
  });
});
