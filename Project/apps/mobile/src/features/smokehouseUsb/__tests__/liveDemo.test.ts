/// <reference types="node" />
// SIMULATED: fake sensors, fake backend, fake clock. Verifies the logic only.
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import type { SmokehouseBatchResponse } from '../../../types/smokehouse';
import { LiveDemo, modelHistory, nextLiveTime, type PreviewRequest } from '../../smokehouse/liveDemo';
import type { CommandResult } from '../connection';
import type { SensorReport } from '../protocol';

const T0 = Date.UTC(2026, 11, 24, 10, 3, 0);
const saved = (minutesAgo: number, temperature_c = 50) => ({
  recorded_at: new Date(T0 - minutesAgo * 60_000).toISOString(), temperature_c, humidity_pct: 60,
});
const BATCH = {
  batch_code: 'B1', smokehouse_id: 'SH1', started_at: new Date(T0 - 7_200_000).toISOString(), status: 'active',
  layers: ['L1', 'L2', 'L3'].map((layer_code, id) => ({ id, layer_code, number_of_sheets: 40, layer_area_m2: 20 })),
  measurement: { volume_m3: 60 },
} as unknown as SmokehouseBatchResponse;
const sensors = (l2: 'ok' | 'read_error' = 'ok'): CommandResult<SensorReport> => ({
  ok: true,
  value: {
    bus: 'ok',
    sensors: [
      { layerCode: 'L1', status: 'ok', temperatureC: 51, humidityPct: 61 },
      l2 === 'ok'
        ? { layerCode: 'L2', status: 'ok', temperatureC: 52, humidityPct: 62 }
        : { layerCode: 'L2', status: l2, temperatureC: null, humidityPct: null },
    ],
  },
});
async function settle() {
  for (let i = 0; i < 12; i += 1) await new Promise<void>((resolve) => setImmediate(resolve));
}

function setup(report: () => CommandResult<SensorReport>, start = T0, predictFails = false) {
  let now = start;
  let id = 0;
  const timers = new Map<number, { at: number; fn: () => void }>();
  const requests: PreviewRequest[] = [];
  const readTimes: number[] = [];
  const demo = new LiveDemo(BATCH, {
    checkSensors: async () => {
      readTimes.push(now);
      return report();
    },
    loadHistory: async () => [saved(5), saved(13), saved(23)],
    predict: async (request) => {
      requests.push(request);
      if (predictFails) throw new Error('down');
      return { remaining_drying_time_hours: 80, fire_risk_label: 'Normal' };
    },
    scheduler: {
      setTimeout: (fn, ms) => {
        id += 1;
        timers.set(id, { at: now + ms, fn });
        return id;
      },
      clearTimeout: (handle) => void timers.delete(handle as number),
    },
    now: () => now,
  });
  const advance = async (ms: number) => {
    const target = now + ms;
    for (;;) {
      await settle();
      const due = [...timers].filter(([, timer]) => timer.at <= target).sort((a, b) => a[1].at - b[1].at)[0];
      if (!due) break;
      timers.delete(due[0]);
      now = due[1].at;
      due[1].fn();
    }
    now = target;
    await settle();
  };
  return { demo, requests, readTimes, timers, advance };
}

describe('Live Demo', () => {
  it('reads and predicts every 10 seconds with the live sensor values', async () => {
    const { demo, requests, readTimes, advance } = setup(() => sensors());
    demo.start();
    await advance(30_000);
    assert.deepEqual(readTimes.map((time) => time - T0), [0, 10_000, 20_000, 30_000]);
    assert.equal(demo.getState().samples.length, 4);
    assert.equal(requests[0].temperature_c, 51);
    assert.equal(requests[0].smokehouse_volume_m3, 60);
    assert.equal(demo.getState().samples[0].layers[0].hours, 80);
  });

  it('gives the models only saved readings at least 10 minutes old', () => {
    assert.deepEqual(modelHistory([saved(5), saved(13), saved(23)], T0).map((item) => item.recorded_at), [saved(23).recorded_at, saved(13).recorded_at]);
  });

  it('shows a failed sensor as a problem, never as a value or prediction', async () => {
    const { demo, requests, advance } = setup(() => sensors('read_error'));
    demo.start();
    await advance(0);
    const l2 = demo.getState().samples[0].layers[1];
    assert.deepEqual([l2.temperatureC, l2.hours, l2.risk], [null, null, null]);
    assert.match(l2.problem ?? '', /read error/);
    assert.ok(requests.every((request) => request.layer_id !== 'L2'));
  });

  it('shows missing ESP32 replies and predictions as problems', async () => {
    const lost = setup(() => ({ ok: false, message: 'The ESP32 is not connected.' }));
    lost.demo.start();
    await lost.advance(0);
    assert.equal(lost.demo.getState().samples[0].problem, 'The ESP32 is not connected.');
    const down = setup(() => sensors(), T0, true);
    down.demo.start();
    await down.advance(0);
    const layer = down.demo.getState().samples[0].layers[0];
    assert.deepEqual([layer.temperatureC, layer.hours], [51, null]);
    assert.ok(layer.problem);
  });

  it('never reads around the 10-minute mark, when the relay saves its reading', async () => {
    const boundary = Date.UTC(2026, 11, 24, 10, 10, 0);
    assert.equal(nextLiveTime(boundary - 9_000), boundary + 10_000);
    const { demo, readTimes, advance } = setup(() => sensors(), boundary + 1_000);
    demo.start();
    await advance(20_000);
    assert.equal(readTimes[0], boundary + 10_000);
  });

  it('stops completely and keeps only the last 5 minutes', async () => {
    const { demo, readTimes, timers, advance } = setup(() => sensors());
    demo.start();
    await advance(360_000);
    assert.equal(demo.getState().samples.length, 30);
    demo.stop();
    const before = readTimes.length;
    await advance(60_000);
    assert.equal(readTimes.length, before);
    assert.equal(timers.size, 0);
  });
});
