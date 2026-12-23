/**
 * Component 3 — Live Demo: a real sensor reading and a real model prediction
 * every 10 seconds, for presentations. Nothing is saved.
 *
 * Each step asks the ESP32 for a live reading over USB and sends it to the
 * backend's stateless preview endpoint (same models as saved predictions).
 * The history given to the models is the batch's SAVED readings that are at
 * least 10 minutes old: the models use changes "per 10 minutes", so comparing
 * with a value from 10 seconds ago would blow sensor noise up 60 times.
 *
 * Never fabricated: a missing ESP32, sensor or prediction is shown as such.
 * The demo keeps clear of the 10-minute USB relay, whose saved readings
 * matter more. Pure TypeScript with injected dependencies (testable in node).
 */
import type { FireRiskLabel, LayerCode, SmokehouseBatchResponse } from '../../types/smokehouse';
import type { CommandResult, Scheduler } from '../smokehouseUsb/connection';
import type { SensorReport } from '../smokehouseUsb/protocol';

export const LIVE_INTERVAL_MS = 10_000;
const SLOT_MS = 10 * 60_000;
/** About five minutes of live history. */
const KEEP_SAMPLES = 30;
const MAX_HISTORY = 50;
const HISTORY_REFRESH_MS = 60_000;
const REQUEST_TIMEOUT_MS = 8_000;
// The relay reads 2 s after each 10-minute mark and may retry 5 s later; a
// sensor request can take up to 8 s.
const GUARD_BEFORE_MS = 8_500;
const GUARD_AFTER_MS = 9_500;

export interface SavedReading {
  recorded_at: string;
  temperature_c: number;
  humidity_pct: number;
}

export interface PreviewRequest {
  smokehouse_id: string;
  layer_id: LayerCode;
  temperature_c: number;
  humidity_pct: number;
  recorded_at: string;
  batch_started_at: string;
  number_of_sheets: number;
  layer_area_m2: number;
  smokehouse_volume_m3?: number;
  history: SavedReading[];
}

export interface PreviewResult {
  remaining_drying_time_hours: number;
  fire_risk_label: FireRiskLabel;
}

export interface LiveLayer {
  code: LayerCode;
  temperatureC: number | null;
  humidityPct: number | null;
  hours: number | null;
  risk: FireRiskLabel | null;
  /** Why a value is missing; null when everything is real and complete. */
  problem: string | null;
}

export interface LiveSample {
  at: string;
  layers: LiveLayer[];
  /** The whole step failed (for example, the ESP32 is not connected). */
  problem: string | null;
}

export interface LiveDemoState {
  running: boolean;
  reading: boolean;
  /** Newest first. */
  samples: LiveSample[];
  nextAt: number | null;
  /** Saved readings used as history (fewest of the layers). */
  historyCount: number | null;
}

export interface LiveDemoDeps {
  checkSensors(): Promise<CommandResult<SensorReport>>;
  loadHistory(layer: LayerCode): Promise<SavedReading[]>;
  predict(request: PreviewRequest): Promise<PreviewResult>;
  scheduler: Scheduler;
  now(): number;
}

/** Saved readings at least 10 minutes older than the live one, oldest first. */
export function modelHistory(saved: SavedReading[], at: number): SavedReading[] {
  return saved
    .filter((item) => new Date(item.recorded_at).getTime() <= at - SLOT_MS)
    .sort((a, b) => new Date(a.recorded_at).getTime() - new Date(b.recorded_at).getTime())
    .slice(-MAX_HISTORY)
    .map(({ recorded_at, temperature_c, humidity_pct }) => ({ recorded_at, temperature_c, humidity_pct }));
}

const inRelayWindow = (time: number) => {
  const offset = time % SLOT_MS;
  return offset < GUARD_AFTER_MS || offset > SLOT_MS - GUARD_BEFORE_MS;
};

/** The first 10-second mark after `now` that leaves the relay undisturbed. */
export function nextLiveTime(now: number): number {
  let next = (Math.floor(now / LIVE_INTERVAL_MS) + 1) * LIVE_INTERVAL_MS;
  while (inRelayWindow(next)) next += LIVE_INTERVAL_MS;
  return next;
}

const IDLE: LiveDemoState = { running: false, reading: false, samples: [], nextAt: null, historyCount: null };

export class LiveDemo {
  private state: LiveDemoState = IDLE;
  private readonly listeners = new Set<() => void>();
  private timer: unknown = null;
  private epoch = 0;
  private readonly history = new Map<LayerCode, { at: number; readings: SavedReading[] }>();

  private readonly batch: SmokehouseBatchResponse;
  private readonly deps: LiveDemoDeps;

  constructor(batch: SmokehouseBatchResponse, deps: LiveDemoDeps) {
    this.batch = batch;
    this.deps = deps;
  }

  getState = (): LiveDemoState => this.state;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  start(): void {
    if (this.state.running) return;
    this.epoch += 1;
    this.set({ running: true });
    const now = this.deps.now();
    if (inRelayWindow(now)) this.schedule(this.epoch);
    else void this.step(this.epoch);
  }

  stop(): void {
    this.epoch += 1;
    if (this.timer !== null) this.deps.scheduler.clearTimeout(this.timer);
    this.timer = null;
    this.set({ running: false, reading: false, nextAt: null });
  }

  private schedule(epoch: number): void {
    if (epoch !== this.epoch) return;
    const now = this.deps.now();
    const nextAt = nextLiveTime(now);
    this.timer = this.deps.scheduler.setTimeout(() => {
      this.timer = null;
      void this.step(epoch);
    }, nextAt - now);
    this.set({ nextAt });
  }

  private async step(epoch: number): Promise<void> {
    this.set({ reading: true, nextAt: null });
    const report = await this.deps.checkSensors();
    if (epoch !== this.epoch) return;
    const at = this.deps.now();
    let sample: LiveSample;
    if (report.ok) {
      const layers = await Promise.all(report.value.sensors.map((sensor) => this.predictLayer(sensor, at)));
      if (epoch !== this.epoch) return;
      sample = { at: new Date(at).toISOString(), layers, problem: layers.length ? null : 'The ESP32 reported no sensors.' };
    } else {
      sample = { at: new Date(at).toISOString(), layers: [], problem: report.message };
    }
    const counts = [...this.history.values()].map((entry) => modelHistory(entry.readings, at).length);
    this.set({
      reading: false,
      samples: [sample, ...this.state.samples].slice(0, KEEP_SAMPLES),
      historyCount: counts.length ? Math.min(...counts) : null,
    });
    this.schedule(epoch);
  }

  private async predictLayer(sensor: SensorReport['sensors'][number], at: number): Promise<LiveLayer> {
    const code = sensor.layerCode;
    const none: LiveLayer = { code, temperatureC: null, humidityPct: null, hours: null, risk: null, problem: null };
    if (sensor.status !== 'ok' || sensor.temperatureC === null || sensor.humidityPct === null) {
      return { ...none, problem: `Sensor problem: ${sensor.status.replace(/_/g, ' ')}` };
    }
    const live = { ...none, temperatureC: sensor.temperatureC, humidityPct: sensor.humidityPct };
    const config = this.batch.layers.find((item) => item.layer_code === code);
    if (!config) return { ...live, problem: 'This layer is not part of the batch.' };
    try {
      const saved = await this.savedReadings(code, at);
      const volume = this.batch.measurement?.volume_m3;
      const result = await this.withTimeout(
        this.deps.predict({
          smokehouse_id: this.batch.smokehouse_id,
          layer_id: code,
          temperature_c: sensor.temperatureC,
          humidity_pct: sensor.humidityPct,
          recorded_at: new Date(at).toISOString(),
          batch_started_at: this.batch.started_at,
          number_of_sheets: config.number_of_sheets,
          layer_area_m2: config.layer_area_m2,
          ...(volume ? { smokehouse_volume_m3: volume } : {}),
          history: modelHistory(saved, at),
        }),
      );
      return { ...live, hours: result.remaining_drying_time_hours, risk: result.fire_risk_label };
    } catch {
      return { ...live, problem: 'No prediction: the backend did not answer correctly.' };
    }
  }

  private async savedReadings(code: LayerCode, at: number): Promise<SavedReading[]> {
    const cached = this.history.get(code);
    if (cached && at - cached.at < HISTORY_REFRESH_MS) return cached.readings;
    const readings = await this.withTimeout(this.deps.loadHistory(code));
    this.history.set(code, { at, readings });
    return readings;
  }

  private withTimeout<T>(work: Promise<T>): Promise<T> {
    return new Promise((resolve, reject) => {
      const timer = this.deps.scheduler.setTimeout(() => reject(new Error('timeout')), REQUEST_TIMEOUT_MS);
      work.then(resolve, reject).finally(() => this.deps.scheduler.clearTimeout(timer));
    });
  }

  private set(patch: Partial<LiveDemoState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }
}
