/**
 * Component 3 — USB telemetry relay (development: ESP32 on USB).
 *
 * Every 10 minutes, while the registered ESP32 is connected and verified
 * over USB (phone or Windows bridge), asks it for a live sensor reading and
 * forwards that reading to the backend's authenticated device-telemetry
 * endpoint AS THE DEVICE (its bearer token). The backend then stores the
 * readings as sensor data (source "iot", linked to the device) and runs the
 * existing prediction models — exactly as for Wi-Fi telemetry.
 *
 * Never fabricated: a slot with no connected device or no sensor answer is
 * skipped and counted. message_id "usb-<slot>" makes a resend idempotent.
 * Pure TypeScript with injected dependencies (testable in node).
 */
import type { CommandResult, Esp32UsbState, Scheduler } from './connection';
import type { SensorReport } from './protocol';

export const SAMPLE_INTERVAL_MS = 10 * 60 * 1000;

export interface RelayController {
  getState(): Esp32UsbState;
  checkSensors(): Promise<CommandResult<SensorReport>>;
}

export interface RelayConfig {
  batchCode: string;
  deviceUid: string;
  token: string;
  firmwareVersion: string | null;
}

export interface RelayStorage {
  load(): Promise<RelayConfig | null>;
  save(config: RelayConfig): Promise<void>;
  clear(): Promise<void>;
}

export interface RelayDeps {
  controller: RelayController;
  post(token: string, payload: unknown): Promise<{ status: number; body: unknown }>;
  scheduler: Scheduler;
  now(): number;
  storage: RelayStorage;
  onActiveChange?(active: boolean): void;
  /** Called after a message was accepted (new predictions may exist). */
  onSent?(): void;
  intervalMs?: number;
  retryMs?: number;
  maxRetries?: number;
}

export type RelayPhase = 'inactive' | 'waiting_for_esp32' | 'reading_sensors' | 'sending' | 'running' | 'stopped';

export interface RelayStatus {
  phase: RelayPhase;
  batchCode: string | null;
  lastSentAt: string | null;
  lastResult: string | null;
  lastError: string | null;
  nextSampleAt: string | null;
  storedReadings: number;
  skippedSlots: number;
  stopReason: string | null;
}

const INACTIVE: RelayStatus = {
  phase: 'inactive',
  batchCode: null,
  lastSentAt: null,
  lastResult: null,
  lastError: null,
  nextSampleAt: null,
  storedReadings: 0,
  skippedSlots: 0,
  stopReason: null,
};

interface TelemetryReading {
  layer_code: string;
  recorded_at: string;
  sensor_status: string;
  temperature_c?: number;
  humidity_pct?: number;
}

/** Live USB sensor report -> telemetry readings (faults carry no values). */
export function buildReadings(report: SensorReport, recordedAt: string): TelemetryReading[] {
  return report.sensors
    .filter((sensor) => sensor.status !== 'not_configured')
    .map((sensor) =>
      sensor.status === 'ok'
        ? {
            layer_code: sensor.layerCode,
            recorded_at: recordedAt,
            sensor_status: 'ok',
            temperature_c: sensor.temperatureC as number,
            humidity_pct: sensor.humidityPct as number,
          }
        : { layer_code: sensor.layerCode, recorded_at: recordedAt, sensor_status: sensor.status },
    );
}

export class UsbTelemetryRelay {
  private readonly deps: RelayDeps;
  private readonly intervalMs: number;
  private readonly retryMs: number;
  private readonly maxRetries: number;
  private config: RelayConfig | null = null;
  private status: RelayStatus = INACTIVE;
  private readonly listeners = new Set<(status: RelayStatus) => void>();
  private timer: unknown = null;
  private epoch = 0;
  private lastSlotDone = -1;
  private restored = false;

  constructor(deps: RelayDeps) {
    this.deps = deps;
    this.intervalMs = deps.intervalMs ?? SAMPLE_INTERVAL_MS;
    this.retryMs = deps.retryMs ?? 30_000;
    this.maxRetries = deps.maxRetries ?? 3;
  }

  getStatus(): RelayStatus {
    return this.status;
  }

  subscribe(listener: (status: RelayStatus) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  isActiveFor(batchCode: string): boolean {
    return this.config?.batchCode === batchCode;
  }

  isActiveForDevice(deviceUid: string): boolean {
    return this.config?.deviceUid === deviceUid;
  }

  /** Resumes a relay saved before an app restart (once per process). */
  async restore(): Promise<void> {
    if (this.restored) return;
    this.restored = true;
    const saved = await this.deps.storage.load().catch(() => null);
    if (saved && !this.config) this.activate(saved);
  }

  async start(config: RelayConfig): Promise<void> {
    this.restored = true;
    await this.deps.storage.save(config);
    this.activate(config);
  }

  async stop(reason: string | null = null): Promise<void> {
    const wasActive = this.config !== null;
    this.epoch += 1;
    this.clearTimer();
    this.config = null;
    await this.deps.storage.clear().catch(() => undefined);
    this.set({ ...this.status, phase: reason ? 'stopped' : 'inactive', nextSampleAt: null, stopReason: reason });
    if (wasActive) this.deps.onActiveChange?.(false);
  }

  private activate(config: RelayConfig): void {
    this.epoch += 1;
    this.config = config;
    this.lastSlotDone = -1;
    this.set({ ...INACTIVE, phase: 'waiting_for_esp32', batchCode: config.batchCode });
    this.deps.onActiveChange?.(true);
    void this.runSlot(this.epoch);
  }

  private async runSlot(epoch: number): Promise<void> {
    if (epoch !== this.epoch || !this.config) return;
    const now = this.deps.now();
    const slot = Math.floor(now / this.intervalMs);
    // Next sample shortly after the next 10-minute boundary.
    const nextAt = (slot + 1) * this.intervalMs + 2000;
    this.clearTimer();
    this.timer = this.deps.scheduler.setTimeout(() => {
      this.timer = null;
      void this.runSlot(epoch);
    }, nextAt - now);
    this.set({ nextSampleAt: new Date(nextAt).toISOString() });
    if (slot === this.lastSlotDone) return;
    await this.sampleAndSend(epoch, slot, 0);
  }

  private async sampleAndSend(epoch: number, slot: number, attempt: number): Promise<void> {
    const config = this.config;
    if (epoch !== this.epoch || !config) return;
    const usb = this.deps.controller.getState();
    if (usb.phase !== 'connected' || usb.device?.deviceUid !== config.deviceUid) {
      return this.skip(slot, 'The registered ESP32 is not connected — this reading was skipped.', 'waiting_for_esp32');
    }
    this.set({ phase: 'reading_sensors' });
    const report = await this.deps.controller.checkSensors();
    if (epoch !== this.epoch) return;
    if (!report.ok) {
      if (attempt === 0) return this.retry(epoch, slot, attempt, 5000);
      return this.skip(slot, `Sensors could not be read: ${report.message}`, 'running');
    }
    const readings = buildReadings(report.value, new Date(this.deps.now()).toISOString());
    if (readings.length === 0) return this.skip(slot, 'No sensor is configured in the ESP32 firmware.', 'running');
    await this.send(epoch, slot, config, readings, 0);
  }

  private async send(
    epoch: number,
    slot: number,
    config: RelayConfig,
    readings: TelemetryReading[],
    attempt: number,
  ): Promise<void> {
    if (epoch !== this.epoch) return;
    this.set({ phase: 'sending' });
    const payload = {
      protocol_version: 1,
      device_id: config.deviceUid,
      message_id: `usb-${slot}`,
      ...(config.firmwareVersion ? { firmware_version: config.firmwareVersion } : {}),
      sent_at: new Date(this.deps.now()).toISOString(), // this attempt; recorded_at never changes
      readings,
    };
    const { status, body } = await this.deps.post(config.token, payload);
    if (epoch !== this.epoch) return;
    const result = (body ?? {}) as { processing_status?: string; reading_count?: number; duplicate?: boolean; detail?: unknown };
    if (status === 201 || status === 200) {
      this.lastSlotDone = slot;
      const stored = status === 201 ? (result.reading_count ?? 0) : 0;
      this.set({
        phase: 'running',
        lastSentAt: payload.sent_at,
        lastResult: `${result.duplicate ? 'already received' : result.processing_status ?? 'accepted'}: ${result.reading_count ?? 0} of ${readings.length} readings stored`,
        lastError: null,
        storedReadings: this.status.storedReadings + stored,
      });
      this.deps.onSent?.();
      return;
    }
    if (status === 401) return void this.stop('The backend rejected the ESP32 credential. Register the ESP32 again.');
    if (status === 409) return void this.stop('The batch no longer accepts readings (completed, or the ESP32 is no longer assigned).');
    const timing = typeof result.detail === 'object' && result.detail !== null && (result.detail as { code?: string }).code === 'sent_at_out_of_window';
    if (status === 422 && !timing) {
      this.lastSlotDone = slot;
      return this.set({ phase: 'running', lastError: 'The backend rejected this reading as invalid.' });
    }
    if (attempt < this.maxRetries && slot === Math.floor(this.deps.now() / this.intervalMs)) {
      this.set({ phase: 'running', lastError: status === 0 ? 'Backend not reachable — retrying.' : `Backend error ${status} — retrying.` });
      this.clearTimer();
      this.timer = this.deps.scheduler.setTimeout(() => {
        this.timer = null;
        void this.send(epoch, slot, config, readings, attempt + 1).then(() => this.scheduleNext(epoch));
      }, this.retryMs);
      return;
    }
    this.skip(slot, status === 0 ? 'Backend not reachable — this reading was not stored.' : `Backend error ${status} — this reading was not stored.`, 'running');
  }

  private retry(epoch: number, slot: number, attempt: number, delayMs: number): void {
    this.clearTimer();
    this.timer = this.deps.scheduler.setTimeout(() => {
      this.timer = null;
      void this.sampleAndSend(epoch, slot, attempt + 1).then(() => this.scheduleNext(epoch));
    }, delayMs);
  }

  private scheduleNext(epoch: number): void {
    if (epoch !== this.epoch || !this.config || this.timer !== null) return;
    const now = this.deps.now();
    const nextAt = (Math.floor(now / this.intervalMs) + 1) * this.intervalMs + 2000;
    this.timer = this.deps.scheduler.setTimeout(() => {
      this.timer = null;
      void this.runSlot(epoch);
    }, nextAt - now);
    this.set({ nextSampleAt: new Date(nextAt).toISOString() });
  }

  private skip(slot: number, message: string, phase: RelayPhase): void {
    this.lastSlotDone = slot;
    this.set({ phase, lastError: message, skippedSlots: this.status.skippedSlots + 1 });
  }

  private clearTimer(): void {
    if (this.timer !== null) this.deps.scheduler.clearTimeout(this.timer);
    this.timer = null;
  }

  private set(patch: Partial<RelayStatus>): void {
    this.status = { ...this.status, ...patch };
    for (const listener of this.listeners) listener(this.status);
  }
}
