/**
 * Component 3 — automatic fire-risk alert monitor (app side).
 *
 * The server derives alerts from stored predictions; this monitor keeps
 * them fresh and turns NEW notifiable events into one local notification
 * each. Event ids are stable, so a repeated Warning/Critical (no new
 * event) or a refresh never notifies twice, also across app restarts.
 * Acknowledgement is recorded on this device only and never changes the
 * alert's status — only a newer Normal prediction resolves it.
 *
 * Pure TypeScript with injected dependencies (testable in node).
 */
import type { Scheduler } from '../smokehouseUsb/connection';
import type { AlertsOverview, MonitoringHealthAlert, NotifiableAlertEvent } from '../../types/smokehouse';

export interface AlertNotification {
  id: string;
  /** Android notification tag: one notification per alert (shared with the native listener). */
  tag?: string;
  title: string;
  body: string;
  severity: 'critical' | 'warning' | 'monitoring';
}

export interface AlertMonitorStorage {
  load(key: string): Promise<string[]>;
  save(key: string, ids: string[]): Promise<void>;
}

export interface AlertMonitorDeps {
  fetchOverview(): Promise<AlertsOverview>;
  notify(notification: AlertNotification): Promise<void>;
  scheduler: Scheduler;
  storage: AlertMonitorStorage;
  now(): number;
  intervalMs?: number;
  maxRemembered?: number;
}

export interface AlertMonitorState {
  overview: AlertsOverview | null;
  lastUpdatedAt: string | null;
  /** Set when the latest refresh failed; the last known alerts stay shown. */
  error: string | null;
  acknowledged: string[];
}

export const ALERT_REFRESH_MS = 30_000;
const NOTIFIED_KEY = 'component3.alerts.notified.v1';
const ACKNOWLEDGED_KEY = 'component3.alerts.acknowledged.v1';

export function fireRiskNotification(event: NotifiableAlertEvent): AlertNotification {
  const critical = event.level === 'Critical';
  const where = `${event.batch_code} · layer ${event.layer_code} · ${event.smokehouse_id}`;
  return {
    id: event.event_id,
    tag: event.alert_id,
    severity: critical ? 'critical' : 'warning',
    title: critical ? 'Experimental Critical Fire-Risk Prediction' : 'Experimental Fire-Risk Warning',
    body: `${where}: the model predicts ${event.level} fire risk${event.kind === 'escalated' ? ' (escalated)' : ''}. This is not a fire detector — check the smokehouse.`,
  };
}

export function healthNotification(alert: MonitoringHealthAlert): AlertNotification {
  return {
    id: alert.alert_id,
    tag: alert.alert_id,
    severity: 'monitoring',
    title: `Check your sensors! — ${alert.batch_code}`,
    body: `${alert.detail} Fire-risk status cannot be updated until readings resume.`,
  };
}

export class FireRiskAlertMonitor {
  private readonly deps: AlertMonitorDeps;
  private readonly intervalMs: number;
  private readonly maxRemembered: number;
  private state: AlertMonitorState = { overview: null, lastUpdatedAt: null, error: null, acknowledged: [] };
  private readonly listeners = new Set<(state: AlertMonitorState) => void>();
  private notified: string[] = [];
  private timer: unknown = null;
  private started = false;
  private loaded: Promise<void> | null = null;
  private inflight: Promise<void> | null = null;

  constructor(deps: AlertMonitorDeps) {
    this.deps = deps;
    this.intervalMs = deps.intervalMs ?? ALERT_REFRESH_MS;
    this.maxRemembered = deps.maxRemembered ?? 500;
  }

  getState(): AlertMonitorState {
    return this.state;
  }

  subscribe(listener: (state: AlertMonitorState) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /** Starts periodic refresh (idempotent); keeps running app-wide. */
  start(): void {
    if (this.started) return;
    this.started = true;
    void this.refreshNow();
  }

  stop(): void {
    this.started = false;
    if (this.timer !== null) this.deps.scheduler.clearTimeout(this.timer);
    this.timer = null;
  }

  /** Refresh immediately (after a new prediction, relay send or app resume). */
  refreshNow(): Promise<void> {
    if (this.inflight) return this.inflight;
    this.inflight = this.refresh().finally(() => {
      this.inflight = null;
      this.schedule();
    });
    return this.inflight;
  }

  isAcknowledged(alertId: string): boolean {
    return this.state.acknowledged.includes(alertId);
  }

  async acknowledge(alertId: string): Promise<void> {
    await this.ensureLoaded();
    if (this.isAcknowledged(alertId)) return;
    const acknowledged = [...this.state.acknowledged, alertId];
    this.set({ acknowledged });
    await this.deps.storage.save(ACKNOWLEDGED_KEY, acknowledged).catch(() => undefined);
  }

  private ensureLoaded(): Promise<void> {
    if (!this.loaded) {
      this.loaded = (async () => {
        this.notified = await this.deps.storage.load(NOTIFIED_KEY).catch(() => []);
        const acknowledged = await this.deps.storage.load(ACKNOWLEDGED_KEY).catch(() => []);
        this.set({ acknowledged });
      })();
    }
    return this.loaded;
  }

  private schedule(): void {
    if (!this.started) return;
    if (this.timer !== null) this.deps.scheduler.clearTimeout(this.timer);
    this.timer = this.deps.scheduler.setTimeout(() => {
      this.timer = null;
      void this.refreshNow();
    }, this.intervalMs);
  }

  private async refresh(): Promise<void> {
    await this.ensureLoaded();
    let overview: AlertsOverview;
    try {
      overview = await this.deps.fetchOverview();
    } catch {
      // Keep the last known alerts; never fall back to "Normal".
      this.set({ error: 'Alert status could not be refreshed — the backend is not reachable.' });
      return;
    }
    const active = new Set(overview.fire_risk.map((alert) => alert.alert_id));
    const pending: AlertNotification[] = [
      // Only events of alerts that are still active (not long-resolved ones).
      ...overview.recent_events
        .filter((event) => event.notify && active.has(event.alert_id) && !this.notified.includes(event.event_id))
        .map(fireRiskNotification),
      ...overview.health.filter((alert) => !this.notified.includes(alert.alert_id)).map(healthNotification),
    ];
    // Acknowledgements only matter while an alert is active.
    const acknowledged = this.state.acknowledged.filter((id) => active.has(id));
    this.set({ overview, lastUpdatedAt: new Date(this.deps.now()).toISOString(), error: null, acknowledged });
    for (const notification of pending) {
      await this.deps.notify(notification).catch(() => undefined);
      this.notified.push(notification.id);
    }
    if (pending.length > 0) {
      this.notified = this.notified.slice(-this.maxRemembered);
      await this.deps.storage.save(NOTIFIED_KEY, this.notified).catch(() => undefined);
    }
    await this.deps.storage.save(ACKNOWLEDGED_KEY, acknowledged).catch(() => undefined);
  }

  private set(patch: Partial<AlertMonitorState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener(this.state);
  }
}
