/// <reference types="node" />
// SIMULATED alert-monitor tests: fake server overviews, fake clock, fake
// storage and a recording notifier. App logic only — no real device.
import assert from 'node:assert/strict';
import { beforeEach, describe, it } from 'node:test';

import type { AlertsOverview, FireRiskAlert, NotifiableAlertEvent } from '../../../types/smokehouse';
import { type AlertNotification, FireRiskAlertMonitor } from '../alertMonitor';

const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
async function settle(rounds = 6) {
  for (let i = 0; i < rounds; i += 1) await flush();
}

const alert = (id: string, level: 'Warning' | 'Critical', batch = 'B1', layer: 'L1' | 'L2' | 'L3' = 'L1'): FireRiskAlert => ({
  alert_id: id, alert_type: 'experimental_fire_risk_prediction', batch_code: batch, smokehouse_id: 'SH01', layer_code: layer,
  level, peak_level: level, status: 'active', started_at: '2026-11-29T10:10:00Z', last_prediction_at: '2026-11-29T10:10:00Z',
  resolved_at: null, events: [],
});
const event = (alertId: string, predictionId: number, kind: 'started' | 'escalated', level: 'Warning' | 'Critical', batch = 'B1', layer: 'L1' | 'L2' | 'L3' = 'L1'): NotifiableAlertEvent => ({
  event_id: `${alertId}-${predictionId}`, kind, level, prediction_id: predictionId, recorded_at: '2026-11-29T10:10:00Z',
  predicted_at: '2026-11-29T10:10:01Z', notify: true, alert_id: alertId, batch_code: batch, smokehouse_id: 'SH01', layer_code: layer,
});
const overview = (fire: FireRiskAlert[], events: NotifiableAlertEvent[], health: AlertsOverview['health'] = []): AlertsOverview => ({
  generated_at: '2026-11-29T10:10:05Z', disclaimer: 'Experimental', fire_risk: fire, recent_events: events, health,
});

let server: AlertsOverview | Error;
let notified: AlertNotification[];
let store: Record<string, string[]>;

function make() {
  return new FireRiskAlertMonitor({
    fetchOverview: async () => {
      if (server instanceof Error) throw server;
      return server;
    },
    notify: async (notification) => {
      notified.push(notification);
    },
    scheduler: { setTimeout: () => 0, clearTimeout: () => undefined },
    storage: {
      load: async (key) => [...(store[key] ?? [])],
      save: async (key, ids) => {
        store[key] = [...ids];
      },
    },
    now: () => Date.UTC(2026, 10, 29, 10, 10, 30),
  });
}

beforeEach(() => {
  server = overview([], []);
  notified = [];
  store = {};
});

describe('fire-risk alert monitor', () => {
  it('Normal -> Warning notifies once; the same Warning on later refreshes does not repeat', async () => {
    const monitor = make();
    server = overview([alert('fr-1-L1-10', 'Warning')], [event('fr-1-L1-10', 10, 'started', 'Warning')]);
    await monitor.refreshNow();
    await monitor.refreshNow();
    await monitor.refreshNow();
    assert.equal(notified.length, 1);
    assert.equal(notified[0].severity, 'warning');
    assert.match(notified[0].title, /experimental/i);
    assert.match(notified[0].body, /not a fire detector/);
  });

  it('Warning -> Critical escalation notifies again, prominently', async () => {
    const monitor = make();
    server = overview([alert('fr-1-L1-10', 'Warning')], [event('fr-1-L1-10', 10, 'started', 'Warning')]);
    await monitor.refreshNow();
    server = overview([alert('fr-1-L1-10', 'Critical')], [event('fr-1-L1-10', 10, 'started', 'Warning'), event('fr-1-L1-10', 11, 'escalated', 'Critical')]);
    await monitor.refreshNow();
    assert.deepEqual(notified.map((n) => n.severity), ['warning', 'critical']);
    assert.match(notified[1].title, /Critical Fire-Risk/);
  });

  it('a resolved alert is not notified late (its events are no longer active)', async () => {
    const monitor = make();
    server = overview([], [event('fr-1-L1-10', 10, 'started', 'Warning')]);
    await monitor.refreshNow();
    assert.equal(notified.length, 0);
  });

  it('separate alerts per batch and layer each notify', async () => {
    const monitor = make();
    server = overview(
      [alert('fr-1-L1-10', 'Warning'), alert('fr-1-L2-12', 'Critical', 'B1', 'L2'), alert('fr-2-L3-20', 'Critical', 'B2', 'L3')],
      [event('fr-1-L1-10', 10, 'started', 'Warning'), event('fr-1-L2-12', 12, 'started', 'Critical', 'B1', 'L2'), event('fr-2-L3-20', 20, 'started', 'Critical', 'B2', 'L3')],
    );
    await monitor.refreshNow();
    assert.equal(notified.length, 3);
    assert.ok(notified.some((n) => n.body.includes('B2 · layer L3')));
  });

  it('no duplicate after an app restart (remembered event ids)', async () => {
    server = overview([alert('fr-1-L1-10', 'Critical')], [event('fr-1-L1-10', 10, 'started', 'Critical')]);
    await make().refreshNow();
    await make().refreshNow();
    assert.equal(notified.length, 1);
  });

  it('monitoring problems notify once, separately from fire risk', async () => {
    const monitor = make();
    server = overview([], [], [{ alert_id: 'health-device_not_reporting-1-all-123', kind: 'device_not_reporting', batch_code: 'B1', smokehouse_id: 'SH01', layer_code: null, since: '2026-11-29T09:30:00Z', detail: 'No sensor readings from the ESP32 for over 30 minutes.' }]);
    await monitor.refreshNow();
    await monitor.refreshNow();
    assert.equal(notified.length, 1);
    assert.equal(notified[0].severity, 'monitoring');
    assert.match(notified[0].body, /cannot be updated/);
  });

  it('acknowledging keeps the alert active; acknowledgement is dropped once it resolves', async () => {
    const monitor = make();
    server = overview([alert('fr-1-L1-10', 'Critical')], [event('fr-1-L1-10', 10, 'started', 'Critical')]);
    await monitor.refreshNow();
    await monitor.acknowledge('fr-1-L1-10');
    assert.ok(monitor.isAcknowledged('fr-1-L1-10'));
    await monitor.refreshNow();
    assert.equal(monitor.getState().overview?.fire_risk.length, 1, 'still active after acknowledgement');
    server = overview([], []);
    await monitor.refreshNow();
    assert.ok(!monitor.isAcknowledged('fr-1-L1-10'));
  });

  it('a backend failure keeps the last known alerts and reports an error (never Normal)', async () => {
    const monitor = make();
    server = overview([alert('fr-1-L1-10', 'Critical')], [event('fr-1-L1-10', 10, 'started', 'Critical')]);
    await monitor.refreshNow();
    server = new Error('network');
    await monitor.refreshNow();
    assert.equal(monitor.getState().overview?.fire_risk[0].level, 'Critical');
    assert.match(monitor.getState().error ?? '', /could not be refreshed/);
  });

  it('start() refreshes immediately', async () => {
    const monitor = make();
    server = overview([alert('fr-1-L1-10', 'Warning')], [event('fr-1-L1-10', 10, 'started', 'Warning')]);
    monitor.start();
    await settle();
    assert.equal(notified.length, 1);
  });
});
