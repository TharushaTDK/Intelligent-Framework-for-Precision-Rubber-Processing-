/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  alertStreamUrl,
  describeListener,
  isListenerRunning,
  type ListenerStatus,
  serviceHandlesNotifications,
  withSmokehouse,
} from '../alertListener';

const snap = (status: ListenerStatus, detail: string | null = null) => ({ status, detail, smokehouseIds: ['SH01'] });

describe('background alert listener display', () => {
  it('uses the required status labels', () => {
    const labels = (['off', 'connecting', 'connected', 'reconnecting', 'lost', 'restricted', 'stopped'] as ListenerStatus[]).map(
      (status) => describeListener(snap(status), true).label,
    );
    assert.deepEqual(labels, [
      'Monitoring Service Off',
      'Connecting',
      'Connected',
      'Reconnecting',
      'Connection Lost',
      'Service Restricted by Android',
      'Monitoring Stopped',
    ]);
  });

  it('never says Connected without the native service reporting it', () => {
    assert.notEqual(describeListener(null, true).label, 'Connected');
    assert.equal(describeListener(snap('connected'), false).label, 'Not available in this build');
  });

  it('says plainly when alerts are not being received, and that Connected is not "safe"', () => {
    for (const status of ['off', 'reconnecting', 'lost', 'restricted', 'unauthorized', 'stopped'] as ListenerStatus[]) {
      assert.match(describeListener(snap(status), true).explanation, /NOT being received/);
    }
    assert.match(describeListener(snap('connected'), true).explanation, /does not mean conditions are safe/);
  });

  it('only a connected service takes over notifications', () => {
    assert.equal(serviceHandlesNotifications('connected'), true);
    for (const status of ['off', 'connecting', 'reconnecting', 'lost', 'stopped', null] as const) {
      assert.equal(serviceHandlesNotifications(status), false);
    }
    assert.equal(isListenerRunning('lost'), true);
    assert.equal(isListenerRunning('stopped'), false);
  });

  it('builds the stream URL without credentials', () => {
    assert.equal(alertStreamUrl('http://127.0.0.1:8000'), 'ws://127.0.0.1:8000/api/v1/smokehouse/ws/alerts');
    assert.equal(alertStreamUrl('https://c3.example.org/'), 'wss://c3.example.org/api/v1/smokehouse/ws/alerts');
    assert.throws(() => alertStreamUrl('ftp://x'));
  });

  it('keeps an explicit, bounded smokehouse list', () => {
    assert.deepEqual(withSmokehouse(['A'], ' B '), ['A', 'B']);
    assert.deepEqual(withSmokehouse(['A'], 'A'), ['A']);
    assert.equal(withSmokehouse(Array.from({ length: 10 }, (_, i) => `S${i}`), 'NEW').length, 10);
  });
});
