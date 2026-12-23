/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import type { DryingRecommendation, SmokehouseDashboardBatch } from '../../../types/smokehouse';
import { groupCompletedSmokehouses } from '../../smokehouse/completedBatches';
import { farmerAdvice } from '../../smokehouse/recommendationView';

const batch = (batch_code: string, smokehouse_id: string, status: string, ended_at: string | null) =>
  ({ batch_code, smokehouse_id, status, ended_at, started_at: '2026-10-01T00:00:00Z' }) as SmokehouseDashboardBatch;

describe('completed batches by smokehouse', () => {
  it('lists only smokehouses with a finished batch, latest first, and reports running ones', () => {
    const sheds = groupCompletedSmokehouses([
      batch('A1', 'SH01', 'completed', '2026-10-05T00:00:00Z'),
      batch('A2', 'SH01', 'completed', '2026-10-09T00:00:00Z'),
      batch('B1', 'SH02', 'completed', '2026-10-12T00:00:00Z'),
      batch('B2', 'SH02', 'active', null),
      batch('C1', 'SH03', 'active', null),
    ]);
    assert.deepEqual(sheds.map((shed) => shed.smokehouseId), ['SH02', 'SH01']);
    assert.deepEqual(sheds[1].batches.map((item) => item.batch_code), ['A2', 'A1']);
    assert.deepEqual(sheds[0].running, ['B2']);
  });
});

describe('farmer advice', () => {
  const rec = (code: string, severity: DryingRecommendation['severity']): DryingRecommendation => ({
    code, severity, title: 'Title', message: 'Message', reasons: [],
  });
  it('uses plain words and keeps the severity', () => {
    assert.equal(farmerAdvice(rec('fire_risk_critical', 'critical')).tone, 'danger');
    assert.equal(farmerAdvice(rec('steady', 'info')).tone, 'good');
    assert.equal(farmerAdvice(rec('no_data', 'info')).tone, 'waiting');
  });
  it('keeps the backend words for a specific or unknown problem', () => {
    const advice = farmerAdvice(rec('monitoring_problem', 'warning'));
    assert.deepEqual([advice.headline, advice.steps, advice.tone], ['Title', ['Message'], 'careful']);
  });
});
