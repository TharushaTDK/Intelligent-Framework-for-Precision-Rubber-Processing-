/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { ageText, topRecommendation } from '../../smokehouse/recommendationView';
import type { BatchRecommendations, DryingRecommendation, RecommendationSeverity } from '../../../types/smokehouse';

const rec = (code: string, severity: RecommendationSeverity): DryingRecommendation => ({
  code,
  severity,
  title: code,
  message: '',
  reasons: ['r'],
});

const batch = (layers: Record<string, DryingRecommendation[]>): BatchRecommendations => ({
  batch_code: 'B',
  smokehouse_id: 'S',
  generated_at: '2026-11-29T12:00:00Z',
  guidance_note: '',
  advisory_note: '',
  layers: Object.entries(layers).map(([layer_code, recommendations]) => ({
    layer_code,
    status: 'ok',
    age_minutes: 2,
    latest: null,
    recommendations,
  })),
});

describe('smart drying recommendation display', () => {
  it('summarises the most severe recommendation across layers', () => {
    const top = topRecommendation(
      batch({
        L1: [rec('steady', 'info')],
        L2: [rec('fire_risk_critical', 'critical'), rec('check_dryness', 'advisory')],
        L3: [rec('progress_stalled', 'advisory')],
      }),
    );
    assert.equal(top?.layerCode, 'L2');
    assert.equal(top?.recommendation.code, 'fire_risk_critical');
    assert.deepEqual(top?.alsoLayers, []);
  });

  it('lists other layers with the same top severity', () => {
    const top = topRecommendation(batch({ L1: [rec('data_stale', 'warning')], L2: [rec('steady', 'info')], L3: [rec('fire_risk_warning', 'warning')] }));
    assert.equal(top?.layerCode, 'L1');
    assert.deepEqual(top?.alsoLayers, ['L3']);
  });

  it('handles no data', () => {
    assert.equal(topRecommendation(null), null);
    assert.equal(topRecommendation(batch({})), null);
  });

  it('formats reading age', () => {
    assert.equal(ageText(null), 'no reading yet');
    assert.equal(ageText(0.4), 'just now');
    assert.equal(ageText(12.4), '12 min ago');
    assert.equal(ageText(90), '1.5 h ago');
  });
});
