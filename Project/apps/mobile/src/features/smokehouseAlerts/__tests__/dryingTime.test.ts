/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { formatRemainingDays, formatRemainingDrying } from '../../smokehouse/dryingTime';

describe('remaining drying-time display', () => {
  it('shows a below-zero model value as 0 h with an explanation, keeping the raw value', () => {
    const shown = formatRemainingDrying(-8.2318);
    assert.equal(shown.text, '0.0 h');
    assert.equal(shown.clamped, true);
    assert.equal(shown.raw, -8.2318);
    assert.match(shown.note ?? '', /-8\.2 h is below zero/);
  });
  it('leaves normal values unchanged', () => {
    assert.deepEqual(formatRemainingDrying(86.7877), { text: '86.8 h', clamped: false, note: null, raw: 86.7877 });
    assert.equal(formatRemainingDrying(0).text, '0.0 h');
    assert.equal(formatRemainingDrying(14.25, 2).text, '14.25 h');
  });
  it('converts the hours to days', () => {
    assert.equal(formatRemainingDays(86.7877), '3 days 15 h');
    assert.equal(formatRemainingDays(24), '1 day');
    assert.equal(formatRemainingDays(47.8), '2 days');
    assert.equal(formatRemainingDays(10), 'less than 1 day');
    assert.equal(formatRemainingDays(-2), null);
    assert.equal(formatRemainingDays(Number.NaN), null);
  });
  it('never shows NaN', () => {
    assert.equal(formatRemainingDrying(Number.NaN).text, '—');
  });
});
