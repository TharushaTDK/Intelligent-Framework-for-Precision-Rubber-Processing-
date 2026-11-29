/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { RAIN_CONDITIONS, siteMonthName } from '../../smokehouse/externalContext';

describe('external context (rain condition + month)', () => {
  it('offers exactly the four rain conditions the backend accepts, in intensity order', () => {
    assert.deepEqual([...RAIN_CONDITIONS], ['No Rain', 'Light Rain', 'Moderate Rain', 'Heavy Rain']);
  });

  it('uses Sri Lanka local time for the month, like the backend', () => {
    // 31 Aug 20:00 UTC is already 1 Sep 01:30 in Sri Lanka.
    assert.equal(siteMonthName(new Date('2026-08-31T20:00:00Z')), 'September');
    assert.equal(siteMonthName(new Date('2026-08-31T18:00:00Z')), 'August');
    assert.equal(siteMonthName(new Date('2026-11-30T03:00:00Z')), 'November');
  });
});
