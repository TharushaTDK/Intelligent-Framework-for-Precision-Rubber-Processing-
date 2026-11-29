/**
 * Display of the drying-time model's "remaining drying time".
 *
 * The regression model can return a value below zero for very dry
 * conditions. Remaining time cannot be negative, so the DISPLAY shows
 * 0 h with an explanation. The raw model value is never changed: it stays
 * in the database and the API for research and auditing.
 */
export interface DryingTimeDisplay {
  text: string;
  /** True when a below-zero model value is shown as 0 h. */
  clamped: boolean;
  note: string | null;
  raw: number;
}

export function formatRemainingDrying(hours: number, digits = 1): DryingTimeDisplay {
  if (!Number.isFinite(hours)) {
    return { text: '—', clamped: false, note: 'No valid drying-time estimate.', raw: hours };
  }
  if (hours < 0) {
    return {
      text: `${(0).toFixed(digits)} h`,
      clamped: true,
      note: `Model estimate ${hours.toFixed(1)} h is below zero: this layer may already be at or past its expected drying point. Check the sheets.`,
      raw: hours,
    };
  }
  return { text: `${hours.toFixed(digits)} h`, clamped: false, note: null, raw: hours };
}
