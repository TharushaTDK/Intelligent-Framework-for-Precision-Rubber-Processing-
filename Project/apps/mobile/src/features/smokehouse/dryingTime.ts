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

/**
 * The same remaining time in days, e.g. 86.8 h -> "3 days 15 h".
 * Display only (hours / 24); null when there is no time left or no estimate.
 */
export function formatRemainingDays(hours: number): string | null {
  if (!Number.isFinite(hours) || hours <= 0) return null;
  const total = Math.round(hours);
  if (total < 24) return 'less than 1 day';
  const days = Math.floor(total / 24);
  const rest = total % 24;
  return `${days} ${days === 1 ? 'day' : 'days'}${rest > 0 ? ` ${rest} h` : ''}`;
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
