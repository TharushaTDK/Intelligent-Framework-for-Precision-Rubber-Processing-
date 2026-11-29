/**
 * Component 3 — external context shown with a reading.
 *
 * Rain condition is OPTIONAL user input. Month of the year is never
 * typed: the backend takes it from the reading time (Sri Lanka local
 * time, UTC+05:30), and this helper shows the same month to the user.
 */
import type { RainCondition } from '../../types/smokehouse';

export const RAIN_CONDITIONS: readonly RainCondition[] = ['No Rain', 'Light Rain', 'Moderate Rain', 'Heavy Rain'];

const MONTHS = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
];

/** Sri Lanka is UTC+05:30 all year (no daylight saving). */
const SITE_OFFSET_MS = (5 * 60 + 30) * 60 * 1000;

/** Month name of a moment in smokehouse-site local time (matches the backend). */
export function siteMonthName(moment: Date): string {
  return MONTHS[new Date(moment.getTime() + SITE_OFFSET_MS).getUTCMonth()];
}
