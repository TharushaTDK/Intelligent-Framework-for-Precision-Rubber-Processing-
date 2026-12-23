/**
 * Display helpers for Component 3 smart drying recommendations (advisory).
 * Pure TypeScript (testable in node).
 */
import type { BatchRecommendations, DryingRecommendation, RecommendationSeverity } from '../../types/smokehouse';

export const SEVERITY_LABEL: Record<RecommendationSeverity, string> = {
  critical: 'Safety',
  warning: 'Attention',
  advisory: 'Suggestion',
  info: 'Info',
};

const RANK: Record<RecommendationSeverity, number> = { critical: 0, warning: 1, advisory: 2, info: 3 };

export interface TopRecommendation {
  layerCode: string;
  recommendation: DryingRecommendation;
  /** Other layers with a recommendation of the same severity. */
  alsoLayers: string[];
}

/** The most important recommendation of a batch, for a one-line dashboard summary. */
export function topRecommendation(data: BatchRecommendations | null): TopRecommendation | null {
  if (!data) return null;
  const all = data.layers.flatMap((layer) => layer.recommendations.map((rec) => ({ layerCode: layer.layer_code, rec })));
  if (all.length === 0) return null;
  all.sort((a, b) => RANK[a.rec.severity] - RANK[b.rec.severity]);
  const first = all[0];
  const alsoLayers = [
    ...new Set(
      all.filter((item) => item.layerCode !== first.layerCode && item.rec.severity === first.rec.severity).map((item) => item.layerCode),
    ),
  ];
  return { layerCode: first.layerCode, recommendation: first.rec, alsoLayers };
}

export type AdviceTone = 'danger' | 'careful' | 'check' | 'good' | 'waiting';

export interface FarmerAdvice {
  icon: string;
  tone: AdviceTone;
  /** What to do, in a few plain words. */
  headline: string;
  steps: string[];
}

const TONE: Record<RecommendationSeverity, AdviceTone> = {
  critical: 'danger',
  warning: 'careful',
  advisory: 'check',
  info: 'waiting',
};

// Plain words for the backend's rules. The meaning is the backend's own: no
// target temperatures, and never advice to add heat.
const PLAIN: Record<string, Omit<FarmerAdvice, 'tone'>> = {
  fire_risk_critical: {
    icon: '🔥',
    headline: 'Do not add firewood',
    steps: ['Go and look at this layer now', 'Follow your fire-safety steps'],
  },
  fire_risk_warning: {
    icon: '⚠️',
    headline: 'Do not make the fire bigger',
    steps: ['Keep the heat as it is, or lower it', 'Look at this layer if the warning stays'],
  },
  data_stale: {
    icon: '⏰',
    headline: 'Readings are old',
    steps: ['Do not change the fire using this screen', 'Check the sensor, or add a new reading'],
  },
  check_dryness: {
    icon: '✋',
    headline: 'Sheets may be dry',
    steps: ['Check the sheets by hand', 'Take them out only if they are really dry'],
  },
  humidity_rising: {
    icon: '💧',
    headline: 'Air is getting wetter',
    steps: ['Check that the vents are open', 'Check that sheets are not too close together'],
  },
  progress_stalled: {
    icon: '🐢',
    headline: 'Drying has slowed down',
    steps: ['Check smoke, vents and space between sheets', 'Do not raise the heat only because of this'],
  },
  layer_uneven: {
    icon: '⚖️',
    headline: 'This layer dries slower',
    steps: ['Check that heat and smoke reach this layer', 'Look for anything blocking the way'],
  },
  no_data: { icon: '⏳', headline: 'Waiting for the first reading', steps: ['Advice will appear after a reading'] },
};

export function farmerAdvice(rec: DryingRecommendation): FarmerAdvice {
  if (rec.code === 'steady') {
    return { icon: '👍', tone: 'good', headline: 'Drying is going well', steps: ['Keep doing your usual checks'] };
  }
  const plain = PLAIN[rec.code];
  // Unknown or specific problems (e.g. a sensor fault) keep the backend's words.
  if (!plain) return { icon: rec.code === 'monitoring_problem' ? '📡' : 'ℹ️', tone: TONE[rec.severity], headline: rec.title, steps: [rec.message] };
  return { ...plain, tone: TONE[rec.severity] };
}

export function ageText(minutes: number | null): string {
  if (minutes === null) return 'no reading yet';
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${Math.round(minutes)} min ago`;
  return `${(minutes / 60).toFixed(1)} h ago`;
}
