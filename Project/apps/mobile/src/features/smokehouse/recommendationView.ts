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

export function ageText(minutes: number | null): string {
  if (minutes === null) return 'no reading yet';
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${Math.round(minutes)} min ago`;
  return `${(minutes / 60).toFixed(1)} h ago`;
}
