import { useEffect, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { colors, radii, spacing } from '../../constants/theme';
import { getBatchRecommendations } from '../../services/smokehouseApi';
import type { BatchRecommendations, RecommendationSeverity } from '../../types/smokehouse';
import { formatRemainingDrying } from './dryingTime';
import { SEVERITY_LABEL, ageText, topRecommendation } from './recommendationView';

const severityColor: Record<RecommendationSeverity, string> = {
  critical: colors.critical,
  warning: colors.warning,
  advisory: colors.primary,
  info: colors.textSecondary,
};

/** Re-fetches whenever refreshKey changes (the batch screen's own refresh). */
function useRecommendations(batchCode: string, refreshKey?: number) {
  const [data, setData] = useState<BatchRecommendations | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    getBatchRecommendations(batchCode)
      .then((result) => {
        if (!cancelled) {
          setData(result);
          setError(null);
        }
      })
      .catch(() => {
        // Keep the last recommendations visible, but say they may be outdated.
        if (!cancelled) setError('Recommendations could not be refreshed — the backend is not reachable.');
      });
    return () => {
      cancelled = true;
    };
  }, [batchCode, refreshKey]);
  return { data, error };
}

/** Layer-wise smart drying recommendations for one batch (advisory only). */
export function DryingRecommendationsPanel({ batchCode, refreshKey }: { batchCode: string; refreshKey?: number }) {
  const { data, error } = useRecommendations(batchCode, refreshKey);

  return (
    <View style={styles.card}>
      <Text style={styles.heading}>Smart drying recommendations</Text>
      <Text style={styles.note}>{data?.advisory_note ?? 'Advisory only. Nothing here controls the fire.'}</Text>
      {error ? <Text style={styles.error}>{error}</Text> : null}
      {!data && !error ? <Text style={styles.muted}>Preparing recommendations…</Text> : null}

      {data?.layers.map((layer) => (
        <View key={layer.layer_code} style={styles.layer}>
          <View style={styles.rowBetween}>
            <Text style={styles.layerCode}>{layer.layer_code}</Text>
            <Text style={styles.muted}>
              {layer.latest
                ? `${layer.latest.temperature_c.toFixed(1)} °C · ${layer.latest.humidity_pct.toFixed(1)} % · ${
                    formatRemainingDrying(layer.latest.remaining_drying_time_hours).text
                  } left · ${layer.latest.fire_risk_label} · ${ageText(layer.age_minutes)}`
                : ageText(null)}
            </Text>
          </View>
          {layer.recommendations.map((rec) => (
            <View key={rec.code} style={[styles.rec, { borderLeftColor: severityColor[rec.severity] }]}>
              <Text style={[styles.recTitle, { color: severityColor[rec.severity] }]}>
                {SEVERITY_LABEL[rec.severity]} · {rec.title}
              </Text>
              <Text style={styles.recText}>{rec.message}</Text>
              {rec.reasons.map((reason) => (
                <Text key={reason} style={styles.reason}>
                  Why: {reason}
                </Text>
              ))}
            </View>
          ))}
        </View>
      ))}

      {data ? <Text style={styles.footnote}>{data.guidance_note}</Text> : null}
    </View>
  );
}

/** One-line summary for the dashboard list (most important recommendation). */
export function RecommendationSummary({ batchCode, refreshKey }: { batchCode: string; refreshKey?: number }) {
  const { data } = useRecommendations(batchCode, refreshKey);
  const top = topRecommendation(data);
  if (!top) return null;
  const { recommendation: rec } = top;
  const where = [top.layerCode, ...top.alsoLayers].join(', ');
  return (
    <Text style={[styles.summary, { color: severityColor[rec.severity] }]} numberOfLines={2}>
      {SEVERITY_LABEL[rec.severity]} ({where}): {rec.title}
    </Text>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.sm,
  },
  heading: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  note: { fontSize: 11, color: colors.textSecondary, lineHeight: 16, fontStyle: 'italic' },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600' },
  muted: { fontSize: 12, color: colors.textSecondary, flexShrink: 1, textAlign: 'right' },
  layer: { gap: spacing.xs, marginTop: spacing.xs },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm },
  layerCode: { fontSize: 14, fontWeight: '800', color: colors.textPrimary },
  rec: { borderLeftWidth: 4, paddingLeft: spacing.sm, gap: 2 },
  recTitle: { fontSize: 13, fontWeight: '700' },
  recText: { fontSize: 12, color: colors.textPrimary, lineHeight: 18 },
  reason: { fontSize: 11, color: colors.textSecondary, lineHeight: 16 },
  footnote: { fontSize: 10, color: colors.textSecondary, lineHeight: 15 },
  summary: { fontSize: 12, fontWeight: '600', marginTop: 2 },
});
