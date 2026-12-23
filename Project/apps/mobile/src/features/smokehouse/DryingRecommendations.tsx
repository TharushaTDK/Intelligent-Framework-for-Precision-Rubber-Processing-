import { useEffect, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { FadeInView } from '../../components/FadeInView';
import { colors, radii, spacing } from '../../constants/theme';
import { getBatchRecommendations } from '../../services/smokehouseApi';
import type { BatchRecommendations, LayerRecommendations } from '../../types/smokehouse';
import { formatRemainingDays, formatRemainingDrying } from './dryingTime';
import { type AdviceTone, ageText, farmerAdvice, topRecommendation } from './recommendationView';

const TONES: Record<AdviceTone, { label: string; solid: string; soft: string; onSolid: string }> = {
  danger: { label: 'ACT NOW', solid: colors.critical, soft: '#FDECEA', onSolid: colors.textOnPrimary },
  careful: { label: 'BE CAREFUL', solid: colors.warning, soft: '#FFF6E0', onSolid: colors.textPrimary },
  check: { label: 'PLEASE CHECK', solid: '#2F6F9F', soft: '#E8F1F8', onSolid: colors.textOnPrimary },
  good: { label: 'GOING WELL', solid: colors.primary, soft: '#EAF4ED', onSolid: colors.textOnPrimary },
  waiting: { label: 'WAITING', solid: colors.textSecondary, soft: '#EFF3F0', onSolid: colors.textOnPrimary },
};

const LAYER_NAME: Record<string, string> = { L1: 'Lower layer', L2: 'Middle layer', L3: 'Upper layer' };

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

/** Little smokehouse with three racks; the rack this tile is about is lit. */
export function SmokehousePicture({ layerCode, color }: { layerCode: string; color: string }) {
  return (
    <View style={styles.house} accessible={false}>
      <View style={styles.roof} />
      <View style={styles.walls}>
        {['L3', 'L2', 'L1'].map((code) => (
          <View key={code} style={[styles.rack, code === layerCode && { backgroundColor: color, height: 11 }]} />
        ))}
      </View>
    </View>
  );
}

function Fact({ icon, value, label }: { icon: string; value: string; label: string }) {
  return (
    <View style={styles.fact}>
      <Text style={styles.factIcon}>{icon}</Text>
      <Text style={styles.factValue} adjustsFontSizeToFit numberOfLines={1}>
        {value}
      </Text>
      <Text style={styles.factLabel}>{label}</Text>
    </View>
  );
}

function LayerTile({ layer }: { layer: LayerRecommendations }) {
  const [open, setOpen] = useState(false);
  if (layer.recommendations.length === 0) return null;
  // The backend sorts the most important recommendation first.
  const advice = layer.recommendations.map((rec) => ({ rec, plain: farmerAdvice(rec) }));
  const tone = TONES[advice[0].plain.tone];
  const latest = layer.latest;

  return (
    <View style={[styles.tile, { backgroundColor: tone.soft, borderColor: tone.solid }]}>
      <View style={[styles.banner, { backgroundColor: tone.solid }]}>
        <SmokehousePicture layerCode={layer.layer_code} color="#FFD36B" />
        <View style={styles.bannerText}>
          <Text style={[styles.layerName, { color: tone.onSolid }]}>{LAYER_NAME[layer.layer_code] ?? layer.layer_code}</Text>
          <Text style={[styles.layerCode, { color: tone.onSolid }]}>
            {layer.layer_code} · {ageText(layer.age_minutes)}
          </Text>
        </View>
        <View style={styles.toneBadge}>
          <Text style={styles.toneText}>{tone.label}</Text>
        </View>
      </View>

      {advice.map(({ rec, plain }, index) => (
        <View key={`${rec.code}-${index}`} style={[styles.advice, index > 0 && styles.adviceNext]}>
          <View style={[styles.iconCircle, { borderColor: TONES[plain.tone].solid }]}>
            <Text style={styles.icon}>{plain.icon}</Text>
          </View>
          <View style={styles.adviceText}>
            <Text style={styles.headline}>{plain.headline}</Text>
            {plain.steps.map((step) => (
              <View key={step} style={styles.step}>
                <Text style={[styles.stepMark, { color: tone.solid }]}>➜</Text>
                <Text style={styles.stepText}>{step}</Text>
              </View>
            ))}
          </View>
        </View>
      ))}

      {latest ? (
        <View style={styles.facts}>
          <Fact icon="🌡️" value={`${latest.temperature_c.toFixed(1)} °C`} label="Heat" />
          <Fact icon="💧" value={`${latest.humidity_pct.toFixed(0)} %`} label="Humidity" />
          <Fact
            icon="🕒"
            value={formatRemainingDrying(latest.remaining_drying_time_hours).text}
            label={formatRemainingDays(latest.remaining_drying_time_hours) ?? 'time left'}
          />
        </View>
      ) : null}

      <Pressable
        accessibilityRole="button"
        accessibilityState={{ expanded: open }}
        onPress={() => setOpen((value) => !value)}
        style={styles.whyButton}
      >
        <Text style={styles.whyText}>{open ? 'Hide details ▴' : 'Why this advice? ▾'}</Text>
      </Pressable>
      {open ? (
        <FadeInView distance={6} style={styles.why}>
          {layer.recommendations.map((rec, index) => (
            <View key={`${rec.code}-${index}`} style={styles.whyItem}>
              <Text style={styles.whyTitle}>{rec.title}</Text>
              <Text style={styles.whyBody}>{rec.message}</Text>
              {rec.reasons.map((reason) => (
                <Text key={reason} style={styles.reason}>
                  • {reason}
                </Text>
              ))}
            </View>
          ))}
        </FadeInView>
      ) : null}
    </View>
  );
}

/** Layer-wise smart drying recommendations for one batch (advisory only). */
export function DryingRecommendationsPanel({ batchCode, refreshKey }: { batchCode: string; refreshKey?: number }) {
  const { data, error } = useRecommendations(batchCode, refreshKey);

  return (
    <View style={styles.panel}>
      <View>
        <Text style={styles.heading}>What should I do now?</Text>
        <Text style={styles.subheading}>Smart drying advice for each layer</Text>
      </View>
      {error ? <Text style={styles.error}>{error}</Text> : null}
      {!data && !error ? <Text style={styles.note}>Preparing recommendations…</Text> : null}

      {data?.layers.map((layer, index) => (
        <FadeInView key={layer.layer_code} delay={index * 90}>
          <LayerTile layer={layer} />
        </FadeInView>
      ))}

      <Text style={styles.note}>{data?.advisory_note ?? 'Advisory only. Nothing here controls the fire.'}</Text>
      {data ? <Text style={styles.note}>{data.guidance_note}</Text> : null}
    </View>
  );
}

/** Small advice tile for batch lists (the most important recommendation). */
export function RecommendationSummary({ batchCode, refreshKey }: { batchCode: string; refreshKey?: number }) {
  const { data } = useRecommendations(batchCode, refreshKey);
  const top = topRecommendation(data);
  if (!top) return null;
  const plain = farmerAdvice(top.recommendation);
  const tone = TONES[plain.tone];
  const where = [top.layerCode, ...top.alsoLayers].join(', ');
  return (
    <View style={[styles.mini, { backgroundColor: tone.soft, borderColor: tone.solid }]}>
      <View style={[styles.iconCircle, { borderColor: tone.solid }]}>
        <Text style={styles.icon}>{plain.icon}</Text>
      </View>
      <View style={styles.adviceText}>
        <View style={[styles.miniBadge, { backgroundColor: tone.solid }]}>
          <Text style={[styles.miniBadgeText, { color: tone.onSolid }]}>
            {tone.label} · {where}
          </Text>
        </View>
        <Text style={styles.miniHeadline}>{plain.headline}</Text>
        <Text style={styles.stepText}>{plain.steps[0]}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  panel: { gap: spacing.md },
  heading: { fontSize: 20, fontWeight: '800', color: colors.textPrimary },
  subheading: { fontSize: 13, color: colors.textSecondary, marginTop: 2 },
  note: { fontSize: 11, color: colors.textSecondary, lineHeight: 16 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600' },

  tile: { borderRadius: radii.lg, borderWidth: 1.5, overflow: 'hidden' },
  banner: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm + 4, paddingHorizontal: spacing.md, paddingVertical: spacing.sm + 4 },
  bannerText: { flex: 1 },
  layerName: { fontSize: 18, fontWeight: '800' },
  layerCode: { fontSize: 12, fontWeight: '600' },
  toneBadge: { backgroundColor: colors.surface, borderRadius: radii.pill, paddingHorizontal: spacing.sm + 2, paddingVertical: 5 },
  toneText: { fontSize: 11, fontWeight: '800', color: colors.textPrimary, letterSpacing: 0.4 },

  house: { width: 42, alignItems: 'center' },
  roof: {
    width: 0,
    height: 0,
    borderLeftWidth: 21,
    borderRightWidth: 21,
    borderBottomWidth: 13,
    borderLeftColor: 'transparent',
    borderRightColor: 'transparent',
    borderBottomColor: colors.surface,
  },
  walls: { width: 36, height: 38, backgroundColor: colors.primaryDark, borderWidth: 2, borderTopWidth: 0, borderColor: colors.surface, justifyContent: 'space-evenly', paddingHorizontal: 4 },
  rack: { height: 4, borderRadius: 2, backgroundColor: '#8FA79A' },

  advice: { flexDirection: 'row', gap: spacing.sm + 4, padding: spacing.md },
  adviceNext: { borderTopWidth: 1, borderTopColor: colors.border },
  adviceText: { flex: 1, gap: 3 },
  iconCircle: { width: 50, height: 50, borderRadius: 25, borderWidth: 2, backgroundColor: colors.surface, alignItems: 'center', justifyContent: 'center' },
  icon: { fontSize: 24 },
  headline: { fontSize: 19, fontWeight: '800', color: colors.textPrimary, lineHeight: 24 },
  step: { flexDirection: 'row', gap: 6 },
  stepMark: { fontSize: 13, lineHeight: 20, fontWeight: '800' },
  stepText: { flexShrink: 1, fontSize: 14, color: colors.textPrimary, lineHeight: 20 },

  facts: { flexDirection: 'row', gap: spacing.sm, paddingHorizontal: spacing.md },
  fact: { flex: 1, alignItems: 'center', backgroundColor: colors.surface, borderRadius: radii.md, paddingVertical: spacing.sm, paddingHorizontal: 4 },
  factIcon: { fontSize: 16 },
  factValue: { fontSize: 15, fontWeight: '800', color: colors.textPrimary },
  factLabel: { fontSize: 11, color: colors.textSecondary, textAlign: 'center' },

  whyButton: { minHeight: 44, alignItems: 'center', justifyContent: 'center' },
  whyText: { fontSize: 13, fontWeight: '700', color: colors.primary },
  why: { paddingHorizontal: spacing.md, paddingBottom: spacing.md, gap: spacing.sm },
  whyItem: { backgroundColor: colors.surface, borderRadius: radii.md, padding: spacing.sm + 4, gap: 3 },
  whyTitle: { fontSize: 13, fontWeight: '700', color: colors.textPrimary },
  whyBody: { fontSize: 12, color: colors.textPrimary, lineHeight: 18 },
  reason: { fontSize: 12, color: colors.textSecondary, lineHeight: 17 },

  mini: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm + 4, borderRadius: radii.md, borderWidth: 1.5, padding: spacing.sm + 4, marginTop: spacing.xs },
  miniBadge: { alignSelf: 'flex-start', borderRadius: radii.pill, paddingHorizontal: spacing.sm, paddingVertical: 2 },
  miniBadgeText: { fontSize: 10, fontWeight: '800', letterSpacing: 0.3 },
  miniHeadline: { fontSize: 16, fontWeight: '800', color: colors.textPrimary },
});
