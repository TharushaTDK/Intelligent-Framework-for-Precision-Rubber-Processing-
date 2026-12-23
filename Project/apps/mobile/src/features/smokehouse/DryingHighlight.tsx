import { StyleSheet, Text, View } from 'react-native';

import { FadeInView } from '../../components/FadeInView';
import { colors, radii, spacing } from '../../constants/theme';
import type { FireRiskLabel, LayerCode } from '../../types/smokehouse';
import { formatRemainingDays, formatRemainingDrying } from './dryingTime';

// Readings come every 10 minutes; older than this is not a current estimate.
const OLD_AFTER_MINUTES = 30;

export interface LayerEstimate {
  code: LayerCode;
  /** null while there is no stored prediction. */
  hours: number | null;
  risk: FireRiskLabel | null;
  recordedAt: string | null;
}

function ageMinutes(iso: string): number {
  return Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 60000));
}

function ageLabel(minutes: number): string {
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  return hours < 48 ? `${hours} h ago` : `${Math.floor(hours / 24)} days ago`;
}

/** Solid, coloured fire-risk level (experimental model output). */
export function RiskPill({ level, prefix = '' }: { level: FireRiskLabel; prefix?: string }) {
  const tone = level === 'Critical' ? styles.pillCritical : level === 'Warning' ? styles.pillWarning : styles.pillNormal;
  const text = level === 'Critical' ? colors.textOnPrimary : level === 'Warning' ? colors.textPrimary : colors.primaryDark;
  return (
    <View style={[styles.pill, tone]}>
      <Text style={[styles.pillText, { color: text }]}>
        {prefix}
        {level.toUpperCase()}
      </Text>
    </View>
  );
}

/** Headline of a batch: the slowest layer's remaining drying time, then every layer. */
export function DryingTimeHighlight({ layers, active, stopped = false }: { layers: LayerEstimate[]; active: boolean; stopped?: boolean }) {
  const known = layers.filter(
    (layer): layer is LayerEstimate & { hours: number } => layer.hours !== null && Number.isFinite(layer.hours),
  );
  // The batch is dry only when its slowest layer is dry.
  const slowest = known.length ? known.reduce((a, b) => (b.hours > a.hours ? b : a)) : null;
  const missing = layers.filter((layer) => !known.some((item) => item.code === layer.code)).map((layer) => layer.code);
  const display = slowest ? formatRemainingDrying(slowest.hours) : null;
  const days = slowest ? formatRemainingDays(slowest.hours) : null;
  const age = slowest?.recordedAt ? ageMinutes(slowest.recordedAt) : null;
  const old = active && age !== null && age > OLD_AFTER_MINUTES;

  return (
    <View style={styles.hero}>
      <Text style={styles.heroLabel}>{active && !stopped ? 'REMAINING DRYING TIME' : 'LAST DRYING ESTIMATE'}</Text>

      {slowest && display ? (
        <FadeInView key={display.text} distance={8}>
          <Text style={styles.heroValue} adjustsFontSizeToFit numberOfLines={1}>
            {display.text}
          </Text>
          {days ? <Text style={styles.heroDays}>≈ {days}</Text> : null}
          <Text style={styles.heroText}>
            {[
              `slowest layer ${slowest.code}`,
              age !== null ? ageLabel(age) : null,
            ].filter(Boolean).join(' · ')}
          </Text>
        </FadeInView>
      ) : (
        <Text style={styles.heroText}>Waiting for the first prediction…</Text>
      )}

      {display?.clamped ? <Text style={styles.heroNotice}>May already be dry. Check the sheets.</Text> : null}
      {stopped ? <Text style={styles.heroNotice}>Predictions stopped. Check your sensors.</Text> : null}
      {old && !stopped ? <Text style={styles.heroNotice}>Old reading, not a current estimate.</Text> : null}
      {slowest && missing.length > 0 ? (
        <Text style={styles.heroNotice}>No estimate yet for {missing.join(', ')}.</Text>
      ) : null}

      <View style={styles.tiles}>
        {layers.map((layer) => {
          const text = layer.hours !== null ? formatRemainingDrying(layer.hours).text : '—';
          const layerDays = layer.hours !== null ? formatRemainingDays(layer.hours) : null;
          return (
            <View key={layer.code} style={styles.tile}>
              <Text style={styles.tileCode}>{layer.code}</Text>
              <FadeInView key={`${text}-${layer.risk}`} distance={6} style={styles.tileBody}>
                <Text style={styles.tileValue} adjustsFontSizeToFit numberOfLines={1}>
                  {text}
                </Text>
                {layerDays ? <Text style={styles.tileDays}>{layerDays}</Text> : null}
                {layer.risk ? <RiskPill level={layer.risk} /> : <Text style={styles.tileCode}>No data</Text>}
              </FadeInView>
            </View>
          );
        })}
      </View>
      <Text style={styles.heroFootnote}>Estimated time and experimental fire risk for each layer</Text>
    </View>
  );
}

/** Highlighted estimate for a batch list: the layer predicted most recently. */
export function BatchEstimate({ layerCode, hours, risk }: { layerCode: LayerCode; hours: number; risk: FireRiskLabel }) {
  const display = formatRemainingDrying(hours);
  const days = formatRemainingDays(hours);
  return (
    <FadeInView key={`${layerCode}-${display.text}-${risk}`} distance={6} style={styles.strip}>
      <View style={styles.stripMain}>
        <Text style={styles.stripLabel}>Remaining drying · {layerCode}</Text>
        <Text style={styles.stripValue}>{display.text}</Text>
        {days ? <Text style={styles.stripDays}>≈ {days}</Text> : null}
        {display.clamped ? <Text style={styles.stripLabel}>May already be dry. Check the sheets.</Text> : null}
      </View>
      <View style={styles.stripRisk}>
        <Text style={styles.stripLabel}>Fire risk (experimental)</Text>
        <RiskPill level={risk} />
      </View>
    </FadeInView>
  );
}

const styles = StyleSheet.create({
  pill: { alignSelf: 'center', borderRadius: radii.pill, paddingHorizontal: spacing.sm, paddingVertical: 3 },
  pillCritical: { backgroundColor: colors.critical },
  pillWarning: { backgroundColor: colors.warning },
  pillNormal: { backgroundColor: '#D5EBDC' },
  pillText: { fontSize: 11, fontWeight: '800', letterSpacing: 0.3 },

  hero: { backgroundColor: colors.primary, borderRadius: radii.lg, padding: spacing.md, gap: spacing.xs },
  heroLabel: { fontSize: 12, fontWeight: '800', letterSpacing: 1.2, color: '#D5EBDC' },
  heroValue: { fontSize: 46, fontWeight: '800', color: colors.textOnPrimary },
  heroDays: { fontSize: 20, fontWeight: '800', color: '#FFE3A8', marginBottom: 2 },
  heroText: { fontSize: 13, fontWeight: '600', color: '#E6F2EA' },
  heroNotice: { fontSize: 13, fontWeight: '700', color: '#FFD98A' },
  heroFootnote: { fontSize: 11, color: '#D5EBDC', marginTop: spacing.xs },
  tiles: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm },
  tile: {
    flex: 1,
    alignItems: 'center',
    gap: 2,
    backgroundColor: colors.surface,
    borderRadius: radii.md,
    paddingVertical: spacing.sm,
    paddingHorizontal: spacing.xs,
  },
  tileBody: { alignItems: 'center', gap: spacing.xs },
  tileCode: { fontSize: 12, fontWeight: '700', color: colors.textSecondary },
  tileDays: { fontSize: 12, fontWeight: '700', color: colors.primary, textAlign: 'center' },
  tileValue: { fontSize: 18, fontWeight: '800', color: colors.textPrimary },

  strip: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: spacing.sm,
    backgroundColor: '#EAF4ED',
    borderRadius: radii.md,
    padding: spacing.sm + 4,
    marginVertical: spacing.xs,
  },
  stripMain: { flexShrink: 1 },
  stripRisk: { alignItems: 'center', gap: spacing.xs, flexShrink: 1 },
  stripLabel: { fontSize: 11, fontWeight: '600', color: colors.textSecondary },
  stripDays: { fontSize: 14, fontWeight: '800', color: colors.primaryDark },
  stripValue: { fontSize: 26, fontWeight: '800', color: colors.primary },
});
