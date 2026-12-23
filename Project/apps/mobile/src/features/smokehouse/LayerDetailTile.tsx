import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radii, shadows, spacing } from '../../constants/theme';
import type { SmokehouseLatestStatusResponse } from '../../types/smokehouse';
import { RiskPill } from './DryingHighlight';
import { SmokehousePicture } from './DryingRecommendations';
import { formatRemainingDays, formatRemainingDrying } from './dryingTime';

interface LayerDetailTileProps {
  code: string;
  label: string;
  sheets: number | null;
  loading: boolean;
  error: string | null;
  /** null while the layer has no stored reading. */
  data: SmokehouseLatestStatusResponse | null;
  recorded: string;
  age: string;
  onHistory: () => void;
  /** Absent when the batch no longer accepts readings. */
  onAddReading?: () => void;
}

/** Latest stored reading and prediction of one layer. */
export function LayerDetailTile({ code, label, sheets, loading, error, data, recorded, age, onHistory, onAddReading }: LayerDetailTileProps) {
  const reading = data?.latest_reading;
  const prediction = data?.latest_prediction;
  const drying = prediction ? formatRemainingDrying(prediction.remaining_drying_time_hours) : null;
  const days = prediction ? formatRemainingDays(prediction.remaining_drying_time_hours) : null;

  return (
    <View style={styles.tile}>
      <View style={styles.banner}>
        <SmokehousePicture layerCode={code} color="#FFD36B" />
        <View style={styles.flex}>
          <Text style={styles.name}>{label}</Text>
          <Text style={styles.sub}>
            {code}
            {sheets !== null ? ` · ${sheets} sheets` : ''}
          </Text>
        </View>
        {prediction ? (
          <View style={styles.risk}>
            <RiskPill level={prediction.fire_risk_label} />
            <Text style={styles.riskLabel}>Fire risk (experimental)</Text>
          </View>
        ) : null}
      </View>

      <View style={styles.body}>
        {loading ? <ActivityIndicator color={colors.primary} /> : null}
        {error ? <Text style={styles.error}>{error}</Text> : null}
        {!loading && !error && !reading ? (
          <View style={styles.empty}>
            <Text style={styles.emptyIcon}>⏳</Text>
            <Text style={styles.muted}>No readings yet.</Text>
          </View>
        ) : null}

        {reading ? (
          <>
            <View style={styles.sensors}>
              <View style={[styles.sensor, styles.heat]}>
                <Text style={styles.sensorLabel}>🌡️ Temperature</Text>
                <Text style={styles.sensorValue}>{reading.temperature_c.toFixed(1)} °C</Text>
              </View>
              <View style={[styles.sensor, styles.wet]}>
                <Text style={styles.sensorLabel}>💧 Humidity</Text>
                <Text style={styles.sensorValue}>{reading.humidity_pct.toFixed(1)} %</Text>
              </View>
            </View>

            {drying ? (
              <View style={styles.drying}>
                <Text style={styles.dryingLabel}>Remaining drying time</Text>
                <View style={styles.dryingRow}>
                  <Text style={styles.hours}>{drying.text}</Text>
                  {days ? <Text style={styles.days}>≈ {days}</Text> : null}
                </View>
                {drying.note ? <Text style={styles.muted}>{drying.note}</Text> : null}
              </View>
            ) : (
              <Text style={styles.muted}>Collecting readings — prediction pending.</Text>
            )}

            <Text style={styles.muted}>
              🕒 {recorded}
              {age ? ` · ${age}` : ''} · {reading.source === 'iot' ? 'sensor' : 'manual'}
              {reading.rain_condition ? ` · ${reading.rain_condition}` : ''}
            </Text>
          </>
        ) : null}

        <View style={styles.actions}>
          {reading ? (
            <Pressable
              accessibilityRole="button"
              accessibilityLabel={`View prediction history of layer ${code}`}
              onPress={onHistory}
              style={({ pressed }) => [styles.button, styles.primary, pressed && styles.pressed]}
            >
              <Text style={[styles.buttonText, styles.primaryText]}>View history</Text>
            </Pressable>
          ) : null}
          {onAddReading ? (
            <Pressable
              accessibilityRole="button"
              accessibilityLabel={`Add manual reading for layer ${code}`}
              onPress={onAddReading}
              style={({ pressed }) => [styles.button, pressed && styles.pressed]}
            >
              <Text style={styles.buttonText}>+ Add reading</Text>
            </Pressable>
          ) : null}
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  tile: { backgroundColor: colors.surface, borderRadius: radii.lg, ...shadows.soft },
  banner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm + 4,
    backgroundColor: colors.primary,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 4,
  },
  name: { fontSize: 18, fontWeight: '800', color: colors.textOnPrimary },
  sub: { fontSize: 13, fontWeight: '600', color: '#D5EBDC' },
  risk: { alignItems: 'center', gap: 3 },
  riskLabel: { fontSize: 10, color: '#D5EBDC' },
  body: { padding: spacing.md, gap: spacing.sm + 4 },

  sensors: { flexDirection: 'row', gap: spacing.sm },
  sensor: { flex: 1, borderRadius: radii.md, padding: spacing.sm + 4, gap: 2 },
  heat: { backgroundColor: '#FDF1E4' },
  wet: { backgroundColor: '#E8F1F8' },
  sensorLabel: { fontSize: 12, fontWeight: '600', color: colors.textSecondary },
  sensorValue: { fontSize: 22, fontWeight: '800', color: colors.textPrimary },

  drying: { backgroundColor: '#EAF4ED', borderRadius: radii.md, padding: spacing.sm + 4, gap: 2 },
  dryingLabel: { fontSize: 12, fontWeight: '600', color: colors.textSecondary },
  dryingRow: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'baseline', columnGap: spacing.sm + 4 },
  hours: { fontSize: 28, fontWeight: '800', color: colors.primary },
  days: { fontSize: 16, fontWeight: '800', color: colors.primaryDark },

  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  error: { fontSize: 13, fontWeight: '600', color: colors.critical },
  empty: { alignItems: 'center', gap: spacing.xs, paddingVertical: spacing.sm },
  emptyIcon: { fontSize: 26 },

  actions: { flexDirection: 'row', gap: spacing.sm },
  button: {
    flex: 1,
    minHeight: 44,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: radii.pill,
    borderWidth: 1.5,
    borderColor: colors.primary,
    paddingHorizontal: spacing.sm,
  },
  primary: { backgroundColor: colors.primary },
  pressed: { opacity: 0.8 },
  buttonText: { fontSize: 14, fontWeight: '700', color: colors.primary },
  primaryText: { color: colors.textOnPrimary },
});
