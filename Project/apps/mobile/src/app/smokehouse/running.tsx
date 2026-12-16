import { router, useFocusEffect } from 'expo-router';
import { useCallback, useState } from 'react';
import { ActivityIndicator, Pressable, RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { PrimaryButton } from '../../components/PrimaryButton';
import { colors, radii, spacing, typography } from '../../constants/theme';
import { BatchEstimate } from '../../features/smokehouse/DryingHighlight';
import { RecommendationSummary } from '../../features/smokehouse/DryingRecommendations';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import { getSmokehouseBatch, listDashboardBatches, SmokehouseApiError } from '../../services/smokehouseApi';
import type { SmokehouseDashboardBatch } from '../../types/smokehouse';

const REFRESH_MS = 60_000;
const when = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—';

/** All running batches, one tap to open (no smokehouse ID to type). */
export default function RunningBatchesScreen() {
  const { setBatch } = useSmokehouseFlow();
  const [batches, setBatches] = useState<SmokehouseDashboardBatch[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);

  const load = useCallback(async () => {
    try {
      const data = await listDashboardBatches();
      setBatches(data.batches.filter((item) => item.status === 'active'));
      setUpdatedAt(new Date());
      setError(null);
    } catch (err) {
      setError(err instanceof SmokehouseApiError ? err.message : 'Could not reach the backend. Pull down to try again.');
    } finally {
      setRefreshing(false);
    }
  }, []);

  useFocusEffect(
    useCallback(() => {
      void load();
      const timer = setInterval(() => void load(), REFRESH_MS);
      return () => clearInterval(timer);
    }, [load]),
  );

  async function open(item: SmokehouseDashboardBatch) {
    setBusy(item.batch_code);
    try {
      setBatch(await getSmokehouseBatch(item.batch_code));
      router.push('/smokehouse/layers');
    } catch (err) {
      setError(err instanceof SmokehouseApiError ? err.message : 'Unable to open this batch.');
    } finally {
      setBusy(null);
    }
  }

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <ScrollView
        contentContainerStyle={styles.content}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={() => { setRefreshing(true); void load(); }} />}
      >
        <Text style={styles.title}>Running batches</Text>
        <Text style={styles.subtitle}>Tap a batch to see each layer, predictions, alerts and recommendations.</Text>

        {batches === null && !error ? <ActivityIndicator color={colors.primary} /> : null}
        {error ? <Text style={styles.error}>{error}</Text> : null}

        {batches?.length === 0 ? (
          <View style={styles.card}>
            <Text style={styles.cardTitle}>No batch is running</Text>
            <Text style={styles.muted}>Start a new batch to begin monitoring a smokehouse.</Text>
            <PrimaryButton label="Start New Batch" onPress={() => router.navigate('/smokehouse/batch')} />
          </View>
        ) : null}

        {batches?.map((item) => (
          <Pressable
            key={item.batch_code}
            accessibilityRole="button"
            accessibilityLabel={`Open running batch ${item.batch_code}`}
            onPress={() => void open(item)}
            style={({ pressed }) => [styles.card, pressed && { opacity: 0.85 }]}
          >
            <View style={styles.rowBetween}>
              <Text style={styles.cardTitle}>{item.batch_code}</Text>
              <Text style={styles.badge}>{busy === item.batch_code ? 'Opening…' : 'RUNNING'}</Text>
            </View>
            <Text style={styles.muted}>
              {item.smokehouse_id} · {item.reading_mode === 'automatic' ? 'Automatic (ESP32)' : 'Manual readings'} · started {when(item.started_at)}
            </Text>
            {item.latest_reading ? (
              <Text style={styles.value}>
                {item.latest_reading.layer_code}: {item.latest_reading.temperature_c.toFixed(1)} °C · {item.latest_reading.humidity_pct.toFixed(0)} %
              </Text>
            ) : (
              <Text style={styles.muted}>No readings yet.</Text>
            )}
            {item.latest_prediction ? (
              <BatchEstimate
                layerCode={item.latest_prediction.layer_code}
                hours={item.latest_prediction.remaining_drying_time_hours}
                risk={item.latest_prediction.fire_risk_label}
              />
            ) : null}
            <Text style={styles.muted}>Last reading: {when(item.last_reading_at)}</Text>
            <RecommendationSummary batchCode={item.batch_code} refreshKey={updatedAt?.getTime()} />
          </Pressable>
        ))}

        <Pressable accessibilityRole="button" onPress={() => router.push('/smokehouse/batches')}>
          <Text style={styles.link}>Completed batches and search by smokehouse ›</Text>
        </Pressable>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  content: { paddingHorizontal: spacing.xl, paddingTop: spacing.lg, paddingBottom: spacing.xl, gap: spacing.md },
  title: { fontSize: typography.title.fontSize, fontWeight: typography.title.fontWeight, color: colors.textPrimary },
  subtitle: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, borderWidth: 1, borderColor: colors.border, padding: spacing.md, gap: spacing.xs },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm },
  cardTitle: { fontSize: 16, fontWeight: '800', color: colors.textPrimary, flexShrink: 1 },
  badge: { fontSize: 11, fontWeight: '800', color: colors.surface, backgroundColor: colors.success, borderRadius: radii.pill, paddingHorizontal: spacing.sm, paddingVertical: 3, overflow: 'hidden' },
  value: { fontSize: 13, fontWeight: '600', color: colors.textPrimary },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600' },
  link: { fontSize: 13, fontWeight: '700', color: colors.primary, paddingVertical: spacing.sm },
});
