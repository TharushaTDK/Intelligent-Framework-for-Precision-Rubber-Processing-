import { router, useFocusEffect } from 'expo-router';
import { useCallback, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { PrimaryButton } from '../../components/PrimaryButton';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, radii, spacing, typography } from '../../constants/theme';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import { RecommendationSummary } from '../../features/smokehouse/DryingRecommendations';
import { AlertListenerCard } from '../../features/smokehouseAlerts/AlertListenerCard';
import { FireRiskAlertsPanel } from '../../features/smokehouseAlerts/FireRiskAlertsPanel';
import {
  getSmokehouseBatch,
  listDashboardBatches,
  SmokehouseApiError,
} from '../../services/smokehouseApi';
import type {
  ReadingSource,
  SmokehouseDashboardBatch,
  SmokehouseDashboardResponse,
} from '../../types/smokehouse';
import { formatRemainingDrying } from '../../features/smokehouse/dryingTime';

// Readings older than this are shown as stale for running batches.
const STALE_AFTER_MINUTES = 20;

// The dashboard re-reads stored data while it is on screen. This only
// refreshes the view; it does not collect or schedule sensor readings.
const REFRESH_INTERVAL_MS = 60_000;

function formatDateTime(iso: string | null): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return `${date.toLocaleDateString(undefined, {
    day: '2-digit',
    month: 'short',
  })} · ${date.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}`;
}

function formatDuration(startIso: string, endIso: string | null): string {
  if (!endIso) return '—';
  const ms = new Date(endIso).getTime() - new Date(startIso).getTime();
  if (!Number.isFinite(ms) || ms < 0) return '—';
  const totalMinutes = Math.round(ms / 60000);
  const hours = Math.floor(totalMinutes / 60);
  return `${hours} h ${totalMinutes % 60} min`;
}

/** Describes how readings actually arrived, from stored data only. */
function readingSourceLabel(sources: ReadingSource[]): string {
  if (sources.length === 0) return 'No readings yet';
  if (sources.includes('manual') && sources.includes('iot')) return 'Manual + sensor';
  return sources[0] === 'iot' ? 'Automatic (sensor)' : 'Manual entry';
}

function sensorStatusLabel(batch: SmokehouseDashboardBatch): string {
  if (!batch.reading_sources.includes('iot')) return 'No sensor connected';
  if (!batch.last_reading_at) return 'No recent data';
  const ageMinutes = (Date.now() - new Date(batch.last_reading_at).getTime()) / 60000;
  return ageMinutes > STALE_AFTER_MINUTES ? 'No recent data' : 'Reading received';
}

export default function SmokehouseDashboard() {
  const { setBatch, setSelectedLayer } = useSmokehouseFlow();

  const [data, setData] = useState<SmokehouseDashboardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busyBatch, setBusyBatch] = useState<string | null>(null);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);

  const load = useCallback(async (isRefresh = false) => {
    if (isRefresh) setRefreshing(true);
    setError(null);
    try {
      setData(await listDashboardBatches());
      setUpdatedAt(new Date());
    } catch (err) {
      setError(
        err instanceof SmokehouseApiError
          ? err.message
          : 'Could not reach the backend. Pull down to try again.',
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  // Refresh on focus, then periodically while the dashboard stays on screen.
  useFocusEffect(
    useCallback(() => {
      load();
      const timer = setInterval(() => load(), REFRESH_INTERVAL_MS);
      return () => clearInterval(timer);
    }, [load]),
  );

  async function openBatch(item: SmokehouseDashboardBatch) {
    setBusyBatch(item.batch_code);
    setError(null);
    try {
      const fullBatch = await getSmokehouseBatch(item.batch_code);
      setBatch(fullBatch);
      if (item.status === 'active') {
        router.push('/smokehouse/layers');
      } else {
        setSelectedLayer('L1');
        router.push('/smokehouse/history');
      }
    } catch (err) {
      setError(
        err instanceof SmokehouseApiError ? err.message : 'Unable to open this batch.',
      );
    } finally {
      setBusyBatch(null);
    }
  }

  const running = data?.batches.filter((b) => b.status === 'active') ?? [];
  const finished = data?.batches.filter((b) => b.status !== 'active') ?? [];

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <Pressable
        accessibilityRole="button"
        onPress={() => router.back()}
        style={styles.backButton}
      >
        <Text style={styles.backLabel}>{'‹ Back'}</Text>
      </Pressable>

      <ScrollView
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
        refreshControl={
          <RefreshControl refreshing={refreshing} onRefresh={() => load(true)} />
        }
      >
        <Text style={styles.title}>Smokehouse Monitoring</Text>
        <Text style={styles.subtitle}>
          Drying-time estimates and an experimental fire-risk assessment for each
          smokehouse layer.
        </Text>

        <FireRiskAlertsPanel />
        <AlertListenerCard />

        <PrimaryButton
          label="Start New Batch"
          onPress={() => router.push('/smokehouse/batch')}
        />
        <SecondaryButton label="ESP32 Devices" onPress={() => router.push('/smokehouse/devices')} />

        <View style={styles.alarmCard}>
          <Text style={styles.alarmTitle}>Fire-alarm system</Text>
          <Text style={styles.alarmStatus}>Not connected</Text>
          <Text style={styles.mutedText}>
            No independent fire-alarm hardware is linked to this app. The
            fire-risk shown below is an experimental model output, not an alarm.
            Follow your site&apos;s fire-safety procedures at all times.
          </Text>
        </View>

        {loading ? (
          <View style={styles.centerRow}>
            <ActivityIndicator color={colors.primary} />
            <Text style={styles.mutedText}>Loading batches…</Text>
          </View>
        ) : null}

        {error ? (
          <View style={styles.errorBox}>
            <Text style={styles.errorText}>
              {error}
              {data ? ' The list below may be out of date.' : ''}
            </Text>
          </View>
        ) : null}

        {data ? (
          <>
            {updatedAt ? (
              <Text style={styles.mutedText}>
                Updated{' '}
                {updatedAt.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}
                {' · refreshes every minute while open'}
              </Text>
            ) : null}

            <View style={styles.countRow}>
              <View style={styles.countBox}>
                <Text style={styles.countValue}>{data.active_count}</Text>
                <Text style={styles.countLabel}>Running</Text>
              </View>
              <View style={styles.countBox}>
                <Text style={styles.countValue}>{data.completed_count}</Text>
                <Text style={styles.countLabel}>Completed</Text>
              </View>
            </View>

            <Text style={styles.sectionTitle}>Running batches</Text>
            {running.length === 0 ? (
              <Text style={styles.mutedText}>No running batches.</Text>
            ) : (
              running.map((item) => (
                <Pressable
                  key={item.batch_code}
                  accessibilityRole="button"
                  accessibilityLabel={`Open running batch ${item.batch_code}`}
                  onPress={() => openBatch(item)}
                  style={({ pressed }) => [styles.batchCard, pressed && styles.pressed]}
                >
                  <View style={styles.batchHeader}>
                    <Text style={styles.batchCode}>{item.batch_code}</Text>
                    {busyBatch === item.batch_code ? (
                      <ActivityIndicator color={colors.primary} />
                    ) : (
                      <Text style={styles.arrow}>{'›'}</Text>
                    )}
                  </View>
                  <Row label="Smokehouse" value={item.smokehouse_id} />
                  <Row label="Started" value={formatDateTime(item.started_at)} />
                  {item.reading_mode ? (
                    <Row
                      label="Mode"
                      value={item.reading_mode === 'automatic' ? 'Automatic (ESP32)' : 'Manual'}
                    />
                  ) : null}
                  <Row label="Readings" value={readingSourceLabel(item.reading_sources)} />
                  <Row label="Sensors" value={sensorStatusLabel(item)} />
                  <Row label="Last update" value={formatDateTime(item.last_reading_at)} />
                  {item.latest_reading ? (
                    <Row
                      label={`Latest reading (${item.latest_reading.layer_code})`}
                      value={`${item.latest_reading.temperature_c.toFixed(1)} °C · ${item.latest_reading.humidity_pct.toFixed(0)} %`}
                    />
                  ) : null}
                  {item.latest_prediction ? (
                    <>
                      <Row
                        label="Est. remaining drying"
                        value={`${formatRemainingDrying(item.latest_prediction.remaining_drying_time_hours).text} (${item.latest_prediction.layer_code})`}
                      />
                      {formatRemainingDrying(item.latest_prediction.remaining_drying_time_hours).note ? (
                        <Text style={styles.mutedText}>
                          {formatRemainingDrying(item.latest_prediction.remaining_drying_time_hours).note}
                        </Text>
                      ) : null}
                      <Row
                        label="Fire-risk (experimental)"
                        value={item.latest_prediction.fire_risk_label}
                      />
                      <RecommendationSummary batchCode={item.batch_code} refreshKey={updatedAt?.getTime()} />
                    </>
                  ) : (
                    <Text style={styles.mutedText}>Collecting readings — prediction pending.</Text>
                  )}
                </Pressable>
              ))
            )}

            <Text style={styles.sectionTitle}>Completed batches</Text>
            {finished.length === 0 ? (
              <Text style={styles.mutedText}>No completed batches yet.</Text>
            ) : (
              finished.map((item) => (
                <Pressable
                  key={item.batch_code}
                  accessibilityRole="button"
                  accessibilityLabel={`Open history for batch ${item.batch_code}`}
                  onPress={() => openBatch(item)}
                  style={({ pressed }) => [styles.batchCard, pressed && styles.pressed]}
                >
                  <View style={styles.batchHeader}>
                    <Text style={styles.batchCode}>{item.batch_code}</Text>
                    <Text style={styles.statusTag}>
                      {item.status === 'completed' ? 'Completed' : 'Cancelled'}
                    </Text>
                  </View>
                  <Row label="Smokehouse" value={item.smokehouse_id} />
                  <Row label="Started" value={formatDateTime(item.started_at)} />
                  <Row label="Ended" value={formatDateTime(item.ended_at)} />
                  <Row label="Duration" value={formatDuration(item.started_at, item.ended_at)} />
                  <Row label="Stored readings" value={String(item.reading_count)} />
                </Pressable>
              ))
            )}
          </>
        ) : null}

        <SecondaryButton
          label="Find batches by smokehouse"
          onPress={() => router.push('/smokehouse/batches')}
        />
      </ScrollView>
    </SafeAreaView>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.row}>
      <Text style={styles.rowLabel}>{label}</Text>
      <Text style={styles.rowValue}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  backButton: {
    alignSelf: 'flex-start',
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
    paddingBottom: spacing.sm,
  },
  backLabel: {
    fontSize: typography.body.fontSize,
    fontWeight: '600',
    color: colors.primary,
  },
  scrollContent: {
    paddingHorizontal: spacing.xl,
    paddingBottom: spacing.xxl,
    gap: spacing.md,
  },
  title: {
    fontSize: typography.title.fontSize,
    fontWeight: typography.title.fontWeight,
    color: colors.textPrimary,
  },
  subtitle: { fontSize: 14, color: colors.textSecondary, lineHeight: 20 },
  sectionTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: colors.textPrimary,
    marginTop: spacing.sm,
  },
  mutedText: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  alarmCard: {
    backgroundColor: colors.surface,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.xs,
  },
  alarmTitle: { fontSize: 13, fontWeight: '600', color: colors.textSecondary },
  alarmStatus: { fontSize: 16, fontWeight: '700', color: colors.textPrimary },
  centerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
    paddingVertical: spacing.md,
  },
  errorBox: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.critical,
    borderRadius: radii.md,
    padding: spacing.md,
  },
  errorText: { color: colors.critical, fontSize: 13, fontWeight: '600' },
  countRow: { flexDirection: 'row', gap: spacing.sm },
  countBox: {
    flex: 1,
    backgroundColor: colors.surface,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
    paddingVertical: spacing.md,
    alignItems: 'center',
  },
  countValue: { fontSize: 22, fontWeight: '700', color: colors.textPrimary },
  countLabel: { fontSize: 12, color: colors.textSecondary },
  batchCard: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.xs,
  },
  pressed: { opacity: 0.85 },
  batchHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: spacing.xs,
  },
  batchCode: { fontSize: 16, fontWeight: '700', color: colors.textPrimary },
  arrow: { fontSize: 22, fontWeight: '700', color: colors.primary },
  statusTag: { fontSize: 12, fontWeight: '600', color: colors.textSecondary },
  row: { flexDirection: 'row', justifyContent: 'space-between', gap: spacing.md },
  rowLabel: { fontSize: 13, color: colors.textSecondary },
  rowValue: {
    fontSize: 13,
    fontWeight: '600',
    color: colors.textPrimary,
    flexShrink: 1,
    textAlign: 'right',
  },
});
