import { router, useFocusEffect } from 'expo-router';
import { useCallback, useMemo, useState } from 'react';
import { ActivityIndicator, Alert, BackHandler, Pressable, RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { FadeInView } from '../../components/FadeInView';
import { colors, radii, shadows, spacing, typography } from '../../constants/theme';
import { type CompletedSmokehouse, groupCompletedSmokehouses } from '../../features/smokehouse/completedBatches';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import {
  deleteSmokehouse,
  deleteSmokehouseBatch,
  getSmokehouseBatch,
  listDashboardBatches,
  SmokehouseApiError,
} from '../../services/smokehouseApi';
import type { SmokehouseDashboardBatch } from '../../types/smokehouse';

const day = (iso: string | null) =>
  iso ? new Date(iso).toLocaleDateString(undefined, { day: '2-digit', month: 'short', year: 'numeric' }) : '—';

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 'es'}`;

function duration(batch: SmokehouseDashboardBatch): string {
  if (!batch.ended_at) return '—';
  const hours = Math.round((new Date(batch.ended_at).getTime() - new Date(batch.started_at).getTime()) / 3_600_000);
  if (!Number.isFinite(hours) || hours < 0) return '—';
  return hours < 24 ? `${hours} h` : `${Math.floor(hours / 24)} d ${hours % 24} h`;
}

/** Smokehouses with completed batches -> tap one -> its completed batches. */
export default function CompletedBatches() {
  const { batch: openBatch, setBatch, setSelectedLayer } = useSmokehouseFlow();
  const [all, setAll] = useState<SmokehouseDashboardBatch[] | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  /** Batch code or smokehouse ID being opened or deleted. */
  const [busy, setBusy] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setAll((await listDashboardBatches()).batches);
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
    }, [load]),
  );

  const sheds = useMemo(() => groupCompletedSmokehouses(all ?? []), [all]);
  // Falls back to the list when the last batch of a smokehouse is deleted.
  const selected = sheds.find((shed) => shed.smokehouseId === selectedId) ?? null;
  const inside = selected !== null;

  // Android back: from one smokehouse to the list, then leave the screen.
  useFocusEffect(
    useCallback(() => {
      if (!inside) return undefined;
      const subscription = BackHandler.addEventListener('hardwareBackPress', () => {
        setSelectedId(null);
        return true;
      });
      return () => subscription.remove();
    }, [inside]),
  );

  async function viewHistory(code: string) {
    setBusy(code);
    setError(null);
    try {
      setBatch(await getSmokehouseBatch(code));
      setSelectedLayer('L1');
      router.push('/smokehouse/history');
    } catch (err) {
      setError(err instanceof SmokehouseApiError ? err.message : 'Unable to open batch history.');
    } finally {
      setBusy(null);
    }
  }

  async function remove(key: string, request: () => Promise<{ deleted_batches: string[] }>) {
    setBusy(key);
    setError(null);
    try {
      const { deleted_batches: gone } = await request();
      setAll((items) => items?.filter((item) => !gone.includes(item.batch_code)) ?? null);
      if (openBatch && gone.includes(openBatch.batch_code)) setBatch(null);
    } catch (err) {
      setError(err instanceof SmokehouseApiError ? err.message : 'Could not reach the backend. Check the list before trying again.');
    } finally {
      setBusy(null);
    }
  }

  function confirmDeleteBatch(item: SmokehouseDashboardBatch) {
    Alert.alert(
      `Delete batch ${item.batch_code}?`,
      `Its ${item.reading_count} readings and all their predictions will be removed from the database. This cannot be undone.`,
      [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Delete', style: 'destructive', onPress: () => void remove(item.batch_code, () => deleteSmokehouseBatch(item.batch_code)) },
      ],
    );
  }

  function confirmDeleteSmokehouse(shed: CompletedSmokehouse) {
    if (shed.running.length > 0) {
      Alert.alert('A batch is still running', `Complete ${shed.running.join(', ')} before deleting smokehouse ${shed.smokehouseId}.`);
      return;
    }
    Alert.alert(
      `Delete smokehouse ${shed.smokehouseId}?`,
      `All ${plural(shed.batches.length, 'batch')} with every reading and prediction will be removed from the database. This cannot be undone.`,
      [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Delete all', style: 'destructive', onPress: () => void remove(shed.smokehouseId, () => deleteSmokehouse(shed.smokehouseId)) },
      ],
    );
  }

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <Pressable accessibilityRole="button" onPress={() => (inside ? setSelectedId(null) : router.back())} style={styles.back}>
        <Text style={styles.backLabel}>{inside ? '‹ All smokehouses' : '‹ Back'}</Text>
      </Pressable>

      <ScrollView
        contentContainerStyle={styles.content}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={() => { setRefreshing(true); void load(); }} />}
      >
        <Text style={styles.title}>{selected ? selected.smokehouseId : 'Completed batches'}</Text>
        <Text style={styles.subtitle}>
          {selected ? `${plural(selected.batches.length, 'completed batch')} in this smokehouse.` : 'Tap a smokehouse to see its completed batches.'}
        </Text>

        {all === null && !error ? <ActivityIndicator color={colors.primary} /> : null}
        {error ? <Text style={styles.error}>{error}</Text> : null}
        {all !== null && sheds.length === 0 ? <Text style={styles.empty}>No completed batches yet.</Text> : null}

        {!selected
          ? sheds.map((shed, index) => (
              <FadeInView key={shed.smokehouseId} delay={Math.min(index, 5) * 60}>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel={`Open completed batches of smokehouse ${shed.smokehouseId}`}
                  onPress={() => setSelectedId(shed.smokehouseId)}
                  style={({ pressed }) => [styles.card, styles.shed, pressed && styles.pressed]}
                >
                  <View style={styles.shedIcon}>
                    <Text style={styles.shedEmoji}>🏠</Text>
                  </View>
                  <View style={styles.shedText}>
                    <Text style={styles.cardTitle}>{shed.smokehouseId}</Text>
                    <Text style={styles.count}>{plural(shed.batches.length, 'completed batch')}</Text>
                    <Text style={styles.muted}>Last finished {day(shed.lastEndedAt)}</Text>
                  </View>
                  <Text style={styles.arrow}>›</Text>
                </Pressable>
              </FadeInView>
            ))
          : null}

        {selected?.batches.map((item, index) => (
          <FadeInView key={item.batch_code} delay={Math.min(index, 5) * 60} style={styles.card}>
            <View style={styles.rowBetween}>
              <Text style={styles.cardTitle}>{item.batch_code}</Text>
              <Text style={styles.badge}>{item.status === 'completed' ? '✓ Completed' : 'Cancelled'}</Text>
            </View>
            <Text style={styles.muted}>
              {day(item.started_at)} → {day(item.ended_at)}
            </Text>
            <Text style={styles.muted}>
              Took {duration(item)} · {item.total_sheets} sheets · {item.reading_count} readings
            </Text>
            {busy === item.batch_code ? (
              <ActivityIndicator color={colors.primary} style={styles.actions} />
            ) : (
              <View style={styles.actions}>
                <Pressable
                  accessibilityRole="button"
                  disabled={busy !== null}
                  onPress={() => void viewHistory(item.batch_code)}
                  style={({ pressed }) => [styles.button, styles.view, pressed && styles.pressed]}
                >
                  <Text style={styles.viewText}>View history</Text>
                </Pressable>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel={`Delete batch ${item.batch_code}`}
                  disabled={busy !== null}
                  onPress={() => confirmDeleteBatch(item)}
                  style={({ pressed }) => [styles.button, styles.delete, pressed && styles.pressed]}
                >
                  <Text style={styles.deleteText}>Delete</Text>
                </Pressable>
              </View>
            )}
          </FadeInView>
        ))}

        {selected ? (
          busy === selected.smokehouseId ? (
            <ActivityIndicator color={colors.critical} />
          ) : (
            <Pressable
              accessibilityRole="button"
              disabled={busy !== null}
              onPress={() => confirmDeleteSmokehouse(selected)}
              style={({ pressed }) => [styles.button, styles.delete, styles.deleteShed, pressed && styles.pressed]}
            >
              <Text style={styles.deleteText}>Delete this smokehouse</Text>
            </Pressable>
          )
        ) : null}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  back: { alignSelf: 'flex-start', paddingHorizontal: spacing.lg, paddingTop: spacing.md, paddingBottom: spacing.sm },
  backLabel: { fontSize: typography.body.fontSize, fontWeight: '600', color: colors.primary },
  content: { paddingHorizontal: spacing.lg, paddingBottom: spacing.xxl, gap: spacing.md },
  title: { fontSize: typography.title.fontSize, fontWeight: typography.title.fontWeight, color: colors.textPrimary },
  subtitle: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  error: { fontSize: 13, color: colors.critical, fontWeight: '600' },
  empty: { fontSize: 14, color: colors.textSecondary, textAlign: 'center', paddingVertical: spacing.lg },
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, padding: spacing.md, gap: spacing.xs, ...shadows.soft },
  pressed: { opacity: 0.8 },
  shed: { flexDirection: 'row', alignItems: 'center', gap: spacing.md },
  shedIcon: { width: 56, height: 56, borderRadius: radii.md, backgroundColor: '#EAF4ED', alignItems: 'center', justifyContent: 'center' },
  shedEmoji: { fontSize: 28 },
  shedText: { flex: 1, gap: 2 },
  cardTitle: { fontSize: 17, fontWeight: '800', color: colors.textPrimary, flexShrink: 1 },
  count: { fontSize: 14, fontWeight: '700', color: colors.primary },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  arrow: { fontSize: 28, fontWeight: '700', color: colors.primary },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm },
  badge: { fontSize: 11, fontWeight: '800', color: colors.primaryDark, backgroundColor: '#D5EBDC', borderRadius: radii.pill, paddingHorizontal: spacing.sm, paddingVertical: 3, overflow: 'hidden' },
  actions: { flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm },
  button: { minHeight: 44, borderRadius: radii.pill, alignItems: 'center', justifyContent: 'center', paddingHorizontal: spacing.md },
  view: { flex: 1, backgroundColor: colors.primary },
  viewText: { fontSize: 14, fontWeight: '700', color: colors.textOnPrimary },
  delete: { borderWidth: 1.5, borderColor: colors.critical, backgroundColor: colors.surface },
  deleteText: { fontSize: 14, fontWeight: '700', color: colors.critical },
  deleteShed: { marginTop: spacing.sm },
});
