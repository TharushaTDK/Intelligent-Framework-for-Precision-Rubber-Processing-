import { router, useFocusEffect } from 'expo-router';
import { useCallback, useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { FadeInView } from '../../components/FadeInView';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, radii, shadows, spacing, typography } from '../../constants/theme';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import { DryingTimeHighlight, type LayerEstimate } from '../../features/smokehouse/DryingHighlight';
import { DryingRecommendationsPanel } from '../../features/smokehouse/DryingRecommendations';
import { LayerDetailTile } from '../../features/smokehouse/LayerDetailTile';
import { SensorConnectionCard } from '../../features/smokehouse/SensorConnectionCard';
import { useBatchSensors } from '../../features/smokehouse/useSensorConnection';
import { AlertListenerCard } from '../../features/smokehouseAlerts/AlertListenerCard';
import { FireRiskAlertHistory, FireRiskAlertsPanel } from '../../features/smokehouseAlerts/FireRiskAlertsPanel';
import { remoteMonitoringStatus, usbStatus } from '../../features/smokehouseUsb/statusText';
import { getUsbRelay, useEsp32Usb, useUsbRelayStatus } from '../../features/smokehouseUsb/useEsp32Usb';
import {
  getSmokehouseBatch,
  getSmokehouseLatestStatus,
  SmokehouseApiError,
  updateSmokehouseBatchStatus,
} from '../../services/smokehouseApi';
import type { LayerCode, SmokehouseBatchResponse, SmokehouseLatestStatusResponse } from '../../types/smokehouse';

const LAYER_META: { code: LayerCode; label: string }[] = [
  { code: 'L1', label: 'Lower layer' },
  { code: 'L2', label: 'Middle layer' },
  { code: 'L3', label: 'Upper layer' },
];

// Re-read stored data while this screen is open (view refresh only).
const REFRESH_INTERVAL_MS = 60_000;

type LayerState =
  | { kind: 'loading' }
  | { kind: 'empty' }
  | { kind: 'error'; message: string }
  | { kind: 'ready'; data: SmokehouseLatestStatusResponse };

// The emergency step comes first.
const GUIDANCE: { icon: string; tint: string; urgent?: boolean; title: string; body: string }[] = [
  {
    icon: '🚨',
    tint: '#FDECEA',
    urgent: true,
    title: 'Fire, smoke or an alarm',
    body: "Follow your site's emergency plan, move everyone to safety and contact the local emergency services. Do not wait for the app.",
  },
  {
    icon: '👀',
    tint: '#EAF4ED',
    title: 'Routine monitoring',
    body: 'Keep your usual in-person smokehouse checks. These estimates support, and do not replace, inspection by the operator.',
  },
  {
    icon: '🔥',
    tint: '#FFF6E0',
    title: 'Experimental fire-risk result',
    body: 'Warning or Critical is a prompt to inspect the smokehouse in person and follow your site procedures. The model misses some high-risk situations, so a Normal result does not mean the smokehouse is safe.',
  },
  {
    icon: '📡',
    tint: '#E8F1F8',
    title: 'Missing or old readings',
    body: 'If readings stop or look wrong, check the smokehouse in person. Do not rely on the app while data is missing.',
  },
];

function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return `${date.toLocaleDateString(undefined, {
    day: '2-digit',
    month: 'short',
  })} · ${date.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}`;
}

/** Relative age of a reading, so old values are not mistaken for current ones. */
function formatAge(iso: string): string {
  const minutes = Math.floor((Date.now() - new Date(iso).getTime()) / 60000);
  if (!Number.isFinite(minutes) || minutes < 0) return '';
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 48) return `${hours} h ago`;
  return `${Math.floor(hours / 24)} days ago`;
}

export default function LiveBatch() {
  const { batch: openedBatch, setBatch, setSelectedLayer } = useSmokehouseFlow();
  // Refreshed copy, so the sensor status below does not stay as it was on opening.
  const [freshBatch, setFreshBatch] = useState<SmokehouseBatchResponse | null>(null);
  const batch = freshBatch && freshBatch.batch_code === openedBatch?.batch_code ? freshBatch : openedBatch;

  const [layers, setLayers] = useState<Record<LayerCode, LayerState>>({
    L1: { kind: 'loading' },
    L2: { kind: 'loading' },
    L3: { kind: 'loading' },
  });
  const [refreshing, setRefreshing] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [completing, setCompleting] = useState(false);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);

  const batchCode = batch?.batch_code;
  const sensors = useBatchSensors(
    batch && batch.status === 'active' && batch.reading_mode === 'automatic' ? batch.batch_code : null,
  );

  // Never show one batch's layer values while another batch loads.
  useEffect(() => {
    setLayers({ L1: { kind: 'loading' }, L2: { kind: 'loading' }, L3: { kind: 'loading' } });
    setActionError(null);
  }, [batchCode]);

  const load = useCallback(
    async (isRefresh = false) => {
      if (!batchCode) return;
      if (isRefresh) setRefreshing(true);
      const entries = await Promise.all(
        LAYER_META.map(async ({ code }): Promise<[LayerCode, LayerState]> => {
          try {
            return [code, { kind: 'ready', data: await getSmokehouseLatestStatus(batchCode, code) }];
          } catch (err) {
            if (err instanceof SmokehouseApiError && err.status === 404) {
              return [code, { kind: 'empty' }];
            }
            return [
              code,
              {
                kind: 'error',
                message:
                  err instanceof SmokehouseApiError ? err.message : 'Could not reach the backend.',
              },
            ];
          }
        }),
      );
      const latestBatch = await getSmokehouseBatch(batchCode).catch(() => null);
      if (latestBatch) setFreshBatch(latestBatch);
      setLayers(Object.fromEntries(entries) as Record<LayerCode, LayerState>);
      setUpdatedAt(new Date());
      setRefreshing(false);
    },
    [batchCode],
  );

  useFocusEffect(
    useCallback(() => {
      load();
      const timer = setInterval(() => load(), REFRESH_INTERVAL_MS);
      // Show a new prediction as soon as the relay has sent its reading.
      let lastSent = getUsbRelay().getStatus().lastSentAt;
      const unsubscribe = getUsbRelay().subscribe((status) => {
        if (status.lastSentAt === lastSent) return;
        lastSent = status.lastSentAt;
        if (lastSent) void load();
      });
      return () => {
        clearInterval(timer);
        unsubscribe();
      };
    }, [load]),
  );

  if (!batch) {
    return (
      <SafeAreaView style={styles.root} edges={['top']}>
        <View style={styles.emptyState}>
          <Text style={styles.emptyTitle}>No batch selected</Text>
          <Text style={styles.mutedText}>Open a running batch from the dashboard.</Text>
          <SecondaryButton label="Go to Dashboard" onPress={() => router.replace('/smokehouse')} />
        </View>
      </SafeAreaView>
    );
  }

  const isActive = batch.status === 'active';

  // Derived from the latest stored reading of each layer; the reading
  // mode chosen at batch start is not persisted by the backend schema.
  const latestSources = LAYER_META.flatMap(({ code }) => {
    const state = layers[code];
    return state.kind === 'ready' ? [state.data.latest_reading.source] : [];
  });
  // Layers whose latest stored experimental result is Warning or Critical.
  const flagged = LAYER_META.flatMap(({ code }) => {
    const state = layers[code];
    const label = state.kind === 'ready' ? state.data.latest_prediction?.fire_risk_label : undefined;
    return label === 'Warning' || label === 'Critical' ? [{ code, label }] : [];
  });
  const criticalLayers = flagged.filter((item) => item.label === 'Critical').map((item) => item.code);
  const warningLayers = flagged.filter((item) => item.label === 'Warning').map((item) => item.code);

  const estimates: LayerEstimate[] = LAYER_META.map(({ code }) => {
    const state = layers[code];
    const data = state.kind === 'ready' ? state.data : null;
    return {
      code,
      hours: data?.latest_prediction?.remaining_drying_time_hours ?? null,
      risk: data?.latest_prediction?.fire_risk_label ?? null,
      recordedAt: data?.latest_reading.recorded_at ?? null,
    };
  });

  const readingModeLabel =
    latestSources.length === 0
      ? 'No readings yet'
      : latestSources.includes('iot')
        ? latestSources.includes('manual')
          ? 'Manual + sensor'
          : 'Sensor'
        : 'Manual entry';

  function addReading(code: LayerCode) {
    setSelectedLayer(code);
    router.push('/smokehouse/reading');
  }

  // The history screen loads this batch + layer automatically.
  function viewHistory(code: LayerCode) {
    setSelectedLayer(code);
    router.push('/smokehouse/history');
  }

  async function completeBatch() {
    if (!batchCode) return;
    setActionError(null);
    setCompleting(true);
    try {
      await updateSmokehouseBatchStatus(batchCode, { status: 'completed' });
      // Stop the 10-minute USB relay for this batch (the backend has
      // released the ESP32's assignment).
      if (getUsbRelay().isActiveFor(batchCode)) await getUsbRelay().stop(null);
      setBatch(await getSmokehouseBatch(batchCode));
      router.replace('/smokehouse');
    } catch (err) {
      setActionError(
        err instanceof SmokehouseApiError ? err.message : 'Unable to complete this batch.',
      );
    } finally {
      setCompleting(false);
    }
  }

  function confirmComplete() {
    Alert.alert(
      'Complete this batch?',
      'The batch will stop accepting readings and predictions. Its history is kept.',
      [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Complete Batch', style: 'destructive', onPress: completeBatch },
      ],
    );
  }

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <Pressable accessibilityRole="button" onPress={() => router.back()} style={styles.backButton}>
        <Text style={styles.backLabel}>{'‹ Back'}</Text>
      </Pressable>

      <ScrollView
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={() => load(true)} />}
      >
        <Text style={styles.title}>{batch.batch_code}</Text>
        {updatedAt ? (
          <Text style={styles.mutedText}>
            Updated {updatedAt.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}
          </Text>
        ) : null}

        <SensorConnectionCard key={batch.batch_code} batchCode={batch.batch_code} sensors={sensors} onChanged={() => void load()} />

        {isActive ? <SecondaryButton label="Live Demo" onPress={() => router.push('/smokehouse/live')} /> : null}

        <FadeInView>
          <FireRiskAlertsPanel batchCode={batch.batch_code} />
        </FadeInView>
        <FadeInView delay={80}>
          <DryingTimeHighlight layers={estimates} active={isActive} stopped={sensors.state?.kind === 'problem'} />
        </FadeInView>
        {isActive ? (
          <FadeInView delay={160}>
            <AlertListenerCard smokehouseId={batch.smokehouse_id} />
          </FadeInView>
        ) : null}

        {isActive ? <DryingRecommendationsPanel batchCode={batch.batch_code} refreshKey={updatedAt?.getTime()} /> : null}

        <FireRiskAlertHistory batchCode={batch.batch_code} refreshKey={updatedAt?.getTime()} />

        <Text style={styles.sectionTitle}>Layer details</Text>
        {LAYER_META.map(({ code, label }) => {
          const config = batch.layers.find((item) => item.layer_code === code);
          const state = layers[code];

          const data = state.kind === 'ready' ? state.data : null;

          return (
            <LayerDetailTile
              key={code}
              code={code}
              label={label}
              sheets={config?.number_of_sheets ?? null}
              loading={state.kind === 'loading'}
              error={state.kind === 'error' ? state.message : null}
              data={data}
              recorded={data ? formatDateTime(data.latest_reading.recorded_at) : ''}
              age={data ? formatAge(data.latest_reading.recorded_at) : ''}
              onHistory={() => viewHistory(code)}
              onAddReading={isActive ? () => addReading(code) : undefined}
            />
          );
        })}

        {flagged.length > 0 ? (
          <View
            style={[
              styles.card,
              { borderColor: criticalLayers.length > 0 ? colors.critical : colors.warning },
            ]}
            accessibilityRole="summary"
          >
            <Text style={styles.cardTitle}>Experimental fire-risk result</Text>
            {criticalLayers.length > 0 ? (
              <Text style={styles.mutedText}>
                Critical on {criticalLayers.join(', ')}. Inspect the smokehouse in person now and
                follow your site&apos;s fire procedures.
              </Text>
            ) : null}
            {warningLayers.length > 0 ? (
              <Text style={styles.mutedText}>
                Warning on {warningLayers.join(', ')}. Check the smokehouse in person soon.
              </Text>
            ) : null}
            <Text style={styles.footnote}>
              This is a model estimate, not a fire alarm. It can miss real danger.
            </Text>
          </View>
        ) : null}

        <View style={styles.panel}>
          <View style={[styles.panelHeader, styles.safetyHeader]}>
            <Text style={styles.panelIcon}>🧯</Text>
            <View style={styles.flex}>
              <Text style={styles.panelTitle}>Fire-safety guidance</Text>
              <Text style={styles.panelSub}>Keep people safe first</Text>
            </View>
          </View>
          <View style={styles.panelBody}>
            {GUIDANCE.map((item) => (
              <View key={item.title} style={[styles.guidanceItem, { backgroundColor: item.tint }]}>
                <View style={styles.guidanceIcon}>
                  <Text style={styles.guidanceEmoji}>{item.icon}</Text>
                </View>
                <View style={styles.flex}>
                  <Text style={[styles.guidanceTitle, item.urgent && { color: colors.critical }]}>{item.title}</Text>
                  <Text style={styles.guidanceText}>{item.body}</Text>
                </View>
              </View>
            ))}
            <Text style={styles.footnote}>
              General guidance only. Site-specific fire procedures should be confirmed by a qualified
              fire-safety professional.
            </Text>
          </View>
        </View>

        <FadeInView delay={240}>
          <View style={styles.panel}>
            <View style={styles.panelHeader}>
              <Text style={styles.panelIcon}>📋</Text>
              <View style={styles.flex}>
                <Text style={styles.panelTitle}>Batch details</Text>
                <Text style={styles.panelSub}>{batch.batch_code}</Text>
              </View>
              <Text style={styles.statusBadge}>
                {isActive ? 'RUNNING' : batch.status === 'completed' ? 'COMPLETED' : 'CANCELLED'}
              </Text>
            </View>
            <View style={styles.detailsBody}>
              <Row label="Smokehouse" value={batch.smokehouse_id} />
              <Row label="Started" value={formatDateTime(batch.started_at)} />
              <Row label="Total sheets" value={String(batch.layers.reduce((sum, item) => sum + item.number_of_sheets, 0))} />
              {batch.reading_mode ? (
                <Row
                  label="Mode"
                  value={batch.reading_mode === 'automatic' ? 'Automatic (ESP32)' : 'Manual entry'}
                />
              ) : null}
              {batch.measurement ? (
                <Row
                  label="Volume"
                  value={`${batch.measurement.volume_m3.toFixed(2)} m³ (${
                    batch.measurement.verification_status === 'verified' ? 'verified' : 'unverified'
                  })`}
                />
              ) : null}
              <Row label="Readings" value={readingModeLabel} />
              <Row
                label="Sensors"
                value={
                  batch.monitoring_status === 'receiving_telemetry'
                    ? 'Receiving sensor readings'
                    : batch.monitoring_status === 'telemetry_stale'
                      ? 'No recent sensor readings (over 30 min)'
                      : latestSources.includes('iot')
                    ? 'Sensor readings received'
                    : batch.monitoring_status === 'awaiting_device'
                      ? 'Waiting for a device'
                      : batch.monitoring_status === 'device_assigned_unverified'
                        ? 'Device assigned — not yet verified'
                        : 'No sensor connected'
                }
              />
              {batch.reading_mode === 'automatic' ? (
                <>
                  {/* Two independent facts: server-side telemetry and the phone's USB link. */}
                  <Row
                    label="Remote monitoring"
                    value={remoteMonitoringStatus(batch.monitoring_status, batch.status).title}
                  />
                  <UsbConnectionRow />
                  <UsbRelayRows batchCode={batch.batch_code} />
                </>
              ) : null}
            </View>
          </View>
        </FadeInView>

        {actionError ? <Text style={styles.errorText}>{actionError}</Text> : null}

        {isActive ? (
          completing ? (
            <ActivityIndicator color={colors.primary} />
          ) : (
            <Pressable accessibilityRole="button" onPress={confirmComplete} style={styles.completeButton}>
              <Text style={styles.completeText}>Complete Batch</Text>
            </Pressable>
          )
        ) : null}
      </ScrollView>
    </SafeAreaView>
  );
}

/** The 10-minute USB relay for this batch (shown only while it applies). */
function UsbRelayRows({ batchCode }: { batchCode: string }) {
  const relay = useUsbRelayStatus();
  if (relay.batchCode !== batchCode) return null;
  const time = (iso: string | null) => (iso ? new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '—');
  const label =
    relay.phase === 'stopped'
      ? 'Stopped'
      : relay.phase === 'waiting_for_esp32'
        ? 'Waiting for the ESP32'
        : relay.phase === 'reading_sensors'
          ? 'Reading sensors…'
          : relay.phase === 'sending'
            ? 'Sending…'
            : 'Every 10 minutes';
  return (
    <>
      <Row label="Automatic readings" value={label} />
      {relay.phase !== 'stopped' ? <Row label="Next reading" value={time(relay.nextSampleAt)} /> : null}
      <Row label="Last sent" value={relay.lastSentAt ? `${time(relay.lastSentAt)} — ${relay.lastResult ?? ''}` : 'Not yet'} />
      <Row label="Stored / skipped" value={`${relay.storedReadings} readings / ${relay.skippedSlots} slots`} />
      {relay.lastError || relay.stopReason ? <Row label="Note" value={relay.stopReason ?? relay.lastError ?? ''} /> : null}
    </>
  );
}

/** USB link to the phone; unplugging it does not stop Wi-Fi monitoring. */
function UsbConnectionRow() {
  const { state } = useEsp32Usb();
  const usb = usbStatus(state);
  const value =
    state.phase === 'connected'
      ? 'USB Connected'
      : state.phase === 'disconnected' || state.phase === 'disconnected_after_connection'
        ? 'USB Disconnected'
        : usb.title;
  return <Row label="USB" value={value} />;
}

const ROW_ICON: Record<string, string> = {
  Smokehouse: '🏠',
  Started: '📅',
  'Total sheets': '📄',
  Mode: '⚙️',
  Volume: '📐',
  Readings: '📝',
  Sensors: '🌡️',
  'Remote monitoring': '📶',
  USB: '🔌',
  'Automatic readings': '🔄',
  'Next reading': '⏭️',
  'Last sent': '📤',
  'Stored / skipped': '💾',
};

function Row({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.row}>
      <Text style={styles.rowIcon}>{ROW_ICON[label] ?? 'ℹ️'}</Text>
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
  backLabel: { fontSize: typography.body.fontSize, fontWeight: '600', color: colors.primary },
  scrollContent: { paddingHorizontal: spacing.xl, paddingBottom: spacing.xxl, gap: spacing.md },
  title: {
    fontSize: typography.title.fontSize,
    fontWeight: typography.title.fontWeight,
    color: colors.textPrimary,
  },
  card: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.xs,
  },
  cardTitle: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  flex: { flex: 1 },
  sectionTitle: { fontSize: 20, fontWeight: '800', color: colors.textPrimary },
  panel: { backgroundColor: colors.surface, borderRadius: radii.lg, ...shadows.soft },
  panelHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm + 4,
    backgroundColor: colors.primary,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    padding: spacing.md,
  },
  safetyHeader: { backgroundColor: '#A93226' },
  panelIcon: { fontSize: 28 },
  panelTitle: { fontSize: 18, fontWeight: '800', color: colors.textOnPrimary },
  panelSub: { fontSize: 13, color: colors.textOnPrimary },
  panelBody: { padding: spacing.sm + 4, gap: spacing.sm },
  statusBadge: {
    fontSize: 11,
    fontWeight: '800',
    color: colors.primaryDark,
    backgroundColor: '#D5EBDC',
    borderRadius: radii.pill,
    paddingHorizontal: spacing.sm + 2,
    paddingVertical: 4,
    overflow: 'hidden',
  },
  guidanceItem: { flexDirection: 'row', gap: spacing.sm + 4, borderRadius: radii.md, padding: spacing.sm + 4 },
  guidanceIcon: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: colors.surface,
    alignItems: 'center',
    justifyContent: 'center',
  },
  guidanceEmoji: { fontSize: 21 },
  guidanceTitle: { fontSize: 15, fontWeight: '800', color: colors.textPrimary },
  guidanceText: { fontSize: 13, color: colors.textPrimary, lineHeight: 19, marginTop: 2 },
  detailsBody: { paddingHorizontal: spacing.md, paddingBottom: spacing.sm },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    paddingVertical: spacing.sm + 2,
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
  },
  rowIcon: { width: 26, fontSize: 16, textAlign: 'center' },
  rowLabel: { fontSize: 13, color: colors.textSecondary },
  rowValue: { flex: 1, fontSize: 14, fontWeight: '700', color: colors.textPrimary, textAlign: 'right' },
  mutedText: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  errorText: { fontSize: 13, fontWeight: '600', color: colors.critical },
  footnote: { fontSize: 11, color: colors.textSecondary, marginTop: spacing.sm },
  completeButton: {
    minHeight: 48,
    borderRadius: radii.pill,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.border,
    alignItems: 'center',
    justifyContent: 'center',
  },
  completeText: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  emptyState: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: spacing.xl,
    gap: spacing.md,
  },
  emptyTitle: {
    fontSize: typography.title.fontSize,
    fontWeight: typography.title.fontWeight,
    color: colors.textPrimary,
  },
});
