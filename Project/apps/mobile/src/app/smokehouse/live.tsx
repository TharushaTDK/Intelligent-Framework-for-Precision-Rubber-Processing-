import { router, useFocusEffect } from 'expo-router';
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { FadeInView } from '../../components/FadeInView';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, radii, shadows, spacing, typography } from '../../constants/theme';
import { RiskPill } from '../../features/smokehouse/DryingHighlight';
import { formatRemainingDays, formatRemainingDrying } from '../../features/smokehouse/dryingTime';
import { LiveDemo, type LiveLayer } from '../../features/smokehouse/liveDemo';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import { usbStatus } from '../../features/smokehouseUsb/statusText';
import { useEsp32Usb } from '../../features/smokehouseUsb/useEsp32Usb';
import { getDevice, getSmokehouseLayerHistory, previewSmokehousePrediction, SmokehouseApiError } from '../../services/smokehouseApi';
import type { SmokehouseBatchResponse } from '../../types/smokehouse';

const LAYER_NAME: Record<string, string> = { L1: 'Lower layer', L2: 'Middle layer', L3: 'Upper layer' };
const clock = (iso: string) =>
  new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

/** Live Demo: real sensors and real model predictions every 10 s, not saved. */
export default function LiveDemoScreen() {
  const { batch } = useSmokehouseFlow();
  if (!batch || batch.status !== 'active') {
    return (
      <SafeAreaView style={styles.root} edges={['top']}>
        <View style={styles.content}>
          <Text style={styles.title}>Live Demo</Text>
          <Text style={styles.muted}>Open a running batch first, then tap Live Demo.</Text>
          <SecondaryButton label="Go to running batches" onPress={() => router.replace('/smokehouse/running')} />
        </View>
      </SafeAreaView>
    );
  }
  return <LiveView key={batch.batch_code} batch={batch} />;
}

function LiveView({ batch }: { batch: SmokehouseBatchResponse }) {
  const { state: usb, controller } = useEsp32Usb();
  const demo = useMemo(
    () =>
      new LiveDemo(batch, {
        checkSensors: () => controller.checkSensors(),
        loadHistory: async (layer) =>
          (await getSmokehouseLayerHistory(batch.batch_code, layer)).items.map((item) => item.reading),
        predict: previewSmokehousePrediction,
        scheduler: {
          setTimeout: (callback, ms) => setTimeout(callback, ms),
          clearTimeout: (handle) => clearTimeout(handle as ReturnType<typeof setTimeout>),
        },
        now: Date.now,
      }),
    [batch, controller],
  );
  const live = useSyncExternalStore(demo.subscribe, demo.getState);
  const [paused, setPaused] = useState(false);
  const uid = usb.phase === 'connected' ? (usb.device?.deviceUid ?? null) : null;
  const allowed = useDeviceAllowed(uid);
  // A revoked or deleted ESP32 gives no live predictions either.
  const connected = uid !== null && allowed === true;

  // Runs only while this screen is open, the ESP32 is verified and not paused.
  useFocusEffect(
    useCallback(() => {
      if (!connected || paused) return undefined;
      demo.start();
      return () => demo.stop();
    }, [demo, connected, paused]),
  );

  const latest = live.samples[0] ?? null;
  // Old numbers are never shown as live ones.
  const current = connected ? latest : null;

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <Pressable accessibilityRole="button" onPress={() => router.back()} style={styles.back}>
        <Text style={styles.backLabel}>‹ Back</Text>
      </Pressable>
      <ScrollView contentContainerStyle={styles.content}>
        <View style={styles.hero}>
          <View style={styles.rowBetween}>
            <View style={[styles.badge, !live.running && styles.badgeOff]}>
              <Text style={styles.badgeText}>{live.running ? '● LIVE' : paused ? 'PAUSED' : 'NOT LIVE'}</Text>
            </View>
            <NextReading reading={live.reading} nextAt={live.nextAt} />
          </View>
          <Text style={styles.heroTitle}>Live Demo · {batch.batch_code}</Text>
          <Text style={styles.heroText}>
            Real sensors and the trained models, every 10 seconds. These live results are not saved.
          </Text>
          {connected ? (
            <Pressable accessibilityRole="button" onPress={() => setPaused((value) => !value)} style={styles.pause}>
              <Text style={styles.pauseText}>{paused ? 'Continue' : 'Pause'}</Text>
            </Pressable>
          ) : null}
        </View>

        {uid !== null && allowed === false ? (
          <View style={styles.notice}>
            <Text style={styles.noticeTitle}>Check your sensors!</Text>
            <Text style={styles.muted}>This ESP32 is revoked or not in your device list, so predictions have stopped.</Text>
            <SecondaryButton label="Open Devices" onPress={() => router.push('/smokehouse/devices')} />
          </View>
        ) : null}
        {uid === null ? (
          <View style={styles.notice}>
            <Text style={styles.noticeTitle}>{usbStatus(usb).title}</Text>
            <Text style={styles.muted}>{usbStatus(usb).detail} Live Demo starts by itself when the ESP32 is connected.</Text>
          </View>
        ) : null}
        {current?.problem ? (
          <View style={styles.notice}>
            <Text style={styles.noticeTitle}>No live reading</Text>
            <Text style={styles.muted}>{current.problem}</Text>
          </View>
        ) : null}
        {connected && !paused && !latest ? <Text style={styles.muted}>Waiting for the first live reading…</Text> : null}

        {current?.layers.map((layer) => <LayerCard key={layer.code} layer={layer} at={current.at} />)}

        {live.historyCount !== null && live.historyCount < 6 ? (
          <Text style={styles.muted}>
            The models have {live.historyCount} saved reading{live.historyCount === 1 ? '' : 's'} of history. They have a
            full picture after about 1 hour of 10-minute readings.
          </Text>
        ) : null}

        {live.samples.length > 0 ? (
          <View style={styles.card}>
            <Text style={styles.cardTitle}>Live history</Text>
            <Text style={styles.muted}>Last 5 minutes, only while this screen is open. Saved 10-minute records are in the batch history.</Text>
            {live.samples.map((sample) => (
              <View key={sample.at} style={styles.sample}>
                <Text style={styles.sampleTime}>{clock(sample.at)}</Text>
                <View style={styles.sampleBody}>
                  {sample.problem ? <Text style={styles.problem}>{sample.problem}</Text> : null}
                  {sample.layers.map((layer) => (
                    <Text key={layer.code} style={layer.problem ? styles.problem : styles.sampleText}>
                      <Text style={styles.bold}>{layer.code}</Text>
                      {layer.temperatureC !== null ? `  ${layer.temperatureC.toFixed(1)} °C · ${layer.humidityPct?.toFixed(1)} %` : ''}
                      {layer.hours !== null ? ` · ${formatRemainingDrying(layer.hours).text} · ${layer.risk}` : ''}
                      {layer.problem ? `  ${layer.problem}` : ''}
                    </Text>
                  ))}
                </View>
              </View>
            ))}
          </View>
        ) : null}

        <Text style={styles.muted}>Fire risk is an experimental prediction, not a fire alarm.</Text>
      </ScrollView>
    </SafeAreaView>
  );
}

/** null while unknown; false once the backend says the ESP32 is revoked or deleted. */
function useDeviceAllowed(uid: string | null): boolean | null {
  const [checked, setChecked] = useState<{ uid: string; allowed: boolean } | null>(null);
  useFocusEffect(
    useCallback(() => {
      if (!uid) return undefined;
      let open = true;
      const check = async () => {
        try {
          const { status } = await getDevice(uid);
          if (open) setChecked({ uid, allowed: status === 'active' });
        } catch (error) {
          // A network problem is not a revoked device.
          if (open && error instanceof SmokehouseApiError && error.status === 404) setChecked({ uid, allowed: false });
        }
      };
      void check();
      const timer = setInterval(() => void check(), 10_000);
      return () => {
        open = false;
        clearInterval(timer);
      };
    }, [uid]),
  );
  return checked && checked.uid === uid ? checked.allowed : null;
}

function NextReading({ reading, nextAt }: { reading: boolean; nextAt: number | null }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);
  const text = reading ? 'Reading sensors…' : nextAt !== null ? `Next in ${Math.max(0, Math.ceil((nextAt - now) / 1000))} s` : '';
  return <Text style={styles.heroText}>{text}</Text>;
}

function LayerCard({ layer, at }: { layer: LiveLayer; at: string }) {
  const drying = layer.hours !== null ? formatRemainingDrying(layer.hours) : null;
  const days = layer.hours !== null ? formatRemainingDays(layer.hours) : null;
  return (
    <View style={styles.card}>
      <View style={styles.rowBetween}>
        <Text style={styles.cardTitle}>
          {LAYER_NAME[layer.code]} · {layer.code}
        </Text>
        {layer.risk ? <RiskPill level={layer.risk} /> : null}
      </View>
      {layer.problem ? <Text style={styles.problem}>{layer.problem}</Text> : null}
      <FadeInView key={at} distance={4} style={styles.values}>
        {layer.temperatureC !== null ? (
          <View style={styles.value}>
            <Text style={styles.valueText}>{layer.temperatureC.toFixed(1)} °C</Text>
            <Text style={styles.valueText}>{layer.humidityPct?.toFixed(1)} %</Text>
            <Text style={styles.muted}>Sensor</Text>
          </View>
        ) : null}
        {drying ? (
          <View style={[styles.value, styles.prediction]}>
            <Text style={styles.hours}>{drying.text}</Text>
            {days ? <Text style={styles.days}>≈ {days}</Text> : null}
            <Text style={styles.muted}>{drying.clamped ? 'May already be dry. Check the sheets.' : 'Remaining drying'}</Text>
          </View>
        ) : null}
      </FadeInView>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  back: { alignSelf: 'flex-start', paddingHorizontal: spacing.lg, paddingTop: spacing.md, paddingBottom: spacing.sm },
  backLabel: { fontSize: typography.body.fontSize, fontWeight: '600', color: colors.primary },
  content: { paddingHorizontal: spacing.lg, paddingBottom: spacing.xxl, gap: spacing.md },
  title: { fontSize: typography.title.fontSize, fontWeight: typography.title.fontWeight, color: colors.textPrimary },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  bold: { fontWeight: '800' },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm },

  hero: { backgroundColor: colors.primary, borderRadius: radii.lg, padding: spacing.md, gap: spacing.sm },
  heroTitle: { fontSize: 22, fontWeight: '800', color: colors.textOnPrimary },
  heroText: { fontSize: 13, color: '#E6F2EA', lineHeight: 19 },
  badge: { backgroundColor: colors.critical, borderRadius: radii.pill, paddingHorizontal: spacing.sm + 4, paddingVertical: 4 },
  badgeOff: { backgroundColor: colors.textSecondary },
  badgeText: { fontSize: 12, fontWeight: '800', letterSpacing: 0.8, color: colors.textOnPrimary },
  pause: { alignSelf: 'flex-start', minHeight: 40, justifyContent: 'center', backgroundColor: colors.surface, borderRadius: radii.pill, paddingHorizontal: spacing.lg },
  pauseText: { fontSize: 14, fontWeight: '700', color: colors.primary },

  notice: { backgroundColor: '#FFF6E0', borderRadius: radii.md, padding: spacing.md, gap: 4 },
  noticeTitle: { fontSize: 15, fontWeight: '800', color: colors.textPrimary },
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, padding: spacing.md, gap: spacing.sm, ...shadows.soft },
  cardTitle: { fontSize: 16, fontWeight: '800', color: colors.textPrimary, flexShrink: 1 },
  values: { flexDirection: 'row', gap: spacing.sm },
  value: { flex: 1, backgroundColor: colors.background, borderRadius: radii.md, padding: spacing.sm + 4, justifyContent: 'center' },
  valueText: { fontSize: 18, fontWeight: '800', color: colors.textPrimary },
  prediction: { flex: 1.4, backgroundColor: '#EAF4ED' },
  hours: { fontSize: 26, fontWeight: '800', color: colors.primary },
  days: { fontSize: 14, fontWeight: '800', color: colors.primaryDark },
  problem: { fontSize: 13, fontWeight: '600', color: colors.critical, lineHeight: 19 },

  sample: { flexDirection: 'row', gap: spacing.sm, borderTopWidth: 1, borderTopColor: colors.border, paddingTop: spacing.sm },
  sampleTime: { width: 86, fontSize: 12, fontWeight: '700', color: colors.primary, lineHeight: 18 },
  sampleBody: { flex: 1 },
  sampleText: { fontSize: 12, color: colors.textPrimary, lineHeight: 18 },
});
