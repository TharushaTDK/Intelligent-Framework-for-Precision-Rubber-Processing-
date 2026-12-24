import AsyncStorage from '@react-native-async-storage/async-storage';
import { router, useFocusEffect } from 'expo-router';
import { useCallback, useState } from 'react';
import { Alert, Pressable, RefreshControl, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { PrimaryButton } from '../../components/PrimaryButton';
import { colors, radii, spacing, typography } from '../../constants/theme';
import {
  connectionTestOutcome,
  describeDevice,
  runUsbSwitch,
  runWifiSetup,
  sensorSummary,
  STEP_LABEL,
  type SetupResult,
  WIFI_SETUP_KEY,
} from '../../features/smokehouse/deviceConnection';
import { AddDevicePanel } from '../../features/smokehouse/AddDevicePanel';
import { NO_SMOKEHOUSE_YET, type SensorCheck, smokehouseLabel } from '../../features/smokehouse/deviceChoice';
import { checkUsbSensors } from '../../features/smokehouse/reconnectSensors';
import { useSensorCheck } from '../../features/smokehouse/useSensorCheck';
import { connectSensors, reconnectDeps, refreshAlerts } from '../../features/smokehouse/useSensorConnection';
import { getEsp32Controller, getUsbRelay, useEsp32Usb } from '../../features/smokehouseUsb/useEsp32Usb';
import { deleteDevice, enrollDevice, listDashboardBatches, listDevices, revokeDevice, rotateDeviceCredential, SmokehouseApiError } from '../../services/smokehouseApi';
import type { DeviceStatus, SmokehouseDashboardBatch } from '../../types/smokehouse';

const toneColor = { ok: colors.success, pending: colors.warning, problem: colors.critical, idle: colors.textSecondary };
const time = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—';
const apiMessage = (error: unknown) =>
  error instanceof SmokehouseApiError ? error.message : 'The backend could not be reached. Try again.';

export default function DevicesScreen() {
  const [devices, setDevices] = useState<DeviceStatus[] | null>(null);
  const sensors = useSensorCheck(devices);
  const usb = sensors.usb;
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [batches, setBatches] = useState<SmokehouseDashboardBatch[]>([]);

  const load = useCallback(async () => {
    try {
      const [list, dashboard] = await Promise.all([listDevices(), listDashboardBatches()]);
      setDevices(list.devices);
      setBatches(dashboard.batches.filter((item) => item.status === 'active' && item.reading_mode === 'automatic'));
      setError(null);
    } catch (e) {
      setError(apiMessage(e));
    } finally {
      setRefreshing(false);
    }
  }, []);

  useFocusEffect(
    useCallback(() => {
      void load();
      const timer = setInterval(() => void load(), 30_000);
      return () => clearInterval(timer);
    }, [load]),
  );

  const usbDevice = usb.phase === 'connected' ? usb.device : null;
  const usbRegistered = usbDevice ? devices?.find((d) => d.device_uid === usbDevice.deviceUid) : undefined;

  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <Pressable accessibilityRole="button" onPress={() => router.back()} style={styles.backButton}>
        <Text style={styles.backLabel}>{'‹ Back'}</Text>
      </Pressable>
      <ScrollView
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={() => { setRefreshing(true); void load(); }} />}
      >
        <Text style={styles.title}>Your devices</Text>
        <Text style={styles.subtitle}>
          Add your device here first. Then choose it when you start a new batch.
        </Text>
        {usbDevice && devices && !usbRegistered && !adding ? (
          <Text style={styles.notice}>A new device is plugged in. Tap “+ Add device” to save it.</Text>
        ) : null}

        {adding ? (
          <AddDevicePanel
            devices={devices ?? []}
            sensors={sensors}
            onClose={() => setAdding(false)}
            onDone={(message) => {
              setAdding(false);
              setNotice(message);
              void load();
            }}
          />
        ) : (
          <PrimaryButton label="+ Add device" onPress={() => { setNotice(null); setAdding(true); }} />
        )}
        {notice ? <Text style={styles.notice}>{notice}</Text> : null}

        {error ? <Text style={styles.error}>{error}</Text> : null}
        {devices && devices.length === 0 ? <Text style={styles.muted}>No devices yet. Tap “+ Add device” to add your first one.</Text> : null}
        {devices?.map((device) => (
          <DeviceCard
            key={device.device_uid}
            device={device}
            batches={batches}
            check={sensors.check}
            onChanged={load}
            onDeleted={(message) => setNotice(message)}
          />
        ))}
      </ScrollView>
    </SafeAreaView>
  );
}

interface DeviceCardProps {
  device: DeviceStatus;
  /** Running automatic batches. */
  batches: SmokehouseDashboardBatch[];
  /** Sensors of the device that is plugged in now. */
  check: SensorCheck;
  onChanged: () => Promise<void>;
  onDeleted: (message: string) => void;
}

function DeviceCard({ device, batches, check, onChanged, onDeleted }: DeviceCardProps) {
  const { state: usb } = useEsp32Usb();
  const [choosing, setChoosing] = useState(false);
  const [wifiForm, setWifiForm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; message: string; steps?: SetupResult } | null>(null);
  const [ssid, setSsid] = useState('');
  const [password, setPassword] = useState('');
  const [serverUrl, setServerUrl] = useState('');
  const [caPem, setCaPem] = useState('');
  const [sensorCheck, setSensorCheck] = useState<string | null>(null);
  const linked = usb.phase === 'connected' && usb.device?.deviceUid === device.device_uid;
  const active = device.status === 'active';
  const runningBatch = device.assigned_batch_status === 'active' ? device.assigned_batch_code : null;

  // Without a batch the server has no readings yet: show the live sensor check.
  const view = describeDevice(device);
  const live = linked && active && !runningBatch;
  const statusTone = live ? (check.kind === 'ok' ? 'ok' : check.kind === 'checking' ? 'pending' : 'problem') : view.tone;

  const [pickBatch, setPickBatch] = useState(false);

  /** Back to the batch it last fed; asks only when that batch is not known. */
  async function reconnect(chosenBatch?: string) {
    const target = chosenBatch ?? runningBatch ?? device.reconnect_batch_code ?? null;
    setResult(null);
    if (!target && batches.length > 0) return setPickBatch(true);
    setPickBatch(false);
    setBusy(true);
    try {
      setResult(target ? await connectSensors(device, target) : await reactivate());
    } finally {
      setBusy(false);
      await onChanged();
    }
  }

  /** No running batch: only check the sensors and make the device usable again. */
  async function reactivate() {
    const ready = await checkUsbSensors(reconnectDeps, device.device_uid);
    if (!ready.ok) return ready;
    try {
      if (!active) await enrollDevice({ smokehouse_id: device.smokehouse_id ?? NO_SMOKEHOUSE_YET, device_uid: device.device_uid });
    } catch (e) {
      return { ok: false, message: apiMessage(e) };
    }
    return { ok: true, message: `Sensors are connected.${ready.message} Start an automatic batch to get predictions.` };
  }

  async function stopReadings(reason: string) {
    if (getUsbRelay().isActiveForDevice(device.device_uid)) await getUsbRelay().stop(reason);
  }

  function confirmDelete() {
    Alert.alert(
      'Delete this ESP32?',
      `${device.device_uid} is removed from the app and the database.${runningBatch ? ` Predictions of ${runningBatch} stop until you connect another ESP32.` : ''} Saved readings and predictions are kept.`,
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Delete',
          style: 'destructive',
          onPress: async () => {
            try {
              await deleteDevice(device.device_uid);
              await stopReadings('The ESP32 was deleted.');
              onDeleted(`ESP32 ${device.device_uid} deleted.`);
              refreshAlerts();
            } catch (e) {
              setResult({ ok: false, message: apiMessage(e) });
            }
            await onChanged();
          },
        },
      ],
    );
  }

  async function switchToUsb() {
    if (runningBatch && !linked) {
      setResult({ ok: false, message: `Connect this ESP32 by USB first: batch ${runningBatch} would otherwise stop receiving readings.` });
      return;
    }
    setBusy(true);
    const outcome = await runUsbSwitch({
      issueCredential: async (method) => (await rotateDeviceCredential(device.device_uid, method)).token,
      startUsbRelay: async (token) => {
        if (!runningBatch || !usb.device) return 'no_running_batch';
        await getUsbRelay().start({ batchCode: runningBatch, deviceUid: device.device_uid, token, firmwareVersion: usb.device.firmwareVersion });
        return 'started';
      },
    });
    setResult(outcome);
    setBusy(false);
    setChoosing(false);
    await onChanged();
  }

  async function setupWifi() {
    setBusy(true);
    const controller = getEsp32Controller();
    const outcome = await runWifiSetup(
      {
        setWifi: async (s, p) => toOutcome(await controller.setWifi(s, p)),
        setServer: async (u, c) => toOutcome(await controller.setServer(u, c)),
        issueCredential: async (method) => (await rotateDeviceCredential(device.device_uid, method)).token,
        setToken: async (token) => toOutcome(await controller.setToken(token)),
        testConnection: async () => {
          const test = await controller.testConnection();
          return test.ok ? connectionTestOutcome(test.value) : { ok: false, message: test.message };
        },
        exitProvisioning: async () => toOutcome(await controller.exitProvisioning()),
        stopUsbRelay: async () => {
          if (runningBatch && getUsbRelay().isActiveFor(runningBatch)) await getUsbRelay().stop(null);
        },
      },
      { ssid, password, serverUrl: serverUrl.trim(), caPem: caPem.trim() },
    );
    setPassword('');
    if (outcome.ok) {
      const saved = JSON.parse((await AsyncStorage.getItem(WIFI_SETUP_KEY)) ?? '{}') as Record<string, string>;
      await AsyncStorage.setItem(WIFI_SETUP_KEY, JSON.stringify({ ...saved, [device.device_uid]: new Date().toISOString() }));
      setWifiForm(false);
      setChoosing(false);
    }
    setResult({ ok: outcome.ok, message: outcome.message, steps: outcome });
    setBusy(false);
    await onChanged();
  }

  async function checkSensors() {
    const report = await getEsp32Controller().checkSensors();
    setSensorCheck(
      report.ok
        ? report.value.sensors.map((s) => `${s.layerCode} ${s.status === 'ok' ? `OK ${s.temperatureC?.toFixed(1)} °C / ${s.humidityPct?.toFixed(1)} %` : s.status}`).join(' · ')
        : report.message,
    );
  }

  function confirmRevoke() {
    Alert.alert('Revoke this ESP32?', `It stops sending readings${runningBatch ? ` and predictions of ${runningBatch} stop` : ''}. Saved readings are kept. You can use Reconnect Sensors later.`, [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Revoke',
        style: 'destructive',
        onPress: async () => {
          try {
            await revokeDevice(device.device_uid);
            await stopReadings('The ESP32 was revoked.');
            refreshAlerts();
          } catch (e) {
            setResult({ ok: false, message: apiMessage(e) });
          }
          await onChanged();
        },
      },
    ]);
  }

  return (
    <View style={styles.card}>
      <View style={styles.rowBetween}>
        <Text style={styles.cardTitle}>{device.device_uid}</Text>
        <Text style={[styles.status, { color: toneColor[statusTone] }]}>{live ? check.title : view.connectionLabel}</Text>
      </View>
      <Text style={styles.muted}>{live ? check.detail : view.explanation}</Text>
      <Row label="Smokehouse" value={smokehouseLabel(device.smokehouse_id)} />
      <Row label="Active connection method" value={view.methodLabel} />
      <Row label="Monitoring batch" value={device.assigned_batch_code ? `${device.assigned_batch_code}${runningBatch ? ' (running)' : ''}` : 'None'} />
      <Row label="Last successful reading" value={time(device.last_reading_at)} />
      <Row label="Next expected reading" value={device.next_expected_reading_at ? time(device.next_expected_reading_at) : '—'} />
      <Text style={styles.muted}>Sensors (from received readings): {sensorSummary(device)}</Text>
      {linked ? (
        <Pressable accessibilityRole="button" style={styles.chip} onPress={() => void checkSensors()}>
          <Text style={styles.chipText}>Check sensors now over USB</Text>
        </Pressable>
      ) : null}
      {sensorCheck ? <Text style={styles.muted}>USB sensor check: {sensorCheck}</Text> : null}

      {!choosing ? (
        <View style={styles.actions}>
          <Pressable accessibilityRole="button" style={styles.primarySmall} disabled={busy} onPress={() => void reconnect()}>
            <Text style={styles.primarySmallText}>{busy ? 'Connecting…' : 'Reconnect Sensors'}</Text>
          </Pressable>
          {active ? (
            <Pressable accessibilityRole="button" style={styles.chip} disabled={busy} onPress={() => { setResult(null); setChoosing(true); }}>
              <Text style={styles.chipText}>Connection method</Text>
            </Pressable>
          ) : null}
          {active ? (
            <Pressable accessibilityRole="button" style={styles.dangerSmall} disabled={busy} onPress={confirmRevoke}>
              <Text style={styles.dangerSmallText}>Revoke</Text>
            </Pressable>
          ) : null}
          <Pressable accessibilityRole="button" style={styles.dangerSmall} disabled={busy} onPress={confirmDelete}>
            <Text style={styles.dangerSmallText}>Delete</Text>
          </Pressable>
        </View>
      ) : null}

      {pickBatch ? (
        <View style={styles.choice}>
          <Text style={styles.rowTitle}>Which running batch should it work with?</Text>
          <View style={styles.actions}>
            {batches.map((item) => (
              <Pressable key={item.batch_code} accessibilityRole="button" style={styles.chip} onPress={() => void reconnect(item.batch_code)}>
                <Text style={styles.chipText}>{item.batch_code}</Text>
              </Pressable>
            ))}
          </View>
          <Pressable accessibilityRole="button" onPress={() => setPickBatch(false)}>
            <Text style={styles.link}>Cancel</Text>
          </Pressable>
        </View>
      ) : null}

      {choosing ? (
        <View style={styles.choice}>
          <Text style={styles.rowTitle}>Choose Your ESP32 Connection Method</Text>
          <Pressable accessibilityRole="button" style={styles.option} disabled={busy} onPress={() => void switchToUsb()}>
            <Text style={styles.optionTitle}>Connect via USB</Text>
            <Text style={styles.muted}>
              The phone (or laptop bridge + emulator) reads the sensors every 10 minutes. No Wi-Fi needed, but the phone
              or laptop and this app must keep running. Switching here turns off the ESP32's own Wi-Fi sending.
            </Text>
          </Pressable>
          <Pressable accessibilityRole="button" style={styles.option} disabled={busy} onPress={() => setWifiForm(true)}>
            <Text style={styles.optionTitle}>Connect via Wi-Fi</Text>
            <Text style={styles.muted}>
              The ESP32 sends readings itself over HTTPS every 10 minutes, also when this app is closed. Set up once over
              USB{linked ? '' : ' (connect it by USB first)'}.
            </Text>
          </Pressable>
          {wifiForm ? (
            <View style={{ gap: spacing.xs }}>
              {!linked ? <Text style={styles.error}>Connect this ESP32 by USB to send it the Wi-Fi settings.</Text> : null}
              <TextInput value={ssid} onChangeText={setSsid} placeholder="Wi-Fi network name" autoCapitalize="none" style={styles.input} />
              <TextInput value={password} onChangeText={setPassword} placeholder="Wi-Fi password" secureTextEntry autoCapitalize="none" style={styles.input} />
              <TextInput value={serverUrl} onChangeText={setServerUrl} placeholder="https://your-backend:8443" autoCapitalize="none" keyboardType="url" style={styles.input} />
              <TextInput value={caPem} onChangeText={setCaPem} placeholder="Backend CA certificate (PEM)" autoCapitalize="none" multiline style={[styles.input, { minHeight: 80 }]} />
              <PrimaryButton label={busy ? 'Setting up…' : 'Set up Wi-Fi monitoring'} onPress={() => (busy || !linked ? undefined : void setupWifi())} />
            </View>
          ) : null}
          <Pressable accessibilityRole="button" onPress={() => { setChoosing(false); setWifiForm(false); }}>
            <Text style={styles.link}>Cancel</Text>
          </Pressable>
        </View>
      ) : null}

      {result ? (
        <View style={{ gap: 2 }}>
          {result.steps
            ? (Object.keys(STEP_LABEL) as (keyof typeof STEP_LABEL)[]).map((step) => (
                <Text key={step} style={styles.muted}>
                  {result.steps?.completed.includes(step) ? '✓' : result.steps?.failedStep === step ? '✗' : '·'} {STEP_LABEL[step]}
                </Text>
              ))
            : null}
          <Text style={result.ok ? styles.ok : styles.error}>{result.message}</Text>
        </View>
      ) : null}
    </View>
  );
}

function toOutcome(result: { ok: true } | { ok: false; message: string }) {
  return result.ok ? { ok: true } : { ok: false, message: result.message };
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.rowBetween}>
      <Text style={styles.muted}>{label}</Text>
      <Text style={styles.value}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.background },
  backButton: { alignSelf: 'flex-start', paddingHorizontal: spacing.lg, paddingTop: spacing.md, paddingBottom: spacing.sm },
  backLabel: { fontSize: typography.body.fontSize, fontWeight: '600', color: colors.primary },
  content: { paddingHorizontal: spacing.xl, paddingBottom: spacing.xxl, gap: spacing.md },
  title: { fontSize: typography.title.fontSize, fontWeight: typography.title.fontWeight, color: colors.textPrimary },
  subtitle: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, borderWidth: 1, borderColor: colors.border, padding: spacing.md, gap: spacing.sm },
  cardTitle: { fontSize: 15, fontWeight: '700', color: colors.textPrimary, flexShrink: 1 },
  rowBetween: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: spacing.sm },
  rowTitle: { fontSize: 13, fontWeight: '700', color: colors.textPrimary },
  status: { fontSize: 13, fontWeight: '800', textAlign: 'right', flexShrink: 1 },
  value: { fontSize: 13, fontWeight: '600', color: colors.textPrimary, flexShrink: 1, textAlign: 'right' },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  notice: { fontSize: 12, color: colors.primary, fontWeight: '600', lineHeight: 18 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600', lineHeight: 18 },
  ok: { fontSize: 12, color: colors.success, fontWeight: '600', lineHeight: 18 },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  chip: { alignSelf: 'flex-start', borderWidth: 1.5, borderColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 8 },
  chipText: { fontSize: 12, fontWeight: '700', color: colors.primary },
  primarySmall: { backgroundColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 8 },
  primarySmallText: { fontSize: 12, fontWeight: '700', color: colors.surface },
  dangerSmall: { borderWidth: 1.5, borderColor: colors.critical, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 8 },
  dangerSmallText: { fontSize: 12, fontWeight: '700', color: colors.critical },
  choice: { gap: spacing.sm, borderTopWidth: 1, borderTopColor: colors.border, paddingTop: spacing.sm },
  option: { borderWidth: 1, borderColor: colors.border, borderRadius: radii.md, padding: spacing.sm, gap: 2 },
  optionTitle: { fontSize: 14, fontWeight: '700', color: colors.primary },
  input: { borderWidth: 1, borderColor: colors.border, borderRadius: radii.md, paddingHorizontal: spacing.md, paddingVertical: 10, fontSize: 14, color: colors.textPrimary, backgroundColor: colors.background },
  link: { fontSize: 12, fontWeight: '700', color: colors.primary, paddingVertical: 4 },
});
