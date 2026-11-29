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
import { getEsp32Controller, getUsbRelay, useEsp32Usb } from '../../features/smokehouseUsb/useEsp32Usb';
import { enrollDevice, listDevices, revokeDevice, rotateDeviceCredential, SmokehouseApiError } from '../../services/smokehouseApi';
import type { DeviceStatus } from '../../types/smokehouse';

const toneColor = { ok: colors.success, pending: colors.warning, problem: colors.critical, idle: colors.textSecondary };
const time = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—';
const apiMessage = (error: unknown) =>
  error instanceof SmokehouseApiError ? error.message : 'The backend could not be reached. Try again.';

export default function DevicesScreen() {
  const { state: usb } = useEsp32Usb();
  const [devices, setDevices] = useState<DeviceStatus[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [registerId, setRegisterId] = useState('');

  const load = useCallback(async () => {
    try {
      setDevices((await listDevices()).devices);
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

  async function register(smokehouseId: string) {
    if (!usbDevice) return;
    setNotice(null);
    if (!smokehouseId.trim()) {
      setNotice('Enter the Smokehouse ID first (exactly as used for your batches).');
      return;
    }
    try {
      await enrollDevice({
        smokehouse_id: smokehouseId,
        device_uid: usbDevice.deviceUid,
        ...(usbDevice.board ? { hardware_model: usbDevice.board } : {}),
        firmware_version: usbDevice.firmwareVersion,
      });
      setNotice(`ESP32 ${usbDevice.deviceUid} registered to ${smokehouseId}. Choose its connection method below.`);
      await load();
    } catch (e) {
      setNotice(apiMessage(e));
    }
  }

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
        <Text style={styles.title}>ESP32 devices</Text>
        <Text style={styles.subtitle}>
          Register your ESP32 and choose how it sends readings: over USB (phone or laptop bridge) or by itself over
          Wi-Fi. Readings, predictions, alerts and recommendations work the same way for both.
        </Text>

        <View style={styles.card}>
          <Text style={styles.cardTitle}>USB link</Text>
          <Text style={styles.muted}>
            {usbDevice
              ? `ESP32 ${usbDevice.deviceUid} is connected over ${usb.connectionKind === 'windows_bridge' ? 'the laptop USB bridge' : 'USB'} (firmware ${usbDevice.firmwareVersion}).`
              : 'No ESP32 connected over USB right now. This is only the USB cable/bridge link, not whether readings arrive.'}
          </Text>
          {usbDevice && devices && !usbRegistered ? (
            <>
              <Text style={styles.rowTitle}>Register this ESP32 to a smokehouse</Text>
              <TextInput
                value={registerId}
                onChangeText={setRegisterId}
                placeholder="Smokehouse ID, e.g. SH01"
                autoCapitalize="none"
                autoCorrect={false}
                style={styles.input}
              />
              <PrimaryButton label="Register this ESP32" onPress={() => void register(registerId.trim())} />
            </>
          ) : null}
          {notice ? <Text style={styles.notice}>{notice}</Text> : null}
        </View>

        {error ? <Text style={styles.error}>{error}</Text> : null}
        {devices && devices.length === 0 ? <Text style={styles.muted}>No registered devices yet. Connect your ESP32 by USB to register it.</Text> : null}
        {devices?.map((device) => (
          <DeviceCard key={device.device_uid} device={device} onChanged={load} />
        ))}
      </ScrollView>
    </SafeAreaView>
  );
}

function DeviceCard({ device, onChanged }: { device: DeviceStatus; onChanged: () => Promise<void> }) {
  const { state: usb } = useEsp32Usb();
  const view = describeDevice(device);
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
    Alert.alert('Revoke this ESP32?', 'Its credential stops working at once and it is released from its batch. Readings already stored are kept.', [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Revoke',
        style: 'destructive',
        onPress: async () => {
          try {
            await revokeDevice(device.device_uid);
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
        <Text style={[styles.status, { color: toneColor[view.tone] }]}>{view.connectionLabel}</Text>
      </View>
      <Text style={styles.muted}>{view.explanation}</Text>
      <Row label="Smokehouse" value={device.smokehouse_id ?? '—'} />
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

      {active && !choosing ? (
        <View style={styles.actions}>
          <Pressable accessibilityRole="button" style={styles.primarySmall} onPress={() => { setResult(null); setChoosing(true); }}>
            <Text style={styles.primarySmallText}>Choose connection method</Text>
          </Pressable>
          <Pressable accessibilityRole="button" style={styles.dangerSmall} onPress={confirmRevoke}>
            <Text style={styles.dangerSmallText}>Revoke</Text>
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
  status: { fontSize: 13, fontWeight: '800', textAlign: 'right' },
  value: { fontSize: 13, fontWeight: '600', color: colors.textPrimary, flexShrink: 1, textAlign: 'right' },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  notice: { fontSize: 12, color: colors.primary, fontWeight: '600', lineHeight: 18 },
  error: { fontSize: 12, color: colors.critical, fontWeight: '600', lineHeight: 18 },
  ok: { fontSize: 12, color: colors.success, fontWeight: '600', lineHeight: 18 },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  chip: { alignSelf: 'flex-start', borderWidth: 1.5, borderColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 6 },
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
