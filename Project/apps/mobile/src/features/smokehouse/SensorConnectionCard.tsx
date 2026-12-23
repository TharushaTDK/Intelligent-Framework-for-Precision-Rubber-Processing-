import { router } from 'expo-router';
import { useState } from 'react';
import { ActivityIndicator, Alert, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radii, shadows, spacing } from '../../constants/theme';
import type { DeviceStatus } from '../../types/smokehouse';
import { describeDevice } from './deviceConnection';
import { type BatchSensors, connectSensors } from './useSensorConnection';

/** Sensor connection of a running batch: warning, reconnect and device choice. */
export function SensorConnectionCard({ batchCode, sensors, onChanged }: { batchCode: string; sensors: BatchSensors; onChanged: () => void }) {
  const { state, devices, usb } = sensors;
  const [choosing, setChoosing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; message: string } | null>(null);
  if (!state || !devices) return null;
  const problem = state.kind === 'problem';
  const pluggedUid = usb.phase === 'connected' ? usb.device?.deviceUid : undefined;

  async function connect(device: DeviceStatus) {
    setBusy(true);
    setResult(null);
    const outcome = await connectSensors(device, batchCode);
    setResult(outcome);
    if (outcome.ok) setChoosing(false);
    await sensors.reload();
    setBusy(false);
    onChanged();
  }

  function reconnect() {
    if (state?.device) return void connect(state.device);
    setChoosing(true);
    setResult({ ok: false, message: 'Choose the ESP32 for this batch below, or add a new one.' });
  }

  function choose(device: DeviceStatus) {
    const other = device.assigned_batch_code && device.assigned_batch_code !== batchCode ? device.assigned_batch_code : null;
    Alert.alert(
      'Use this ESP32?',
      `${device.device_uid} will send the readings of ${batchCode}.${other ? ` It leaves ${other}, and predictions stop there.` : ''}`,
      [
        { text: 'Cancel', style: 'cancel' },
        { text: 'Use this ESP32', onPress: () => void connect(device) },
      ],
    );
  }

  return (
    <View style={[styles.card, problem && styles.cardProblem]} accessibilityLiveRegion="polite">
      <View style={styles.header}>
        <View style={[styles.icon, problem && styles.iconProblem]}>
          <Text style={styles.emoji}>{problem ? '⚠️' : state.kind === 'waiting' ? '⏳' : '📡'}</Text>
        </View>
        <View style={styles.flex}>
          <Text style={[styles.title, problem && styles.titleProblem]}>{state.title}</Text>
          <Text style={styles.text}>{state.detail}</Text>
          {state.device ? <Text style={styles.muted}>ESP32: {state.device.device_uid}</Text> : null}
        </View>
      </View>

      {result ? <Text style={result.ok ? styles.ok : styles.error}>{result.message}</Text> : null}

      {busy ? (
        <View style={styles.busy}>
          <ActivityIndicator color={colors.primary} />
          <Text style={styles.text}>Connecting to the sensors…</Text>
        </View>
      ) : (
        <View style={styles.actions}>
          <Pressable
            accessibilityRole="button"
            onPress={reconnect}
            style={({ pressed }) => [styles.button, problem && styles.buttonMain, pressed && styles.pressed]}
          >
            <Text style={[styles.buttonText, problem && styles.buttonMainText]}>Reconnect Sensors</Text>
          </Pressable>
          <Pressable
            accessibilityRole="button"
            accessibilityState={{ expanded: choosing }}
            onPress={() => setChoosing((value) => !value)}
            style={({ pressed }) => [styles.button, pressed && styles.pressed]}
          >
            <Text style={styles.buttonText}>{choosing ? 'Close' : 'Choose device'}</Text>
          </Pressable>
        </View>
      )}

      {choosing && !busy ? (
        <View style={styles.list}>
          <Text style={styles.listTitle}>Which ESP32 should this batch use?</Text>
          {devices.length === 0 ? <Text style={styles.muted}>No devices yet. Add one first.</Text> : null}
          {devices.map((device) => {
            const current = device.assigned_batch_code === batchCode;
            return (
              <Pressable
                key={device.device_uid}
                accessibilityRole="radio"
                accessibilityState={{ checked: current }}
                disabled={current}
                onPress={() => choose(device)}
                style={({ pressed }) => [styles.option, current && styles.optionCurrent, pressed && styles.pressed]}
              >
                <View style={[styles.radio, current && styles.radioOn]} />
                <View style={styles.flex}>
                  <Text style={styles.optionTitle}>{device.device_uid}</Text>
                  <Text style={styles.muted}>
                    {current ? 'Used by this batch' : device.assigned_batch_code ? `Used by ${device.assigned_batch_code}` : describeDevice(device).connectionLabel}
                    {device.device_uid === pluggedUid ? ' · plugged in now' : ''}
                  </Text>
                </View>
              </Pressable>
            );
          })}
          <Pressable accessibilityRole="button" onPress={() => router.push('/smokehouse/devices')}>
            <Text style={styles.link}>+ Add new ESP32</Text>
          </Pressable>
        </View>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, padding: spacing.md, gap: spacing.sm + 4, ...shadows.soft },
  cardProblem: { backgroundColor: '#FDECEA', borderWidth: 1.5, borderColor: colors.critical },
  header: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm + 4 },
  icon: { width: 48, height: 48, borderRadius: 24, backgroundColor: '#EAF4ED', alignItems: 'center', justifyContent: 'center' },
  iconProblem: { backgroundColor: colors.surface },
  emoji: { fontSize: 24 },
  title: { fontSize: 17, fontWeight: '800', color: colors.primaryDark },
  titleProblem: { color: colors.critical },
  text: { fontSize: 13, color: colors.textPrimary, lineHeight: 19 },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  ok: { fontSize: 13, fontWeight: '600', color: colors.primary, lineHeight: 19 },
  error: { fontSize: 13, fontWeight: '600', color: colors.critical, lineHeight: 19 },
  busy: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, minHeight: 44 },
  actions: { flexDirection: 'row', gap: spacing.sm },
  button: {
    flex: 1,
    minHeight: 44,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: radii.pill,
    borderWidth: 1.5,
    borderColor: colors.primary,
    backgroundColor: colors.surface,
    paddingHorizontal: spacing.sm,
  },
  buttonMain: { backgroundColor: colors.primary },
  buttonText: { fontSize: 14, fontWeight: '700', color: colors.primary },
  buttonMainText: { color: colors.textOnPrimary },
  pressed: { opacity: 0.8 },
  list: { gap: spacing.sm },
  listTitle: { fontSize: 14, fontWeight: '700', color: colors.textPrimary },
  option: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm + 4,
    minHeight: 52,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
    padding: spacing.sm + 4,
  },
  optionCurrent: { borderColor: colors.primary, backgroundColor: '#EAF4ED' },
  optionTitle: { fontSize: 14, fontWeight: '700', color: colors.textPrimary },
  radio: { width: 18, height: 18, borderRadius: 9, borderWidth: 2, borderColor: colors.textSecondary },
  radioOn: { borderColor: colors.primary, backgroundColor: colors.primary },
  link: { fontSize: 14, fontWeight: '700', color: colors.primary, paddingVertical: spacing.sm },
});
