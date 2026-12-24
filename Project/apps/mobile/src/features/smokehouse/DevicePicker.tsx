import AsyncStorage from '@react-native-async-storage/async-storage';
import { router, useFocusEffect } from 'expo-router';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';

import { PrimaryButton } from '../../components/PrimaryButton';
import { colors, radii, spacing } from '../../constants/theme';
import { listDevices, SmokehouseApiError } from '../../services/smokehouseApi';
import type { DeviceStatus } from '../../types/smokehouse';
import { type DeviceChoice, deviceChoice, type WifiSetups } from './deviceChoice';
import { WIFI_SETUP_KEY } from './deviceConnection';
import { HelpButton, UsbHelp } from './UsbHelp';
import { useSensorCheck } from './useSensorCheck';

const REFRESH_MS = 15_000;

const DOT: Record<DeviceChoice['kind'], string> = {
  connected: colors.success,
  wifi_ready: colors.success,
  checking: colors.warning,
  sensor_problem: colors.critical,
  unplugged: colors.textSecondary,
  busy: colors.textSecondary,
  off: colors.textSecondary,
};

interface DevicePickerProps {
  selectedUid: string | null;
  onSelect: (deviceUid: string) => void;
  /** The selected device with its live status; null while none is chosen. */
  onChoice: (choice: DeviceChoice | null) => void;
}

/** Registered devices with a plain "connected / not connected" status. */
export function DevicePicker({ selectedUid, onSelect, onChoice }: DevicePickerProps) {
  const [devices, setDevices] = useState<DeviceStatus[] | null>(null);
  const [setups, setSetups] = useState<WifiSetups>({});
  const [error, setError] = useState<string | null>(null);
  const { usb, controller, progress, checkNow } = useSensorCheck(devices);

  const load = useCallback(async () => {
    try {
      const [list, saved] = await Promise.all([listDevices(), AsyncStorage.getItem(WIFI_SETUP_KEY)]);
      setDevices(list.devices);
      setSetups(JSON.parse(saved ?? '{}') as WifiSetups);
      setError(null);
    } catch (e) {
      setError(e instanceof SmokehouseApiError ? e.message : 'Your devices could not be loaded. Check the connection.');
    }
  }, []);

  useFocusEffect(
    useCallback(() => {
      void load();
      const timer = setInterval(() => void load(), REFRESH_MS);
      return () => clearInterval(timer);
    }, [load]),
  );

  const choices = useMemo(() => devices?.map((device) => deviceChoice(device, usb, progress, setups)) ?? null, [devices, usb, progress, setups]);
  const selected = choices?.find((choice) => choice.device.device_uid === selectedUid) ?? null;
  useEffect(() => onChoice(selected), [selected, onChoice]);

  const openDevices = () => router.push('/smokehouse/devices');

  if (!choices) {
    return error ? (
      <View style={styles.gap}>
        <Text style={styles.error}>{error}</Text>
        <HelpButton label="Try again" onPress={() => void load()} />
      </View>
    ) : (
      <ActivityIndicator color={colors.primary} />
    );
  }
  if (choices.length === 0) {
    return (
      <View style={styles.gap}>
        <Text style={styles.text}>You have no devices yet. Add your device once, then choose it here.</Text>
        <PrimaryButton label="Add a device" onPress={openDevices} />
      </View>
    );
  }
  return (
    <View style={styles.gap} accessibilityRole="radiogroup">
      {error ? <Text style={styles.error}>{error}</Text> : null}
      {choices.map((choice) => {
        const uid = choice.device.device_uid;
        const on = uid === selectedUid;
        const blocked = choice.kind === 'busy' || choice.kind === 'off';
        return (
          <View key={uid} style={[styles.option, on && styles.optionOn, on && choice.kind === 'sensor_problem' && styles.optionProblem, blocked && styles.blocked]}>
            <Pressable
              accessibilityRole="radio"
              accessibilityState={{ checked: on, disabled: blocked }}
              accessibilityLabel={`${uid}. ${choice.title}. ${choice.detail}`}
              disabled={blocked}
              onPress={() => onSelect(uid)}
              style={styles.optionRow}
            >
              <View style={[styles.radio, on && styles.radioOn]}>{on ? <View style={styles.radioDot} /> : null}</View>
              <View style={styles.flex}>
                <Text style={styles.name}>{uid}</Text>
                <View style={styles.statusRow}>
                  <View style={[styles.dot, { backgroundColor: DOT[choice.kind] }]} />
                  <Text style={[styles.status, choice.ready && styles.statusOk, choice.kind === 'sensor_problem' && styles.statusProblem]}>{choice.title}</Text>
                </View>
                <Text style={styles.text}>{choice.detail}</Text>
              </View>
            </Pressable>
            {on && choice.kind === 'sensor_problem' ? <HelpButton label="Check again" onPress={() => void checkNow()} /> : null}
            {on && choice.kind === 'unplugged' ? <UsbHelp usb={usb} controller={controller} /> : null}
          </View>
        );
      })}
      <Pressable accessibilityRole="button" onPress={openDevices} style={styles.linkButton}>
        <Text style={styles.link}>Add or manage devices</Text>
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  gap: { gap: spacing.sm + 4 },
  text: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  error: { fontSize: 13, fontWeight: '600', color: colors.critical, lineHeight: 19 },
  option: { borderRadius: radii.md, borderWidth: 1.5, borderColor: colors.border, padding: spacing.md, gap: spacing.sm + 4, backgroundColor: colors.surface },
  optionOn: { borderColor: colors.primary, backgroundColor: '#EAF4ED' },
  optionProblem: { borderColor: colors.critical, backgroundColor: '#FDECEA' },
  blocked: { opacity: 0.6 },
  optionRow: { flexDirection: 'row', alignItems: 'center', gap: spacing.md },
  radio: { width: 22, height: 22, borderRadius: 11, borderWidth: 2, borderColor: colors.textSecondary, alignItems: 'center', justifyContent: 'center' },
  radioOn: { borderColor: colors.primary },
  radioDot: { width: 12, height: 12, borderRadius: 6, backgroundColor: colors.primary },
  name: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  statusRow: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, marginTop: 2 },
  dot: { width: 9, height: 9, borderRadius: 5 },
  status: { fontSize: 14, fontWeight: '700', color: colors.textPrimary, flexShrink: 1 },
  statusOk: { color: colors.primary },
  statusProblem: { color: colors.critical },
  linkButton: { minHeight: 44, justifyContent: 'center', alignSelf: 'flex-start' },
  link: { fontSize: 14, fontWeight: '700', color: colors.primary },
});
