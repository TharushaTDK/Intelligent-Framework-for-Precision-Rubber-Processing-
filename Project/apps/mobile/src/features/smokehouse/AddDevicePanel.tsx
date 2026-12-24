import { useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';

import { PrimaryButton } from '../../components/PrimaryButton';
import { colors, radii, shadows, spacing } from '../../constants/theme';
import { enrollDevice, SmokehouseApiError } from '../../services/smokehouseApi';
import type { DeviceStatus } from '../../types/smokehouse';
import { NO_SMOKEHOUSE_YET } from './deviceChoice';
import { HelpButton, UsbHelp } from './UsbHelp';
import type { SensorCheckState } from './useSensorCheck';

interface AddDevicePanelProps {
  devices: DeviceStatus[];
  sensors: SensorCheckState;
  onDone: (message: string) => void;
  onClose: () => void;
}

/** Register the plugged-in ESP32 once its sensors answer. The batch is chosen later. */
export function AddDevicePanel({ devices, sensors, onDone, onClose }: AddDevicePanelProps) {
  const { usb, controller, check, checkNow } = sensors;
  const plugged = usb.phase === 'connected' ? usb.device : null;
  const known = devices.some((item) => item.device_uid === plugged?.deviceUid);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function add() {
    if (!plugged) return;
    setBusy(true);
    setError(null);
    try {
      await enrollDevice({
        smokehouse_id: NO_SMOKEHOUSE_YET,
        device_uid: plugged.deviceUid,
        ...(plugged.board ? { hardware_model: plugged.board } : {}),
        firmware_version: plugged.firmwareVersion,
      });
      onDone('Device connected successfully. You can now choose it when you start a new batch.');
    } catch (e) {
      setError(e instanceof SmokehouseApiError ? e.message : 'The device could not be saved. Check the connection and try again.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <View style={styles.card}>
      <View style={styles.row}>
        <Text style={styles.title}>Add device</Text>
        <Pressable accessibilityRole="button" onPress={onClose} hitSlop={12}>
          <Text style={styles.link}>Close</Text>
        </Pressable>
      </View>

      {!plugged ? (
        <>
          <Text style={styles.text}>Plug in your device with the USB cable. It is found by itself.</Text>
          <UsbHelp usb={usb} controller={controller} />
        </>
      ) : known ? (
        <Text style={styles.text}>This device is already in your list. To add another one, unplug it and plug in the new device.</Text>
      ) : (
        <>
          <View style={[styles.status, check.kind === 'ok' && styles.statusOk, check.kind === 'problem' && styles.statusProblem]} accessibilityLiveRegion="polite">
            {check.kind === 'checking' ? <ActivityIndicator color={colors.primary} /> : null}
            <View style={styles.flex}>
              <Text style={[styles.statusTitle, check.kind === 'problem' && styles.problemText]}>
                {check.kind === 'ok' ? '✓ ' : ''}
                {check.title}
              </Text>
              <Text style={styles.text}>{check.detail}</Text>
            </View>
          </View>
          {error ? <Text style={styles.error}>{error}</Text> : null}
          {busy ? <ActivityIndicator color={colors.primary} /> : null}
          {!busy && check.kind === 'ok' ? <PrimaryButton label="Save device" onPress={() => void add()} /> : null}
          {!busy && check.kind === 'problem' ? <HelpButton label="Check again" onPress={() => void checkNow()} /> : null}
        </>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, padding: spacing.md, gap: spacing.sm + 4, ...shadows.soft },
  row: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  title: { fontSize: 17, fontWeight: '800', color: colors.textPrimary },
  text: { fontSize: 14, color: colors.textPrimary, lineHeight: 21 },
  error: { fontSize: 13, fontWeight: '600', color: colors.critical, lineHeight: 19 },
  link: { fontSize: 14, fontWeight: '700', color: colors.primary },
  status: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm + 4, borderRadius: radii.md, padding: spacing.md, backgroundColor: colors.background },
  statusOk: { backgroundColor: '#EAF4ED' },
  statusProblem: { backgroundColor: '#FDECEA' },
  statusTitle: { fontSize: 16, fontWeight: '800', color: colors.primaryDark },
  problemText: { color: colors.critical },
});
