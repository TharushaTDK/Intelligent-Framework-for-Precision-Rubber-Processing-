import { useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import { PrimaryButton } from '../../components/PrimaryButton';
import { colors, radii, shadows, spacing } from '../../constants/theme';
import { enrollDevice, SmokehouseApiError } from '../../services/smokehouseApi';
import type { DeviceStatus, SmokehouseDashboardBatch } from '../../types/smokehouse';
import { usbStatus } from '../smokehouseUsb/statusText';
import { useEsp32Usb } from '../smokehouseUsb/useEsp32Usb';
import { reconnectSensors } from './reconnectSensors';
import { reconnectDeps, refreshAlerts } from './useSensorConnection';

interface AddDevicePanelProps {
  devices: DeviceStatus[];
  /** Running automatic batches. */
  batches: SmokehouseDashboardBatch[];
  onDone: (message: string) => void;
  onClose: () => void;
}

/** Add the ESP32 that is plugged in now and, if wanted, connect it to a batch. */
export function AddDevicePanel({ devices, batches, onDone, onClose }: AddDevicePanelProps) {
  const { state: usb, controller } = useEsp32Usb();
  const [batchCode, setBatchCode] = useState<string | null>(null);
  const [smokehouseId, setSmokehouseId] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const plugged = usb.phase === 'connected' ? usb.device : null;
  const known = plugged ? devices.some((item) => item.device_uid === plugged.deviceUid) : false;
  const batch = batches.find((item) => item.batch_code === batchCode) ?? null;
  const replaced = batch ? devices.find((item) => item.assigned_batch_code === batch.batch_code) : undefined;

  async function add() {
    if (!plugged) return;
    const shed = batch?.smokehouse_id ?? smokehouseId.trim();
    if (!shed) return setError('Choose a running batch, or type the Smokehouse ID.');
    setBusy(true);
    setError(null);
    try {
      await enrollDevice({
        smokehouse_id: shed,
        device_uid: plugged.deviceUid,
        ...(plugged.board ? { hardware_model: plugged.board } : {}),
        firmware_version: plugged.firmwareVersion,
      });
      if (!batch) return onDone(`ESP32 ${plugged.deviceUid} added to ${shed}. Choose it when you start an automatic batch.`);
      const outcome = await reconnectSensors(
        reconnectDeps,
        { device_uid: plugged.deviceUid, status: 'active', connection_method: 'usb' },
        batch.batch_code,
      );
      refreshAlerts();
      onDone(outcome.ok ? `ESP32 added. ${outcome.message}` : `ESP32 added, but not connected to ${batch.batch_code}. ${outcome.message}`);
    } catch (e) {
      setError(e instanceof SmokehouseApiError ? e.message : 'The backend could not be reached. Try again.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <View style={styles.card}>
      <View style={styles.row}>
        <Text style={styles.title}>Add new ESP32</Text>
        <Pressable accessibilityRole="button" onPress={onClose} hitSlop={12}>
          <Text style={styles.link}>Close</Text>
        </Pressable>
      </View>

      {!plugged || known ? (
        <>
          <Text style={styles.text}>
            {known ? `The plugged-in ESP32 (${plugged?.deviceUid}) is already in your list. Unplug it and plug in the new one.` : '1. Plug the new ESP32 into USB.\n2. Wait until it is found here.'}
          </Text>
          <Text style={styles.muted}>
            {usbStatus(usb).title}. {usbStatus(usb).detail}
          </Text>
          <Pressable accessibilityRole="button" style={styles.chip} onPress={() => controller.retry()}>
            <Text style={styles.chipText}>Search again</Text>
          </Pressable>
        </>
      ) : (
        <>
          <View style={styles.found}>
            <Text style={styles.foundText}>✓ New ESP32 found: {plugged.deviceUid}</Text>
          </View>
          <Text style={styles.label}>Connect it to a running batch</Text>
          <View style={styles.chips}>
            {batches.map((item) => {
              const on = item.batch_code === batchCode;
              return (
                <Pressable
                  key={item.batch_code}
                  accessibilityRole="radio"
                  accessibilityState={{ checked: on }}
                  style={[styles.chip, on && styles.chipOn]}
                  onPress={() => setBatchCode(on ? null : item.batch_code)}
                >
                  <Text style={[styles.chipText, on && styles.chipTextOn]}>{item.batch_code}</Text>
                </Pressable>
              );
            })}
            {batches.length === 0 ? <Text style={styles.muted}>No automatic batch is running.</Text> : null}
          </View>
          {replaced ? <Text style={styles.muted}>It replaces {replaced.device_uid} in this batch.</Text> : null}
          {!batch ? (
            <>
              <Text style={styles.label}>Or only add it to a smokehouse</Text>
              <TextInput
                value={smokehouseId}
                onChangeText={setSmokehouseId}
                placeholder="Smokehouse ID, e.g. SH01"
                autoCapitalize="none"
                autoCorrect={false}
                style={styles.input}
              />
            </>
          ) : null}
          {error ? <Text style={styles.error}>{error}</Text> : null}
          {busy ? <ActivityIndicator color={colors.primary} /> : <PrimaryButton label="Add device" onPress={() => void add()} />}
        </>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.surface, borderRadius: radii.lg, padding: spacing.md, gap: spacing.sm + 2, ...shadows.soft },
  row: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  title: { fontSize: 17, fontWeight: '800', color: colors.textPrimary },
  label: { fontSize: 13, fontWeight: '700', color: colors.textPrimary },
  text: { fontSize: 14, color: colors.textPrimary, lineHeight: 21 },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  error: { fontSize: 13, fontWeight: '600', color: colors.critical, lineHeight: 19 },
  link: { fontSize: 13, fontWeight: '700', color: colors.primary },
  found: { backgroundColor: '#EAF4ED', borderRadius: radii.md, padding: spacing.sm + 4 },
  foundText: { fontSize: 14, fontWeight: '700', color: colors.primaryDark },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  chip: { alignSelf: 'flex-start', borderWidth: 1.5, borderColor: colors.primary, borderRadius: radii.pill, paddingHorizontal: spacing.md, paddingVertical: 10 },
  chipOn: { backgroundColor: colors.primary },
  chipText: { fontSize: 13, fontWeight: '700', color: colors.primary },
  chipTextOn: { color: colors.textOnPrimary },
  input: { borderWidth: 1, borderColor: colors.border, borderRadius: radii.md, paddingHorizontal: spacing.md, paddingVertical: 10, fontSize: 14, color: colors.textPrimary, backgroundColor: colors.background },
});
