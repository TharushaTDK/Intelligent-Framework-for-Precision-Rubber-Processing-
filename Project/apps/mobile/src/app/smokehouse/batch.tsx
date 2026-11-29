import { router } from 'expo-router';
import { type ReactNode, useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { FormField } from '../../components/FormField';
import { PrimaryButton } from '../../components/PrimaryButton';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, radii, spacing, typography } from '../../constants/theme';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import { SmokehouseIdInput } from '../../features/smokehouse/SmokehouseIdInput';
import { Esp32ConnectionCard } from '../../features/smokehouseUsb/Esp32ConnectionCard';
import { getEsp32Controller, getUsbRelay, useEsp32Usb } from '../../features/smokehouseUsb/useEsp32Usb';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { describeDevice, WIFI_SETUP_KEY } from '../../features/smokehouse/deviceConnection';
import type { DeviceStatus } from '../../types/smokehouse';
import {
  assignDevice,
  createSmokehouseBatch,
  getSmokehouseBatch,
  enrollDevice,
  listDevices,
  SmokehouseApiError,
} from '../../services/smokehouseApi';
import type {
  LayerCode,
  SmokehouseLayerCreate,
  SmokehouseMeasurementCreate,
} from '../../types/smokehouse';

// The backend and the drying-time model support exactly three layers.
const LAYER_CODES: LayerCode[] = ['L1', 'L2', 'L3'];
const LAYER_NAMES: Record<LayerCode, string> = {
  L1: 'Lower layer',
  L2: 'Middle layer',
  L3: 'Upper layer',
};

// Plausibility ranges for hand-entered measurements (metres).
const PLAN_RANGE = { min: 0.5, max: 30 };
const HEIGHT_RANGE = { min: 0.5, max: 10 };

type ReadingMode = 'manual' | 'automatic';
type RoofShape = 'flat' | 'gable';
type LayerInputs = Record<LayerCode, string>;

const EMPTY_LAYER_INPUTS: LayerInputs = { L1: '', L2: '', L3: '' };

function parseMetres(text: string): number | null {
  if (!text.trim()) return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

function inRange(value: number | null, range: { min: number; max: number }) {
  return value !== null && value >= range.min && value <= range.max;
}

/**
 * Internal volume from hand-entered dimensions.
 *  - Flat roof:  W × L × H
 *  - Gable roof (ridge running along the length):
 *      W × L × eave height + ½ × W × L × (ridge height − eave height)
 * Returns null when the inputs are incomplete or inconsistent.
 */
function calculateVolume(
  shape: RoofShape,
  width: number | null,
  length: number | null,
  eave: number | null,
  ridge: number | null,
): number | null {
  if (!inRange(width, PLAN_RANGE) || !inRange(length, PLAN_RANGE)) return null;
  if (!inRange(eave, HEIGHT_RANGE)) return null;
  const w = width as number;
  const l = length as number;
  const h = eave as number;
  if (shape === 'flat') return w * l * h;
  if (!inRange(ridge, HEIGHT_RANGE) || (ridge as number) <= h) return null;
  return w * l * h + 0.5 * w * l * ((ridge as number) - h);
}

export default function BatchSetup() {
  const { setBatch } = useSmokehouseFlow();

  const [mode, setMode] = useState<ReadingMode | null>(null);
  // Automatic monitoring: how the ESP32 reaches the backend.
  const [method, setMethod] = useState<'usb' | 'wifi'>('usb');
  const [wifiDevice, setWifiDevice] = useState<string | null>(null);

  const [batchCode, setBatchCode] = useState('');
  const [smokehouseId, setSmokehouseId] = useState('');
  const [widthInput, setWidthInput] = useState('');
  const [lengthInput, setLengthInput] = useState('');
  const [roofShape, setRoofShape] = useState<RoofShape>('gable');
  const [eaveInput, setEaveInput] = useState('');
  const [ridgeInput, setRidgeInput] = useState('');
  const [layerInputs, setLayerInputs] = useState<LayerInputs>(EMPTY_LAYER_INPUTS);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const width = parseMetres(widthInput);
  const length = parseMetres(lengthInput);
  const eave = parseMetres(eaveInput);
  const ridge = parseMetres(ridgeInput);

  const layerArea =
    inRange(width, PLAN_RANGE) && inRange(length, PLAN_RANGE)
      ? (width as number) * (length as number)
      : null;
  const volume = calculateVolume(roofShape, width, length, eave, ridge);

  const sheetCounts = LAYER_CODES.map((code) => Number(layerInputs[code]));
  const totalSheets = sheetCounts.every((n) => Number.isInteger(n) && n > 0)
    ? sheetCounts.reduce((sum, n) => sum + n, 0)
    : null;

  function validate(): SmokehouseLayerCreate[] | null {
    const next: Record<string, string> = {};

    if (!batchCode.trim()) next.batchCode = 'Batch code is required.';
    if (!smokehouseId.trim()) next.smokehouseId = 'Smokehouse ID is required.';

    const planMessage = `Enter a value between ${PLAN_RANGE.min} and ${PLAN_RANGE.max} m.`;
    if (!inRange(width, PLAN_RANGE)) next.width = planMessage;
    if (!inRange(length, PLAN_RANGE)) next.length = planMessage;

    // Heights are optional: volume is informational only. If entered,
    // they must be plausible and consistent.
    const heightMessage = `Enter a value between ${HEIGHT_RANGE.min} and ${HEIGHT_RANGE.max} m.`;
    if (eaveInput.trim() && !inRange(eave, HEIGHT_RANGE)) next.eave = heightMessage;
    // A partly entered gable is never silently dropped.
    if (roofShape === 'gable' && eaveInput.trim() && !ridgeInput.trim()) {
      next.ridge = 'Enter the ridge height, or clear the wall height.';
    }
    if (roofShape === 'gable' && ridgeInput.trim() && !eaveInput.trim()) {
      next.eave = 'Enter the wall height, or clear the ridge height.';
    }
    if (roofShape === 'gable' && ridgeInput.trim()) {
      if (!inRange(ridge, HEIGHT_RANGE)) next.ridge = heightMessage;
      else if (eave !== null && (ridge as number) <= eave) {
        next.ridge = 'Ridge height must be greater than the wall height.';
      }
    }

    const layers: SmokehouseLayerCreate[] = [];
    for (const code of LAYER_CODES) {
      const sheets = Number(layerInputs[code]);
      if (!layerInputs[code].trim() || !Number.isInteger(sheets) || sheets <= 0) {
        next[`${code}.sheets`] = 'Enter a positive whole number.';
      } else if (layerArea !== null) {
        layers.push({ layer_code: code, number_of_sheets: sheets, layer_area_m2: layerArea });
      }
    }

    setErrors(next);
    return Object.keys(next).length === 0 && layers.length === LAYER_CODES.length
      ? layers
      : null;
  }

  // Dimensions are sent only when a complete, valid height was entered.
  // The server recalculates and stores the volume as unverified.
  const measurement: SmokehouseMeasurementCreate | undefined =
    volume !== null
      ? {
          roof_shape: roofShape,
          length_m: length as number,
          width_m: width as number,
          wall_height_m: eave as number,
          ...(roofShape === 'gable' ? { ridge_height_m: ridge as number } : {}),
        }
      : undefined;

  async function createBatch(layers: SmokehouseLayerCreate[]) {
    if (mode === 'automatic') return startAutomaticBatch(layers);
    setSubmitError(null);
    setLoading(true);
    try {
      const response = await createSmokehouseBatch({
        batch_code: batchCode.trim(),
        smokehouse_id: smokehouseId.trim(),
        layers,
        reading_mode: 'manual',
        ...(measurement ? { measurement } : {}),
      });
      setBatch(response);
      router.replace('/smokehouse/layers');
    } catch (error) {
      setSubmitError(
        error instanceof SmokehouseApiError
          ? error.message
          : 'Could not reach the backend. Please try again.',
      );
    } finally {
      setLoading(false);
    }
  }

  /**
   * Automatic monitoring.
   *  USB:   register the verified ESP32 to this smokehouse (new credential, held
   *         only by this app), create the batch, assign the ESP32, start the
   *         10-minute USB relay.
   *  Wi-Fi: create the batch and assign an ESP32 whose Wi-Fi setup passed its own
   *         backend test; the ESP32 then sends readings itself (no relay).
   */
  async function startAutomaticBatch(layers: SmokehouseLayerCreate[]) {
    setSubmitError(null);
    const shed = smokehouseId.trim();
    const usb = getEsp32Controller().getState();
    if (method === 'usb' && (usb.phase !== 'connected' || !usb.device)) {
      setSubmitError('The ESP32 is no longer connected. Reconnect it and try again.');
      return;
    }
    if (method === 'wifi' && !wifiDevice) {
      setSubmitError('Choose an ESP32 that is set up for Wi-Fi.');
      return;
    }
    setLoading(true);
    let created: string | null = null;
    try {
      let usbToken: string | null = null;
      let deviceUid = wifiDevice as string;
      if (method === 'usb' && usb.device) {
        const credential = await enrollDevice({
          smokehouse_id: shed,
          device_uid: usb.device.deviceUid,
          ...(usb.device.board ? { hardware_model: usb.device.board } : {}),
          firmware_version: usb.device.firmwareVersion,
        });
        usbToken = credential.token;
        deviceUid = credential.device_uid;
      }
      const response = await createSmokehouseBatch({
        batch_code: batchCode.trim(),
        smokehouse_id: shed,
        layers,
        reading_mode: 'automatic',
        ...(measurement ? { measurement } : {}),
      });
      created = response.batch_code;
      await assignDevice(deviceUid, response.batch_code);
      if (usbToken && usb.device) {
        await getUsbRelay().start({
          batchCode: response.batch_code,
          deviceUid,
          token: usbToken,
          firmwareVersion: usb.device.firmwareVersion,
        });
      }
      setBatch(await getSmokehouseBatch(response.batch_code));
      router.replace('/smokehouse/layers');
    } catch (error) {
      const prefix = created ? `Batch ${created} was created, but ` : '';
      setSubmitError(
        error instanceof SmokehouseApiError
          ? `${prefix}${error.message}`
          : `${prefix}could not reach the backend. Please try again.`,
      );
    } finally {
      setLoading(false);
    }
  }

  function handleReview() {
    const layers = validate();
    if (!layers) return;
    const automatic = mode === 'automatic';
    const esp32 = getEsp32Controller().getState().device;

    const summary = [
      `Batch: ${batchCode.trim()}`,
      `Smokehouse: ${smokehouseId.trim()}`,
      automatic
        ? method === 'usb'
          ? `Reading mode: Automatic — ESP32 ${esp32?.deviceUid ?? ''} over USB, every 10 minutes (keep this app open)`
          : `Reading mode: Automatic — ESP32 ${wifiDevice ?? ''} over Wi-Fi, every 10 minutes`
        : 'Reading mode: Manual entry',
      `Layer area: ${(layerArea as number).toFixed(2)} m²`,
      volume !== null
        ? `Volume: ${volume.toFixed(2)} m³ (saved as unverified)`
        : 'Volume: not entered',
      ...LAYER_CODES.map(
        (code) => `${code} (${LAYER_NAMES[code]}): ${layerInputs[code]} sheets`,
      ),
      `Total sheets: ${totalSheets}`,
    ].join('\n');

    Alert.alert(automatic ? 'Start automatic monitoring?' : 'Start this batch?', summary, [
      { text: 'Edit', style: 'cancel' },
      { text: automatic ? 'Start Monitoring' : 'Start Batch', onPress: () => createBatch(layers) },
    ]);
  }

  // ------------------------------------------------------------
  // STEP 1 — choose how readings will be collected
  // ------------------------------------------------------------
  if (mode === null) {
    return (
      <Screen title="Start New Batch" subtitle="How would you like to monitor this batch?">
        <ModeCard
          title="Manual Reading"
          description="Enter temperature and humidity for each layer yourself. Available now."
          onPress={() => setMode('manual')}
        />
        <ModeCard
          title="Automatic Reading — ESP32"
          description="An ESP32 with three layer sensors sends readings every 10 minutes."
          note="Choose USB or Wi-Fi in the next step"
          onPress={() => setMode('automatic')}
        />
      </Screen>
    );
  }

  // ------------------------------------------------------------
  // MANUAL or AUTOMATIC — batch, dimensions, layers, review
  // ------------------------------------------------------------
  const automatic = mode === 'automatic';
  return (
    <Screen
      title={automatic ? 'Automatic Reading' : 'Manual Reading Batch'}
      subtitle={
        automatic
          ? 'Choose how the ESP32 sends readings. Every 10 minutes they are saved with predictions. Nothing is simulated.'
          : 'You will enter temperature and humidity readings for each layer.'
      }
      onBack={() => setMode(null)}
    >
      {automatic ? <MethodSelector method={method} onChange={setMethod} /> : null}
      {automatic && method === 'usb' ? <Esp32ConnectionCard /> : null}
      {automatic && method === 'usb' ? <AutomaticReadiness /> : null}
      {automatic && method === 'wifi' ? (
        <WifiDevicePicker smokehouseId={smokehouseId.trim()} selected={wifiDevice} onSelect={setWifiDevice} />
      ) : null}

      <View style={styles.card}>
        <FormField
          label="Batch Code"
          value={batchCode}
          onChangeText={setBatchCode}
          placeholder="e.g. SH01_B01"
          error={errors.batchCode}
        />
        <SmokehouseIdInput
          value={smokehouseId}
          onChangeText={setSmokehouseId}
          error={errors.smokehouseId}
        />
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Smokehouse floor</Text>
        <FormField
          label="Width (m)"
          value={widthInput}
          onChangeText={setWidthInput}
          placeholder="e.g. 4"
          keyboardType="decimal-pad"
          error={errors.width}
        />
        <FormField
          label="Length (m)"
          value={lengthInput}
          onChangeText={setLengthInput}
          placeholder="e.g. 6"
          keyboardType="decimal-pad"
          error={errors.length}
        />
        <ReadOnlyValue
          label="Layer area (used by the drying-time model)"
          value={layerArea !== null ? `${layerArea.toFixed(2)} m²` : '— m²'}
        />
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Smokehouse height (optional)</Text>
        <View style={styles.segmentRow}>
          {(['flat', 'gable'] as const).map((shape) => (
            <Pressable
              key={shape}
              accessibilityRole="button"
              accessibilityState={{ selected: roofShape === shape }}
              onPress={() => setRoofShape(shape)}
              style={[styles.segment, roofShape === shape && styles.segmentSelected]}
            >
              <Text
                style={[styles.segmentText, roofShape === shape && styles.segmentTextSelected]}
              >
                {shape === 'flat' ? 'Flat roof' : 'Pitched (gable) roof'}
              </Text>
            </Pressable>
          ))}
        </View>
        <FormField
          label={roofShape === 'flat' ? 'Height (m)' : 'Wall height to eaves (m)'}
          value={eaveInput}
          onChangeText={setEaveInput}
          placeholder="e.g. 2.4"
          keyboardType="decimal-pad"
          error={errors.eave}
        />
        {roofShape === 'gable' ? (
          <FormField
            label="Height to ridge (m)"
            value={ridgeInput}
            onChangeText={setRidgeInput}
            placeholder="e.g. 3.4"
            keyboardType="decimal-pad"
            error={errors.ridge}
          />
        ) : null}
        <ReadOnlyValue
          label="Calculated volume"
          value={volume !== null ? `${volume.toFixed(2)} m³` : '— m³'}
        />
        <Text style={styles.mutedText}>
          {roofShape === 'gable'
            ? 'Gable volume = W × L × wall height + ½ × W × L × (ridge height − wall height), with the ridge running along the length. '
            : ''}
          Based on the measurements you entered. If you enter the height, the
          dimensions are saved with the batch and marked unverified. The current
          drying-time model does not use the volume.
        </Text>
      </View>

      {LAYER_CODES.map((code) => (
        <View key={code} style={styles.card}>
          <Text style={styles.cardTitle}>
            {code} · {LAYER_NAMES[code]}
          </Text>
          <FormField
            label="Number of rubber sheets"
            value={layerInputs[code]}
            onChangeText={(value) =>
              setLayerInputs((previous) => ({ ...previous, [code]: value }))
            }
            placeholder="e.g. 40"
            keyboardType="number-pad"
            error={errors[`${code}.sheets`]}
          />
        </View>
      ))}

      <ReadOnlyValue
        label="Total sheets"
        value={totalSheets !== null ? String(totalSheets) : '—'}
      />

      {submitError ? (
        <View style={styles.errorBox}>
          <Text style={styles.errorText}>{submitError}</Text>
        </View>
      ) : null}

      {loading ? (
        <View style={styles.loadingRow}>
          <ActivityIndicator color={colors.primary} />
          <Text style={styles.mutedText}>{automatic ? 'Starting automatic monitoring…' : 'Creating batch…'}</Text>
        </View>
      ) : automatic && method === 'wifi' ? (
        wifiDevice ? <PrimaryButton label="Review & Start Wi-Fi Monitoring" onPress={handleReview} /> : <LockedStart text="Start automatic monitoring (choose a Wi-Fi ESP32 first)" />
      ) : automatic ? (
        <AutomaticStartButton onPress={handleReview} />
      ) : (
        <PrimaryButton label="Review & Start Batch" onPress={handleReview} />
      )}
      {automatic ? <PrimaryButton label="Use Manual Reading instead" onPress={() => setMode('manual')} /> : null}
    </Screen>
  );
}

function Screen({
  title,
  subtitle,
  onBack,
  children,
}: {
  title: string;
  subtitle: string;
  onBack?: () => void;
  children: ReactNode;
}) {
  return (
    <SafeAreaView style={styles.root} edges={['top']}>
      <Pressable
        accessibilityRole="button"
        onPress={onBack ?? (() => router.back())}
        style={styles.backButton}
      >
        <Text style={styles.backLabel}>{'‹ Back'}</Text>
      </Pressable>
      <ScrollView
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
        keyboardShouldPersistTaps="handled"
      >
        <Text style={styles.title}>{title}</Text>
        <Text style={styles.subtitle}>{subtitle}</Text>
        {children}
      </ScrollView>
    </SafeAreaView>
  );
}

function ModeCard({
  title,
  description,
  note,
  onPress,
}: {
  title: string;
  description: string;
  note?: string;
  onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [styles.modeCard, pressed && { opacity: 0.85 }]}
    >
      <View style={styles.stepHeader}>
        <Text style={styles.modeTitle}>{title}</Text>
        <Text style={styles.arrow}>{'›'}</Text>
      </View>
      <Text style={styles.mutedText}>{description}</Text>
      {note ? <Text style={styles.stepStatus}>{note}</Text> : null}
    </Pressable>
  );
}

function automaticReady(state: ReturnType<typeof useEsp32Usb>['state']): { usb: boolean; sensors: boolean } {
  const usb = state.phase === 'connected';
  const sensors = usb && (state.sensorReport?.sensors.every((sensor) => sensor.status === 'ok') ?? false);
  return { usb, sensors };
}

/** Readiness for automatic monitoring over USB, from live evidence only. */
function AutomaticReadiness() {
  const { state } = useEsp32Usb();
  const ready = automaticReady(state);
  const checks = [
    { label: 'ESP32 verified over USB (firmware handshake)', done: ready.usb },
    { label: 'All three layer sensors answered (tap "Check sensors")', done: ready.sensors },
  ];
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Ready to start?</Text>
      {checks.map((check) => (
        <View key={check.label} style={styles.stepHeader}>
          <Text style={[styles.mutedText, { flex: 1 }]}>{check.label}</Text>
          <Text style={styles.stepStatus}>{check.done ? 'Done' : 'Not yet'}</Text>
        </View>
      ))}
      <Text style={styles.mutedText}>
        On start, the ESP32 is registered to your smokehouse (a new credential kept only by this app),
        assigned to this batch, and read every 10 minutes while it stays connected and this app is open
        (USB monitoring depends on this phone or the laptop bridge). Missed readings are skipped, never
        invented. Starting over USB switches off the ESP32's own Wi-Fi sending.
      </Text>
    </View>
  );
}

function AutomaticStartButton({ onPress }: { onPress: () => void }) {
  const { state } = useEsp32Usb();
  const ready = automaticReady(state);
  if (ready.usb && ready.sensors) {
    return <PrimaryButton label="Review & Start Automatic Monitoring" onPress={onPress} />;
  }
  return (
    <View
      accessible
      accessibilityRole="button"
      accessibilityState={{ disabled: true }}
      accessibilityLabel="Start automatic monitoring. Locked until the ESP32 is verified and all three sensors answer."
      style={styles.lockedButton}
    >
      <Text style={styles.lockedButtonText}>Start automatic monitoring</Text>
    </View>
  );
}

function MethodSelector({ method, onChange }: { method: 'usb' | 'wifi'; onChange: (m: 'usb' | 'wifi') => void }) {
  const option = (value: 'usb' | 'wifi', title: string, text: string) => (
    <Pressable
      accessibilityRole="radio"
      accessibilityState={{ selected: method === value }}
      onPress={() => onChange(value)}
      style={[styles.modeCard, method === value && { borderColor: colors.primary, borderWidth: 2 }]}
    >
      <Text style={styles.modeTitle}>{title}</Text>
      <Text style={styles.mutedText}>{text}</Text>
    </Pressable>
  );
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Choose Your ESP32 Connection Method</Text>
      {option('usb', 'Connect via USB', 'The phone (or laptop bridge + emulator) reads the ESP32 every 10 minutes. No Wi-Fi needed; this app must stay open.')}
      {option('wifi', 'Connect via Wi-Fi', 'The ESP32 sends readings itself every 10 minutes, also when this app is closed. Set it up once on the Devices screen.')}
    </View>
  );
}

/** ESP32s of this smokehouse whose Wi-Fi setup passed the device's own backend test after their current credential. */
function WifiDevicePicker({ smokehouseId, selected, onSelect }: { smokehouseId: string; selected: string | null; onSelect: (uid: string | null) => void }) {
  const [devices, setDevices] = useState<DeviceStatus[] | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [list, raw] = await Promise.all([listDevices(), AsyncStorage.getItem(WIFI_SETUP_KEY)]);
        const verified = JSON.parse(raw ?? '{}') as Record<string, string>;
        const usable = list.devices.filter(
          (d) =>
            d.smokehouse_id === smokehouseId &&
            d.status === 'active' &&
            d.assigned_batch_status !== 'active' &&
            !!verified[d.device_uid] &&
            (!d.credential_issued_at || new Date(verified[d.device_uid]) >= new Date(d.credential_issued_at)),
        );
        if (!cancelled) {
          setDevices(usable);
          setMessage(null);
          if (selected && !usable.some((d) => d.device_uid === selected)) onSelect(null);
        }
      } catch (error) {
        if (!cancelled) setMessage(error instanceof SmokehouseApiError ? error.message : 'Could not reach the backend.');
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [smokehouseId, selected, onSelect]);
  return (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>Wi-Fi ESP32</Text>
      {!smokehouseId ? <Text style={styles.mutedText}>Enter the Smokehouse ID below first.</Text> : null}
      {message ? <Text style={styles.errorText}>{message}</Text> : null}
      {smokehouseId && devices && devices.length === 0 ? (
        <Text style={styles.mutedText}>
          No ESP32 of {smokehouseId} is set up for Wi-Fi yet (or it is busy with a running batch). Set it up on the Devices
          screen: register it, choose "Connect via Wi-Fi" and wait until its own connection test passes.
        </Text>
      ) : null}
      {devices?.map((d) => (
        <Pressable
          key={d.device_uid}
          accessibilityRole="radio"
          accessibilityState={{ selected: selected === d.device_uid }}
          onPress={() => onSelect(d.device_uid)}
          style={[styles.modeCard, selected === d.device_uid && { borderColor: colors.primary, borderWidth: 2 }]}
        >
          <Text style={styles.modeTitle}>{d.device_uid}</Text>
          <Text style={styles.mutedText}>{describeDevice(d).connectionLabel} · readings start after the batch is assigned</Text>
        </Pressable>
      ))}
      <PrimaryButton label="Open Devices" onPress={() => router.push('/smokehouse/devices')} />
    </View>
  );
}

function LockedStart({ text }: { text: string }) {
  return (
    <View accessible accessibilityRole="button" accessibilityState={{ disabled: true }} accessibilityLabel={text} style={styles.lockedButton}>
      <Text style={styles.lockedButtonText}>{text}</Text>
    </View>
  );
}

function ReadOnlyValue({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.readOnlyField}>
      <Text style={styles.readOnlyLabel}>{label}</Text>
      <View style={styles.readOnlyBox}>
        <Text style={styles.readOnlyValue}>{value}</Text>
      </View>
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
  subtitle: { fontSize: 13, color: colors.textSecondary, lineHeight: 19 },
  mutedText: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  card: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.sm,
  },
  cardTitle: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  modeCard: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.lg,
    gap: spacing.xs,
    minHeight: 96,
  },
  modeTitle: { fontSize: 17, fontWeight: '700', color: colors.textPrimary },
  arrow: { fontSize: 22, fontWeight: '700', color: colors.primary },
  stepHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: spacing.sm,
  },
  stepStatus: { fontSize: 12, fontWeight: '600', color: colors.textSecondary },
  lockedButton: {
    minHeight: 56,
    borderRadius: radii.pill,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.background,
    alignItems: 'center',
    justifyContent: 'center',
  },
  lockedButtonText: { fontSize: 16, fontWeight: '700', color: colors.textSecondary },
  segmentRow: { flexDirection: 'row', gap: spacing.sm },
  segment: {
    flex: 1,
    minHeight: 44,
    borderRadius: radii.pill,
    borderWidth: 1,
    borderColor: colors.border,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: spacing.sm,
  },
  segmentSelected: { backgroundColor: colors.primary, borderColor: colors.primary },
  segmentText: { fontSize: 13, fontWeight: '600', color: colors.textPrimary },
  segmentTextSelected: { color: colors.textOnPrimary },
  readOnlyField: { gap: spacing.xs },
  readOnlyLabel: { fontSize: 13, fontWeight: '600', color: colors.textPrimary },
  readOnlyBox: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: radii.md,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    backgroundColor: colors.background,
  },
  readOnlyValue: {
    fontSize: typography.body.fontSize,
    fontWeight: '700',
    color: colors.textPrimary,
  },
  errorBox: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.critical,
    borderRadius: radii.md,
    padding: spacing.md,
  },
  errorText: { color: colors.critical, fontSize: 13, fontWeight: '600' },
  loadingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
    paddingVertical: spacing.md,
  },
});
