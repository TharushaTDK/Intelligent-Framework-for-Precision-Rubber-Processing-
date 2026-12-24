import { router } from 'expo-router';
import { type ReactNode, useState } from 'react';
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

import { ThermometerMark, WaveMark } from '../../components/ComponentMarks';
import { FadeInView } from '../../components/FadeInView';
import { FormField } from '../../components/FormField';
import { PrimaryButton } from '../../components/PrimaryButton';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, radii, shadows, spacing, typography } from '../../constants/theme';
import type { DeviceChoice } from '../../features/smokehouse/deviceChoice';
import { DevicePicker } from '../../features/smokehouse/DevicePicker';
import { reconnectSensors } from '../../features/smokehouse/reconnectSensors';
import { useSmokehouseFlow } from '../../features/smokehouse/SmokehouseFlowContext';
import { SmokehouseIdInput } from '../../features/smokehouse/SmokehouseIdInput';
import { SmokehousePreview } from '../../features/smokehouse/SmokehousePreview';
import { readSensors } from '../../features/smokehouse/useSensorCheck';
import { reconnectDeps, refreshAlerts } from '../../features/smokehouse/useSensorConnection';
import {
  createSmokehouseBatch,
  getSmokehouseBatch,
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
  // Automatic reading: the registered device chosen for this batch.
  const [deviceUid, setDeviceUid] = useState<string | null>(null);
  const [choice, setChoice] = useState<DeviceChoice | null>(null);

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

  const layerSheets = Object.fromEntries(
    LAYER_CODES.map((code) => {
      const count = Number(layerInputs[code]);
      return [code, Number.isInteger(count) && count > 0 ? count : null];
    }),
  ) as Record<LayerCode, number | null>;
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
   * Automatic reading: read the sensors once more, create the batch, then
   * connect the chosen device to it (this also moves the device to the
   * batch's smokehouse). If only the last step fails, the batch page opens:
   * it shows the problem and has the Reconnect Sensors button.
   */
  async function startAutomaticBatch(layers: SmokehouseLayerCreate[]) {
    if (!choice?.ready) return setSubmitError('Choose a connected device first.');
    const { device, method } = choice;
    setSubmitError(null);
    setLoading(true);
    try {
      if (method === 'usb') {
        const report = await readSensors();
        if (!report.ok || report.value.sensors.some((sensor) => sensor.status !== 'ok')) {
          setSubmitError('A sensor stopped answering. Check the wires and try again. The batch was not started.');
          return;
        }
      }
      const created = await createSmokehouseBatch({
        batch_code: batchCode.trim(),
        smokehouse_id: smokehouseId.trim(),
        layers,
        reading_mode: 'automatic',
        ...(measurement ? { measurement } : {}),
      });
      const outcome = await reconnectSensors(
        reconnectDeps,
        { device_uid: device.device_uid, status: 'active', connection_method: method },
        created.batch_code,
      );
      refreshAlerts();
      setBatch(await getSmokehouseBatch(created.batch_code).catch(() => created));
      router.replace('/smokehouse/layers');
      if (!outcome.ok) {
        Alert.alert('Batch started, but the device is not connected', `${outcome.message} Use Reconnect Sensors on the batch page.`);
      }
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

  function handleReview() {
    const layers = validate();
    if (!layers) return;
    const automatic = mode === 'automatic';

    const summary = [
      `Batch: ${batchCode.trim()}`,
      `Smokehouse: ${smokehouseId.trim()}`,
      automatic
        ? `Readings: automatic, every 10 minutes\nDevice: ${choice?.device.device_uid ?? ''}${
            choice?.method === 'usb' ? '\nKeep the device plugged in and this app open.' : ''
          }`
        : 'Readings: typed by you',
      `Layer area: ${(layerArea as number).toFixed(2)} m²`,
      volume !== null
        ? `Volume: ${volume.toFixed(2)} m³ (saved as unverified)`
        : 'Volume: not entered',
      ...LAYER_CODES.map(
        (code) => `${code} (${LAYER_NAMES[code]}): ${layerInputs[code]} sheets`,
      ),
      `Total sheets: ${totalSheets}`,
    ].join('\n');

    Alert.alert(automatic ? 'Start automatic reading?' : 'Start this batch?', summary, [
      { text: 'Edit', style: 'cancel' },
      { text: 'Start batch', onPress: () => createBatch(layers) },
    ]);
  }

  // ------------------------------------------------------------
  // STEP 1 — choose how readings will be collected
  // ------------------------------------------------------------
  if (mode === null) {
    return (
      <Screen title="Start a new batch" subtitle="How do you want to take the readings?">
        <FadeInView>
          <ModeCard
            title="Automatic reading"
            description="Your device reads all 3 layers every 10 minutes."
            icon={<WaveMark size={30} tone={colors.textOnPrimary} />}
            featured
            onPress={() => setMode('automatic')}
          />
        </FadeInView>
        <FadeInView delay={80}>
          <ModeCard
            title="Manual reading"
            description="You type the temperature and humidity of each layer."
            icon={<ThermometerMark size={32} tone={colors.primary} />}
            onPress={() => setMode('manual')}
          />
        </FadeInView>
      </Screen>
    );
  }

  // ------------------------------------------------------------
  // MANUAL or AUTOMATIC — device, batch, dimensions, layers, review
  // ------------------------------------------------------------
  const automatic = mode === 'automatic';
  const firstStep = automatic ? 2 : 1;
  return (
    <Screen
      title={automatic ? 'Automatic reading' : 'Manual reading'}
      subtitle={automatic ? 'Choose your device, then fill in the batch.' : 'Fill in the batch. You type the readings later.'}
      onBack={() => setMode(null)}
    >
      <SmokehousePreview
        roofShape={roofShape}
        sheets={layerSheets}
        totalSheets={totalSheets}
        area={layerArea}
        workingSensors={automatic ? (choice?.working ?? []) : null}
      />

      {automatic ? (
        <Section step={1} title="Choose your device">
          <DevicePicker selectedUid={deviceUid} onSelect={setDeviceUid} onChoice={setChoice} />
        </Section>
      ) : null}

      <Section step={firstStep} title="Name the batch">
        <FormField
          label="Batch code"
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
      </Section>

      <Section step={firstStep + 1} title="Smokehouse size">
        <View style={styles.pair}>
          <View style={styles.flex}>
            <FormField
              label="Width (m)"
              value={widthInput}
              onChangeText={setWidthInput}
              placeholder="e.g. 4"
              keyboardType="decimal-pad"
              error={errors.width}
            />
          </View>
          <View style={styles.flex}>
            <FormField
              label="Length (m)"
              value={lengthInput}
              onChangeText={setLengthInput}
              placeholder="e.g. 6"
              keyboardType="decimal-pad"
              error={errors.length}
            />
          </View>
        </View>
        <Fact label="Layer area" value={layerArea !== null ? `${layerArea.toFixed(2)} m²` : '— m²'} />

        <View style={styles.divider} />
        <Text style={styles.groupTitle}>Roof and height (optional)</Text>
        <View style={styles.segmentRow}>
          {(['gable', 'flat'] as const).map((shape) => (
            <Pressable
              key={shape}
              accessibilityRole="button"
              accessibilityState={{ selected: roofShape === shape }}
              onPress={() => setRoofShape(shape)}
              style={[styles.segment, roofShape === shape && styles.segmentSelected]}
            >
              <Text style={[styles.segmentText, roofShape === shape && styles.segmentTextSelected]}>
                {shape === 'flat' ? 'Flat roof' : 'Pitched roof'}
              </Text>
            </Pressable>
          ))}
        </View>
        <View style={styles.pair}>
          <View style={styles.flex}>
            <FormField
              label={roofShape === 'flat' ? 'Height (m)' : 'Wall height (m)'}
              value={eaveInput}
              onChangeText={setEaveInput}
              placeholder="e.g. 2.4"
              keyboardType="decimal-pad"
              error={errors.eave}
            />
          </View>
          {roofShape === 'gable' ? (
            <View style={styles.flex}>
              <FormField
                label="Roof top height (m)"
                value={ridgeInput}
                onChangeText={setRidgeInput}
                placeholder="e.g. 3.4"
                keyboardType="decimal-pad"
                error={errors.ridge}
              />
            </View>
          ) : null}
        </View>
        <Fact label="Volume" value={volume !== null ? `${volume.toFixed(2)} m³` : '— m³'} />
        <Text style={styles.mutedText}>
          The volume is saved for your records as unverified. It does not change the drying-time estimate.
        </Text>
      </Section>

      <Section step={firstStep + 2} title="Rubber sheets in each layer">
        {[...LAYER_CODES].reverse().map((code) => (
          <FormField
            key={code}
            label={`${LAYER_NAMES[code]} (${code})`}
            value={layerInputs[code]}
            onChangeText={(value) =>
              setLayerInputs((previous) => ({ ...previous, [code]: value }))
            }
            placeholder="e.g. 40"
            keyboardType="number-pad"
            error={errors[`${code}.sheets`]}
          />
        ))}
        <Fact label="Total sheets" value={totalSheets !== null ? String(totalSheets) : '—'} />
      </Section>

      {submitError ? (
        <View style={styles.errorBox}>
          <Text style={styles.errorText}>{submitError}</Text>
        </View>
      ) : null}
      {Object.keys(errors).length > 0 ? (
        <Text style={styles.errorText}>Some details are missing or wrong. Check the fields marked in red.</Text>
      ) : null}

      {loading ? (
        <View style={styles.loadingRow}>
          <ActivityIndicator color={colors.primary} />
          <Text style={styles.mutedText}>{automatic ? 'Connecting your device…' : 'Starting the batch…'}</Text>
        </View>
      ) : automatic && !choice?.ready ? (
        <LockedStart text={choice ? 'Connect your device to start' : 'Choose a device to start'} />
      ) : (
        <PrimaryButton label="Review and start" onPress={handleReview} />
      )}
      {automatic && !loading ? <SecondaryButton label="Use manual reading instead" onPress={() => setMode('manual')} /> : null}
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
  icon,
  featured = false,
  onPress,
}: {
  title: string;
  description: string;
  icon: ReactNode;
  featured?: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [styles.modeCard, featured && styles.modeCardFeatured, pressed && { opacity: 0.85 }]}
    >
      <View style={[styles.modeIcon, featured && styles.modeIconFeatured]}>{icon}</View>
      <View style={styles.flex}>
        <Text style={[styles.modeTitle, featured && styles.onDark]}>{title}</Text>
        <Text style={[styles.modeText, featured && styles.onDark]}>{description}</Text>
      </View>
      <Text style={[styles.arrow, featured && styles.onDark]}>{'›'}</Text>
    </Pressable>
  );
}

function Section({ step, title, children }: { step: number; title: string; children: ReactNode }) {
  return (
    <View style={styles.card}>
      <View style={styles.sectionHeader}>
        <View style={styles.stepBadge}>
          <Text style={styles.stepNumber}>{step}</Text>
        </View>
        <Text style={styles.cardTitle}>{title}</Text>
      </View>
      {children}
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

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.fact}>
      <Text style={styles.factLabel}>{label}</Text>
      <Text style={styles.factValue}>{value}</Text>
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
    paddingHorizontal: spacing.lg,
    paddingBottom: spacing.xxl,
    gap: spacing.md,
  },
  title: {
    fontSize: typography.title.fontSize,
    fontWeight: typography.title.fontWeight,
    color: colors.textPrimary,
  },
  subtitle: { fontSize: 15, color: colors.textSecondary, lineHeight: 22 },
  mutedText: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  flex: { flex: 1 },
  card: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    padding: spacing.md,
    gap: spacing.md,
    ...shadows.soft,
  },
  sectionHeader: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm + 4 },
  stepBadge: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: colors.primary,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepNumber: { fontSize: 15, fontWeight: '800', color: colors.textOnPrimary },
  cardTitle: { fontSize: 17, fontWeight: '700', color: colors.textPrimary, flexShrink: 1 },
  groupTitle: { fontSize: 14, fontWeight: '700', color: colors.textPrimary },
  divider: { height: 1, backgroundColor: colors.border },
  pair: { flexDirection: 'row', gap: spacing.md },
  modeCard: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.md,
    minHeight: 124,
    borderRadius: radii.lg,
    backgroundColor: colors.surface,
    padding: spacing.lg,
    ...shadows.soft,
  },
  modeCardFeatured: { backgroundColor: colors.primary },
  modeIcon: {
    width: 60,
    height: 60,
    borderRadius: 30,
    backgroundColor: '#EAF4ED',
    alignItems: 'center',
    justifyContent: 'center',
  },
  modeIconFeatured: { backgroundColor: colors.accent },
  modeTitle: { fontSize: 19, fontWeight: '700', color: colors.textPrimary },
  modeText: { marginTop: spacing.xs, fontSize: 14, lineHeight: 20, color: colors.textSecondary },
  onDark: { color: colors.textOnPrimary },
  arrow: { fontSize: 26, fontWeight: '700', color: colors.primary },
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
  fact: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: spacing.sm },
  factLabel: { fontSize: 14, color: colors.textSecondary },
  factValue: { fontSize: 17, fontWeight: '700', color: colors.textPrimary },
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
