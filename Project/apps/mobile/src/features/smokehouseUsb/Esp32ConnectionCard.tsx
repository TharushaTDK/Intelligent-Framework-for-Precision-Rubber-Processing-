import { useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, TextInput, View } from 'react-native';

import { PrimaryButton } from '../../components/PrimaryButton';
import { SecondaryButton } from '../../components/SecondaryButton';
import { colors, radii, spacing } from '../../constants/theme';
import { backendStatus, sensorStatus, type StatusLine, type Tone, usbStatus, wifiStatus } from './statusText';
import { useEsp32Usb } from './useEsp32Usb';

const TONE_COLOR: Record<Tone, string> = {
  neutral: colors.textSecondary,
  progress: colors.warning,
  success: colors.success,
  warning: colors.warning,
  error: colors.critical,
};

const IN_PROGRESS = new Set(['opening_port', 'verifying_device']);

/**
 * ESP32 Device Connection — Component 3 automatic setup.
 * Every line comes from fresh native USB evidence or a reply from the
 * device; nothing here is assumed or simulated.
 */
export function Esp32ConnectionCard() {
  const { state, controller } = useEsp32Usb();
  const [ssid, setSsid] = useState('');
  const [password, setPassword] = useState('');
  const [feedback, setFeedback] = useState<string | null>(null);

  const usb = usbStatus(state);
  const connected = state.phase === 'connected';
  const viaBridge = state.connectionKind === 'windows_bridge';
  const working = state.busy !== null && state.busy !== 'permission';

  async function run(action: () => Promise<{ ok: true } | { ok: false; message: string }>, success: string) {
    setFeedback(null);
    const result = await action();
    setFeedback(result.ok ? success : result.message);
  }

  return (
    <View style={styles.card}>
      <Text style={styles.heading}>ESP32 Device Connection</Text>
      <Headline line={usb} spinning={IN_PROGRESS.has(state.phase) || state.busy === 'permission'} />

      {state.phase === 'usb_detected'
        ? state.devices.map((device) => (
            <SecondaryButton
              key={device.deviceId}
              label={`${device.productName ?? device.deviceName} (${device.driver})`}
              onPress={() => controller.selectDevice(device.deviceId)}
            />
          ))
        : null}

      {(state.phase === 'permission_required' || state.phase === 'permission_denied') && state.busy !== 'permission' ? (
        <PrimaryButton label="Allow USB access" onPress={() => void controller.requestPermission()} />
      ) : null}

      {state.phase === 'connection_error' || state.phase === 'unsupported_device' ? (
        <SecondaryButton label="Try again" onPress={() => controller.retry()} />
      ) : null}

      {viaBridge ? (
        <View style={styles.details}>
          <Detail label="Connection type" value="Windows USB Bridge (development)" />
          <Detail
            label="Bridge"
            value={
              state.bridge?.link === 'connected'
                ? 'Connected'
                : state.bridge?.link === 'connecting'
                  ? 'Connecting…'
                  : state.bridge?.link === 'unauthorized'
                    ? 'Token rejected'
                    : 'Not running'
            }
          />
          <Detail
            label="Serial port"
            value={
              state.bridge?.link !== 'connected'
                ? '—'
                : state.bridge.port === 'open'
                  ? `${state.bridge.portName ?? ''} open`
                  : `${state.bridge.portName ?? ''} ${state.bridge.port === 'busy' ? 'in use' : 'not available'}`
            }
          />
          <Detail label="ESP32 verification" value={connected ? 'Verified (handshake)' : 'Not verified'} />
        </View>
      ) : null}

      {connected && state.device ? (
        <View style={styles.details}>
          <Detail label="Device identity" value={state.device.deviceUid} />
          <Detail label="Firmware" value={state.device.firmwareVersion} />
          {state.device.board ? <Detail label="Board (reported)" value={state.device.board} /> : null}
          <Detail label="USB" value={viaBridge ? 'Connected via Windows bridge (handshake verified)' : 'Connected (handshake verified)'} />
          <Detail
            label="Setup access"
            value={
              state.status?.provisioningOpen
                ? `Open (${Math.ceil(state.status.provisioningRemainingS / 60)} min left)`
                : 'Locked — press BOOT on the ESP32 to open'
            }
          />
        </View>
      ) : null}

      <View style={styles.divider} />
      <StatusRow label="Wi-Fi" line={wifiStatus(state)} />
      <StatusRow label="Backend" line={backendStatus(state)} />
      <StatusRow label="Sensors" line={sensorStatus(state)} />
      <StatusRow
        label="Device enrolment"
        line={{
          title: 'Development Registration',
          detail:
            'When you start automatic monitoring, this ESP32 is registered on your local backend (development only). Installer sign-in for real deployments does not exist yet.',
          tone: 'neutral',
        }}
      />

      {connected && viaBridge ? (
        <View style={styles.form}>
          <Text style={styles.muted}>
            Device settings (Wi-Fi, server) are disabled over the development bridge. Status checks only.
          </Text>
          {working ? (
            <View style={styles.row}>
              <ActivityIndicator color={colors.primary} />
              <Text style={styles.muted}>Waiting for the ESP32…</Text>
            </View>
          ) : (
            <>
              <SecondaryButton label="Test Wi-Fi and backend" onPress={() => void run(() => controller.testConnection(), 'Connection test finished.')} />
              <SecondaryButton label="Check sensors" onPress={() => void run(() => controller.checkSensors(), 'Sensor check finished.')} />
            </>
          )}
          {feedback ? <Text style={styles.muted}>{feedback}</Text> : null}
        </View>
      ) : null}

      {connected && !viaBridge ? (
        <View style={styles.form}>
          <Text style={styles.formTitle}>Smokehouse Wi-Fi</Text>
          <TextInput
            value={ssid}
            onChangeText={setSsid}
            placeholder="Network name (SSID)"
            placeholderTextColor={colors.textSecondary}
            autoCapitalize="none"
            autoCorrect={false}
            style={styles.input}
          />
          <TextInput
            value={password}
            onChangeText={setPassword}
            placeholder="Password"
            placeholderTextColor={colors.textSecondary}
            secureTextEntry
            autoCapitalize="none"
            autoCorrect={false}
            autoComplete="off"
            style={styles.input}
          />
          {working ? (
            <View style={styles.row}>
              <ActivityIndicator color={colors.primary} />
              <Text style={styles.muted}>Waiting for the ESP32…</Text>
            </View>
          ) : (
            <>
              <PrimaryButton
                label="Send Wi-Fi settings"
                onPress={() =>
                  void run(async () => {
                    const result = await controller.setWifi(ssid.trim(), password);
                    if (result.ok) setPassword('');
                    return result;
                  }, 'Wi-Fi settings saved on the ESP32. Status updates above.')
                }
              />
              <SecondaryButton label="Test Wi-Fi and backend" onPress={() => void run(() => controller.testConnection(), 'Connection test finished.')} />
              <SecondaryButton label="Check sensors" onPress={() => void run(() => controller.checkSensors(), 'Sensor check finished.')} />
            </>
          )}
          {feedback ? <Text style={styles.muted}>{feedback}</Text> : null}
          {state.sensorReport ? (
            <View style={styles.details}>
              {state.sensorReport.sensors.map((sensor) => (
                <Detail
                  key={sensor.layerCode}
                  label={sensor.layerCode}
                  value={
                    sensor.status === 'ok'
                      ? `${(sensor.temperatureC as number).toFixed(1)} °C, ${(sensor.humidityPct as number).toFixed(1)} % (live USB check, not stored)`
                      : sensor.status.replace(/_/g, ' ')
                  }
                />
              ))}
            </View>
          ) : null}
        </View>
      ) : null}
    </View>
  );
}

function Headline({ line, spinning }: { line: StatusLine; spinning: boolean }) {
  return (
    <View style={styles.headline} accessibilityRole="summary" accessibilityLabel={`${line.title}. ${line.detail}`}>
      <View style={styles.row}>
        {spinning ? <ActivityIndicator color={colors.primary} /> : <View style={[styles.dot, { backgroundColor: TONE_COLOR[line.tone] }]} />}
        <Text style={styles.title}>{line.title}</Text>
      </View>
      <Text style={styles.muted}>{line.detail}</Text>
    </View>
  );
}

function StatusRow({ label, line }: { label: string; line: StatusLine }) {
  return (
    <View style={styles.statusRow}>
      <View style={styles.row}>
        <View style={[styles.dot, { backgroundColor: TONE_COLOR[line.tone] }]} />
        <Text style={styles.statusLabel}>{label}:</Text>
        <Text style={styles.statusValue}>{line.title}</Text>
      </View>
      <Text style={styles.muted}>{line.detail}</Text>
    </View>
  );
}

function Detail({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.detailRow}>
      <Text style={styles.detailLabel}>{label}</Text>
      <Text style={styles.detailValue} selectable>
        {value}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: radii.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: spacing.md,
    gap: spacing.sm,
  },
  heading: { fontSize: 15, fontWeight: '700', color: colors.textPrimary },
  headline: { gap: spacing.xs },
  title: { fontSize: 17, fontWeight: '700', color: colors.textPrimary },
  row: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, flexWrap: 'wrap' },
  dot: { width: 10, height: 10, borderRadius: 5 },
  muted: { fontSize: 12, color: colors.textSecondary, lineHeight: 18 },
  details: { gap: spacing.xs, paddingTop: spacing.xs },
  detailRow: { flexDirection: 'row', justifyContent: 'space-between', gap: spacing.sm },
  detailLabel: { fontSize: 12, fontWeight: '600', color: colors.textSecondary },
  detailValue: { fontSize: 12, color: colors.textPrimary, flexShrink: 1, textAlign: 'right' },
  divider: { height: 1, backgroundColor: colors.border, marginVertical: spacing.xs },
  statusRow: { gap: 2 },
  statusLabel: { fontSize: 13, fontWeight: '600', color: colors.textPrimary },
  statusValue: { fontSize: 13, color: colors.textPrimary },
  form: { gap: spacing.sm, paddingTop: spacing.sm },
  formTitle: { fontSize: 14, fontWeight: '700', color: colors.textPrimary },
  input: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: radii.md,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    fontSize: 15,
    color: colors.textPrimary,
    backgroundColor: colors.surface,
  },
});
