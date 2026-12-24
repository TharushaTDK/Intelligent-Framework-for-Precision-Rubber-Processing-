import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radii, spacing } from '../../constants/theme';
import type { Esp32UsbController, Esp32UsbState } from '../smokehouseUsb/connection';
import { usbStatus } from '../smokehouseUsb/statusText';

/** One short line about the USB cable, and only the button that helps now. */
export function UsbHelp({ usb, controller }: { usb: Esp32UsbState; controller: Esp32UsbController }) {
  if (usb.phase === 'connected') return null;
  const searching = usb.phase === 'opening_port' || usb.phase === 'verifying_device' || usb.busy === 'permission';
  if (searching) {
    return (
      <View style={styles.row}>
        <ActivityIndicator color={colors.primary} />
        <Text style={styles.text}>Connecting to the device…</Text>
      </View>
    );
  }
  const needsPermission = usb.phase === 'permission_required' || usb.phase === 'permission_denied';
  return (
    <View style={styles.box}>
      <Text style={styles.text}>{usbStatus(usb).detail}</Text>
      <View style={styles.row}>
        {usb.phase === 'usb_detected'
          ? usb.devices.map((item) => (
              <HelpButton key={item.deviceId} label={item.productName ?? item.deviceName} onPress={() => controller.selectDevice(item.deviceId)} />
            ))
          : null}
        {needsPermission ? (
          <HelpButton label="Allow USB access" onPress={() => void controller.requestPermission()} />
        ) : (
          <HelpButton label="Search again" onPress={() => controller.retry()} />
        )}
      </View>
    </View>
  );
}

export function HelpButton({ label, onPress }: { label: string; onPress: () => void }) {
  return (
    <Pressable accessibilityRole="button" onPress={onPress} style={({ pressed }) => [styles.button, pressed && styles.pressed]}>
      <Text style={styles.buttonText}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  box: { gap: spacing.sm },
  row: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', gap: spacing.sm },
  text: { fontSize: 13, color: colors.textSecondary, lineHeight: 19, flexShrink: 1 },
  button: { minHeight: 44, justifyContent: 'center', borderRadius: radii.pill, borderWidth: 1.5, borderColor: colors.primary, paddingHorizontal: spacing.md },
  buttonText: { fontSize: 14, fontWeight: '700', color: colors.primary },
  pressed: { opacity: 0.75 },
});
