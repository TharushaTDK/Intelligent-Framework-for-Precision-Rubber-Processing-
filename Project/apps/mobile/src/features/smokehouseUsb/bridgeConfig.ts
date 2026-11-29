/**
 * Development-only selection of the Windows USB bridge transport.
 *
 * Enabled only when ALL hold: a development build (__DEV__), an Android
 * emulator, and EXPO_PUBLIC_C3_USB_BRIDGE=1 when Metro is started. Release
 * builds and real phones always use the direct Android USB module.
 */
import { Platform } from 'react-native';

export const DEFAULT_BRIDGE_URL = 'ws://10.0.2.2:8765'; // emulator alias of the host loopback

export function isAndroidEmulator(): boolean {
  if (Platform.OS !== 'android') return false;
  const constants = Platform.constants as { Fingerprint?: string; Model?: string; Manufacturer?: string };
  const fingerprint = (constants.Fingerprint ?? '').toLowerCase();
  const model = (constants.Model ?? '').toLowerCase();
  return (
    fingerprint.startsWith('generic') ||
    fingerprint.includes('emulator') ||
    fingerprint.includes('sdk_gphone') ||
    model.includes('sdk_gphone') ||
    model.includes('emulator') ||
    model.startsWith('sdk ')
  );
}

export const bridgeConfig = {
  enabled: __DEV__ && process.env.EXPO_PUBLIC_C3_USB_BRIDGE === '1' && isAndroidEmulator(),
  url: process.env.EXPO_PUBLIC_C3_BRIDGE_URL?.trim() || DEFAULT_BRIDGE_URL,
  token: process.env.EXPO_PUBLIC_C3_BRIDGE_TOKEN?.trim() ?? '',
};
