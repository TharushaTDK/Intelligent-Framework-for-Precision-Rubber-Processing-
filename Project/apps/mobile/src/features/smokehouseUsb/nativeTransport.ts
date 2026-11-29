/**
 * Binds the Esp32UsbController to the local Android module
 * (apps/mobile/modules/c3-usb-serial). In Expo Go or on iOS/web the
 * module is absent and the controller reports that honestly.
 */
import { Platform } from 'react-native';

import C3UsbSerial from '../../../modules/c3-usb-serial';
import type { TransportHandlers, UsbDeviceInfo, UsbTransport } from './connection';
import { decodeBase64 } from './protocol';

export function createNativeUsbTransport(): UsbTransport {
  const native = Platform.OS === 'android' ? C3UsbSerial : null;

  return {
    kind: 'android_usb',
    allowsProvisioning: true,
    platformSupported: Platform.OS === 'android',
    nativeAvailable: native !== null,

    isUsbHostSupported: () => native?.isUsbHostSupported() ?? false,

    listDevices: (): UsbDeviceInfo[] => (native ? native.listDevices() : []),

    requestPermission: (deviceId) =>
      native ? native.requestPermission(deviceId) : Promise.resolve(false),

    open: (deviceId, baudRate) =>
      native ? native.open(deviceId, baudRate) : Promise.reject(new Error('USB module unavailable')),

    write: (text) => (native ? native.write(text) : Promise.reject(new Error('USB module unavailable'))),

    close: () => (native ? native.close() : Promise.resolve()),

    subscribe(handlers: TransportHandlers) {
      if (!native) return () => undefined;
      const subscriptions = [
        native.addListener('onAttached', ({ device }) => handlers.onAttached(device)),
        native.addListener('onDetached', ({ deviceId }) => handlers.onDetached(deviceId)),
        native.addListener('onData', ({ sessionId, data }) => handlers.onData(sessionId, decodeBase64(data))),
        native.addListener('onError', ({ sessionId, message }) => handlers.onError(sessionId, message)),
        native.addListener('onClosed', ({ sessionId, reason }) => handlers.onClosed(sessionId, reason)),
      ];
      // Exactly one set of listeners per subscribe call; all removed together.
      return () => subscriptions.forEach((subscription) => subscription.remove());
    },
  };
}
