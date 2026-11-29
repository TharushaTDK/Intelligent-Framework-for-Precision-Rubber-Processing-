/**
 * Component 3 — JavaScript binding of the local Android USB serial module.
 *
 * Returns null where the native module is not compiled in (Expo Go, iOS,
 * web), so callers can report "native module unavailable" honestly.
 */
import { NativeModule, requireOptionalNativeModule } from 'expo';

export type NativeUsbDriver = 'cdc_acm' | 'cp21xx' | 'ch34x' | 'ftdi' | 'prolific' | 'other';

export interface NativeUsbDevice {
  deviceId: number;
  vendorId: number;
  productId: number;
  deviceName: string;
  manufacturerName: string | null;
  productName: string | null;
  /** Serial driver able to talk to the device, or null if none. */
  driver: NativeUsbDriver | null;
  hasPermission: boolean;
}

export type C3UsbSerialEvents = {
  onAttached(event: { device: NativeUsbDevice }): void;
  onDetached(event: { deviceId: number }): void;
  /** `data` is base64; `sessionId` identifies the open port. */
  onData(event: { sessionId: number; data: string }): void;
  onError(event: { sessionId: number; message: string }): void;
  onClosed(event: { sessionId: number; reason: string }): void;
};

declare class C3UsbSerialNativeModule extends NativeModule<C3UsbSerialEvents> {
  isUsbHostSupported(): boolean;
  listDevices(): NativeUsbDevice[];
  requestPermission(deviceId: number): Promise<boolean>;
  /** Opens the device's first serial port; resolves to a new session id. */
  open(deviceId: number, baudRate: number): Promise<number>;
  write(text: string): Promise<void>;
  close(): Promise<void>;
}

const C3UsbSerial = requireOptionalNativeModule<C3UsbSerialNativeModule>('C3UsbSerial');

export default C3UsbSerial;
