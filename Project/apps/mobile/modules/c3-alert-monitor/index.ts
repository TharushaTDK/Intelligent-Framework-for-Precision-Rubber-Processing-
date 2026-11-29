/**
 * Component 3 — JavaScript binding of the native fire-risk alert listener
 * (Android foreground service + WebSocket) and of the Keystore-encrypted
 * secret storage. Returns null where the native
 * module is not compiled in (Expo Go, iOS, web).
 */
import { NativeModule, requireOptionalNativeModule } from 'expo';

export type AlertListenerStatus =
  | 'off'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'lost'
  | 'restricted'
  | 'unauthorized'
  | 'stopped';

export interface AlertListenerSnapshot {
  status: AlertListenerStatus;
  detail: string | null;
  smokehouseIds: string[];
  connectedAt: number | null;
  lastMessageAt: number | null;
  lastEventAt: number | null;
  serviceAlive: boolean;
}

export type C3AlertMonitorEvents = {
  onStatus(snapshot: AlertListenerSnapshot): void;
};

declare class C3AlertMonitorNativeModule extends NativeModule<C3AlertMonitorEvents> {
  getStatus(): AlertListenerSnapshot;
  notificationsEnabled(): boolean;
  start(url: string, key: string, smokehouseIds: string[]): Promise<void>;
  stop(): Promise<void>;
  wasNotified(id: string): boolean;
  markNotified(id: string): void;
  /** Android Keystore-encrypted storage for Component 3 secrets. */
  secureSet(name: string, value: string): void;
  secureGet(name: string): string | null;
  secureDelete(name: string): void;
}

const C3AlertMonitor = requireOptionalNativeModule<C3AlertMonitorNativeModule>('C3AlertMonitor');

export default C3AlertMonitor;
