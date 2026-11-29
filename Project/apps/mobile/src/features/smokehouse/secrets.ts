/**
 * Component 3 secret storage (Android Keystore-encrypted, via the local native
 * module), used for the USB relay's device credential. In builds without the
 * native module (Expo Go) nothing secret is written to disk.
 */
import C3AlertMonitor from '../../../modules/c3-alert-monitor';

export interface SecretStorage {
  get(name: string): string | null;
  set(name: string, value: string): void;
  delete(name: string): void;
}

function nativeStorage(): SecretStorage | null {
  const native = C3AlertMonitor;
  if (!native) return null;
  return {
    get: (name) => native.secureGet(name),
    set: (name, value) => native.secureSet(name, value),
    delete: (name) => native.secureDelete(name),
  };
}

export const secretStorage: SecretStorage | null = nativeStorage();
