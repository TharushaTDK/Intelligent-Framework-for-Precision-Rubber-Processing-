/**
 * Component 3 — background fire-risk alert listener (pure helpers).
 *
 * The listener is a native Android foreground service holding a WebSocket
 * to the backend (modules/c3-alert-monitor). These helpers decide what the
 * app shows about it; they never claim more than the service reports.
 */
export type ListenerStatus =
  | 'off'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'lost'
  | 'restricted'
  | 'unauthorized'
  | 'stopped';

export interface ListenerSnapshotLike {
  status: ListenerStatus;
  detail: string | null;
  smokehouseIds: string[];
}

export type ListenerTone = 'ok' | 'pending' | 'problem' | 'idle';

export interface ListenerView {
  label: string;
  tone: ListenerTone;
  explanation: string;
}

const NOT_RECEIVING = 'New fire-risk alerts are NOT being received in the background.';

export function describeListener(snapshot: ListenerSnapshotLike | null, nativeAvailable: boolean): ListenerView {
  if (!nativeAvailable || !snapshot) {
    return {
      label: 'Not available in this build',
      tone: 'idle',
      explanation: 'The background alert listener needs the Component 3 Android development build (not Expo Go).',
    };
  }
  const where = snapshot.smokehouseIds.length ? ` (${snapshot.smokehouseIds.join(', ')})` : '';
  const detail = snapshot.detail ? ` ${snapshot.detail}` : '';
  switch (snapshot.status) {
    case 'connected':
      return {
        label: 'Connected',
        tone: 'ok',
        explanation: `Listening for experimental fire-risk alerts${where}. Connected does not mean conditions are safe.${detail}`,
      };
    case 'connecting':
      return { label: 'Connecting', tone: 'pending', explanation: `Connecting to the backend alert stream…${detail}` };
    case 'reconnecting':
      return { label: 'Reconnecting', tone: 'pending', explanation: `${NOT_RECEIVING}${detail}` };
    case 'lost':
      return { label: 'Connection Lost', tone: 'problem', explanation: `${NOT_RECEIVING}${detail}` };
    case 'restricted':
      return { label: 'Service Restricted by Android', tone: 'problem', explanation: `${NOT_RECEIVING}${detail}` };
    case 'unauthorized':
      return { label: 'Not Authorized', tone: 'problem', explanation: `${NOT_RECEIVING}${detail}` };
    case 'stopped':
      return { label: 'Monitoring Stopped', tone: 'problem', explanation: `${NOT_RECEIVING}${detail}` };
    default:
      return { label: 'Monitoring Service Off', tone: 'idle', explanation: `${NOT_RECEIVING} Alerts still appear while this app is open.` };
  }
}

/** True while the native service delivers notifications itself. */
export function serviceHandlesNotifications(status: ListenerStatus | null | undefined): boolean {
  return status === 'connected';
}

export function isListenerRunning(status: ListenerStatus | null | undefined): boolean {
  return status === 'connecting' || status === 'connected' || status === 'reconnecting' || status === 'lost';
}

/** http(s)://host:port -> ws(s)://host:port/api/v1/smokehouse/ws/alerts */
export function alertStreamUrl(apiBaseUrl: string): string {
  const base = apiBaseUrl.trim().replace(/\/+$/, '');
  if (base.startsWith('https://')) return `wss://${base.slice('https://'.length)}/api/v1/smokehouse/ws/alerts`;
  if (base.startsWith('http://')) return `ws://${base.slice('http://'.length)}/api/v1/smokehouse/ws/alerts`;
  throw new Error('The backend URL must start with http:// or https://');
}

/** Adds a smokehouse to the monitored set (max 10, no duplicates). */
export function withSmokehouse(current: string[], smokehouseId: string): string[] {
  const id = smokehouseId.trim();
  if (!id || current.includes(id)) return current;
  return [...current, id].slice(-10);
}
