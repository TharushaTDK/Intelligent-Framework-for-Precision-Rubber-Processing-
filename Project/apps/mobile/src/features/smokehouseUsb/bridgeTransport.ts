/**
 * Windows USB serial bridge transport (DEVELOPMENT ONLY, Android emulator).
 *
 * Talks to iot/component_3_smokehouse/bridge/usb_bridge.py over a loopback
 * WebSocket and presents the bridged COM port to the existing
 * Esp32UsbController as one more USB serial device. The controller's hello
 * handshake still decides "connected": an open WebSocket or COM port never
 * does. Each bridge serial session maps to one USB session, so bytes from
 * an earlier session are ignored.
 *
 * Pure TypeScript with an injected WebSocket factory (testable in node).
 */
import type { BridgeLinkStatus, Scheduler, TransportHandlers, UsbDeviceInfo, UsbTransport } from './connection';
import { decodeBase64 } from './protocol';

export interface WebSocketLike {
  readonly readyState: number;
  send(data: string): void;
  close(code?: number, reason?: string): void;
  onopen: ((event: unknown) => void) | null;
  onmessage: ((event: { data: unknown }) => void) | null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null;
  onerror: ((event: unknown) => void) | null;
}

export interface BridgeTransportOptions {
  url: string;
  token: string;
  createSocket: (url: string) => WebSocketLike;
  scheduler: Scheduler;
  reconnectMs?: number;
}

export const BRIDGE_PROTOCOL = 1;
const OPEN = 1;

export function createBridgeTransport(options: BridgeTransportOptions): UsbTransport {
  const reconnectMs = options.reconnectMs ?? 3000;
  let handlers: TransportHandlers | null = null;
  let socket: WebSocketLike | null = null;
  let reconnectTimer: unknown = null;
  let status: BridgeLinkStatus = { link: 'unavailable', port: null, portName: null, message: null };
  let session: number | null = null;
  // Reported by the bridge (started with --allow-provisioning); refused otherwise.
  let bridgeAllowsProvisioning = false;

  const deviceId = () => 50000 + hash(status.portName ?? '');
  const device = (): UsbDeviceInfo => ({
    deviceId: deviceId(),
    vendorId: 0,
    productId: 0,
    deviceName: status.portName ?? 'bridge',
    manufacturerName: null,
    productName: `Windows ${status.portName ?? 'COM port'}`,
    driver: 'windows_bridge',
    hasPermission: true,
  });

  function publish(patch: Partial<BridgeLinkStatus>) {
    status = { ...status, ...patch };
    handlers?.onTransportStatus?.(status);
  }

  function endSession() {
    if (session === null) return;
    const ended = session;
    const id = deviceId();
    session = null;
    handlers?.onClosed(ended, 'detached');
    handlers?.onDetached(id);
  }

  function scheduleReconnect() {
    if (!handlers || reconnectTimer !== null) return;
    reconnectTimer = options.scheduler.setTimeout(() => {
      reconnectTimer = null;
      connect();
    }, reconnectMs);
  }

  function handleMessage(raw: unknown) {
    if (typeof raw !== 'string' || raw.length > 64 * 1024) return;
    let message: Record<string, unknown>;
    try {
      const parsed: unknown = JSON.parse(raw);
      if (typeof parsed !== 'object' || parsed === null) return;
      message = parsed as Record<string, unknown>;
    } catch {
      return;
    }
    switch (message.type) {
      case 'bridge_hello':
        if (message.bridge_protocol !== BRIDGE_PROTOCOL) {
          publish({ link: 'unavailable', message: 'Unsupported bridge version.' });
          socket?.close(1000);
          return;
        }
        bridgeAllowsProvisioning = message.allows_provisioning === true;
        publish({ link: 'connected', message: null });
        return;
      case 'port_status': {
        const state = message.state;
        const port = state === 'open' || state === 'busy' || state === 'error' ? state : 'no_port';
        const nextSession = port === 'open' && Number.isInteger(message.session) ? (message.session as number) : null;
        if (session !== null && session !== nextSession) endSession(); // unplugged or reopened
        publish({
          port,
          portName: typeof message.port === 'string' ? message.port : null,
          message: typeof message.message === 'string' ? message.message : null,
        });
        if (nextSession !== null && nextSession !== session) {
          session = nextSession;
          handlers?.onAttached(device());
        }
        return;
      }
      case 'serial_data':
        if (session !== null && message.session === session && typeof message.data === 'string') {
          handlers?.onData(session, decodeBase64(message.data));
        }
        return;
      default:
        // Bridge errors (e.g. command_not_allowed) leave the request
        // unanswered; the controller then reports an unknown result.
        return;
    }
  }

  function connect() {
    if (!handlers || socket) return;
    publish({ link: 'connecting' });
    let ws: WebSocketLike;
    try {
      ws = options.createSocket(options.url);
    } catch {
      publish({ link: 'unavailable', port: null, message: null });
      scheduleReconnect();
      return;
    }
    socket = ws;
    ws.onopen = () => ws.send(JSON.stringify({ type: 'auth', token: options.token }));
    ws.onmessage = (event) => {
      if (socket === ws) handleMessage(event.data);
    };
    ws.onerror = () => undefined; // onclose follows
    ws.onclose = (event) => {
      if (socket !== ws) return;
      socket = null;
      endSession();
      publish({
        link: event.code === 4401 ? 'unauthorized' : event.code === 4409 ? 'busy' : 'unavailable',
        port: null,
        message: null,
      });
      scheduleReconnect();
    };
  }

  return {
    kind: 'windows_bridge',
    get allowsProvisioning() {
      return bridgeAllowsProvisioning;
    },
    platformSupported: true,
    nativeAvailable: true,
    isUsbHostSupported: () => true,
    listDevices: () => (session !== null ? [device()] : []),
    requestPermission: () => Promise.resolve(true),
    open: (id) => (session !== null && id === deviceId() ? Promise.resolve(session) : Promise.reject(new Error('Bridge port is not open'))),
    write: (text) => {
      if (!socket || socket.readyState !== OPEN || session === null) return Promise.reject(new Error('Bridge not connected'));
      socket.send(JSON.stringify({ type: 'serial_write', line: text.replace(/\n$/, '') }));
      return Promise.resolve();
    },
    // The bridge keeps the COM port; closing a session only stops using it.
    close: () => Promise.resolve(),
    subscribe(next) {
      handlers = next;
      handlers.onTransportStatus?.(status);
      connect();
      return () => {
        handlers = null;
        if (reconnectTimer !== null) options.scheduler.clearTimeout(reconnectTimer);
        reconnectTimer = null;
        const closing = socket;
        socket = null;
        session = null;
        status = { link: 'unavailable', port: null, portName: null, message: null };
        closing?.close(1000, 'app stopped');
      };
    },
  };
}

function hash(text: string): number {
  let value = 0;
  for (let i = 0; i < text.length; i += 1) value = (value * 31 + text.charCodeAt(i)) % 10000;
  return value;
}
