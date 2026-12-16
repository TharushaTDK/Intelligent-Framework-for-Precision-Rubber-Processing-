/**
 * Component 3 — ESP32 USB connection state manager.
 *
 * "connected" is reached ONLY after a valid protocol-v1 hello handshake
 * on an open serial session. USB enumeration or an open port alone never
 * counts. Every asynchronous step is tagged with an epoch; detaching,
 * failing or retrying bumps the epoch, so late replies are discarded and
 * cannot resurrect a dead connection. Nothing is persisted: on every
 * start the real USB state is read again.
 *
 * Pure TypeScript with injected transport and timers (testable in node).
 */
import {
  BAUD_RATE,
  type Command,
  type CommandAck,
  type ConnectionTest,
  type DeviceStatus,
  encodeRequest,
  type HelloInfo,
  LineFramer,
  parseBootFrame,
  parseFrame,
  type SensorReport,
  type Validation,
  validateAck,
  validateConnectionTest,
  validateHelloResponse,
  validateSensorReport,
  validateServerInput,
  validateStatusResponse,
  validateWifiInput,
} from './protocol';

export interface UsbDeviceInfo {
  deviceId: number;
  vendorId: number;
  productId: number;
  deviceName: string;
  manufacturerName: string | null;
  productName: string | null;
  driver: string | null;
  hasPermission: boolean;
}

export type ConnectionKind = 'android_usb' | 'windows_bridge';

/** Development bridge link (Windows USB bridge only). */
export interface BridgeLinkStatus {
  link: 'connecting' | 'connected' | 'unavailable' | 'unauthorized' | 'busy';
  port: 'no_port' | 'open' | 'busy' | 'error' | null;
  portName: string | null;
  message: string | null;
}

export interface TransportHandlers {
  onTransportStatus?(status: BridgeLinkStatus): void;
  onAttached(device: UsbDeviceInfo): void;
  onDetached(deviceId: number): void;
  onData(sessionId: number, bytes: Uint8Array): void;
  onError(sessionId: number, message: string): void;
  onClosed(sessionId: number, reason: string): void;
}

const PROVISIONING_COMMANDS: Command[] = ['set_wifi', 'set_server', 'set_token', 'exit_provisioning'];

export interface UsbTransport {
  readonly kind: ConnectionKind;
  /** False when settings changes are refused (the laptop bridge unless started with --allow-provisioning). */
  readonly allowsProvisioning: boolean;
  readonly platformSupported: boolean;
  readonly nativeAvailable: boolean;
  isUsbHostSupported(): boolean;
  listDevices(): UsbDeviceInfo[];
  requestPermission(deviceId: number): Promise<boolean>;
  open(deviceId: number, baudRate: number): Promise<number>;
  write(text: string): Promise<void>;
  close(): Promise<void>;
  subscribe(handlers: TransportHandlers): () => void;
}

export interface Scheduler {
  setTimeout(callback: () => void, ms: number): unknown;
  clearTimeout(handle: unknown): void;
}

export type UsbPhase =
  | 'unsupported_platform'
  | 'native_module_unavailable'
  | 'usb_host_unavailable'
  | 'disconnected'
  | 'unsupported_device'
  | 'usb_detected'
  | 'permission_required'
  | 'permission_denied'
  | 'opening_port'
  | 'verifying_device'
  | 'connected'
  | 'connection_error'
  | 'disconnected_after_connection';

export interface Esp32UsbState {
  phase: UsbPhase;
  connectionKind: ConnectionKind;
  /** Set only for the Windows development bridge. */
  bridge: BridgeLinkStatus | null;
  /** Attached devices that expose a supported serial interface. */
  devices: UsbDeviceInfo[];
  unsupportedDeviceCount: number;
  selectedDeviceId: number | null;
  /** Only set while connected (from the verified hello). */
  device: HelloInfo | null;
  status: DeviceStatus | null;
  connectionTest: ConnectionTest | null;
  sensorReport: SensorReport | null;
  message: string | null;
  busy: Command | 'permission' | null;
}

export type CommandResult<T> = { ok: true; value: T } | { ok: false; message: string };

export const TIMING = {
  helloTimeoutMs: 2500,
  helloAttempts: 3,
  statusTimeoutMs: 2500,
  statusIntervalMs: 5000,
  statusMissLimit: 2,
  ackTimeoutMs: 5000,
  sensorTimeoutMs: 8000,
  connectionTestTimeoutMs: 45000,
};

const PROVISIONING_LOCKED =
  'Setup is locked on the ESP32. Press its BOOT button once to open setup for 10 minutes, then try again.';

export const INITIAL_STATE: Esp32UsbState = {
  phase: 'disconnected',
  connectionKind: 'android_usb',
  bridge: null,
  devices: [],
  unsupportedDeviceCount: 0,
  selectedDeviceId: null,
  device: null,
  status: null,
  connectionTest: null,
  sensorReport: null,
  message: null,
  busy: null,
};

type PendingRequest = { resolve: (frame: Record<string, unknown> | null) => void; timer: unknown };

export class Esp32UsbController {
  private readonly transport: UsbTransport;
  private readonly scheduler: Scheduler;
  private readonly randomHex: (bytes: number) => string;
  private state: Esp32UsbState = INITIAL_STATE;
  private readonly listeners = new Set<(state: Esp32UsbState) => void>();
  private unsubscribeTransport: (() => void) | null = null;
  private started = false;
  private epoch = 0;
  private sessionId: number | null = null;
  private activeDeviceId: number | null = null;
  private readonly framer = new LineFramer();
  private readonly pending = new Map<string, PendingRequest>();
  private heartbeat: unknown = null;
  private statusMisses = 0;
  private readonly autoRequested = new Set<number>();
  private everConnected = false;
  private requestCounter = 0;

  constructor(transport: UsbTransport, scheduler: Scheduler, randomHex: (bytes: number) => string = defaultRandomHex) {
    this.transport = transport;
    this.scheduler = scheduler;
    this.randomHex = randomHex;
  }

  getState(): Esp32UsbState {
    return this.state;
  }

  subscribe(listener: (state: Esp32UsbState) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  // ----------------------------------------------------------------
  // Lifecycle
  // ----------------------------------------------------------------

  start(): void {
    if (this.started) return;
    this.started = true;
    this.set({ connectionKind: this.transport.kind });
    if (!this.transport.platformSupported) return this.set({ ...INITIAL_STATE, phase: 'unsupported_platform' });
    if (!this.transport.nativeAvailable) return this.set({ ...INITIAL_STATE, phase: 'native_module_unavailable' });
    if (!this.transport.isUsbHostSupported()) return this.set({ ...INITIAL_STATE, phase: 'usb_host_unavailable' });
    this.unsubscribeTransport = this.transport.subscribe({
      onTransportStatus: (status) => this.set({ bridge: status }),
      onAttached: () => this.refresh(),
      onDetached: (deviceId) => this.handleDetached(deviceId),
      onData: (sessionId, bytes) => this.handleData(sessionId, bytes),
      onError: (sessionId) => this.handleSessionLost(sessionId, 'io_error'),
      onClosed: (sessionId, reason) => this.handleSessionLost(sessionId, reason),
    });
    this.refresh();
  }

  stop(): void {
    if (!this.started) return;
    this.started = false;
    this.unsubscribeTransport?.();
    this.unsubscribeTransport = null;
    this.epoch += 1;
    this.teardownSession();
    this.everConnected = false;
    this.autoRequested.clear();
    this.set({ ...INITIAL_STATE, connectionKind: this.transport.kind });
  }

  /** Re-reads attached devices; no effect while a session exists. */
  refresh(): void {
    if (!this.started || this.isTerminalPlatformPhase() || this.activeDeviceId !== null) return;
    const all = this.transport.listDevices();
    const candidates = all.filter((device) => device.driver !== null);
    const base = { devices: candidates, unsupportedDeviceCount: all.length - candidates.length, device: null, status: null };
    if (candidates.length === 0) {
      return this.set({
        ...base,
        selectedDeviceId: null,
        phase: all.length > 0 ? 'unsupported_device' : this.everConnected ? 'disconnected_after_connection' : 'disconnected',
        message: null,
        busy: null,
      });
    }
    let target = candidates.find((device) => device.deviceId === this.state.selectedDeviceId);
    if (!target && candidates.length === 1) target = candidates[0];
    if (!target) {
      // Several serial devices: never pick one silently.
      return this.set({ ...base, selectedDeviceId: null, phase: 'usb_detected', message: null });
    }
    this.set({ ...base, selectedDeviceId: target.deviceId });
    if (!target.hasPermission) {
      this.set({ phase: 'permission_required', message: null });
      if (!this.autoRequested.has(target.deviceId)) {
        this.autoRequested.add(target.deviceId);
        void this.requestPermission();
      }
      return;
    }
    void this.connect(target.deviceId);
  }

  selectDevice(deviceId: number): void {
    if (this.activeDeviceId !== null) return;
    this.set({ selectedDeviceId: deviceId });
    this.refresh();
  }

  /** Shows the Android USB permission dialog for the selected device. */
  async requestPermission(): Promise<void> {
    const deviceId = this.state.selectedDeviceId;
    if (!this.started || deviceId === null || this.state.busy === 'permission' || this.activeDeviceId !== null) return;
    const epoch = this.epoch;
    this.set({ phase: 'permission_required', busy: 'permission', message: null });
    let granted = false;
    try {
      granted = await this.transport.requestPermission(deviceId);
    } catch {
      granted = false;
    }
    if (epoch !== this.epoch || !this.started || this.state.selectedDeviceId !== deviceId) return;
    this.set({ busy: null });
    if (!granted) {
      return this.set({ phase: 'permission_denied', message: 'USB access was not allowed.' });
    }
    void this.connect(deviceId);
  }

  /** Clears an error and evaluates the real USB state again. */
  retry(): void {
    if (!this.started) return;
    this.epoch += 1;
    this.teardownSession();
    this.autoRequested.clear();
    this.set({ message: null, busy: null, phase: this.everConnected ? 'disconnected_after_connection' : 'disconnected' });
    this.refresh();
  }

  /** App returned to the foreground: re-check with fresh evidence. */
  appResumed(): void {
    if (!this.started) return;
    if (this.state.phase === 'connected') {
      this.clearHeartbeat();
      void this.pollStatus(this.epoch);
    } else if (this.activeDeviceId === null) {
      this.refresh();
    }
  }

  // ----------------------------------------------------------------
  // Commands (only while connected)
  // ----------------------------------------------------------------

  async setWifi(ssid: string, password: string): Promise<CommandResult<null>> {
    const invalid = validateWifiInput(ssid, password);
    if (invalid) return { ok: false, message: invalid };
    // The password goes only into the serial frame; it is never stored
    // in state or logged.
    return this.ackCommand('set_wifi', { ssid, password });
  }

  async setServer(url: string, caPem: string): Promise<CommandResult<null>> {
    const invalid = validateServerInput(url, caPem);
    if (invalid) return { ok: false, message: invalid };
    return this.ackCommand('set_server', { url, ca_pem: caPem });
  }

  /**
   * Hands the device credential to the ESP32 for its own Wi-Fi telemetry.
   * The token goes only into the serial frame; never stored in state or logged.
   */
  async setToken(token: string): Promise<CommandResult<null>> {
    if (!/^[A-Za-z0-9_-]{32,256}$/.test(token)) return { ok: false, message: 'The device credential is not valid.' };
    return this.ackCommand('set_token', { token });
  }

  async exitProvisioning(): Promise<CommandResult<null>> {
    return this.ackCommand('exit_provisioning', {});
  }

  async testConnection(): Promise<CommandResult<ConnectionTest>> {
    const result = await this.command('test_connection', {}, TIMING.connectionTestTimeoutMs, validateConnectionTest);
    if (result.ok) this.set({ connectionTest: result.value });
    return result;
  }

  async checkSensors(): Promise<CommandResult<SensorReport>> {
    const result = await this.command('get_sensor_status', {}, TIMING.sensorTimeoutMs, validateSensorReport);
    if (result.ok) this.set({ sensorReport: result.value });
    return result;
  }

  // ----------------------------------------------------------------
  // Internals
  // ----------------------------------------------------------------

  private async ackCommand(command: Command, fields: Record<string, unknown>): Promise<CommandResult<null>> {
    if (!this.transport.allowsProvisioning && PROVISIONING_COMMANDS.includes(command)) {
      return {
        ok: false,
        message: 'Wi-Fi setup is not allowed through this USB bridge. Restart the bridge with --allow-provisioning, or connect the ESP32 to the phone.',
      };
    }
    const result = await this.command<CommandAck>(command, fields, TIMING.ackTimeoutMs, (frame, id) =>
      validateAck(frame, command, id),
    );
    if (!result.ok) return result;
    if (!result.value.ok) {
      const error = result.value.error;
      return { ok: false, message: error === 'provisioning_locked' ? PROVISIONING_LOCKED : `The ESP32 rejected the request (${error}).` };
    }
    void this.pollStatus(this.epoch);
    return { ok: true, value: null };
  }

  private async command<T>(
    command: Command,
    fields: Record<string, unknown>,
    timeoutMs: number,
    validate: (frame: Record<string, unknown>, requestId: string) => Validation<T>,
  ): Promise<CommandResult<T>> {
    if (this.state.phase !== 'connected') return { ok: false, message: 'The ESP32 is not connected.' };
    if (this.state.busy !== null) return { ok: false, message: 'Another ESP32 request is still running.' };
    const epoch = this.epoch;
    const requestId = this.nextRequestId();
    this.set({ busy: command });
    const frame = await this.request(command, requestId, fields, timeoutMs);
    if (epoch !== this.epoch) return { ok: false, message: 'The USB connection changed; the result is unknown.' };
    this.set({ busy: null });
    if (frame === null) return { ok: false, message: 'No reply from the ESP32; the result is unknown.' };
    const checked = validate(frame, requestId);
    return checked.ok ? { ok: true, value: checked.value } : { ok: false, message: `The ESP32 sent an invalid reply (${checked.reason}).` };
  }

  private async connect(deviceId: number): Promise<void> {
    const epoch = ++this.epoch;
    this.activeDeviceId = deviceId;
    this.set({ phase: 'opening_port', message: null, busy: null, device: null, status: null, connectionTest: null, sensorReport: null });
    let sessionId: number;
    try {
      sessionId = await this.transport.open(deviceId, BAUD_RATE);
    } catch {
      if (epoch !== this.epoch) return;
      this.activeDeviceId = null;
      return this.set({ phase: 'connection_error', message: 'The USB serial port could not be opened.' });
    }
    if (epoch !== this.epoch) {
      void this.transport.close().catch(() => undefined);
      return;
    }
    this.sessionId = sessionId;
    this.framer.reset();
    await this.verify(epoch);
  }

  private async verify(epoch: number): Promise<void> {
    this.clearHeartbeat();
    this.set({ phase: 'verifying_device', device: null, status: null });
    for (let attempt = 0; attempt < TIMING.helloAttempts; attempt += 1) {
      const requestId = this.nextRequestId();
      const nonce = this.randomHex(16);
      const frame = await this.request('hello', requestId, { nonce }, TIMING.helloTimeoutMs);
      if (epoch !== this.epoch) return;
      if (frame === null) continue; // no reply yet (device may be booting)
      const checked = validateHelloResponse(frame, requestId, nonce);
      if (!checked.ok) {
        return this.fail(
          epoch,
          checked.reason === 'wrong_device_type'
            ? 'This USB device is not a Component 3 smokehouse ESP32.'
            : checked.reason === 'unsupported_protocol'
              ? 'The ESP32 firmware uses an unsupported protocol version.'
              : `The device answered, but the handshake was invalid (${checked.reason}).`,
        );
      }
      this.everConnected = true;
      this.statusMisses = 0;
      this.set({ phase: 'connected', device: checked.value, message: null });
      if (checked.value.capabilities.includes('set_time')) await this.syncClock(epoch);
      void this.pollStatus(epoch);
      return;
    }
    this.fail(epoch, 'No reply from the Component 3 firmware. Check that it is installed and running.');
  }

  /**
   * Corrects the ESP32's clock (used for its SD card log) from this phone.
   * Best effort: app readings use the phone's time, so a failure here never
   * breaks the connection; the status keeps reporting time_synced = false.
   */
  private async syncClock(epoch: number): Promise<void> {
    if (epoch !== this.epoch) return;
    await this.request('set_time', this.nextRequestId(), { unix_utc: Math.round(Date.now() / 1000) }, TIMING.statusTimeoutMs);
  }

  private async pollStatus(epoch: number): Promise<void> {
    if (epoch !== this.epoch || this.state.phase !== 'connected') return;
    this.clearHeartbeat();
    if (this.state.busy !== null) return this.scheduleHeartbeat(epoch);
    const requestId = this.nextRequestId();
    const frame = await this.request('get_status', requestId, {}, TIMING.statusTimeoutMs);
    if (epoch !== this.epoch || this.state.phase !== 'connected') return;
    const checked = frame === null ? null : validateStatusResponse(frame, requestId);
    if (checked === null || !checked.ok) {
      this.statusMisses += 1;
      if (this.statusMisses >= TIMING.statusMissLimit) {
        return this.fail(epoch, 'The ESP32 stopped responding over USB.');
      }
      return this.scheduleHeartbeat(epoch);
    }
    this.statusMisses = 0;
    if (this.state.device && checked.value.bootId !== this.state.device.bootId) {
      // The board restarted while the cable stayed in: verify again.
      return this.verify(epoch);
    }
    this.set({ status: checked.value });
    this.scheduleHeartbeat(epoch);
  }

  private scheduleHeartbeat(epoch: number): void {
    this.clearHeartbeat();
    this.heartbeat = this.scheduler.setTimeout(() => {
      this.heartbeat = null;
      void this.pollStatus(epoch);
    }, TIMING.statusIntervalMs);
  }

  private clearHeartbeat(): void {
    if (this.heartbeat !== null) this.scheduler.clearTimeout(this.heartbeat);
    this.heartbeat = null;
  }

  private request(
    command: Command,
    requestId: string,
    fields: Record<string, unknown>,
    timeoutMs: number,
  ): Promise<Record<string, unknown> | null> {
    const line = encodeRequest(command, requestId, fields);
    return new Promise((resolve) => {
      const finish = (frame: Record<string, unknown> | null) => {
        const entry = this.pending.get(requestId);
        if (!entry) return; // already settled (duplicate reply)
        this.scheduler.clearTimeout(entry.timer);
        this.pending.delete(requestId);
        resolve(frame);
      };
      const timer = this.scheduler.setTimeout(() => finish(null), timeoutMs);
      this.pending.set(requestId, { resolve: finish, timer });
      this.transport.write(line).catch(() => finish(null));
    });
  }

  private handleData(sessionId: number, bytes: Uint8Array): void {
    if (sessionId !== this.sessionId) return; // stale session
    for (const line of this.framer.push(bytes)) {
      const frame = parseFrame(line);
      if (frame === null) continue; // boot log or noise
      const bootId = parseBootFrame(frame);
      if (bootId !== null) {
        if (this.state.phase === 'connected' && this.state.device?.bootId !== bootId) void this.verify(this.epoch);
        continue;
      }
      const requestId = frame.request_id;
      if (typeof requestId === 'string') this.pending.get(requestId)?.resolve(frame);
      // Unknown or already-answered request ids are ignored.
    }
  }

  private handleDetached(deviceId: number): void {
    this.autoRequested.delete(deviceId);
    if (deviceId === this.activeDeviceId) {
      if (this.state.phase === 'connected') this.everConnected = true;
      this.epoch += 1;
      this.teardownSession();
      this.set({ selectedDeviceId: null, message: null, busy: null });
    } else if (this.state.selectedDeviceId === deviceId) {
      this.set({ selectedDeviceId: null, busy: null });
      this.epoch += 1; // drops a pending permission result
    }
    this.refresh();
  }

  private handleSessionLost(sessionId: number, reason: string): void {
    if (sessionId !== this.sessionId || reason === 'detached') return; // detach is handled separately
    this.fail(this.epoch, 'The USB serial connection closed unexpectedly.');
  }

  private fail(epoch: number, message: string): void {
    if (epoch !== this.epoch) return;
    this.epoch += 1;
    this.teardownSession();
    this.set({ phase: 'connection_error', message, busy: null });
  }

  private teardownSession(): void {
    this.clearHeartbeat();
    for (const entry of [...this.pending.values()]) entry.resolve(null);
    this.pending.clear();
    const hadSession = this.activeDeviceId !== null;
    this.sessionId = null;
    this.activeDeviceId = null;
    this.framer.reset();
    if (hadSession) void this.transport.close().catch(() => undefined);
    this.set({ device: null, status: null, connectionTest: null, sensorReport: null });
  }

  private isTerminalPlatformPhase(): boolean {
    const phase = this.state.phase;
    return phase === 'unsupported_platform' || phase === 'native_module_unavailable' || phase === 'usb_host_unavailable';
  }

  private nextRequestId(): string {
    this.requestCounter += 1;
    return `r${this.requestCounter.toString(36)}-${this.randomHex(4)}`;
  }

  private set(patch: Partial<Esp32UsbState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener(this.state);
  }
}

/** Freshness nonce only (not a security secret). */
function defaultRandomHex(bytes: number): string {
  const values = new Uint8Array(bytes);
  const cryptoApi = (globalThis as { crypto?: { getRandomValues?: (array: Uint8Array) => Uint8Array } }).crypto;
  if (cryptoApi?.getRandomValues) {
    cryptoApi.getRandomValues(values);
  } else {
    for (let i = 0; i < bytes; i += 1) values[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(values, (value) => value.toString(16).padStart(2, '0')).join('');
}
