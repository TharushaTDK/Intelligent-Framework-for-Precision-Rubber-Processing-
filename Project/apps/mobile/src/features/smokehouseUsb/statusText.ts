/**
 * Display text for the Component 3 ESP32 setup. Each status is derived
 * from its own evidence: a USB handshake says nothing about Wi-Fi, the
 * backend or the sensors, and remote monitoring comes only from the
 * backend's stored telemetry.
 */
import type { Esp32UsbState, UsbPhase } from './connection';

export type Tone = 'neutral' | 'progress' | 'success' | 'warning' | 'error';
export interface StatusLine {
  title: string;
  detail: string;
  tone: Tone;
}

const USB_TEXT: Record<UsbPhase, StatusLine> = {
  unsupported_platform: { title: 'USB Not Available', detail: 'ESP32 USB setup works only in the Android app.', tone: 'warning' },
  native_module_unavailable: {
    title: 'USB Not Available in This Build',
    detail: 'Install the Component 3 Android development build. Expo Go cannot access USB devices.',
    tone: 'warning',
  },
  usb_host_unavailable: { title: 'USB Host Not Supported', detail: 'This phone does not support USB host (OTG) mode.', tone: 'warning' },
  disconnected: { title: 'ESP32 Not Connected', detail: 'Connect your ESP32 using a USB cable.', tone: 'neutral' },
  unsupported_device: {
    title: 'Unsupported USB Device',
    detail: 'The attached USB device has no supported serial interface. Use a data-capable cable and the ESP32 USB port.',
    tone: 'warning',
  },
  usb_detected: { title: 'USB Device Detected', detail: 'Several USB serial devices are attached. Choose your ESP32.', tone: 'progress' },
  permission_required: { title: 'USB Device Detected', detail: 'Allow USB access to verify your ESP32.', tone: 'progress' },
  permission_denied: { title: 'USB Access Not Allowed', detail: 'Allow USB access to verify your ESP32.', tone: 'warning' },
  opening_port: { title: 'Verifying ESP32…', detail: 'Opening the USB connection.', tone: 'progress' },
  verifying_device: { title: 'Verifying ESP32…', detail: 'Checking that the device runs the Component 3 firmware.', tone: 'progress' },
  connected: { title: 'ESP32 Connected', detail: 'Your ESP32 is connected through USB.', tone: 'success' },
  connection_error: { title: 'ESP32 Not Verified', detail: 'The device could not be verified.', tone: 'error' },
  disconnected_after_connection: { title: 'ESP32 Disconnected', detail: 'Reconnect the USB cable to continue setup.', tone: 'warning' },
};

const WAITING_DETAIL = 'The development bridge is running, but no verified ESP32 is connected.';

/** Windows development bridge (Android emulator). */
function bridgeStatus(state: Esp32UsbState): StatusLine {
  const bridge = state.bridge;
  const bridgeUp = bridge?.link === 'connected';
  switch (state.phase) {
    case 'connected':
      return { title: 'ESP32 Connected', detail: 'Your ESP32 is connected through the Windows development bridge.', tone: 'success' };
    case 'opening_port':
    case 'verifying_device':
      return { title: 'ESP32 Detected', detail: 'Verifying device communication...', tone: 'progress' };
    case 'disconnected_after_connection':
      return {
        title: 'ESP32 Disconnected',
        detail: bridgeUp
          ? 'Check the USB connection and reconnect your ESP32.'
          : 'The development bridge stopped. Restart it, then reconnect your ESP32.',
        tone: 'warning',
      };
    case 'connection_error':
      return { title: 'ESP32 Not Verified', detail: state.message ?? 'The device could not be verified.', tone: 'error' };
    default:
      if (bridgeUp) {
        const portNote = bridge.port === 'busy' || bridge.port === 'error' ? ` ${bridge.message ?? ''}`.trimEnd() : '';
        return { title: 'Waiting for ESP32', detail: WAITING_DETAIL + portNote, tone: 'progress' };
      }
      if (bridge?.link === 'unauthorized') {
        return { title: 'ESP32 Not Connected', detail: 'The bridge rejected the session token. Start Metro with the token the bridge printed.', tone: 'warning' };
      }
      if (bridge?.link === 'busy') {
        return { title: 'ESP32 Not Connected', detail: 'Another app instance is already connected to the bridge.', tone: 'warning' };
      }
      return {
        title: 'ESP32 Not Connected',
        detail: 'Connect your ESP32 to your laptop using a USB cable and start the local connection bridge.',
        tone: 'neutral',
      };
  }
}

export function usbStatus(state: Esp32UsbState): StatusLine {
  if (state.connectionKind === 'windows_bridge') return bridgeStatus(state);
  const base = USB_TEXT[state.phase];
  return state.phase === 'connection_error' && state.message ? { ...base, detail: state.message } : base;
}

export function wifiStatus(state: Esp32UsbState): StatusLine {
  if (state.phase !== 'connected' || !state.status) return { title: 'Wi-Fi Unknown', detail: 'Reported by the ESP32 once connected over USB.', tone: 'neutral' };
  const wifi = state.status.wifi;
  switch (wifi.state) {
    case 'connected':
      return { title: 'Wi-Fi Connected', detail: wifi.rssiDbm !== null ? `Signal ${wifi.rssiDbm} dBm.` : 'Reported by the ESP32.', tone: 'success' };
    case 'connecting':
      return { title: 'Wi-Fi Connecting', detail: 'The ESP32 is joining the configured network.', tone: 'progress' };
    case 'failed':
      return { title: 'Wi-Fi Connection Failed', detail: 'Check the network name and password, and the signal at the smokehouse.', tone: 'error' };
    default:
      return { title: 'Wi-Fi Not Configured', detail: 'Enter the smokehouse Wi-Fi network below.', tone: 'neutral' };
  }
}

export function backendStatus(state: Esp32UsbState): StatusLine {
  const test = state.phase === 'connected' ? state.connectionTest : null;
  if (!test) return { title: 'Backend Not Connected', detail: 'Not tested yet.', tone: 'neutral' };
  switch (test.backend) {
    case 'authenticated':
      return {
        title: 'Backend Authenticated',
        detail: test.assignment === 'active' ? 'The device is assigned to an active automatic batch.' : 'The device is not assigned to an active automatic batch.',
        tone: 'success',
      };
    case 'auth_failed':
      return { title: 'Backend Authentication Failed', detail: 'The device credential was rejected (invalid, revoked or not provisioned).', tone: 'error' };
    case 'not_enrolled':
      return { title: 'Device Not Enrolled', detail: 'No device credential is installed. Enrolment needs an authorised installer.', tone: 'warning' };
    case 'skipped':
      return { title: 'Backend Not Connected', detail: test.wifi !== 'connected' ? 'Wi-Fi is not connected.' : 'No server is configured.', tone: 'neutral' };
    default:
      return {
        title: 'Backend Not Connected',
        detail: test.tls === 'failed' ? 'Secure (TLS) connection failed.' : test.dns === 'failed' ? 'Server name could not be resolved.' : 'The server could not be reached.',
        tone: 'error',
      };
  }
}

export function sensorStatus(state: Esp32UsbState): StatusLine {
  const report = state.phase === 'connected' ? state.sensorReport : null;
  if (!report) return { title: 'Sensors Not Verified', detail: 'Run a sensor check.', tone: 'neutral' };
  const okCount = report.sensors.filter((sensor) => sensor.status === 'ok').length;
  if (okCount === 3) {
    return { title: 'Sensor Verification Complete', detail: 'All three layer sensors answered with valid values (not a calibration).', tone: 'success' };
  }
  if (report.bus === 'not_configured') {
    return { title: 'Sensors Not Verified', detail: 'The firmware has no sensor wiring configured.', tone: 'warning' };
  }
  return { title: 'Sensors Not Verified', detail: `${okCount} of 3 layer sensors answered correctly.`, tone: 'warning' };
}

/** Remote monitoring comes only from the backend batch status. */
export function remoteMonitoringStatus(monitoringStatus: string | undefined, batchStatus: string | undefined): StatusLine {
  if (batchStatus !== 'active' || monitoringStatus === 'ended') return { title: 'Automatic Monitoring Ended', detail: 'The batch is closed.', tone: 'neutral' };
  switch (monitoringStatus) {
    case 'receiving_telemetry':
      return { title: 'Automatic Monitoring Active', detail: 'Authenticated sensor readings were stored in the last 30 minutes.', tone: 'success' };
    case 'telemetry_stale':
      return { title: 'No Recent Sensor Readings', detail: 'No authenticated readings in the last 30 minutes.', tone: 'warning' };
    case 'device_assigned_unverified':
      return { title: 'Waiting for First Readings', detail: 'A device is assigned; no authenticated readings yet.', tone: 'progress' };
    case 'awaiting_device':
      return { title: 'Waiting for a Device', detail: 'No device is assigned to this batch.', tone: 'neutral' };
    default:
      return { title: 'Manual Monitoring', detail: 'Readings are entered by hand.', tone: 'neutral' };
  }
}
