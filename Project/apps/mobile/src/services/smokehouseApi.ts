import type { PreviewRequest, PreviewResult } from '../features/smokehouse/liveDemo';
import type {
  AlertsOverview,
  DeviceConnected,
  DeviceCredential,
  DeviceList,
  DeviceStatus,
  BatchAlertHistory,
  BatchRecommendations,
  LayerCode,
  SmokehouseBatchCreate,
  SmokehouseBatchListResponse,
  SmokehouseBatchResponse,
  SmokehouseBatchStatusUpdate,
  SmokehouseDashboardResponse,
  SmokehouseLatestStatusResponse,
  SmokehouseLayerHistoryResponse,
  SmokehouseReadingCreate,
  SmokehouseReadingPredictionResponse,
} from '../types/smokehouse';

/**
 * Development-only API base URL.
 *
 * The Android emulator reaches the host FastAPI backend through:
 *   adb -s emulator-5554 reverse tcp:8000 tcp:8000
 * which forwards the emulator's own 127.0.0.1:8000 to the host's
 * 127.0.0.1:8000. This must be re-created whenever the emulator
 * or ADB server restarts.
 */
export const SMOKEHOUSE_API_BASE_URL = 'http://127.0.0.1:8000';

const SMOKEHOUSE_PREFIX = '/api/v1/smokehouse';

export class SmokehouseApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'SmokehouseApiError';
    this.status = status;
  }
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };

    if (typeof body.detail === 'string') {
      return body.detail;
    }

    if (Array.isArray(body.detail)) {
      const messages = body.detail
        .map((entry) =>
          entry && typeof entry === 'object' && 'msg' in entry
            ? String((entry as { msg: unknown }).msg)
            : null,
        )
        .filter((msg): msg is string => Boolean(msg));

      if (messages.length > 0) {
        return messages.join(' ');
      }
    }
  } catch {
    // Response body was not JSON; fall through to the status text.
  }

  return response.statusText || `Request failed with status ${response.status}`;
}

async function request<TResponse>(
  path: string,
  init?: RequestInit,
): Promise<TResponse> {
  const response = await fetch(`${SMOKEHOUSE_API_BASE_URL}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...init?.headers,
    },
  });

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new SmokehouseApiError(message, response.status);
  }

  return (await response.json()) as TResponse;
}

// ============================================================
// BATCH
// ============================================================

export function createSmokehouseBatch(
  payload: SmokehouseBatchCreate,
): Promise<SmokehouseBatchResponse> {
  return request<SmokehouseBatchResponse>(`${SMOKEHOUSE_PREFIX}/batches`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

// ============================================================
// READING + ML INFERENCE
// ============================================================

export function createSmokehouseReading(
  payload: SmokehouseReadingCreate,
): Promise<SmokehouseReadingPredictionResponse> {
  return request<SmokehouseReadingPredictionResponse>(
    `${SMOKEHOUSE_PREFIX}/readings`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

/** Live Demo only: the same models, but nothing is saved. */
export function previewSmokehousePrediction(payload: PreviewRequest): Promise<PreviewResult> {
  return request<PreviewResult>(`${SMOKEHOUSE_PREFIX}/predict-preview`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

// ============================================================
// ESP32 DEVICE MANAGEMENT
// ============================================================

export function listDevices(): Promise<DeviceList> {
  return request<DeviceList>(`${SMOKEHOUSE_PREFIX}/devices`);
}

export function getDevice(deviceUid: string): Promise<DeviceStatus> {
  return request<DeviceStatus>(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}`);
}

/** Register (or re-enrol / move) the ESP32 for a smokehouse; returns a NEW credential once. */
export function enrollDevice(payload: {
  smokehouse_id: string;
  device_uid: string;
  hardware_model?: string;
  firmware_version?: string;
}): Promise<DeviceCredential> {
  return request<DeviceCredential>(`${SMOKEHOUSE_PREFIX}/devices`, { method: 'POST', body: JSON.stringify(payload) });
}

/** Switch connection method: new credential for that path; the old one stops working. */
export function rotateDeviceCredential(deviceUid: string, method: 'usb' | 'wifi'): Promise<DeviceCredential> {
  return request<DeviceCredential>(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}/credential`, {
    method: 'POST',
    body: JSON.stringify({ method }),
  });
}

export function assignDevice(
  deviceUid: string,
  batchCode: string,
): Promise<{ device_uid: string; batch_code: string; monitoring_status: string }> {
  return request(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}/assign`, {
    method: 'POST',
    body: JSON.stringify({ batch_code: batchCode }),
  });
}

export function releaseDevice(deviceUid: string): Promise<DeviceStatus> {
  return request<DeviceStatus>(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}/release`, { method: 'POST' });
}

export function revokeDevice(deviceUid: string): Promise<DeviceStatus> {
  return request<DeviceStatus>(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}/revoke`, { method: 'POST' });
}

/** A server started before these device actions existed answers with a bare "Not Found". */
async function deviceAction<TResponse>(path: string, init: RequestInit): Promise<TResponse> {
  try {
    return await request<TResponse>(path, init);
  } catch (error) {
    if (error instanceof SmokehouseApiError && (error.message === 'Not Found' || error.message === 'Method Not Allowed')) {
      throw new SmokehouseApiError('The backend is an older version. Restart the backend once, then try again.', error.status);
    }
    throw error;
  }
}

/** Connect or reconnect (also after a revoke) the ESP32 to a running automatic batch. */
export function connectDevice(deviceUid: string, batchCode: string, newCredential: boolean): Promise<DeviceConnected> {
  return deviceAction(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}/connect`, {
    method: 'POST',
    body: JSON.stringify({ batch_code: batchCode, new_credential: newCredential }),
  });
}

/** Deletes the device from the database; stored readings and predictions are kept. */
export function deleteDevice(deviceUid: string): Promise<{ device_uid: string }> {
  return deviceAction(`${SMOKEHOUSE_PREFIX}/devices/${encodeURIComponent(deviceUid)}`, { method: 'DELETE' });
}

/**
 * Sends one telemetry message as the ESP32 (bearer = its device token).
 * Returns the HTTP status and parsed body without throwing, so the relay
 * can apply the device response policy. Network failure -> status 0.
 */
export async function postDeviceTelemetry(
  token: string,
  payload: unknown,
): Promise<{ status: number; body: unknown }> {
  try {
    const response = await fetch(`${SMOKEHOUSE_API_BASE_URL}${SMOKEHOUSE_PREFIX}/device/telemetry`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
      body: JSON.stringify(payload),
    });
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    return { status: response.status, body };
  } catch {
    return { status: 0, body: null };
  }
}

// ============================================================
// DASHBOARD — ALL BATCHES WITH THEIR LATEST STORED STATE
// ============================================================

export function listDashboardBatches(): Promise<SmokehouseDashboardResponse> {
  return request<SmokehouseDashboardResponse>(`${SMOKEHOUSE_PREFIX}/batches`);
}

// ============================================================
// BATCHES FOR A SMOKEHOUSE
// ============================================================

export function listSmokehouseBatches(
  smokehouseId: string,
): Promise<SmokehouseBatchListResponse> {
  return request<SmokehouseBatchListResponse>(
    `${SMOKEHOUSE_PREFIX}/smokehouses/${encodeURIComponent(smokehouseId)}/batches`,
  );
}

// ============================================================
// GET ONE BATCH (used to restore a running batch into the flow)
// ============================================================

export function getSmokehouseBatch(
  batchCode: string,
): Promise<SmokehouseBatchResponse> {
  return request<SmokehouseBatchResponse>(
    `${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(batchCode)}`,
  );
}

// ============================================================
// UPDATE BATCH STATUS (mark completed / cancelled)
// ============================================================

export function updateSmokehouseBatchStatus(
  batchCode: string,
  payload: SmokehouseBatchStatusUpdate,
): Promise<SmokehouseBatchResponse> {
  return request<SmokehouseBatchResponse>(
    `${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(batchCode)}/status`,
    {
      method: 'PATCH',
      body: JSON.stringify(payload),
    },
  );
}

// ============================================================
// DELETE (permanent; the backend refuses while a batch is running)
// ============================================================

export function deleteSmokehouseBatch(batchCode: string): Promise<{ deleted_batches: string[] }> {
  return request(`${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(batchCode)}`, { method: 'DELETE' });
}

/** Deletes every batch and measurement of one smokehouse. */
export function deleteSmokehouse(smokehouseId: string): Promise<{ deleted_batches: string[] }> {
  return request(`${SMOKEHOUSE_PREFIX}/smokehouses/${encodeURIComponent(smokehouseId)}`, { method: 'DELETE' });
}

// ============================================================
// LATEST STATUS
// ============================================================

export function getSmokehouseLatestStatus(
  batchCode: string,
  layerCode: LayerCode,
): Promise<SmokehouseLatestStatusResponse> {
  return request<SmokehouseLatestStatusResponse>(
    `${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(
      batchCode,
    )}/layers/${encodeURIComponent(layerCode)}/latest`,
  );
}

// ============================================================
// HISTORY (contract only — not used in UI yet)
// ============================================================

export function getSmokehouseLayerHistory(
  batchCode: string,
  layerCode: LayerCode,
): Promise<SmokehouseLayerHistoryResponse> {
  return request<SmokehouseLayerHistoryResponse>(
    `${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(
      batchCode,
    )}/layers/${encodeURIComponent(layerCode)}/history`,
  );
}

// ============================================================
// AUTOMATIC FIRE-RISK ALERTS (read-only, derived on the server)
// ============================================================

export function getSmokehouseAlerts(): Promise<AlertsOverview> {
  return request<AlertsOverview>(`${SMOKEHOUSE_PREFIX}/alerts`);
}

export function getBatchAlertHistory(batchCode: string): Promise<BatchAlertHistory> {
  return request<BatchAlertHistory>(`${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(batchCode)}/alerts`);
}

export function getBatchRecommendations(batchCode: string): Promise<BatchRecommendations> {
  return request<BatchRecommendations>(`${SMOKEHOUSE_PREFIX}/batches/${encodeURIComponent(batchCode)}/recommendations`);
}
