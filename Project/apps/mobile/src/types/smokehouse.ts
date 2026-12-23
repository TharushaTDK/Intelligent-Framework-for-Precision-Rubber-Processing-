/**
 * TypeScript mirror of the Component 3 Smokehouse API contract.
 *
 * Field names match the FastAPI/Pydantic schemas exactly
 * (backend/app/schemas/smokehouse.py). This file defines shapes
 * only — no ML/business logic is implemented here. All inference
 * and guidance text originate from the backend response.
 *
 * Timestamps are ISO 8601 strings, as returned by FastAPI's JSON
 * serialization of Python datetime values.
 */

export type LayerCode = 'L1' | 'L2' | 'L3';

export type ReadingSource = 'manual' | 'iot';

export type BatchStatus = 'active' | 'completed' | 'cancelled';

export type FireRiskLabel = 'Normal' | 'Warning' | 'Critical';

export type ReadingMode = 'manual' | 'automatic';

export type RoofShape = 'flat' | 'gable';

export type MonitoringStatus =
  | 'manual'
  | 'awaiting_device'
  | 'device_assigned_unverified'
  /** Authenticated sensor readings stored within the last 30 minutes. */
  | 'receiving_telemetry'
  /** Authenticated readings were stored, but none in the last 30 minutes. */
  | 'telemetry_stale'
  | 'ended';

// ============================================================
// SMOKEHOUSE MEASUREMENT
// ============================================================

/** Dimensions in metres. The server calculates the volume. */
export interface SmokehouseMeasurementCreate {
  roof_shape: RoofShape;
  length_m: number;
  width_m: number;
  wall_height_m: number;
  ridge_height_m?: number;
  measured_at?: string;
}

export interface SmokehouseMeasurementResponse {
  id: number;
  roof_shape: RoofShape;
  length_m: number;
  width_m: number;
  wall_height_m: number;
  ridge_height_m: number | null;
  volume_m3: number;
  unit: string;
  measurement_source: 'user_entered' | 'surveyed';
  verification_status: 'unverified' | 'verified';
  measured_at: string;
}

// ============================================================
// LAYER SCHEMAS
// ============================================================

export interface SmokehouseLayerCreate {
  layer_code: LayerCode;
  number_of_sheets: number;
  layer_area_m2: number;
}

export interface SmokehouseLayerResponse {
  id: number;
  layer_code: LayerCode;
  number_of_sheets: number;
  layer_area_m2: number;
}

// ============================================================
// BATCH SCHEMAS
// ============================================================

export interface SmokehouseBatchCreate {
  batch_code: string;
  smokehouse_id: string;
  started_at?: string;
  layers: SmokehouseLayerCreate[];
  reading_mode?: ReadingMode;
  measurement?: SmokehouseMeasurementCreate;
}

export interface SmokehouseBatchResponse {
  id: number;
  batch_code: string;
  smokehouse_id: string;
  started_at: string;
  ended_at: string | null;
  status: BatchStatus;
  layers: SmokehouseLayerResponse[];
  reading_mode?: ReadingMode;
  measurement?: SmokehouseMeasurementResponse | null;
  monitoring_status?: MonitoringStatus;
}

export interface SmokehouseBatchSummary {
  batch_code: string;
  smokehouse_id: string;
  started_at: string;
  ended_at: string | null;
  status: BatchStatus;
}

export interface SmokehouseBatchListResponse {
  smokehouse_id: string;
  batches: SmokehouseBatchSummary[];
}

// ============================================================
// DASHBOARD (GET /batches)
// ============================================================

export interface SmokehouseDashboardPrediction {
  layer_code: LayerCode;
  predicted_at: string;
  reading_recorded_at: string;
  remaining_drying_time_hours: number;
  fire_risk_label: FireRiskLabel;
}

export interface SmokehouseDashboardReading {
  layer_code: LayerCode;
  recorded_at: string;
  temperature_c: number;
  humidity_pct: number;
  source: ReadingSource;
}

export interface SmokehouseDashboardBatch {
  batch_code: string;
  smokehouse_id: string;
  status: BatchStatus;
  reading_mode?: ReadingMode;
  started_at: string;
  ended_at: string | null;
  layer_count: number;
  total_sheets: number;
  reading_count: number;
  /** Sources of the readings actually stored for the batch. */
  reading_sources: ReadingSource[];
  last_reading_at: string | null;
  latest_prediction: SmokehouseDashboardPrediction | null;
  /** Most recent stored reading across all layers (absent from older servers). */
  latest_reading?: SmokehouseDashboardReading | null;
}

export interface SmokehouseDashboardResponse {
  active_count: number;
  completed_count: number;
  cancelled_count: number;
  batches: SmokehouseDashboardBatch[];
}

export interface SmokehouseBatchStatusUpdate {
  status: 'completed' | 'cancelled';
  ended_at?: string;
}

// ============================================================
// READING SCHEMAS
// ============================================================

/** Optional outdoor rain condition entered with a reading. */
export type RainCondition = 'No Rain' | 'Light Rain' | 'Moderate Rain' | 'Heavy Rain';

export interface SmokehouseReadingCreate {
  batch_code: string;
  layer_code: LayerCode;
  temperature_c: number;
  humidity_pct: number;
  recorded_at?: string;
  source?: ReadingSource;
  /** Optional; leave out when unknown. Month comes from recorded_at. */
  rain_condition?: RainCondition;
}

export interface SmokehouseReadingResponse {
  id: number;
  layer_id: number;
  recorded_at: string;
  temperature_c: number;
  humidity_pct: number;
  source: ReadingSource;
  /** null when the user did not enter it (and for ESP32 readings). */
  rain_condition?: RainCondition | null;
}

// ============================================================
// PREDICTION SCHEMAS
// ============================================================

export interface FireRiskProbabilities {
  normal: number;
  warning: number;
  critical: number;
}

export interface SmokehousePredictionResponse {
  prediction_id: number;
  reading_id: number;
  predicted_at: string;
  remaining_drying_time_hours: number;
  fire_risk_label: FireRiskLabel;
  probabilities: FireRiskProbabilities;
  guidance: string | null;
  regression_model_version: string;
  classification_model_version: string;
}

export interface SmokehouseReadingPredictionResponse {
  reading: SmokehouseReadingResponse;
  prediction: SmokehousePredictionResponse;
  missing_numeric_features: string[];
  historical_reading_count: number;
  /** Alert change caused by this prediction (absent on older servers). */
  fire_risk_alert?: FireRiskTransition | null;
}

// ============================================================
// LATEST STATUS / HISTORY SCHEMAS
// ============================================================

export interface SmokehouseLatestStatusResponse {
  batch_code: string;
  smokehouse_id: string;
  layer_code: LayerCode;
  latest_reading: SmokehouseReadingResponse;
  latest_prediction: SmokehousePredictionResponse | null;
}

export interface SmokehouseHistoryItemResponse {
  reading: SmokehouseReadingResponse;
  prediction: SmokehousePredictionResponse | null;
}

export interface SmokehouseLayerHistoryResponse {
  batch_code: string;
  smokehouse_id: string;
  layer_code: LayerCode;
  items: SmokehouseHistoryItemResponse[];
}

// ============================================================
// AUTOMATIC FIRE-RISK ALERTS (experimental ML predictions)
// ============================================================

export type AlertEventKind = 'started' | 'escalated' | 'deescalated' | 'resolved';

export interface FireRiskAlertEvent {
  event_id: string;
  kind: AlertEventKind;
  level: FireRiskLabel;
  prediction_id: number;
  recorded_at: string;
  predicted_at: string;
  /** True only for Normal->Warning/Critical and Warning->Critical. */
  notify: boolean;
}

export interface FireRiskAlert {
  alert_id: string;
  alert_type: 'experimental_fire_risk_prediction';
  batch_code: string;
  smokehouse_id: string;
  layer_code: LayerCode;
  level: FireRiskLabel;
  peak_level: FireRiskLabel;
  status: 'active' | 'resolved' | 'unresolved_batch_closed';
  started_at: string;
  last_prediction_at: string;
  resolved_at: string | null;
  events: FireRiskAlertEvent[];
}

export interface NotifiableAlertEvent extends FireRiskAlertEvent {
  alert_id: string;
  batch_code: string;
  smokehouse_id: string;
  layer_code: LayerCode;
}

export interface MonitoringHealthAlert {
  alert_id: string;
  kind: 'no_device' | 'device_not_reporting' | 'layer_readings_stale' | 'sensor_fault';
  batch_code: string;
  smokehouse_id: string;
  layer_code: LayerCode | null;
  since: string;
  detail: string;
}

export interface AlertsOverview {
  generated_at: string;
  disclaimer: string;
  fire_risk: FireRiskAlert[];
  recent_events: NotifiableAlertEvent[];
  health: MonitoringHealthAlert[];
}

export interface BatchAlertHistory {
  batch_code: string;
  smokehouse_id: string;
  batch_status: BatchStatus;
  disclaimer: string;
  alerts: FireRiskAlert[];
}

export interface FireRiskTransition {
  kind: AlertEventKind | 'unchanged' | 'none';
  level: FireRiskLabel;
  alert_id: string | null;
  notify: boolean;
}

// ---- Smart drying recommendations (advisory only) ----

export type RecommendationSeverity = 'critical' | 'warning' | 'advisory' | 'info';

export interface DryingRecommendation {
  code: string;
  severity: RecommendationSeverity;
  title: string;
  message: string;
  reasons: string[];
}

export interface LayerRecommendations {
  layer_code: string;
  status: 'ok' | 'stale' | 'no_data' | 'inactive';
  age_minutes: number | null;
  latest: {
    recorded_at: string;
    temperature_c: number;
    humidity_pct: number;
    /** Raw model value; may be below zero. */
    remaining_drying_time_hours: number;
    fire_risk_label: FireRiskLabel;
  } | null;
  recommendations: DryingRecommendation[];
}

export interface BatchRecommendations {
  batch_code: string;
  smokehouse_id: string;
  generated_at: string;
  guidance_note: string;
  advisory_note: string;
  layers: LayerRecommendations[];
}

// ---- ESP32 device management ----

export type ConnectionMethod = 'usb' | 'wifi';

export interface DeviceCredential {
  device_uid: string;
  smokehouse_id: string;
  method: ConnectionMethod | null;
  /** Shown once; keep only in secure storage or send straight to the ESP32. */
  token: string;
  sensor_layers: LayerCode[];
}

export interface DeviceConnected {
  device_uid: string;
  batch_code: string;
  smokehouse_id: string;
  /** Shown once; null when the device keeps its own credential. */
  token: string | null;
}

export interface DeviceSensorState {
  layer_code: LayerCode;
  state: 'ok' | 'fault' | 'no_recent_reading' | 'not_configured';
  fault: string | null;
  last_reading_at: string | null;
}

export interface DeviceStatus {
  device_uid: string;
  smokehouse_id: string | null;
  hardware_model: string | null;
  firmware_version: string | null;
  status: 'pending' | 'active' | 'revoked';
  credential_issued_at: string | null;
  /** From real telemetry only. */
  connection: 'revoked' | 'never_connected' | 'awaiting_first_reading' | 'receiving' | 'not_reporting';
  connection_method: ConnectionMethod | 'other' | null;
  last_method: ConnectionMethod | 'other' | null;
  last_telemetry_at: string | null;
  last_reading_at: string | null;
  next_expected_reading_at: string | null;
  assigned_batch_code: string | null;
  assigned_batch_status: string | null;
  /** Running batch it was last on and that still waits for a device (absent from older servers). */
  reconnect_batch_code?: string | null;
  sensors: DeviceSensorState[];
}

export interface DeviceList {
  devices: DeviceStatus[];
}

