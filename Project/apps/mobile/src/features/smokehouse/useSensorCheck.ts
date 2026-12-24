import { useCallback, useEffect, useState } from 'react';

import type { DeviceStatus } from '../../types/smokehouse';
import type { CommandResult } from '../smokehouseUsb/connection';
import type { SensorReport } from '../smokehouseUsb/protocol';
import { getEsp32Controller, useEsp32Usb } from '../smokehouseUsb/useEsp32Usb';
import { type CheckProgress, sensorCheck } from './deviceChoice';

const BUSY_WAIT_MS = 10_000;
let running: Promise<CommandResult<SensorReport>> | null = null;

async function readWhenFree(): Promise<CommandResult<SensorReport>> {
  const controller = getEsp32Controller();
  const until = Date.now() + BUSY_WAIT_MS;
  while (controller.getState().busy !== null && Date.now() < until) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  return controller.checkSensors();
}

/** The ESP32 answers one request at a time, so screens share one running check. */
export function readSensors(): Promise<CommandResult<SensorReport>> {
  running ??= readWhenFree().finally(() => {
    running = null;
  });
  return running;
}

/**
 * Reads the sensors of the plugged-in ESP32 once by itself, and again on
 * request. Never disturbs an ESP32 that is feeding a running batch; waits
 * until the registered devices are known (null) to be sure of that.
 */
export function useSensorCheck(devices: DeviceStatus[] | null) {
  const { state: usb, controller } = useEsp32Usb();
  const [progress, setProgress] = useState<CheckProgress>('idle');
  const uid = usb.phase === 'connected' ? (usb.device?.deviceUid ?? null) : null;
  const free = devices !== null && !devices.some((item) => item.device_uid === uid && item.assigned_batch_status === 'active');

  const checkNow = useCallback(async () => {
    setProgress('checking');
    const result = await readSensors();
    setProgress(result.ok ? 'idle' : 'failed');
  }, []);

  useEffect(() => {
    if (!uid || !free) return undefined;
    const timer = setTimeout(() => void checkNow(), 0);
    return () => clearTimeout(timer);
  }, [uid, free, checkNow]);

  return { usb, controller, progress, check: sensorCheck(usb, progress), checkNow };
}

export type SensorCheckState = ReturnType<typeof useSensorCheck>;
