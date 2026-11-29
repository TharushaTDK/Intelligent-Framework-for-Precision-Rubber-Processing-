/**
 * React binding of the native background alert listener
 * (modules/c3-alert-monitor). Starting it is always an explicit user action.
 */
import { useCallback, useEffect, useState } from 'react';

import C3AlertMonitor, { type AlertListenerSnapshot } from '../../../modules/c3-alert-monitor';
import { SMOKEHOUSE_API_BASE_URL } from '../../services/smokehouseApi';
import { alertStreamUrl, withSmokehouse } from './alertListener';
import { prepareNotifications } from './notifier';


export function useAlertListener() {
  const [snapshot, setSnapshot] = useState<AlertListenerSnapshot | null>(() => C3AlertMonitor?.getStatus() ?? null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!C3AlertMonitor) return;
    setSnapshot(C3AlertMonitor.getStatus());
    const subscription = C3AlertMonitor.addListener('onStatus', setSnapshot);
    return () => subscription.remove();
  }, []);

  const start = useCallback(async (smokehouseId: string) => {
    setError(null);
    if (!C3AlertMonitor) return;
    try {
      const granted = await prepareNotifications();
      if (!granted || !C3AlertMonitor.notificationsEnabled()) {
        setError('Allow notifications for RubberSense first; otherwise background alerts cannot be shown.');
        return;
      }
      const ids = withSmokehouse(C3AlertMonitor.getStatus().smokehouseIds, smokehouseId);
      await C3AlertMonitor.start(alertStreamUrl(SMOKEHOUSE_API_BASE_URL), '', ids);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The alert listener could not be started.');
    }
  }, []);

  const stop = useCallback(async () => {
    setError(null);
    await C3AlertMonitor?.stop().catch(() => undefined);
  }, []);

  return { available: C3AlertMonitor !== null, snapshot, error, start, stop };
}
