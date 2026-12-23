/**
 * App-wide fire-risk alert monitor. Started the first time a Component 3
 * screen (or the USB relay) needs it, then kept running while the app's
 * process is alive, so new predictions are checked even away from the
 * smokehouse screens.
 */
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useEffect, useSyncExternalStore } from 'react';
import { Alert, AppState } from 'react-native';

import C3AlertMonitor from '../../../modules/c3-alert-monitor';
import { getSmokehouseAlerts } from '../../services/smokehouseApi';
import { type AlertMonitorState, type AlertNotification, FireRiskAlertMonitor } from './alertMonitor';
import { serviceHandlesNotifications } from './alertListener';
import { prepareNotifications, showAlertNotification } from './notifier';

let monitor: FireRiskAlertMonitor | null = null;

/**
 * In-app notification, coordinated with the native background listener:
 * while the listener is connected it notifies (from the WebSocket); events
 * either side already showed are never shown again.
 */
async function notifyOnce(notification: AlertNotification): Promise<void> {
  if (!C3AlertMonitor) return showSensorProblem(notification);
  if (C3AlertMonitor.wasNotified(notification.id)) return;
  if (serviceHandlesNotifications(C3AlertMonitor.getStatus().status)) return;
  await showSensorProblem(notification);
  C3AlertMonitor.markNotified(notification.id);
}

/** Phone notification; a sensor problem falls back to a message in the app. */
export async function showSensorProblem(notification: AlertNotification): Promise<void> {
  const shown = await showAlertNotification(notification).catch(() => false);
  if (!shown && notification.severity === 'monitoring') Alert.alert(notification.title, notification.body);
}

let appStateHooked = false;

export function getFireRiskAlertMonitor(): FireRiskAlertMonitor {
  if (!monitor) {
    monitor = new FireRiskAlertMonitor({
      fetchOverview: getSmokehouseAlerts,
      notify: notifyOnce,
      scheduler: {
        setTimeout: (callback, ms) => setTimeout(callback, ms),
        clearTimeout: (handle) => clearTimeout(handle as ReturnType<typeof setTimeout>),
      },
      storage: {
        load: async (key) => JSON.parse((await AsyncStorage.getItem(key)) ?? '[]') as string[],
        save: (key, ids) => AsyncStorage.setItem(key, JSON.stringify(ids)),
      },
      now: () => Date.now(),
    });
  }
  if (!appStateHooked) {
    appStateHooked = true;
    AppState.addEventListener('change', (next) => {
      if (next === 'active') void monitor?.refreshNow();
    });
  }
  return monitor;
}

export function useFireRiskAlerts(): { state: AlertMonitorState; monitor: FireRiskAlertMonitor } {
  const instance = getFireRiskAlertMonitor();
  const state = useSyncExternalStore(
    (listener) => instance.subscribe(listener),
    () => instance.getState(),
  );
  useEffect(() => {
    void prepareNotifications();
    instance.start();
  }, [instance]);
  return { state, monitor: instance };
}
