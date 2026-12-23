/**
 * Local notifications for Component 3 experimental fire-risk alerts.
 *
 * New alerts are found by polling while the app is in the FOREGROUND. Android
 * pauses React Native timers when the app goes to the background, so polling
 * stops there. Background delivery is done by the native foreground-service
 * listener (modules/c3-alert-monitor, WebSocket), when the user starts it.
 * Notifications use the alert id as their tag, like the native listener, so
 * a later event of the same alert replaces the earlier notification.
 * Nothing here controls a siren or a fire-alarm system.
 */
import * as Notifications from 'expo-notifications';
import { Platform, Vibration } from 'react-native';

import type { AlertNotification } from './alertMonitor';

const CHANNELS = {
  critical: 'c3-fire-risk-critical',
  warning: 'c3-fire-risk-warning',
  monitoring: 'c3-monitoring',
} as const;

let ready: Promise<boolean> | null = null;

/** Notification channels + permission (Android 13+ asks the user once). */
export function prepareNotifications(): Promise<boolean> {
  if (!ready) {
    ready = (async () => {
      try {
        Notifications.setNotificationHandler({
          handleNotification: async () => ({
            shouldShowBanner: true,
            shouldShowList: true,
            shouldPlaySound: true,
            shouldSetBadge: false,
          }),
        });
        if (Platform.OS === 'android') {
          await Notifications.setNotificationChannelAsync(CHANNELS.critical, {
            name: 'Fire risk — CRITICAL (experimental prediction)',
            importance: Notifications.AndroidImportance.MAX,
            vibrationPattern: [0, 600, 300, 600, 300, 600],
            enableVibrate: true,
            // Lock screen: "contents hidden" (no smokehouse/batch names).
            lockscreenVisibility: Notifications.AndroidNotificationVisibility.PRIVATE,
            // No 'sound' here: that field names a custom sound file; omitting it
            // gives the system default notification sound.
          });
          await Notifications.setNotificationChannelAsync(CHANNELS.warning, {
            name: 'Fire risk — warning (experimental prediction)',
            importance: Notifications.AndroidImportance.HIGH,
            vibrationPattern: [0, 400],
            enableVibrate: true,
            lockscreenVisibility: Notifications.AndroidNotificationVisibility.PRIVATE,
          });
          await Notifications.setNotificationChannelAsync(CHANNELS.monitoring, {
            name: 'Smokehouse monitoring problems',
            importance: Notifications.AndroidImportance.DEFAULT,
            lockscreenVisibility: Notifications.AndroidNotificationVisibility.PRIVATE,
          });
        }
        const current = await Notifications.getPermissionsAsync();
        if (current.granted) return true;
        return (await Notifications.requestPermissionsAsync()).granted;
      } catch {
        return false; // native module missing (e.g. Expo Go) — in-app alerts still show
      }
    })();
  }
  return ready;
}

/** Returns false when Android notifications are not available or not allowed. */
export async function showAlertNotification(notification: AlertNotification): Promise<boolean> {
  if (notification.severity === 'critical') Vibration.vibrate([0, 600, 300, 600]);
  if (!(await prepareNotifications())) return false;
  await Notifications.scheduleNotificationAsync({
    identifier: notification.tag,
    content: {
      title: notification.title,
      body: notification.body,
      sound: notification.severity !== 'monitoring',
      priority:
        notification.severity === 'critical'
          ? Notifications.AndroidNotificationPriority.MAX
          : Notifications.AndroidNotificationPriority.HIGH,
      data: { component: 'smokehouse', alertId: notification.id },
    },
    trigger: Platform.OS === 'android' ? { channelId: CHANNELS[notification.severity] } : null,
  });
  return true;
}
