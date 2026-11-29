package expo.modules.c3alertmonitor

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import org.json.JSONObject

/**
 * Local notifications for live experimental fire-risk events.
 *
 * Uses the app's existing Component 3 channels (created by the JS notifier
 * with the same ids; created here too if missing). One notification per
 * alert: tag = alert id, so escalation, lowering and resolution replace it,
 * and the in-app notifier uses the same tag. The lock screen only shows a
 * public version without smokehouse, batch or layer identifiers.
 * Nothing here controls a siren or a fire-alarm system.
 */
internal class AlertNotifier(private val context: Context) {

  companion object {
    const val CHANNEL_CRITICAL = "c3-fire-risk-critical"
    const val CHANNEL_WARNING = "c3-fire-risk-warning"
    const val CHANNEL_MONITORING = "c3-monitoring"
    const val CHANNEL_SERVICE = "c3-monitoring-service"
    const val NOTIFICATION_ID = 0 // same id as expo-notifications, so tags match
    const val SERVICE_NOTIFICATION_ID = 31_001

    const val TITLE_WARNING = "Experimental Fire-Risk Warning"
    const val TITLE_CRITICAL = "Experimental Critical Fire-Risk Prediction"
    const val NOT_A_DETECTOR = "Not a fire detector — check the smokehouse."
  }

  private val manager = NotificationManagerCompat.from(context)

  fun ensureChannels() {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
    val system = context.getSystemService(NotificationManager::class.java) ?: return
    fun create(id: String, name: String, importance: Int, vibration: LongArray?) {
      if (system.getNotificationChannel(id) != null) return // user settings win
      val channel = NotificationChannel(id, name, importance)
      channel.lockscreenVisibility = NotificationCompat.VISIBILITY_PRIVATE
      if (vibration != null) {
        channel.enableVibration(true)
        channel.vibrationPattern = vibration
      } else {
        channel.enableVibration(false)
      }
      system.createNotificationChannel(channel)
    }
    create(CHANNEL_CRITICAL, "Fire risk — CRITICAL (experimental prediction)", NotificationManager.IMPORTANCE_MAX, longArrayOf(0, 600, 300, 600, 300, 600))
    create(CHANNEL_WARNING, "Fire risk — warning (experimental prediction)", NotificationManager.IMPORTANCE_HIGH, longArrayOf(0, 400))
    create(CHANNEL_MONITORING, "Smokehouse monitoring problems", NotificationManager.IMPORTANCE_DEFAULT, null)
    create(CHANNEL_SERVICE, "Fire-risk alert listener (running)", NotificationManager.IMPORTANCE_LOW, null)
  }

  fun canNotify(): Boolean = manager.areNotificationsEnabled()

  private fun smallIcon(): Int = context.applicationInfo.icon

  private fun openAppIntent(): PendingIntent? {
    val launch = context.packageManager.getLaunchIntentForPackage(context.packageName) ?: return null
    launch.flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
    return PendingIntent.getActivity(context, 0, launch, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
  }

  // ------------------------------------------------------------ service

  fun serviceNotification(statusText: String, stopIntent: PendingIntent): android.app.Notification =
    NotificationCompat.Builder(context, CHANNEL_SERVICE)
      .setSmallIcon(smallIcon())
      .setContentTitle("Fire-risk alert listener is on")
      .setContentText(statusText)
      .setStyle(NotificationCompat.BigTextStyle().bigText("$statusText\nExperimental ML predictions only — not a fire alarm. Sensor readings over USB still need the app open."))
      .setOngoing(true)
      .setOnlyAlertOnce(true)
      .setSilent(true)
      .setCategory(NotificationCompat.CATEGORY_SERVICE)
      .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
      .setContentIntent(openAppIntent())
      .addAction(0, "Stop", stopIntent)
      .build()

  // ------------------------------------------------------------ events

  /** One live event. Returns true when it produced or updated a notification. */
  fun handleEvent(event: JSONObject): Boolean {
    val eventId = event.optString("event_id")
    val alertId = event.optString("alert_id")
    if (eventId.isEmpty() || alertId.isEmpty()) return false
    if (SeenStore.wasSeen(context, eventId)) return false // reconnect / sync / retry repeat
    SeenStore.markSeen(context, eventId)
    return when (event.optString("kind")) {
      "started", "escalated" -> postAlert(event, loud = true)
      "deescalated" -> postAlert(event, loud = false)
      "resolved" -> postEnded(alertId, event.optString("smokehouse_id"), resolved = true)
      else -> false
    }
  }

  /** Current state after (re)connecting or periodically: recovers missed events. */
  fun handleSync(sync: JSONObject) {
    val scope = sync.optJSONArray("smokehouse_ids")?.let { a -> (0 until a.length()).map { a.getString(it) }.toSet() } ?: emptySet()
    val recent = sync.optJSONArray("recent_events")
    val active = sync.optJSONArray("active")
    val activeIds = mutableSetOf<String>()
    if (active != null) {
      for (i in 0 until active.length()) {
        val alert = active.getJSONObject(i)
        val alertId = alert.optString("alert_id")
        activeIds.add(alertId)
        val latest = alert.optJSONObject("latest_event") ?: continue
        if (SeenStore.wasSeen(context, latest.optString("event_id"))) continue
        // Show the alert's CURRENT state once, instead of replaying every missed step.
        if (recent != null) {
          for (j in 0 until recent.length()) {
            val item = recent.getJSONObject(j)
            if (item.optString("alert_id") == alertId) SeenStore.markSeen(context, item.optString("event_id"))
          }
        }
        SeenStore.markSeen(context, latest.optString("event_id"))
        val loud = latest.optBoolean("notify") || !SeenStore.shownAlerts(context).containsKey(alertId)
        postAlert(latest, loud = loud)
      }
    }
    // Alerts this device showed that the server no longer lists as active
    // (resolved, or their batch ended). Never presented as "safe".
    val shown = SeenStore.shownAlerts(context)
    for ((alertId, smokehouseId) in shown.toMap()) {
      if (smokehouseId in scope && alertId !in activeIds) postEnded(alertId, smokehouseId, resolved = false)
    }
    val health = sync.optJSONArray("health")
    if (health != null) {
      for (i in 0 until health.length()) postHealth(health.getJSONObject(i))
    }
  }

  private fun postAlert(event: JSONObject, loud: Boolean): Boolean {
    val alertId = event.optString("alert_id")
    val level = event.optString("level")
    val critical = level == "Critical"
    val kind = event.optString("kind")
    val title = when {
      critical -> TITLE_CRITICAL
      kind == "deescalated" -> "$TITLE_WARNING (lowered from Critical)"
      else -> TITLE_WARNING
    }
    val detail = "${event.optString("batch_code")} · layer ${event.optString("layer_code")} · ${event.optString("smokehouse_id")}: " +
      "the model predicts $level fire risk${if (kind == "escalated") " (escalated)" else ""}. $NOT_A_DETECTOR"
    val publicVersion = NotificationCompat.Builder(context, if (critical) CHANNEL_CRITICAL else CHANNEL_WARNING)
      .setSmallIcon(smallIcon())
      .setContentTitle(title)
      .setContentText("Open RubberSense for details. $NOT_A_DETECTOR")
      .build()
    val notification = NotificationCompat.Builder(context, if (critical) CHANNEL_CRITICAL else CHANNEL_WARNING)
      .setSmallIcon(smallIcon())
      .setContentTitle(title)
      .setContentText(detail)
      .setStyle(NotificationCompat.BigTextStyle().bigText(detail))
      .setPriority(if (critical) NotificationCompat.PRIORITY_MAX else NotificationCompat.PRIORITY_HIGH)
      .setCategory(NotificationCompat.CATEGORY_STATUS)
      .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
      .setPublicVersion(publicVersion)
      .setSilent(!loud)
      .setAutoCancel(true)
      .setContentIntent(openAppIntent())
      .build()
    val posted = notify(alertId, notification)
    if (posted) {
      val shown = SeenStore.shownAlerts(context)
      shown[alertId] = event.optString("smokehouse_id")
      SeenStore.saveShownAlerts(context, shown)
    }
    return posted
  }

  private fun postEnded(alertId: String, smokehouseId: String, resolved: Boolean): Boolean {
    val shown = SeenStore.shownAlerts(context)
    if (!shown.containsKey(alertId)) return false // nothing on screen to update
    val text = if (resolved) {
      "A newer prediction for this layer is Normal. Experimental prediction only — check the smokehouse if in doubt."
    } else {
      "This alert is no longer active (resolved, or its batch ended). This does not confirm safe conditions — open RubberSense."
    }
    val notification = NotificationCompat.Builder(context, CHANNEL_WARNING)
      .setSmallIcon(smallIcon())
      .setContentTitle(if (resolved) "Experimental fire-risk prediction back to Normal" else "Fire-risk alert no longer active")
      .setContentText(text)
      .setStyle(NotificationCompat.BigTextStyle().bigText(text))
      .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
      .setSilent(true)
      .setAutoCancel(true)
      .setContentIntent(openAppIntent())
      .build()
    shown.remove(alertId)
    SeenStore.saveShownAlerts(context, shown)
    return notify(alertId, notification)
  }

  private fun postHealth(item: JSONObject) {
    val alertId = item.optString("alert_id")
    if (alertId.isEmpty() || SeenStore.wasSeen(context, alertId)) return
    SeenStore.markSeen(context, alertId)
    val text = "${item.optString("detail")} Fire-risk status cannot be updated until readings resume."
    val publicVersion = NotificationCompat.Builder(context, CHANNEL_MONITORING)
      .setSmallIcon(smallIcon())
      .setContentTitle("Smokehouse monitoring problem")
      .setContentText("Open RubberSense for details.")
      .build()
    notify(
      alertId,
      NotificationCompat.Builder(context, CHANNEL_MONITORING)
        .setSmallIcon(smallIcon())
        .setContentTitle("Smokehouse monitoring problem — ${item.optString("batch_code")}")
        .setContentText(text)
        .setStyle(NotificationCompat.BigTextStyle().bigText(text))
        .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
        .setPublicVersion(publicVersion)
        .setAutoCancel(true)
        .setContentIntent(openAppIntent())
        .build(),
    )
  }

  private fun notify(tag: String, notification: android.app.Notification): Boolean {
    if (!canNotify()) return false
    return try {
      manager.notify(tag, NOTIFICATION_ID, notification)
      true
    } catch (_: SecurityException) {
      false // notification permission revoked
    }
  }
}
