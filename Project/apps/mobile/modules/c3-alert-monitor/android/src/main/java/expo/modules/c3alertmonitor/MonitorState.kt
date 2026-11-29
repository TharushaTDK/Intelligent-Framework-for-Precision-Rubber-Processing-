package expo.modules.c3alertmonitor

import android.content.Context
import android.content.SharedPreferences
import org.json.JSONArray
import org.json.JSONObject

/**
 * Live state of the alert listener, shared by the service and the JS bridge
 * (same process). "connected" is only set after the backend accepted the
 * authenticated subscription.
 */
object MonitorState {
  // off | connecting | connected | reconnecting | lost | restricted | unauthorized | stopped
  @Volatile var status: String = "off"
    private set
  @Volatile var detail: String? = null
    private set
  @Volatile var smokehouseIds: List<String> = emptyList()
  @Volatile var connectedAt: Long? = null
  @Volatile var lastMessageAt: Long? = null
  @Volatile var lastEventAt: Long? = null
  @Volatile var serviceAlive: Boolean = false

  @Volatile var listener: ((Map<String, Any?>) -> Unit)? = null

  fun update(newStatus: String, newDetail: String? = null) {
    status = newStatus
    detail = newDetail
    if (newStatus != "connected") connectedAt = null
    listener?.invoke(snapshot(null))
  }

  fun touch() {
    listener?.invoke(snapshot(null))
  }

  fun snapshot(context: Context?): Map<String, Any?> {
    var reported = status
    var reportedDetail = detail
    // The process restarted (or Android ended the service) while the user
    // had monitoring switched on: say so instead of "off".
    if (!serviceAlive && reported == "off" && context != null && Prefs.of(context).getBoolean(Prefs.RUNNING, false)) {
      reported = "stopped"
      reportedDetail = "Monitoring ended without being stopped in the app (app process ended or Android stopped the service)."
    }
    return mapOf(
      "status" to reported,
      "detail" to reportedDetail,
      "smokehouseIds" to smokehouseIds,
      "connectedAt" to connectedAt?.toDouble(),
      "lastMessageAt" to lastMessageAt?.toDouble(),
      "lastEventAt" to lastEventAt?.toDouble(),
      "serviceAlive" to serviceAlive,
    )
  }
}

internal object Prefs {
  const val NAME = "component3.alertMonitor"
  const val RUNNING = "running"
  const val URL = "url"
  const val KEY = "key" // legacy plain-text entry; removed on next start (now in SecureStore)
  const val SMOKEHOUSES = "smokehouses"
  const val SEEN = "seenIds"
  const val SHOWN = "shownAlerts"

  fun of(context: Context): SharedPreferences = context.applicationContext.getSharedPreferences(NAME, Context.MODE_PRIVATE)
}

/**
 * Event/alert ids already notified on this device (stable server ids),
 * bounded, persisted across service and app restarts, and shared with the
 * in-app (JavaScript) monitor so neither notifies the same event twice.
 */
internal object SeenStore {
  private const val MAX_SEEN = 500

  @Synchronized
  fun wasSeen(context: Context, id: String): Boolean = load(context).contains(id)

  @Synchronized
  fun markSeen(context: Context, id: String) {
    val ids = load(context)
    if (ids.contains(id)) return
    ids.add(id)
    while (ids.size > MAX_SEEN) ids.removeAt(0)
    Prefs.of(context).edit().putString(Prefs.SEEN, JSONArray(ids).toString()).apply()
  }

  private fun load(context: Context): MutableList<String> {
    val raw = Prefs.of(context).getString(Prefs.SEEN, null) ?: return mutableListOf()
    return try {
      val array = JSONArray(raw)
      MutableList(array.length()) { array.getString(it) }
    } catch (_: Exception) {
      mutableListOf()
    }
  }

  /** Alerts currently shown by this service: alertId -> smokehouseId. */
  @Synchronized
  fun shownAlerts(context: Context): MutableMap<String, String> {
    val raw = Prefs.of(context).getString(Prefs.SHOWN, null) ?: return mutableMapOf()
    return try {
      val obj = JSONObject(raw)
      obj.keys().asSequence().associateWith { obj.getString(it) }.toMutableMap()
    } catch (_: Exception) {
      mutableMapOf()
    }
  }

  @Synchronized
  fun saveShownAlerts(context: Context, alerts: Map<String, String>) {
    Prefs.of(context).edit().putString(Prefs.SHOWN, JSONObject(alerts).toString()).apply()
  }
}
