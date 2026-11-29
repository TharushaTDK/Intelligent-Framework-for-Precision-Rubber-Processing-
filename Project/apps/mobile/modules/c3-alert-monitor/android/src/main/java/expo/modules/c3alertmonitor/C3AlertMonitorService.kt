package expo.modules.c3alertmonitor

import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.Network
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import kotlin.random.Random

/**
 * Component 3 foreground service: owns ONE WebSocket to the backend's alert
 * stream, independent of React Native timers, and turns live experimental
 * fire-risk events into local notifications.
 *
 * Started only by an explicit user action in the visible app. Android may
 * still stop it (process killed under memory pressure, Force stop, battery
 * restrictions); a force-stopped app stays stopped until the user opens it.
 * Live events are best-effort; each (re)connection receives a "sync" built
 * from the stored alert history, so missed events are recovered.
 */
class C3AlertMonitorService : Service() {

  companion object {
    private const val ACTION_START = "expo.modules.c3alertmonitor.START"
    private const val ACTION_STOP = "expo.modules.c3alertmonitor.STOP"
    private const val EXTRA_URL = "url"
    private const val EXTRA_KEY = "key"
    private const val EXTRA_SMOKEHOUSES = "smokehouses"
    private const val MAX_BACKOFF_S = 60
    private const val WATCHDOG_MS = 30_000L
    private const val STALE_AFTER_MS = 75_000L // server pings every 20 s

    // Close codes from the backend (services/smokehouse_alert_stream.py)
    private val FATAL_CLOSE_CODES = setOf(4400, 4401, 4403)

    fun start(context: Context, url: String, key: String, smokehouseIds: List<String>) {
      Prefs.of(context).edit()
        .putBoolean(Prefs.RUNNING, true)
        .putString(Prefs.URL, url)
        .remove(Prefs.KEY) // older builds kept it in plain preferences
        .putString(Prefs.SMOKEHOUSES, JSONArray(smokehouseIds).toString())
        .apply()
      // No access keys any more; clear anything an older build stored.
      SecureStore.remove(context, "alertMonitor.key")
      val intent = Intent(context, C3AlertMonitorService::class.java).setAction(ACTION_START)
      ContextCompat.startForegroundService(context, intent)
    }

    fun stop(context: Context) {
      Prefs.of(context).edit().putBoolean(Prefs.RUNNING, false).apply()
      if (MonitorState.serviceAlive) {
        context.startService(Intent(context, C3AlertMonitorService::class.java).setAction(ACTION_STOP))
      } else {
        MonitorState.update("off")
      }
    }
  }

  private val handler = Handler(Looper.getMainLooper())
  private val client: OkHttpClient = OkHttpClient.Builder()
    .connectTimeout(15, TimeUnit.SECONDS)
    .readTimeout(0, TimeUnit.MILLISECONDS) // long-lived stream; liveness via pings below
    .pingInterval(25, TimeUnit.SECONDS)
    .build()
  private lateinit var notifier: AlertNotifier
  private var socket: WebSocket? = null
  private var generation = 0
  private var attempt = 0
  private var shuttingDown = false
  private var url = ""
  private var smokehouseIds: List<String> = emptyList()
  private var networkCallback: ConnectivityManager.NetworkCallback? = null
  private val reconnectRunnable = Runnable { connect() }
  private val watchdog = object : Runnable {
    override fun run() {
      val last = MonitorState.lastMessageAt
      if (MonitorState.status == "connected" && last != null && System.currentTimeMillis() - last > STALE_AFTER_MS) {
        socket?.cancel() // half-open link: onFailure -> reconnect
      }
      handler.postDelayed(this, WATCHDOG_MS)
    }
  }

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    notifier = AlertNotifier(this)
    notifier.ensureChannels()
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_STOP) {
      shutdown("stopped", "Stopped from the app.")
      return START_NOT_STICKY
    }
    val prefs = Prefs.of(this)
    url = prefs.getString(Prefs.URL, null) ?: ""
    smokehouseIds = try {
      val array = JSONArray(prefs.getString(Prefs.SMOKEHOUSES, "[]"))
      List(array.length()) { array.getString(it) }
    } catch (_: Exception) {
      emptyList()
    }
    if (url.isEmpty() || smokehouseIds.isEmpty() || !prefs.getBoolean(Prefs.RUNNING, false)) {
      stopSelf()
      return START_NOT_STICKY
    }
    try {
      val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0
      ServiceCompat.startForeground(this, AlertNotifier.SERVICE_NOTIFICATION_ID, notifier.serviceNotification("Connecting…", stopIntent()), type)
    } catch (error: Exception) {
      // e.g. ForegroundServiceStartNotAllowedException when Android restarts
      // the service from the background: report it instead of retrying.
      MonitorState.update("restricted", "Android did not allow the monitoring service to start: ${error.javaClass.simpleName}.")
      stopSelf()
      return START_NOT_STICKY
    }
    MonitorState.serviceAlive = true
    MonitorState.smokehouseIds = smokehouseIds
    shuttingDown = false
    if (networkCallback == null) registerNetworkCallback()
    handler.removeCallbacks(watchdog)
    handler.postDelayed(watchdog, WATCHDOG_MS)
    attempt = 0
    connect()
    // If Android kills the process it may recreate the service; starting in
    // the foreground then can be refused, which is reported above.
    return START_STICKY
  }

  private fun stopIntent(): PendingIntent =
    PendingIntent.getService(
      this,
      1,
      Intent(this, C3AlertMonitorService::class.java).setAction(ACTION_STOP),
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

  private fun updateServiceNotification(text: String) {
    if (shuttingDown) return
    try {
      androidx.core.app.NotificationManagerCompat.from(this)
        .notify(AlertNotifier.SERVICE_NOTIFICATION_ID, notifier.serviceNotification(text, stopIntent()))
    } catch (_: SecurityException) {
    }
  }

  // ------------------------------------------------------------ socket

  private fun connect() {
    if (shuttingDown) return
    handler.removeCallbacks(reconnectRunnable)
    socket?.cancel()
    val myGeneration = ++generation
    MonitorState.update(if (attempt == 0) "connecting" else "reconnecting", null)
    updateServiceNotification(if (attempt == 0) "Connecting to the backend…" else "Reconnecting to the backend…")
    socket = client.newWebSocket(Request.Builder().url(url).build(), Listener(myGeneration))
  }

  private fun scheduleReconnect(reason: String) {
    if (shuttingDown) return
    attempt += 1
    val delayS = minOf(MAX_BACKOFF_S, 1 shl minOf(attempt, 6))
    val delayMs = delayS * 1000L + Random.nextLong(0, 1000)
    val status = if (attempt <= 3) "reconnecting" else "lost"
    MonitorState.update(status, "$reason Retrying in ${delayS}s.")
    updateServiceNotification(if (status == "lost") "Connection lost — retrying. Alerts are NOT being received." else "Reconnecting…")
    handler.removeCallbacks(reconnectRunnable)
    handler.postDelayed(reconnectRunnable, delayMs)
  }

  private inner class Listener(private val myGeneration: Int) : WebSocketListener() {
    private fun current() = myGeneration == generation && !shuttingDown

    override fun onOpen(webSocket: WebSocket, response: Response) {
      val auth = JSONObject()
        .put("type", "auth")
        .put("protocol", 1)
        .put("smokehouse_ids", JSONArray(smokehouseIds))
        .put("client", "android-foreground-service")
      webSocket.send(auth.toString())
    }

    override fun onMessage(webSocket: WebSocket, text: String) {
      handler.post {
        if (!current()) return@post
        MonitorState.lastMessageAt = System.currentTimeMillis()
        val message = try {
          JSONObject(text)
        } catch (_: Exception) {
          return@post
        }
        when (message.optString("type")) {
          "auth_ok" -> {
            attempt = 0
            MonitorState.update("connected", null)
            MonitorState.connectedAt = System.currentTimeMillis()
            MonitorState.touch()
            updateServiceNotification("Connected · listening for ${smokehouseIds.size} smokehouse(s)")
          }
          "ping" -> webSocket.send("{\"type\":\"pong\"}")
          "fire_risk_event" -> {
            if (notifier.handleEvent(message)) {
              MonitorState.lastEventAt = System.currentTimeMillis()
              MonitorState.touch()
            }
          }
          "sync" -> notifier.handleSync(message)
          "sync_unavailable" -> MonitorState.update("connected", "Connected, but the alert history could not be loaded; alerts may be incomplete.")
          "error" -> {
            val code = message.optString("code")
            if (code == "unauthorized" || code == "smokehouse_not_authorized") {
              shutdown("unauthorized", "The backend refused the alert subscription ($code).")
            }
          }
        }
      }
    }

    override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
      webSocket.close(1000, null)
    }

    override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
      handler.post {
        if (!current()) return@post
        if (code in FATAL_CLOSE_CODES) {
          shutdown("unauthorized", "The backend refused the alert subscription (code $code).")
        } else {
          scheduleReconnect("Connection closed ($code${if (reason.isNotEmpty()) " $reason" else ""}).")
        }
      }
    }

    override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
      handler.post {
        if (!current()) return@post
        val why = when (response?.code) {
          403 -> "The backend refused the connection (alert stream disabled or not allowed)."
          null -> "Backend not reachable (${t.javaClass.simpleName})."
          else -> "Backend answered HTTP ${response.code}."
        }
        scheduleReconnect(why)
      }
    }
  }

  // ------------------------------------------------------------ network

  private fun registerNetworkCallback() {
    val connectivity = getSystemService(ConnectivityManager::class.java) ?: return
    val callback = object : ConnectivityManager.NetworkCallback() {
      override fun onAvailable(network: Network) {
        handler.post {
          if (!shuttingDown && MonitorState.status != "connected" && MonitorState.status != "connecting") {
            attempt = minOf(attempt, 1)
            connect() // network is back: retry now instead of waiting for the backoff
          }
        }
      }
    }
    try {
      connectivity.registerDefaultNetworkCallback(callback)
      networkCallback = callback
    } catch (_: Exception) {
    }
  }

  // ------------------------------------------------------------ lifecycle

  private fun shutdown(status: String, detail: String?) {
    if (shuttingDown) return
    shuttingDown = true
    if (status != "stopped") Prefs.of(this).edit().putBoolean(Prefs.RUNNING, false).apply()
    generation++
    socket?.close(1000, "monitoring stopped")
    socket = null
    MonitorState.update(status, detail)
    ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
    stopSelf()
  }

  /** Android 15+: called if a time-limited foreground service type runs out. */
  override fun onTimeout(startId: Int, fgsType: Int) {
    shutdown("restricted", "Android ended the monitoring service (foreground-service time limit).")
  }

  override fun onDestroy() {
    handler.removeCallbacksAndMessages(null)
    networkCallback?.let { callback ->
      try {
        getSystemService(ConnectivityManager::class.java)?.unregisterNetworkCallback(callback)
      } catch (_: Exception) {
      }
    }
    networkCallback = null
    if (!shuttingDown) {
      shuttingDown = true
      generation++
      socket?.close(1000, "service destroyed")
      MonitorState.update("stopped", "The monitoring service was stopped.")
    }
    socket = null
    MonitorState.serviceAlive = false
    client.dispatcher.executorService.shutdown()
    client.connectionPool.evictAll()
    super.onDestroy()
  }
}
