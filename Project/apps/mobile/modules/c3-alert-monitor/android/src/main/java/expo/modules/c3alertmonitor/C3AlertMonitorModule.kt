package expo.modules.c3alertmonitor

import android.content.Context
import androidx.core.app.NotificationManagerCompat
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.exception.Exceptions
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class C3AlertMonitorModule : Module() {

  private val context: Context
    get() = appContext.reactContext ?: throw Exceptions.ReactContextLost()

  override fun definition() = ModuleDefinition {
    Name("C3AlertMonitor")

    Events("onStatus")

    OnCreate {
      MonitorState.listener = { snapshot -> sendEvent("onStatus", snapshot) }
    }

    OnDestroy {
      MonitorState.listener = null
    }

    Function("getStatus") {
      MonitorState.snapshot(context)
    }

    Function("notificationsEnabled") {
      NotificationManagerCompat.from(context).areNotificationsEnabled()
    }

    /** Explicit user action from the visible app only. */
    AsyncFunction("start") { url: String, key: String, smokehouseIds: List<String> ->
      if (!(url.startsWith("ws://") || url.startsWith("wss://"))) {
        throw CodedException("ERR_C3_URL", "The alert stream URL must start with ws:// or wss://.", null)
      }
      val ids = smokehouseIds.map { it.trim() }.filter { it.isNotEmpty() }.distinct()
      if (ids.isEmpty() || ids.size > 10) {
        throw CodedException("ERR_C3_SMOKEHOUSES", "Choose between 1 and 10 smokehouses to monitor.", null)
      }
      C3AlertMonitorService.start(context, url, key, ids)
    }

    AsyncFunction("stop") {
      C3AlertMonitorService.stop(context)
    }

    /** Shared with the in-app notifier so neither notifies an event twice. */
    Function("wasNotified") { id: String ->
      SeenStore.wasSeen(context, id)
    }

    Function("markNotified") { id: String ->
      SeenStore.markSeen(context, id)
    }

    /** Keystore-encrypted storage for Component 3 secrets (access keys, device credential). */
    Function("secureSet") { name: String, value: String ->
      if (!SecureStore.validName(name) || value.length > 16_384) {
        throw CodedException("ERR_C3_SECURE", "Invalid secure storage entry.", null)
      }
      SecureStore.put(context, name, value)
    }

    Function("secureGet") { name: String ->
      SecureStore.get(context, name)
    }

    Function("secureDelete") { name: String ->
      SecureStore.remove(context, name)
    }
  }
}
