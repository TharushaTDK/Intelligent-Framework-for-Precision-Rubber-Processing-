package expo.modules.c3usbserial

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.os.Build
import android.util.Base64
import com.hoho.android.usbserial.driver.CdcAcmSerialDriver
import com.hoho.android.usbserial.driver.Ch34xSerialDriver
import com.hoho.android.usbserial.driver.Cp21xxSerialDriver
import com.hoho.android.usbserial.driver.FtdiSerialDriver
import com.hoho.android.usbserial.driver.ProlificSerialDriver
import com.hoho.android.usbserial.driver.UsbSerialDriver
import com.hoho.android.usbserial.driver.UsbSerialPort
import com.hoho.android.usbserial.driver.UsbSerialProber
import com.hoho.android.usbserial.util.SerialInputOutputManager
import expo.modules.kotlin.Promise
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.IOException

/**
 * Component 3 USB host serial bridge.
 *
 * Event-driven: attach/detach come from Android broadcasts, data from a
 * read thread. Every open port gets a new session id; JavaScript drops
 * events of older sessions, so a stale reply can never mark a new
 * connection as verified. No vendor/product ids are hard-coded: drivers
 * are probed, and any CDC-ACM interface is accepted as a candidate.
 * Being a serial device does NOT make it an ESP32 — the app-level
 * handshake decides that.
 */
class C3UsbSerialModule : Module() {

  private val lock = Any()
  private var port: UsbSerialPort? = null
  private var ioManager: SerialInputOutputManager? = null
  private var openDeviceId: Int? = null
  private var sessionId = 0
  private var pendingPermission: Pair<Int, Promise>? = null
  private var receiversRegistered = false

  private val context: Context
    get() = appContext.reactContext
      ?: throw CodedException("ERR_NO_CONTEXT", "Android context is not available.", null)

  private val usbManager: UsbManager
    get() = context.getSystemService(Context.USB_SERVICE) as UsbManager

  private val permissionAction: String
    get() = "${context.packageName}.C3_USB_PERMISSION"

  // ACTION_USB_DEVICE_ATTACHED/DETACHED are protected system broadcasts.
  private val usbReceiver = object : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
      val device = deviceFrom(intent) ?: return
      when (intent.action) {
        UsbManager.ACTION_USB_DEVICE_ATTACHED ->
          sendEvent("onAttached", mapOf("device" to describe(device)))
        UsbManager.ACTION_USB_DEVICE_DETACHED -> {
          if (synchronized(lock) { openDeviceId } == device.deviceId) {
            closeInternal("detached", emit = true)
          }
          sendEvent("onDetached", mapOf("deviceId" to device.deviceId))
        }
      }
    }
  }

  private val permissionReceiver = object : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
      if (intent.action != permissionAction) return
      val device = deviceFrom(intent)
      val pending = synchronized(lock) {
        val current = pendingPermission
        if (current != null && (device == null || current.first == device.deviceId)) {
          pendingPermission = null
          current
        } else {
          null
        }
      } ?: return
      // Trust the system's actual permission state over the extra.
      val target = device ?: findDevice(pending.first)
      val granted = target != null && usbManager.hasPermission(target)
      pending.second.resolve(granted)
    }
  }

  override fun definition() = ModuleDefinition {
    Name("C3UsbSerial")

    Events("onAttached", "onDetached", "onData", "onError", "onClosed")

    OnCreate { registerReceivers() }

    OnDestroy {
      closeInternal("module_destroyed", emit = false)
      unregisterReceivers()
    }

    Function("isUsbHostSupported") {
      context.packageManager.hasSystemFeature(PackageManager.FEATURE_USB_HOST)
    }

    Function("listDevices") {
      usbManager.deviceList.values.map { describe(it) }
    }

    AsyncFunction("requestPermission") { deviceId: Int, promise: Promise ->
      val device = findDevice(deviceId)
      if (device == null) {
        promise.reject("ERR_NO_DEVICE", "The USB device is no longer attached.", null)
        return@AsyncFunction
      }
      if (usbManager.hasPermission(device)) {
        promise.resolve(true)
        return@AsyncFunction
      }
      val alreadyPending = synchronized(lock) {
        if (pendingPermission != null) {
          true
        } else {
          pendingPermission = deviceId to promise
          false
        }
      }
      if (alreadyPending) {
        promise.reject("ERR_PERMISSION_PENDING", "A USB permission request is already open.", null)
        return@AsyncFunction
      }
      // Android 12+: the system adds extras, so the PendingIntent must be
      // mutable; Android 14+: a mutable PendingIntent needs an explicit
      // target, hence setPackage.
      val intent = Intent(permissionAction).setPackage(context.packageName)
      val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) PendingIntent.FLAG_MUTABLE else 0
      usbManager.requestPermission(device, PendingIntent.getBroadcast(context, deviceId, intent, flags))
    }

    AsyncFunction("open") { deviceId: Int, baudRate: Int ->
      openInternal(deviceId, baudRate)
    }

    AsyncFunction("write") { text: String ->
      val current = synchronized(lock) { port }
        ?: throw CodedException("ERR_NOT_OPEN", "No USB serial port is open.", null)
      try {
        current.write(text.toByteArray(Charsets.UTF_8), WRITE_TIMEOUT_MS)
      } catch (e: IOException) {
        throw CodedException("ERR_WRITE_FAILED", "Writing to the USB serial port failed.", e)
      }
    }

    AsyncFunction("close") {
      closeInternal("closed_by_app", emit = false)
    }
  }

  // ------------------------------------------------------------------

  private fun openInternal(deviceId: Int, baudRate: Int): Int {
    closeInternal("reopened", emit = false)
    val device = findDevice(deviceId)
      ?: throw CodedException("ERR_NO_DEVICE", "The USB device is no longer attached.", null)
    if (!usbManager.hasPermission(device)) {
      throw CodedException("ERR_NO_PERMISSION", "USB permission has not been granted.", null)
    }
    val driver = findDriver(device)
      ?: throw CodedException("ERR_UNSUPPORTED_DEVICE", "The USB device has no supported serial interface.", null)
    val serialPort = driver.ports.firstOrNull()
      ?: throw CodedException("ERR_UNSUPPORTED_DEVICE", "The USB device exposes no serial port.", null)
    val connection = usbManager.openDevice(device)
      ?: throw CodedException("ERR_OPEN_FAILED", "Android could not open the USB device.", null)
    try {
      serialPort.open(connection)
      serialPort.setParameters(baudRate, 8, UsbSerialPort.STOPBITS_1, UsbSerialPort.PARITY_NONE)
      // DTR and RTS low: on USB-UART boards with auto-program circuits
      // this neither resets the ESP32 nor holds GPIO0 low.
      try {
        serialPort.setDTR(false)
        serialPort.setRTS(false)
      } catch (_: UnsupportedOperationException) {
        // Some drivers have no modem-control lines.
      }
    } catch (e: IOException) {
      try { serialPort.close() } catch (_: IOException) {}
      throw CodedException("ERR_OPEN_FAILED", "The USB serial port could not be opened.", e)
    }

    val sid = synchronized(lock) {
      sessionId += 1
      sessionId
    }
    val manager = SerialInputOutputManager(serialPort, object : SerialInputOutputManager.Listener {
      override fun onNewData(data: ByteArray) {
        sendEvent("onData", mapOf("sessionId" to sid, "data" to Base64.encodeToString(data, Base64.NO_WRAP)))
      }

      override fun onRunError(e: Exception) {
        val current = synchronized(lock) { sessionId == sid && port != null }
        if (!current) return
        closeInternal("io_error", emit = false)
        sendEvent("onError", mapOf("sessionId" to sid, "message" to "USB serial I/O error."))
        sendEvent("onClosed", mapOf("sessionId" to sid, "reason" to "io_error"))
      }
    })
    synchronized(lock) {
      port = serialPort
      ioManager = manager
      openDeviceId = deviceId
    }
    manager.start()
    return sid
  }

  private fun closeInternal(reason: String, emit: Boolean) {
    val closing = synchronized(lock) {
      val snapshot = Triple(port, ioManager, sessionId)
      port = null
      ioManager = null
      openDeviceId = null
      snapshot
    }
    val (closingPort, closingManager, sid) = closing
    closingManager?.stop()
    try { closingPort?.close() } catch (_: IOException) {}
    if (emit && closingPort != null) {
      sendEvent("onClosed", mapOf("sessionId" to sid, "reason" to reason))
    }
  }

  private fun registerReceivers() {
    if (receiversRegistered) return
    val ctx = appContext.reactContext ?: return
    val usbFilter = IntentFilter().apply {
      addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
      addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
    }
    val permissionFilter = IntentFilter("${ctx.packageName}.C3_USB_PERMISSION")
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      // System broadcasts need an exported receiver; the permission
      // result comes from our own PendingIntent, so it is not exported.
      ctx.registerReceiver(usbReceiver, usbFilter, Context.RECEIVER_EXPORTED)
      ctx.registerReceiver(permissionReceiver, permissionFilter, Context.RECEIVER_NOT_EXPORTED)
    } else {
      @Suppress("UnspecifiedRegisterReceiverFlag")
      ctx.registerReceiver(usbReceiver, usbFilter)
      @Suppress("UnspecifiedRegisterReceiverFlag")
      ctx.registerReceiver(permissionReceiver, permissionFilter)
    }
    receiversRegistered = true
  }

  private fun unregisterReceivers() {
    if (!receiversRegistered) return
    val ctx = appContext.reactContext ?: return
    try { ctx.unregisterReceiver(usbReceiver) } catch (_: IllegalArgumentException) {}
    try { ctx.unregisterReceiver(permissionReceiver) } catch (_: IllegalArgumentException) {}
    receiversRegistered = false
    val pending = synchronized(lock) { pendingPermission.also { pendingPermission = null } }
    pending?.second?.resolve(false)
  }

  private fun findDevice(deviceId: Int): UsbDevice? =
    usbManager.deviceList.values.firstOrNull { it.deviceId == deviceId }

  private fun findDriver(device: UsbDevice): UsbSerialDriver? =
    UsbSerialProber.getDefaultProber().probeDevice(device)
      ?: if (hasCdcInterface(device)) CdcAcmSerialDriver(device) else null

  private fun hasCdcInterface(device: UsbDevice): Boolean =
    (0 until device.interfaceCount).any {
      val cls = device.getInterface(it).interfaceClass
      cls == UsbConstants.USB_CLASS_COMM || cls == UsbConstants.USB_CLASS_CDC_DATA
    }

  private fun driverName(driver: UsbSerialDriver?): String? = when (driver) {
    null -> null
    is CdcAcmSerialDriver -> "cdc_acm"
    is Cp21xxSerialDriver -> "cp21xx"
    is Ch34xSerialDriver -> "ch34x"
    is FtdiSerialDriver -> "ftdi"
    is ProlificSerialDriver -> "prolific"
    else -> "other"
  }

  private fun describe(device: UsbDevice): Map<String, Any?> = mapOf(
    "deviceId" to device.deviceId,
    "vendorId" to device.vendorId,
    "productId" to device.productId,
    "deviceName" to device.deviceName,
    // Names can require permission on some Android versions.
    "manufacturerName" to safely { device.manufacturerName },
    "productName" to safely { device.productName },
    "driver" to driverName(findDriver(device)),
    "hasPermission" to usbManager.hasPermission(device),
  )

  private fun <T> safely(read: () -> T?): T? = try { read() } catch (_: SecurityException) { null }

  private fun deviceFrom(intent: Intent): UsbDevice? =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
    } else {
      @Suppress("DEPRECATION")
      intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
    }

  companion object {
    private const val WRITE_TIMEOUT_MS = 1000
  }
}
