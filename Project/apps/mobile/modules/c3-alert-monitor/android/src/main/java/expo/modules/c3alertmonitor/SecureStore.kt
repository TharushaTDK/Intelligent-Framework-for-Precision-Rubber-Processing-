package expo.modules.c3alertmonitor

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Component 3 secrets (smokehouse access keys, device credential for the USB
 * relay) encrypted with an AES-256-GCM key held in the Android Keystore. The
 * key never leaves the Keystore; only ciphertext is stored, in app-private
 * preferences. No third-party library.
 */
internal object SecureStore {
  private const val ALIAS = "component3_secure_v1"
  private const val PREFS = "component3.secure"
  private const val TRANSFORMATION = "AES/GCM/NoPadding"
  private val NAME = Regex("^[A-Za-z0-9._-]{1,64}$")

  private fun secretKey(): SecretKey {
    val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
    (keyStore.getKey(ALIAS, null) as? SecretKey)?.let { return it }
    val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
    generator.init(
      KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
        .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
        .setKeySize(256)
        .build(),
    )
    return generator.generateKey()
  }

  private fun prefs(context: Context) = context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

  fun validName(name: String): Boolean = NAME.matches(name)

  @Synchronized
  fun put(context: Context, name: String, value: String) {
    require(validName(name)) { "invalid name" }
    val cipher = Cipher.getInstance(TRANSFORMATION)
    cipher.init(Cipher.ENCRYPT_MODE, secretKey())
    val encrypted = cipher.doFinal(value.toByteArray(Charsets.UTF_8))
    val stored = Base64.encodeToString(cipher.iv, Base64.NO_WRAP) + ":" + Base64.encodeToString(encrypted, Base64.NO_WRAP)
    prefs(context).edit().putString(name, stored).apply()
  }

  /** Null when absent or unreadable (e.g. the Keystore key was reset). */
  @Synchronized
  fun get(context: Context, name: String): String? {
    if (!validName(name)) return null
    val stored = prefs(context).getString(name, null) ?: return null
    return try {
      val (iv, data) = stored.split(":", limit = 2)
      val cipher = Cipher.getInstance(TRANSFORMATION)
      cipher.init(Cipher.DECRYPT_MODE, secretKey(), GCMParameterSpec(128, Base64.decode(iv, Base64.NO_WRAP)))
      String(cipher.doFinal(Base64.decode(data, Base64.NO_WRAP)), Charsets.UTF_8)
    } catch (_: Exception) {
      null
    }
  }

  @Synchronized
  fun remove(context: Context, name: String) {
    if (validName(name)) prefs(context).edit().remove(name).apply()
  }
}
