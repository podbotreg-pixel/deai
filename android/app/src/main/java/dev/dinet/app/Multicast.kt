package dev.dinet.app

import android.content.Context
import android.net.wifi.WifiManager

/**
 * Android по умолчанию отфильтровывает входящие multicast-пакеты (mDNS
 * на 224.0.0.251:5353), пока приложение не держит MulticastLock. Без него
 * libp2p-mdns на части устройств не услышит соседей в LAN, хотя TCP-мост
 * и явные адреса «рой:peers» работают. Блокировка берётся только на время
 * сетевой операции (probe/сетевой вклад) и сразу отпускается.
 */
object Multicast {
    fun acquire(ctx: Context): WifiManager.MulticastLock? {
        val wm = ctx.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
            ?: return null
        return try {
            wm.createMulticastLock("dinet-mdns").apply {
                setReferenceCounted(false)
                acquire()
            }
        } catch (e: Throwable) {
            android.util.Log.w("dinet-net", "multicast lock не взят: ${e.message}")
            null
        }
    }

    fun release(lock: WifiManager.MulticastLock?) {
        try {
            lock?.release()
        } catch (_: Throwable) {
        }
    }
}
