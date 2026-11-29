package org.nova508.ondevice.metrics

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import org.json.JSONObject
import java.io.File

/** 배터리 · 온도 · 메모리 한 번 읽기(표준 API 만). 접근 불가 값은 null — 추정하지 않는다. */
class DeviceReadings(private val context: Context) {
    private val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
    private val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager

    private fun prop(id: Int): Int? = bm.getIntProperty(id).takeIf { it != Int.MIN_VALUE }
    private fun longProp(id: Int): Long? = bm.getLongProperty(id).takeIf { it != Long.MIN_VALUE }

    fun battery(): JSONObject {
        val sticky: Intent? = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val volt = sticky?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)?.takeIf { it > 0 }
        val temp = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)?.takeIf { it != Int.MIN_VALUE }
        val plugged = (sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        return JSONObject()
            .put("current_raw", prop(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) ?: JSONObject.NULL)
            .put("current_avg_raw", prop(BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE) ?: JSONObject.NULL)
            .put("charge_counter_uah", prop(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER) ?: JSONObject.NULL)
            .put("energy_counter_nwh", longProp(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER) ?: JSONObject.NULL)
            .put("battery_pct", prop(BatteryManager.BATTERY_PROPERTY_CAPACITY) ?: JSONObject.NULL)
            .put("voltage_mv", volt ?: JSONObject.NULL)
            .put("battery_temp_c", temp?.let { it / 10.0 } ?: JSONObject.NULL)
            .put("plugged", plugged)
    }

    private val headroomGate = HeadroomGate(Build.VERSION.SDK_INT, SystemClock::elapsedRealtime) {
        if (Build.VERSION.SDK_INT >= 30) pm.getThermalHeadroom(10) else Float.NaN
    }

    /** thermal status 만(headroom 호출 없음). 세션 헤더처럼 한 번 읽는 곳에서 쓴다 — 샘플러의 호출 간격을 쓰지 않게. */
    fun thermalStatus(): Int = pm.currentThermalStatus

    /** 매 샘플 thermal status, headroom 은 HeadroomGate 간격(10 s) 마다만. */
    fun thermal(): JSONObject = thermalRecord(thermalStatus(), headroomGate.sample())

    fun memory(): JSONObject {
        val mi = Debug.MemoryInfo()
        Debug.getMemoryInfo(mi)
        val rssKb = runCatching {
            File("/proc/self/statm").readText().trim().split(" ")[1].toLong() * 4096 / 1024
        }.getOrNull()
        return JSONObject().put("pss_kb", mi.totalPss).put("rss_kb", rssKb ?: JSONObject.NULL)
            .put("native_heap_kb", Debug.getNativeHeapAllocatedSize() / 1024)
    }

    /** /sys/class/thermal 읽기 가능 여부만 기록(막히면 의존하지 않는다). */
    fun sysThermalReadable(): Boolean = runCatching {
        File("/sys/class/thermal/thermal_zone0/temp").readText().isNotBlank()
    }.getOrDefault(false)
}

/**
 * 자원 샘플러(별도 저우선 스레드). 200 ms 마다 배터리 · thermal status, 5 번에 한 번(1 Hz) PSS,
 * thermal headroom 은 10 s 에 한 번 이하(HeadroomGate — 그 사이 샘플은 null · headroom_state "not_sampled").
 * phase 는 실행기가 바꾼다(idle · warmup · measure · flight · probe).
 */
class ResourceSampler(private val readings: DeviceReadings, private val sink: (JSONObject) -> Unit) {
    @Volatile var phase = "idle"
    @Volatile var latest: JSONObject = JSONObject()
        private set
    @Volatile private var running = false
    private var thread: Thread? = null

    fun start() {
        running = true
        thread = Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
            var tick = 0
            while (running) {
                val rec = JSONObject().put("t_ns", SystemClock.elapsedRealtimeNanos()).put("phase", phase)
                val b = readings.battery()
                b.keys().forEach { rec.put(it, b.get(it)) }
                val th = readings.thermal()
                th.keys().forEach { rec.put(it, th.get(it)) }
                if (tick % 5 == 0) {
                    val m = readings.memory()
                    m.keys().forEach { rec.put(it, m.get(it)) }
                }
                latest = rec
                sink(rec)
                tick++
                try { Thread.sleep(200) } catch (_: InterruptedException) { break }
            }
        }, "resource-sampler").also { it.start() }
    }

    fun stop() {
        running = false
        thread?.interrupt()
        thread?.join(1000)
    }
}
