package com.edgemesh.llm.cluster

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import com.edgemesh.llm.inference.NativeInferenceBridge
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.NodeTelemetrySnapshot
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.network.NetworkInterfaceBinder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Profiles local smartphone hardware (RAM, storage, ARM NEON 200ms GEMM GFLOPS, Vulkan GPU,
 * PowerManager thermal headroom, BatteryManager temp/charge, Wi-Fi band) for FR-04 & FR-13.
 */
class CapabilityProfiler(private val context: Context) {

    private val appContext = context.applicationContext

    suspend fun profileDevice(
        nodeId: String,
        role: DeviceRole,
        hostAddress: String,
        benchmarkDurationMs: Int = 200
    ): DeviceCapability = withContext(Dispatchers.Default) {
        val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)

        val statFs = StatFs(appContext.filesDir.absolutePath)
        val freeStorage = statFs.availableBytes

        val pm = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermalLevel = mapThermalStatus(pm.currentThermalStatus)
        val thermalHeadroom = runCatching { pm.getThermalHeadroom(10) }
            .getOrDefault(0.25f)
            .let { if (it.isNaN() || it < 0f) 0.25f else it.coerceIn(0f, 1.5f) }

        val battery = readBatteryState()
        val wifi = NetworkInterfaceBinder.inspectWifiQuality(appContext)
        val supportsVulkan = appContext.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL)
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a"
        val deviceName = "${Build.MANUFACTURER.replaceFirstChar { it.uppercase() }} ${Build.MODEL}".trim()

        val bench = NativeInferenceBridge.runMatmulBenchmark(benchmarkDurationMs)

        val score = computeCapabilityScore(
            gflops = bench.gflops,
            availableRamBytes = memInfo.availMem,
            supportsVulkan = supportsVulkan,
            thermalLevel = thermalLevel,
            thermalHeadroom = thermalHeadroom,
            batteryPercent = battery.percent,
            isCharging = battery.isCharging
        )

        DeviceCapability(
            nodeId = nodeId,
            deviceName = deviceName,
            role = role,
            hostAddress = hostAddress,
            totalRamBytes = memInfo.totalMem,
            availableRamBytes = memInfo.availMem,
            freeStorageBytes = freeStorage,
            cpuCores = cores,
            abi = abi,
            supportsVulkan = supportsVulkan,
            neonAccelerated = bench.neonAccelerated,
            benchmarkGflops = bench.gflops,
            batteryPercent = battery.percent,
            isCharging = battery.isCharging,
            batteryTempCelsius = battery.tempCelsius,
            thermalStatus = thermalLevel,
            thermalHeadroom = thermalHeadroom,
            wifiFrequencyMhz = wifi.frequencyMhz,
            wifiLinkSpeedMbps = wifi.linkSpeedMbps,
            capabilityScore = score
        )
    }

    fun sampleLiveTelemetry(
        nodeId: String,
        nativeHandle: Long,
        rttLatencyMs: Double,
        tokensProcessed: Long,
        memoryPressureTrimmed: Boolean = false
    ): NodeTelemetrySnapshot {
        val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)

        val pm = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermalLevel = mapThermalStatus(pm.currentThermalStatus)
        val thermalHeadroom = runCatching { pm.getThermalHeadroom(10) }
            .getOrDefault(0.25f)
            .let { if (it.isNaN() || it < 0f) 0.25f else it.coerceIn(0f, 1.5f) }

        val battery = readBatteryState()
        val nativeTel = if (nativeHandle > 0L) {
            NativeInferenceBridge.getShardTelemetry(nativeHandle)
        } else {
            NativeInferenceBridge.NativeShardTelemetry(0, -1, 0, 4096, 0L, 0L, 0.0)
        }

        return NodeTelemetrySnapshot(
            nodeId = nodeId,
            timestampMs = System.currentTimeMillis(),
            availableRamBytes = memInfo.availMem,
            usedShardRamBytes = nativeTel.mmapBytes,
            kvCacheBytes = nativeTel.kvCacheBytes,
            kvCachedTokens = nativeTel.kvCachedTokens,
            kvMaxTokens = nativeTel.kvMaxTokens,
            batteryPercent = battery.percent,
            isCharging = battery.isCharging,
            batteryTempCelsius = battery.tempCelsius,
            thermalStatus = thermalLevel,
            thermalHeadroom = thermalHeadroom,
            lastForwardLatencyMs = nativeTel.lastForwardMs,
            rttLatencyMs = rttLatencyMs,
            tokensProcessed = tokensProcessed,
            memoryPressureTrimmed = memoryPressureTrimmed
        )
    }

    private data class BatteryReading(
        val percent: Int,
        val isCharging: Boolean,
        val tempCelsius: Float
    )

    private fun readBatteryState(): BatteryReading {
        val intent = appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        if (intent == null) {
            return BatteryReading(percent = 80, isCharging = false, tempCelsius = 32.0f)
        }
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, 80)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100).coerceAtLeast(1)
        val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
        val tempTenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 320)
        val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        return BatteryReading(
            percent = ((level * 100f) / scale).toInt().coerceIn(0, 100),
            isCharging = charging,
            tempCelsius = tempTenths / 10f
        )
    }

    private fun mapThermalStatus(status: Int): ThermalLevel = when (status) {
        PowerManager.THERMAL_STATUS_NONE -> ThermalLevel.NOMINAL
        PowerManager.THERMAL_STATUS_LIGHT -> ThermalLevel.LIGHT
        PowerManager.THERMAL_STATUS_MODERATE -> ThermalLevel.MODERATE
        PowerManager.THERMAL_STATUS_SEVERE -> ThermalLevel.SEVERE
        else -> ThermalLevel.CRITICAL
    }

    companion object {
        fun computeCapabilityScore(
            gflops: Double,
            availableRamBytes: Long,
            supportsVulkan: Boolean,
            thermalLevel: ThermalLevel,
            thermalHeadroom: Float,
            batteryPercent: Int,
            isCharging: Boolean
        ): Double {
            val ramGb = (availableRamBytes / 1_073_741_824.0).coerceIn(0.5, 16.0)
            val computeFactor = (gflops.coerceAtLeast(1.0) / 10.0).coerceIn(0.25, 4.0)
            val gpuBonus = if (supportsVulkan) 1.15 else 1.0

            val thermalFactor = when (thermalLevel) {
                ThermalLevel.NOMINAL -> 1.0
                ThermalLevel.LIGHT -> 0.92
                ThermalLevel.MODERATE -> 0.72
                ThermalLevel.SEVERE -> 0.45
                ThermalLevel.CRITICAL -> 0.20
            } * (if (thermalHeadroom > 0.85f) 0.75 else 1.0)

            val batteryFactor = when {
                isCharging -> 1.05
                batteryPercent < 15 -> 0.50
                batteryPercent < 30 -> 0.80
                else -> 1.0
            }

            return (0.55 * ramGb + 0.45 * computeFactor * 4.0) * gpuBonus * thermalFactor * batteryFactor
        }
    }
}
