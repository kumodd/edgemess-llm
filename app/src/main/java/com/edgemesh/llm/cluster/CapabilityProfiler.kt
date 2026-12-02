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

        val battery = readBatteryState()
        val pm = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermalLevel = readThermalLevelCompat(pm, battery.tempCelsius)
        val thermalHeadroom = readThermalHeadroomCompat(pm, battery.tempCelsius)
        val wifi = NetworkInterfaceBinder.inspectWifiQuality(appContext)
        val supportsVulkan = appContext.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL)
        val supportsVulkanCompute = appContext.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_COMPUTE)
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val abi = Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a"
        val socName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.takeIf { it.isNotBlank() && !it.equals("unknown", ignoreCase = true) }.orEmpty()
        } else {
            Build.HARDWARE.orEmpty()
        }
        val deviceName = "${Build.MANUFACTURER.replaceFirstChar { it.uppercase() }} ${Build.MODEL}".trim()
        val cpuSummary = buildString {
            append("$cores-core $abi")
            if (socName.isNotBlank()) append(" ($socName)")
            if (benchNeonHint(abi)) append(" • ARM NEON")
        }
        val gpuNpuInfo = when {
            supportsVulkanCompute -> "Vulkan Compute GPU + Android NNAPI"
            supportsVulkan -> "Vulkan Graphics/Compute + ARM NEON"
            else -> "ARM NEON SIMD (CPU)"
        }
        val backendLabel = if (supportsVulkan || supportsVulkanCompute) {
            "llama.cpp (ARM64 NEON + Vulkan)"
        } else {
            "llama.cpp (ARM64 NEON)"
        }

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
            capabilityScore = score,
            cpuSummary = cpuSummary,
            gpuNpuInfo = gpuNpuInfo,
            supportedBackend = backendLabel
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

        val battery = readBatteryState()
        val pm = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermalLevel = readThermalLevelCompat(pm, battery.tempCelsius)
        val thermalHeadroom = readThermalHeadroomCompat(pm, battery.tempCelsius)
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

    private fun benchNeonHint(abi: String): Boolean =
        abi.contains("arm64", ignoreCase = true) || abi.contains("armeabi", ignoreCase = true)

    private fun readThermalLevelCompat(pm: PowerManager, tempCelsius: Float): ThermalLevel {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            return mapThermalStatus(pm.currentThermalStatus)
        }
        // Android 9 (API 28) fallback using real BatteryManager temperature
        return when {
            tempCelsius < 38.5f -> ThermalLevel.NOMINAL
            tempCelsius < 40.5f -> ThermalLevel.LIGHT
            tempCelsius < 42.5f -> ThermalLevel.MODERATE
            tempCelsius < 45.0f -> ThermalLevel.SEVERE
            else -> ThermalLevel.CRITICAL
        }
    }

    private fun readThermalHeadroomCompat(pm: PowerManager, tempCelsius: Float): Float {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            return runCatching { pm.getThermalHeadroom(10) }
                .getOrDefault(0.25f)
                .let { if (it.isNaN() || it < 0f) 0.25f else it.coerceIn(0f, 1.5f) }
        }
        // Android 9-10 (API 28-29) smooth thermal headroom proxy
        return ((tempCelsius - 30f) / 18f).coerceIn(0.15f, 0.95f)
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
