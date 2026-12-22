package com.edgemesh.llm.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import com.edgemesh.llm.EdgeMeshApplication
import com.edgemesh.llm.model.DeviceRole

/**
 * Restores persisted Primary or Worker cluster service and watchdog after device reboot
 * or app update (`MY_PACKAGE_REPLACED`).
 */
class ClusterBootAndWatchdogReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        if (action !in SUPPORTED_ACTIONS) return

        val app = context.applicationContext as? EdgeMeshApplication ?: return
        val role = app.sessionStore.read().activeRole
        if (role == DeviceRole.UNASSIGNED) return

        BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
        val started = BackgroundResilienceManager.tryStartClusterService(
            context = app,
            role = role,
            fromForegroundUi = false
        )
        Log.i(TAG, "Handled $action for persisted role=$role (fgsStarted=$started)")
    }

    companion object {
        private const val TAG = "EdgeMeshBootReceiver"
        private val SUPPORTED_ACTIONS = setOf(
            Intent.ACTION_BOOT_COMPLETED,
            Intent.ACTION_LOCKED_BOOT_COMPLETED,
            Intent.ACTION_MY_PACKAGE_REPLACED,
            "android.intent.action.QUICKBOOT_POWERON"
        )
    }
}
