package com.edgemesh.llm

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Color as AndroidColor
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.edgemesh.llm.service.BackgroundResilienceManager
import com.edgemesh.llm.ui.EdgeMeshRoute
import com.edgemesh.llm.ui.EdgeMeshViewModel
import com.edgemesh.llm.ui.screens.ClusterSetupScreen
import com.edgemesh.llm.ui.screens.PrimaryWorkspaceScreen
import com.edgemesh.llm.ui.screens.RoleSelectionScreen
import com.edgemesh.llm.ui.screens.WorkerModeScreen
import com.edgemesh.llm.ui.theme.EdgeMeshTheme
import com.edgemesh.llm.ui.theme.ThemeMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

    override fun onResume() {
        super.onResume()
        val app = application as? EdgeMeshApplication ?: return
        val saved = app.clusterManager.readPersistedSession()
        when (saved.activeRole) {
            com.edgemesh.llm.model.DeviceRole.PRIMARY -> {
                BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
                BackgroundResilienceManager.tryStartClusterService(
                    context = app,
                    role = com.edgemesh.llm.model.DeviceRole.PRIMARY,
                    fromForegroundUi = true
                )
                app.clusterManager.ensurePrimarySessionHealthy()
            }
            com.edgemesh.llm.model.DeviceRole.WORKER -> {
                BackgroundResilienceManager.scheduleKeepAliveWatchdog(app)
                BackgroundResilienceManager.tryStartClusterService(
                    context = app,
                    role = com.edgemesh.llm.model.DeviceRole.WORKER,
                    fromForegroundUi = true
                )
                app.clusterManager.nudgeWorkerReconnect()
            }
            com.edgemesh.llm.model.DeviceRole.UNASSIGNED -> Unit
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(AndroidColor.TRANSPARENT)
        )

        setContent {
            val vm: EdgeMeshViewModel = viewModel()
            val themeMode by vm.themeMode.collectAsStateWithLifecycle()
            val systemDark = isSystemInDarkTheme()
            val isDark = when (themeMode) {
                ThemeMode.DARK -> true
                ThemeMode.LIGHT -> false
                ThemeMode.SYSTEM -> systemDark
            }

            DisposableEffect(isDark) {
                enableEdgeToEdge(
                    statusBarStyle = if (isDark) {
                        SystemBarStyle.dark(AndroidColor.TRANSPARENT)
                    } else {
                        SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
                    },
                    navigationBarStyle = if (isDark) {
                        SystemBarStyle.dark(AndroidColor.TRANSPARENT)
                    } else {
                        SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
                    }
                )
                onDispose {}
            }

            EdgeMeshTheme(themeMode = themeMode) {
                val navController = rememberNavController()
                val context = LocalContext.current
                val lifecycleOwner = LocalLifecycleOwner.current
                var isBatteryExempt by remember {
                    mutableStateOf(BackgroundResilienceManager.isBatteryOptimizationExempt(context))
                }
                DisposableEffect(lifecycleOwner, context) {
                    val observer = LifecycleEventObserver { _, event ->
                        if (event == Lifecycle.Event.ON_RESUME) {
                            isBatteryExempt = BackgroundResilienceManager.isBatteryOptimizationExempt(context)
                        }
                    }
                    lifecycleOwner.lifecycle.addObserver(observer)
                    onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
                }
                val requestBatteryExemption: () -> Unit = {
                    BackgroundResilienceManager.requestBatteryOptimizationExemption(context)
                }

                // Restore directly into active Primary or Worker screen when reopened!
                val initialDestination = remember { vm.resolveInitialRoute().route }

                val primaryState by vm.primaryState.collectAsStateWithLifecycle()
                val workerState by vm.workerState.collectAsStateWithLifecycle()
                val networkState by vm.networkState.collectAsStateWithLifecycle()
                val discoveredPeers by vm.discoveredPeers.collectAsStateWithLifecycle()
                val toastMsg by vm.toastMessage.collectAsStateWithLifecycle()

                val permissionLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.RequestMultiplePermissions()
                ) { grants ->
                    val allGranted = grants.values.all { it }
                    Toast.makeText(
                        context,
                        if (allGranted) "Private wireless permissions granted" else "Grant Nearby Wi-Fi permission for Wi-Fi Direct",
                        Toast.LENGTH_SHORT
                    ).show()
                }

                val ggufPickerLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.OpenDocument()
                ) { uri ->
                    if (uri != null) vm.importLocalGguf(uri)
                }

                LaunchedEffect(vm) {
                    withContext(Dispatchers.Main.immediate) {
                        vm.navEvents.collect { dest ->
                            navController.navigate(dest.route) {
                                launchSingleTop = true
                                if (dest == EdgeMeshRoute.RoleSelection || dest == EdgeMeshRoute.PrimaryWorkspace) {
                                    popUpTo(0) { inclusive = true }
                                }
                            }
                        }
                    }
                }

                LaunchedEffect(toastMsg) {
                    if (!toastMsg.isNullOrBlank()) {
                        Toast.makeText(context, toastMsg, Toast.LENGTH_SHORT).show()
                        vm.clearToast()
                    }
                }

                fun requestClusterPermissions() {
                    val perms = buildList {
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                            add(Manifest.permission.NEARBY_WIFI_DEVICES)
                            add(Manifest.permission.POST_NOTIFICATIONS)
                        } else {
                            add(Manifest.permission.ACCESS_FINE_LOCATION)
                        }
                    }.toTypedArray()
                    permissionLauncher.launch(perms)
                }

                NavHost(
                    navController = navController,
                    startDestination = initialDestination
                ) {
                    composable(EdgeMeshRoute.RoleSelection.route) {
                        RoleSelectionScreen(
                            onCreateCluster = {
                                requestClusterPermissions()
                                vm.startAsPrimary(loopbackTestbed = false)
                            },
                            onJoinCluster = {
                                requestClusterPermissions()
                                vm.startAsWorker()
                            },
                            onLaunchLoopbackTestbed = {
                                vm.startAsPrimary(loopbackTestbed = true)
                            },
                            onToggleTheme = { vm.toggleLightDark(isDark) }
                        )
                    }

                    composable(EdgeMeshRoute.ClusterSetup.route) {
                        ClusterSetupScreen(
                            state = primaryState,
                            networkState = networkState,
                            onBackHome = { vm.shutdownAndReturnHome() },
                            onCopyPairingUri = {
                                val uri = primaryState.pairingPayload?.toUriString() ?: return@ClusterSetupScreen
                                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                cm.setPrimaryClip(ClipData.newPlainText("EdgeMesh Pairing URI", uri))
                                Toast.makeText(context, "Pairing URI copied", Toast.LENGTH_SHORT).show()
                            },
                            onImportGguf = { ggufPickerLauncher.launch(arrayOf("*/*")) },
                            onDownloadCustomUrl = { url, name, token -> vm.downloadCustomModelUrl(url, name, token) },
                            onDownloadModel = { model -> vm.downloadCatalogModel(model, autoSwitchWhenDone = false) },
                            onPauseDownload = { id -> vm.pauseModelDownload(id) },
                            onCancelDownload = { id, path -> vm.cancelModelDownload(id, path) },
                            onDeleteDownloadedModel = { model -> vm.deleteDownloadedModel(model) },
                            onSelectModel = { vm.selectModel(it) },
                            onDistributeAndStart = { vm.distributeAndLaunchChat() },
                            onOpenWorkspace = { vm.openWorkspaceIfReady() },
                            onRequestPermissions = { requestClusterPermissions() },
                            onScanDevices = {
                                requestClusterPermissions()
                                vm.scanForClusterDevices()
                            },
                            onConnectDiscoveredPeer = { peerId -> vm.connectDiscoveredDevice(peerId) },
                            onDisconnectDevice = { nodeId -> vm.disconnectClusterDevice(nodeId) },
                            onToggleParticipation = { nodeId, mode -> vm.setDeviceParticipationMode(nodeId, mode) },
                            onSetMaxDevices = { count -> vm.setMaxClusterDevices(count) },
                            onExpandDeviceCeiling = { vm.expandConfigurableDeviceCeiling() },
                            onSetAutoSelect = { enabled -> vm.setAutoSelectOptimalDevices(enabled) },
                            onApplyRecommended = { vm.applyRecommendedClusterSize() },
                            onSpawnDemoPhone = { vm.spawnAdditionalTestbedPhone() },
                            onHandleAlertAction = { alert -> vm.handleAlertAction(alert) },
                            onDismissAlert = { alert -> vm.dismissAlert(alert.id) },
                            onCancelDistribution = { vm.cancelDistribution() },
                            onToggleTheme = { vm.toggleLightDark(isDark) },
                            isBatteryOptimizationExempt = isBatteryExempt,
                            onRequestBatteryOptimizationExemption = requestBatteryExemption
                        )
                    }

                    composable(EdgeMeshRoute.WorkerMode.route) {
                        WorkerModeScreen(
                            workerState = workerState,
                            discoveredPeers = discoveredPeers,
                            onBackHome = {
                                if (workerState.isSessionActive) {
                                    // Minimize to background while keeping Worker connection alive!
                                    moveTaskToBack(true)
                                } else {
                                    vm.shutdownAndReturnHome()
                                }
                            },
                            onRefreshDiscovery = { vm.refreshPeerDiscovery() },
                            onConnectViaUri = { vm.connectWorkerViaUri(it) },
                            onConnectManual = { host, pin, cid, port ->
                                vm.connectWorkerManual(host, pin, cid, port)
                            },
                            onConnectWifiDirectPeer = { vm.connectWifiDirectPeer(it) },
                            onDisconnect = { vm.disconnectWorkerAndReturnHome() },
                            onToggleTheme = { vm.toggleLightDark(isDark) },
                            isBatteryOptimizationExempt = isBatteryExempt,
                            onRequestBatteryOptimizationExemption = requestBatteryExemption
                        )
                    }

                    composable(EdgeMeshRoute.PrimaryWorkspace.route) {
                        PrimaryWorkspaceScreen(
                            state = primaryState,
                            themeMode = themeMode,
                            onSetThemeMode = { vm.setThemeMode(it) },
                            onSendPrompt = { vm.sendPrompt(it) },
                            onStopGeneration = { vm.stopGeneration() },
                            onClearConversation = { vm.clearConversation() },
                            onUpdateSettings = { vm.updateSettings(it) },
                            onHandleAlertAction = { vm.handleAlertAction(it) },
                            onDismissAlert = { vm.dismissAlert(it.id) },
                            onSimulateDisconnect = { vm.simulateWorkerDisconnect(it) },
                            onOpenClusterSetup = { vm.openSetupFromWorkspace() },
                            onSwitchModel = { vm.switchModelLive(it) },
                            onDownloadModel = { model, autoSwitch -> vm.downloadCatalogModel(model, autoSwitchWhenDone = autoSwitch) },
                            onDownloadCustomUrl = { url, name, token -> vm.downloadCustomModelUrl(url, name, token) },
                            onPauseDownload = { id -> vm.pauseModelDownload(id) },
                            onCancelDownload = { id, path -> vm.cancelModelDownload(id, path) },
                            onDeleteDownloadedModel = { model -> vm.deleteDownloadedModel(model) },
                            onAttachFile = { vm.attachFileInChat(it) },
                            onRemoveAttachment = { vm.removePendingAttachment(it) },
                            onImportGguf = { ggufPickerLauncher.launch(arrayOf("*/*")) },
                            onMinimizeToBackground = { moveTaskToBack(true) },
                            onShutdownCluster = { vm.shutdownAndReturnHome() },
                            isDiscoveringPeers = networkState.isDiscovering,
                            onScanDevices = {
                                requestClusterPermissions()
                                vm.scanForClusterDevices()
                            },
                            onConnectDiscoveredPeer = { peerId -> vm.connectDiscoveredDevice(peerId) },
                            onDisconnectDevice = { nodeId -> vm.disconnectClusterDevice(nodeId) },
                            onToggleParticipation = { nodeId, mode -> vm.setDeviceParticipationMode(nodeId, mode) },
                            onSetMaxDevices = { count -> vm.setMaxClusterDevices(count) },
                            onExpandDeviceCeiling = { vm.expandConfigurableDeviceCeiling() },
                            onSetAutoSelect = { enabled -> vm.setAutoSelectOptimalDevices(enabled) },
                            onApplyRecommended = { vm.applyRecommendedClusterSize() },
                            onSpawnDemoPhone = { vm.spawnAdditionalTestbedPhone() },
                            isBatteryOptimizationExempt = isBatteryExempt,
                            onRequestBatteryOptimizationExemption = requestBatteryExemption
                        )
                    }
                }
            }
        }
    }
}
