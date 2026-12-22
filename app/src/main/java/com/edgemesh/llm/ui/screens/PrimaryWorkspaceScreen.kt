package com.edgemesh.llm.ui.screens

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.AddComment
import androidx.compose.material.icons.rounded.ArrowUpward
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.BrightnessAuto
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Code
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.DeviceHub
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.Functions
import androidx.compose.material.icons.rounded.Insights
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.LightMode
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.PowerSettingsNew
import androidx.compose.material.icons.rounded.QrCode2
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.TableChart
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.ChatMessage
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.InferenceSettings
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.ui.components.AttachmentPickerSheet
import com.edgemesh.llm.ui.components.ClusterDynamicSummaryCard
import com.edgemesh.llm.ui.components.ClusterScalingControlsCard
import com.edgemesh.llm.ui.components.CollapsibleAlertStrip
import com.edgemesh.llm.ui.components.DeviceDetailsDialog
import com.edgemesh.llm.ui.components.DiscoveredPeerItemCard
import com.edgemesh.llm.ui.components.DynamicClusterNodeCard
import com.edgemesh.llm.ui.components.LayerSplitBar
import com.edgemesh.llm.ui.components.MarkdownMessageContent
import com.edgemesh.llm.ui.components.MessageAttachmentCards
import com.edgemesh.llm.ui.components.ModelSwitcherSheet
import com.edgemesh.llm.ui.components.StagedAttachmentsBar
import com.edgemesh.llm.ui.components.StarRingTopologyCanvas
import com.edgemesh.llm.ui.components.TpsSparklineChart
import com.edgemesh.llm.ui.components.buildStableTopologySignature
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import com.edgemesh.llm.ui.theme.ThemeMode
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch

private enum class WorkspaceView {
    CHAT,
    SETTINGS,
    CLUSTER,
    METRICS
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PrimaryWorkspaceScreen(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    themeMode: ThemeMode = ThemeMode.SYSTEM,
    onSetThemeMode: (ThemeMode) -> Unit = {},
    onSendPrompt: (String) -> Unit,
    onStopGeneration: () -> Unit,
    onClearConversation: () -> Unit,
    onUpdateSettings: ((InferenceSettings) -> InferenceSettings) -> Unit,
    onHandleAlertAction: (ClusterAlert) -> Unit,
    onDismissAlert: (ClusterAlert) -> Unit = {},
    onSimulateDisconnect: (String) -> Unit,
    onOpenClusterSetup: () -> Unit,
    isBatteryOptimizationExempt: Boolean = true,
    onRequestBatteryOptimizationExemption: () -> Unit = {},
    onSwitchModel: (GgufModelMetadata) -> Unit = {},
    onDownloadModel: (GgufModelMetadata, Boolean) -> Unit = { _, _ -> },
    onDownloadCustomUrl: (url: String, fileName: String?, token: String?) -> Unit = { _, _, _ -> },
    onPauseDownload: (String) -> Unit = {},
    onCancelDownload: (String, String) -> Unit = { _, _ -> },
    onDeleteDownloadedModel: (GgufModelMetadata) -> Unit = {},
    onAttachFile: (Uri) -> Unit = {},
    onRemoveAttachment: (String) -> Unit = {},
    onImportGguf: () -> Unit = {},
    onMinimizeToBackground: () -> Unit = {},
    onShutdownCluster: () -> Unit = {},
    isDiscoveringPeers: Boolean = false,
    onScanDevices: () -> Unit = {},
    onConnectDiscoveredPeer: (String) -> Unit = {},
    onDisconnectDevice: (String) -> Unit = {},
    onToggleParticipation: (String, NodeParticipationMode) -> Unit = { _, _ -> },
    onSetMaxDevices: (Int) -> Unit = {},
    onExpandDeviceCeiling: () -> Unit = {},
    onSetAutoSelect: (Boolean) -> Unit = {},
    onApplyRecommended: () -> Unit = {},
    onSpawnDemoPhone: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    var activeView by rememberSaveable { mutableStateOf(WorkspaceView.CHAT) }
    var showSamplingDialog by rememberSaveable { mutableStateOf(false) }
    var showModelSwitcher by rememberSaveable { mutableStateOf(false) }
    var showAttachmentSheet by rememberSaveable { mutableStateOf(false) }

    val attachmentDocLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) onAttachFile(uri)
    }

    BackHandler {
        when (activeView) {
            WorkspaceView.CLUSTER, WorkspaceView.METRICS -> activeView = WorkspaceView.SETTINGS
            WorkspaceView.SETTINGS -> activeView = WorkspaceView.CHAT
            WorkspaceView.CHAT -> onMinimizeToBackground()
        }
    }

    Scaffold(
        containerColor = tokens.background,
        topBar = {
            Column(modifier = Modifier.fillMaxWidth()) {
                TopAppBar(
                    navigationIcon = {
                        if (activeView != WorkspaceView.CHAT) {
                            IconButton(
                                onClick = {
                                    activeView = when (activeView) {
                                        WorkspaceView.CLUSTER, WorkspaceView.METRICS -> WorkspaceView.SETTINGS
                                        WorkspaceView.SETTINGS -> WorkspaceView.CHAT
                                        WorkspaceView.CHAT -> WorkspaceView.CHAT
                                    }
                                }
                            ) {
                                Icon(
                                    imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                    contentDescription = "Back",
                                    tint = tokens.textPrimary
                                )
                            }
                        }
                    },
                    title = {
                        if (activeView == WorkspaceView.CHAT) {
                            Column(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(10.dp))
                                    .clickable { showModelSwitcher = true }
                                    .padding(horizontal = 4.dp, vertical = 2.dp)
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Text(
                                        text = state.selectedModel?.modelName ?: "EdgeMesh",
                                        style = MaterialTheme.typography.titleMedium,
                                        color = tokens.textPrimary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        modifier = Modifier.weight(1f, fill = false)
                                    )
                                    Icon(
                                        imageVector = Icons.Rounded.ExpandMore,
                                        contentDescription = "Switch Model",
                                        tint = tokens.textMuted,
                                        modifier = Modifier.size(18.dp)
                                    )
                                }
                                val statusText = when {
                                    state.isSwitchingModel -> "Switching model…"
                                    state.isGenerating -> "${state.health.activeNodeCount} phone(s) · ${"%.1f".format(state.health.currentTps)} tok/s"
                                    else -> "${state.health.activeNodeCount} phone(s) · Offline"
                                }
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .size(6.dp)
                                            .clip(CircleShape)
                                            .background(if (state.isSwitchingModel) tokens.pipelineCyan else tokens.meshGreen)
                                    )
                                    Text(
                                        text = statusText,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = tokens.textMuted,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        } else {
                            Text(
                                text = when (activeView) {
                                    WorkspaceView.SETTINGS -> "Settings"
                                    WorkspaceView.CLUSTER -> "Cluster (${state.health.activeNodeCount})"
                                    WorkspaceView.METRICS -> "Metrics"
                                    WorkspaceView.CHAT -> ""
                                },
                                style = MaterialTheme.typography.titleMedium,
                                color = tokens.textPrimary,
                                maxLines = 1
                            )
                        }
                    },
                    actions = {
                        if (activeView == WorkspaceView.CHAT) {
                            IconButton(onClick = onClearConversation) {
                                Icon(
                                    imageVector = Icons.Rounded.AddComment,
                                    contentDescription = "New Chat",
                                    tint = tokens.textPrimary
                                )
                            }
                            IconButton(onClick = { activeView = WorkspaceView.SETTINGS }) {
                                Icon(
                                    imageVector = Icons.Rounded.Settings,
                                    contentDescription = "Settings",
                                    tint = tokens.textPrimary
                                )
                            }
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(containerColor = tokens.background)
                )
                if (activeView != WorkspaceView.CHAT) {
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle.copy(alpha = 0.8f))
                }
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .consumeWindowInsets(innerPadding)
        ) {
            when (activeView) {
                WorkspaceView.CHAT -> ChatTabContent(
                    state = state,
                    onSendPrompt = onSendPrompt,
                    onStopGeneration = onStopGeneration,
                    onHandleAlertAction = onHandleAlertAction,
                    onDismissAlert = onDismissAlert,
                    onOpenAttachmentSheet = { showAttachmentSheet = true },
                    onRemoveAttachment = onRemoveAttachment,
                    onOpenClusterDetails = { activeView = WorkspaceView.CLUSTER }
                )
                WorkspaceView.SETTINGS -> WorkspaceSettingsScreen(
                    state = state,
                    themeMode = themeMode,
                    onSetThemeMode = onSetThemeMode,
                    onOpenCluster = { activeView = WorkspaceView.CLUSTER },
                    onOpenMetrics = { activeView = WorkspaceView.METRICS },
                    onOpenClusterSetup = onOpenClusterSetup,
                    onOpenModelSwitcher = { showModelSwitcher = true },
                    onOpenSampling = { showSamplingDialog = true },
                    onClearConversation = {
                        onClearConversation()
                        activeView = WorkspaceView.CHAT
                    },
                    onShutdownCluster = onShutdownCluster,
                    isBatteryOptimizationExempt = isBatteryOptimizationExempt,
                    onRequestBatteryOptimizationExemption = onRequestBatteryOptimizationExemption
                )
                WorkspaceView.CLUSTER -> ClusterDashboardTab(
                    state = state,
                    isDiscoveringPeers = isDiscoveringPeers,
                    onHandleAlertAction = onHandleAlertAction,
                    onDismissAlert = onDismissAlert,
                    onSimulateDisconnect = onSimulateDisconnect,
                    onDisconnectDevice = onDisconnectDevice,
                    onToggleParticipation = onToggleParticipation,
                    onScanDevices = onScanDevices,
                    onConnectDiscoveredPeer = onConnectDiscoveredPeer,
                    onSetMaxDevices = onSetMaxDevices,
                    onExpandDeviceCeiling = onExpandDeviceCeiling,
                    onSetAutoSelect = onSetAutoSelect,
                    onApplyRecommended = onApplyRecommended,
                    onSpawnDemoPhone = onSpawnDemoPhone,
                    onOpenClusterSetup = onOpenClusterSetup,
                    onOpenModelSwitcher = { showModelSwitcher = true },
                    onShutdownCluster = onShutdownCluster
                )
                WorkspaceView.METRICS -> TelemetryAndSecurityTab(state = state)
            }
        }
    }

    if (showSamplingDialog) {
        SamplingSettingsDialog(
            settings = state.settings,
            onDismiss = { showSamplingDialog = false },
            onUpdate = onUpdateSettings
        )
    }

    if (showModelSwitcher) {
        val rawOnline = state.nodes.filter { it.connectionState != NodeConnectionState.DISCONNECTED }.map { it.capability }
        val topoSig = buildStableTopologySignature(rawOnline)
        val stableOnlineCaps = remember(topoSig) { rawOnline }
        ModelSwitcherSheet(
            availableModels = state.availableModels,
            selectedModel = state.selectedModel,
            onlineNodes = stableOnlineCaps,
            requestedContext = state.settings.maxContextTokens,
            isSwitching = state.isSwitchingModel,
            downloads = state.downloads,
            freeStorageBytes = state.freeModelStorageBytes,
            onDismiss = { showModelSwitcher = false },
            onSwitchModel = onSwitchModel,
            onDownloadModel = onDownloadModel,
            onDownloadCustomUrl = onDownloadCustomUrl,
            onPauseDownload = onPauseDownload,
            onCancelDownload = onCancelDownload,
            onDeleteDownloadedModel = onDeleteDownloadedModel,
            onImportGguf = onImportGguf
        )
    }

    if (showAttachmentSheet) {
        AttachmentPickerSheet(
            selectedModel = state.selectedModel,
            availableModels = state.availableModels,
            onDismiss = { showAttachmentSheet = false },
            onPickCategoryMimeTypes = { mimes ->
                attachmentDocLauncher.launch(mimes)
            },
            onQuickSwitchToVisionModel = { visionModel ->
                if (visionModel.isDownloaded) {
                    onSwitchModel(visionModel)
                } else {
                    onDownloadModel(visionModel, true)
                }
            }
        )
    }
}

@Composable
private fun ChatTabContent(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    onSendPrompt: (String) -> Unit,
    onStopGeneration: () -> Unit,
    onHandleAlertAction: (ClusterAlert) -> Unit,
    onDismissAlert: (ClusterAlert) -> Unit = {},
    onOpenAttachmentSheet: () -> Unit,
    onRemoveAttachment: (String) -> Unit,
    onOpenClusterDetails: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    var promptText by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()
    val uiScope = rememberCoroutineScope()

    val isNearBottom by remember {
        derivedStateOf {
            val layout = listState.layoutInfo
            val total = layout.totalItemsCount
            if (total == 0) return@derivedStateOf true
            val lastVisible = layout.visibleItemsInfo.lastOrNull() ?: return@derivedStateOf true
            val withinLastTwo = lastVisible.index >= total - 2
            val bottomOverflowPx = (lastVisible.offset + lastVisible.size) - layout.viewportEndOffset
            withinLastTwo && bottomOverflowPx <= 220
        }
    }

    var autoFollowStream by remember { mutableStateOf(true) }

    LaunchedEffect(listState) {
        snapshotFlow { listState.isScrollInProgress to isNearBottom }
            .distinctUntilChanged()
            .collect { (userScrolling, nearBottom) ->
                if (userScrolling && !nearBottom) {
                    autoFollowStream = false
                } else if (nearBottom && !userScrolling) {
                    autoFollowStream = true
                }
            }
    }

    LaunchedEffect(state.messages.size) {
        if (state.messages.isNotEmpty()) {
            autoFollowStream = true
            val anchorIdx = state.messages.size
            if (!listState.isScrollInProgress) {
                listState.scrollToItem(anchorIdx)
            }
        }
    }

    val lastMsgTokens = state.messages.lastOrNull()?.tokensGenerated ?: 0
    LaunchedEffect(lastMsgTokens) {
        if (lastMsgTokens > 0 && autoFollowStream && !listState.isScrollInProgress && state.messages.isNotEmpty()) {
            val anchorIdx = state.messages.size
            listState.scrollToItem(anchorIdx)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .imePadding()
    ) {
        if (state.alerts.isNotEmpty()) {
            CollapsibleAlertStrip(
                alerts = state.alerts,
                onActionClick = onHandleAlertAction,
                onDismiss = onDismissAlert,
                compactMode = true,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp)
            )
        }

        // Chat stream + floating "Jump to bottom" button
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            if (state.messages.isEmpty()) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(horizontal = 20.dp, vertical = 16.dp),
                    contentAlignment = Alignment.Center
                ) {
                    EmptyChatWelcomeView(
                        state = state,
                        onPickStarter = { onSendPrompt(it) },
                        onOpenClusterDetails = onOpenClusterDetails
                    )
                }
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(18.dp)
                ) {
                    items(
                        items = state.messages,
                        key = { it.id },
                        contentType = { if (it.isUser) "user_bubble" else "assistant_bubble" }
                    ) { msg ->
                        ChatMessageBubble(message = msg)
                    }
                    item(key = "__bottom_anchor__", contentType = "anchor") {
                        Spacer(Modifier.height(4.dp))
                    }
                }
            }

            if (state.messages.isNotEmpty() && !isNearBottom) {
                Surface(
                    onClick = {
                        autoFollowStream = true
                        uiScope.launch {
                            listState.animateScrollToItem(state.messages.size)
                        }
                    },
                    shape = CircleShape,
                    color = tokens.surfaceElevated,
                    border = BorderStroke(0.5.dp, tokens.borderStrong),
                    shadowElevation = 4.dp,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = 10.dp)
                        .size(36.dp)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Rounded.KeyboardArrowDown,
                            contentDescription = "Scroll to bottom",
                            tint = tokens.textPrimary,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
        }

        // Iconic ChatGPT Floating Pill Composer
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            shape = RoundedCornerShape(26.dp),
            color = tokens.surfaceElevated,
            border = BorderStroke(0.5.dp, tokens.borderStrong)
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                if (state.isProcessingAttachment) {
                    LinearProgressIndicator(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(2.dp),
                        color = tokens.primaryAction,
                        trackColor = tokens.surfaceCard
                    )
                }
                if (state.pendingAttachments.isNotEmpty()) {
                    StagedAttachmentsBar(
                        attachments = state.pendingAttachments,
                        onRemove = onRemoveAttachment
                    )
                }

                val supportsFiles = state.selectedModel?.supportsAnyAttachments == true
                val canSend = promptText.isNotBlank() || state.pendingAttachments.isNotEmpty()

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 8.dp, end = 8.dp, top = 4.dp, bottom = 4.dp),
                    verticalAlignment = Alignment.Bottom,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    IconButton(
                        onClick = onOpenAttachmentSheet,
                        modifier = Modifier
                            .padding(bottom = 4.dp)
                            .size(38.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Add,
                            contentDescription = if (supportsFiles) "Attach File" else "Attachments Info",
                            tint = if (supportsFiles) tokens.textPrimary else tokens.textMuted.copy(alpha = 0.5f),
                            modifier = Modifier.size(22.dp)
                        )
                    }

                    TextField(
                        value = promptText,
                        onValueChange = { promptText = it },
                        placeholder = {
                            val hint = if (state.pendingAttachments.isNotEmpty()) {
                                "Ask about ${state.pendingAttachments.size} file(s)"
                            } else {
                                "Ask anything"
                            }
                            Text(
                                text = hint,
                                color = tokens.textMuted,
                                style = MaterialTheme.typography.bodyMedium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        },
                        maxLines = 5,
                        textStyle = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.weight(1f),
                        colors = TextFieldDefaults.colors(
                            focusedContainerColor = Color.Transparent,
                            unfocusedContainerColor = Color.Transparent,
                            focusedIndicatorColor = Color.Transparent,
                            unfocusedIndicatorColor = Color.Transparent,
                            disabledIndicatorColor = Color.Transparent,
                            focusedTextColor = tokens.textPrimary,
                            unfocusedTextColor = tokens.textPrimary,
                            cursorColor = tokens.textPrimary
                        )
                    )

                    val actionBg = when {
                        state.isGenerating -> tokens.primaryAction
                        canSend -> tokens.primaryAction
                        else -> tokens.disabledAction
                    }
                    val actionTint = when {
                        state.isGenerating || canSend -> tokens.onPrimaryAction
                        else -> tokens.onDisabledAction
                    }

                    Surface(
                        onClick = {
                            if (state.isGenerating) {
                                onStopGeneration()
                            } else if (canSend) {
                                val toSend = promptText.trim()
                                promptText = ""
                                onSendPrompt(toSend)
                            }
                        },
                        enabled = state.isGenerating || canSend,
                        modifier = Modifier
                            .padding(bottom = 5.dp)
                            .size(36.dp),
                        shape = CircleShape,
                        color = actionBg
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (state.isGenerating) Icons.Rounded.Stop else Icons.Rounded.ArrowUpward,
                                contentDescription = if (state.isGenerating) "Stop" else "Send",
                                tint = actionTint,
                                modifier = Modifier.size(19.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun EmptyChatWelcomeView(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    onPickStarter: (String) -> Unit,
    onOpenClusterDetails: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val starters = listOf(
        Triple(Icons.Rounded.Functions, "Quadratic solver", "Show the quadratic formula in LaTeX and implement a Kotlin solver"),
        Triple(Icons.Rounded.TableChart, "Parallelism table", "Compare Pipeline vs Tensor Parallelism in a Markdown table"),
        Triple(Icons.Rounded.Code, "Binary search", "Write a Python binary search with complexity analysis"),
        Triple(Icons.Rounded.AutoAwesome, "Attention math", "Explain attention softmax with LaTeX equation and bullet points")
    )

    Column(
        modifier = Modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = "What can I help with?",
            style = MaterialTheme.typography.headlineSmall.copy(fontSize = 26.sp),
            fontWeight = FontWeight.SemiBold,
            color = tokens.textPrimary,
            textAlign = TextAlign.Center
        )

        val splitLabel = state.shardPlan?.assignments?.let { list ->
            if (list.size == 1) "${list.first().layerCount} layers local"
            else "${list.sumOf { it.layerCount }} layers across ${list.size} phones"
        }

        Surface(
            onClick = onOpenClusterDetails,
            color = tokens.surfaceCard,
            shape = CircleShape,
            border = BorderStroke(0.5.dp, tokens.borderSubtle)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(6.dp)
                        .clip(CircleShape)
                        .background(tokens.meshGreen)
                )
                Text(
                    text = buildString {
                        append("${state.health.activeNodeCount} phone")
                        if (state.health.activeNodeCount != 1) append("s")
                        append(" offline")
                        if (!splitLabel.isNullOrBlank()) append(" · $splitLabel")
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textSecondary
                )
            }
        }

        Spacer(Modifier.height(4.dp))

        // ChatGPT-style compact 2x2 prompt chip grid
        Column(
            modifier = Modifier.fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            starters.chunked(2).forEach { rowItems ->
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    rowItems.forEach { (icon, shortLabel, fullPrompt) ->
                        Surface(
                            onClick = { onPickStarter(fullPrompt) },
                            color = tokens.surfaceCard,
                            shape = RoundedCornerShape(18.dp),
                            border = BorderStroke(0.5.dp, tokens.borderSubtle),
                            modifier = Modifier.weight(1f)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(
                                    imageVector = icon,
                                    contentDescription = null,
                                    tint = tokens.textSecondary,
                                    modifier = Modifier.size(16.dp)
                                )
                                Text(
                                    text = shortLabel,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = tokens.textPrimary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ChatMessageBubble(message: ChatMessage) {
    val tokens = EdgeMeshThemeTokens.colors
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }

    LaunchedEffect(copied) {
        if (copied) {
            delay(1600)
            copied = false
        }
    }

    if (message.isUser) {
        // User message: compact ChatGPT right-aligned pill, zero border
        Box(
            modifier = Modifier.fillMaxWidth(),
            contentAlignment = Alignment.CenterEnd
        ) {
            Surface(
                color = tokens.surfaceElevated,
                shape = RoundedCornerShape(20.dp),
                modifier = Modifier.widthIn(max = 310.dp)
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 11.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (message.attachments.isNotEmpty()) {
                        MessageAttachmentCards(attachments = message.attachments)
                    }
                    if (message.text.isNotBlank()) {
                        Text(
                            text = message.text,
                            style = MaterialTheme.typography.bodyMedium,
                            color = tokens.textPrimary
                        )
                    }
                }
            }
        }
    } else {
        // Assistant message: full-width borderless ChatGPT prose
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 2.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(22.dp)
                        .clip(CircleShape)
                        .background(tokens.surfaceElevated),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.AutoAwesome,
                        contentDescription = null,
                        tint = tokens.textPrimary,
                        modifier = Modifier.size(13.dp)
                    )
                }
                Text(
                    text = message.modelNameUsed.ifBlank { "EdgeMesh" },
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Medium,
                    color = tokens.textSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            if (message.attachments.isNotEmpty()) {
                MessageAttachmentCards(attachments = message.attachments)
            }

            if (message.text.isBlank()) {
                Text(
                    text = "Thinking…",
                    style = MaterialTheme.typography.bodyMedium,
                    color = tokens.textMuted
                )
            } else {
                MarkdownMessageContent(
                    markdown = message.text,
                    textColor = tokens.textPrimary,
                    isStreaming = message.isStreaming
                )
            }

            if (!message.isStreaming && (message.tokensGenerated > 0 || message.text.isNotBlank())) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Surface(
                        onClick = {
                            clipboard.setText(AnnotatedString(message.text))
                            copied = true
                        },
                        color = Color.Transparent,
                        shape = RoundedCornerShape(6.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(vertical = 3.dp, horizontal = 2.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = if (copied) Icons.Rounded.Check else Icons.Rounded.ContentCopy,
                                contentDescription = "Copy response",
                                tint = if (copied) tokens.meshGreen else tokens.textMuted,
                                modifier = Modifier.size(15.dp)
                            )
                            if (copied) {
                                Text(
                                    text = "Copied",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = tokens.meshGreen
                                )
                            }
                        }
                    }

                    if (message.tokensGenerated > 0) {
                        Text(
                            text = "${"%.1f".format(message.tokensPerSecond)} tok/s · TTFT ${"%.0f".format(message.ttftMs)}ms · ${message.participatingNodes} phone(s)",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ClusterDashboardTab(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    isDiscoveringPeers: Boolean = false,
    onHandleAlertAction: (ClusterAlert) -> Unit,
    onDismissAlert: (ClusterAlert) -> Unit = {},
    onSimulateDisconnect: (String) -> Unit,
    onDisconnectDevice: (String) -> Unit = {},
    onToggleParticipation: (String, NodeParticipationMode) -> Unit = { _, _ -> },
    onScanDevices: () -> Unit = {},
    onConnectDiscoveredPeer: (String) -> Unit = {},
    onSetMaxDevices: (Int) -> Unit = {},
    onExpandDeviceCeiling: () -> Unit = {},
    onSetAutoSelect: (Boolean) -> Unit = {},
    onApplyRecommended: () -> Unit = {},
    onSpawnDemoPhone: () -> Unit = {},
    onOpenClusterSetup: () -> Unit,
    onOpenModelSwitcher: () -> Unit = {},
    onShutdownCluster: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    var inspectedNodeId by rememberSaveable { mutableStateOf<String?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        if (state.alerts.isNotEmpty()) {
            CollapsibleAlertStrip(
                alerts = state.alerts,
                onActionClick = onHandleAlertAction,
                onDismiss = onDismissAlert
            )
        }

        ClusterDynamicSummaryCard(
            health = state.health,
            config = state.clusterConfig,
            recommendation = state.sizingRecommendation,
            onApplyRecommended = onApplyRecommended
        )

        StarRingTopologyCanvas(
            nodes = state.nodes,
            activeHopIndex = state.activePipelineHopIndex,
            isGenerating = state.isGenerating
        )

        ClusterScalingControlsCard(
            config = state.clusterConfig,
            isDiscovering = isDiscoveringPeers,
            isLoopbackTestbed = state.isLoopbackTestbed,
            onScanDevices = onScanDevices,
            onAutoSelectChanged = onSetAutoSelect,
            onMaxDevicesChanged = onSetMaxDevices,
            onExpandCeiling = onExpandDeviceCeiling,
            onSpawnDemoPhone = onSpawnDemoPhone
        )

        state.shardPlan?.let { plan ->
            Card(
                colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                border = BorderStroke(0.5.dp, tokens.borderSubtle),
                shape = RoundedCornerShape(16.dp)
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Layer Workload Allocation", style = MaterialTheme.typography.titleMedium, color = tokens.textPrimary)
                    LayerSplitBar(assignments = plan.assignments)
                    Text(plan.notes, style = MaterialTheme.typography.bodySmall, color = tokens.textSecondary)
                }
            }
        }

        if (state.discoveredPeers.isNotEmpty()) {
            Text(
                text = "DISCOVERED DEVICES (${state.discoveredPeers.size})",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textSecondary
            )
            state.discoveredPeers.forEach { peer ->
                DiscoveredPeerItemCard(
                    peer = peer,
                    onConnectClick = { onConnectDiscoveredPeer(peer.deviceId) }
                )
            }
        }

        Text(
            text = "CLUSTER PHONES (${state.health.connectedCount} ONLINE · ${state.health.activeNodeCount} ACTIVE / ${state.clusterConfig.maxDevices} MAX)",
            style = MaterialTheme.typography.labelSmall,
            color = tokens.textMuted
        )

        state.nodes.forEach { node ->
            DynamicClusterNodeCard(
                node = node,
                showRamBar = true,
                onViewDetails = { inspectedNodeId = node.nodeId },
                onToggleParticipation = {
                    val nextMode = if (node.isIdleStandby) {
                        NodeParticipationMode.ACTIVE
                    } else {
                        NodeParticipationMode.IDLE_STANDBY
                    }
                    onToggleParticipation(node.nodeId, nextMode)
                },
                onDisconnect = {
                    if (state.isLoopbackTestbed) {
                        onSimulateDisconnect(node.nodeId)
                    } else {
                        onDisconnectDevice(node.nodeId)
                    }
                }
            )
        }

        Button(
            onClick = onOpenModelSwitcher,
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = tokens.surfaceElevated,
                contentColor = tokens.textPrimary
            ),
            shape = RoundedCornerShape(14.dp),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
        ) {
            Icon(Icons.Rounded.SwapHoriz, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text(
                text = "Switch AI Model (${state.availableModels.size} Available)",
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }

        OutlinedButton(
            onClick = onOpenClusterSetup,
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp),
            border = BorderStroke(0.5.dp, tokens.borderStrong),
            shape = RoundedCornerShape(14.dp),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
        ) {
            Text(
                text = "Pairing & Cluster Setup",
                color = tokens.textPrimary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }

        Button(
            onClick = onShutdownCluster,
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = tokens.faultRedDim,
                contentColor = tokens.faultRed
            ),
            shape = RoundedCornerShape(14.dp),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
        ) {
            Text("Shut Down Cluster", fontWeight = FontWeight.Medium)
        }

        Spacer(Modifier.height(12.dp))
    }

    val inspectedNode = inspectedNodeId?.let { id -> state.nodes.find { it.nodeId == id } }
    if (inspectedNode != null) {
        DeviceDetailsDialog(
            node = inspectedNode,
            onDismiss = { inspectedNodeId = null }
        )
    }
}

@Composable
private fun TelemetryAndSecurityTab(state: PrimaryClusterCoordinator.CoordinatorUiState) {
    val tokens = EdgeMeshThemeTokens.colors
    val h = state.health

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        TpsSparklineChart(samples = state.perfHistory)

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(IntrinsicSize.Min),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            KpiCard(
                label = "PREFILL",
                value = "${"%.1f".format(h.prefillTps)} tok/s",
                accent = tokens.textPrimary,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
            )
            KpiCard(
                label = "HOP RTT",
                value = "${"%.2f".format(h.lastHopLatencyMs)} ms",
                accent = tokens.textPrimary,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
            )
            KpiCard(
                label = "COOLDOWN",
                value = "${h.thermalCooldownMs} ms",
                accent = if (h.thermalCooldownMs > 0) tokens.thermalAmber else tokens.textMuted,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(IntrinsicSize.Min),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            KpiCard(
                label = "LINK SPEED",
                value = if (h.aggregateThroughputMbps > 0.0) "${"%.0f".format(h.aggregateThroughputMbps)} Mbps" else "Local",
                accent = tokens.textPrimary,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
            )
            KpiCard(
                label = "ACTIVE / IDLE",
                value = "${h.activeNodeCount} / ${h.idleNodeCount}",
                accent = tokens.meshGreen,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
            )
            KpiCard(
                label = "IDEAL SIZE",
                value = "${h.recommendedClusterSize} phone${if (h.recommendedClusterSize == 1) "" else "s"}",
                accent = tokens.textPrimary,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight()
            )
        }

        // GGUF Shard Manifest & SHA-256 Verification Table (FR-07)
        Card(
            colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
            border = BorderStroke(0.5.dp, tokens.borderSubtle),
            shape = RoundedCornerShape(16.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Active Model & Shard Manifest", style = MaterialTheme.typography.titleMedium, color = tokens.textPrimary)
                state.selectedModel?.let { m ->
                    Text(
                        text = "${m.modelName} (${m.architecture}, ${m.quantizationLabel}, ${m.layerCount} layers)",
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textSecondary
                    )
                }
                state.shardPlan?.assignments.orEmpty().forEach { a ->
                    Surface(
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "${a.nodeName} · ${a.layerLabel}",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = tokens.textPrimary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = "SHA-256: ${a.expectedSha256.take(20).ifBlank { "pending" }}…",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    color = tokens.textMuted,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            Text(
                                text = ShardPlanner.formatGb(a.estimatedRamBytes),
                                style = MaterialTheme.typography.labelMedium,
                                fontFamily = FontFamily.Monospace,
                                color = tokens.textPrimary,
                                softWrap = false
                            )
                        }
                    }
                }
            }
        }

        // Zero-Trust Offline Security Audit Card
        Card(
            colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
            border = BorderStroke(0.5.dp, tokens.borderSubtle),
            shape = RoundedCornerShape(16.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Rounded.VerifiedUser, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(18.dp))
                    Text("Zero-Trust Local Security", style = MaterialTheme.typography.titleMedium, color = tokens.textPrimary)
                }
                AuditRow("Transport", "${h.tlsVersion} (${h.activeCipherSuite})")
                AuditRow("Authentication", "SPAKE2 + Ephemeral X.509")
                AuditRow("Network Interface", "${h.boundInterface} (${h.wifiBandLabel})")
                AuditRow("Activation Wire", "${state.settings.activationPrecision} (${if (state.settings.activationPrecision == ActivationPrecision.FP16) "8 KB" else "4 KB"}/hop)")
                AuditRow("Cloud Traffic", "0 bytes (100% Offline)")
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun AuditRow(label: String, value: String) {
    val tokens = EdgeMeshThemeTokens.colors
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(
            modifier = Modifier.weight(1f),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Icon(Icons.Rounded.Lock, contentDescription = null, tint = tokens.textMuted, modifier = Modifier.size(14.dp))
            Text(label, style = MaterialTheme.typography.bodySmall, color = tokens.textSecondary)
        }
        Text(
            text = value,
            style = MaterialTheme.typography.labelSmall,
            color = tokens.textPrimary,
            textAlign = TextAlign.End,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1.2f)
        )
    }
}

@Composable
private fun KpiCard(label: String, value: String, accent: Color, modifier: Modifier = Modifier) {
    val tokens = EdgeMeshThemeTokens.colors
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = value,
                style = MaterialTheme.typography.titleSmall,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                color = accent,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun SamplingSettingsDialog(
    settings: InferenceSettings,
    onDismiss: () -> Unit,
    onUpdate: ((InferenceSettings) -> InferenceSettings) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = tokens.surfaceCard,
        title = { Text("Pipeline & Sampling", color = tokens.textPrimary) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    text = "Temperature: ${"%.2f".format(settings.temperature)}",
                    style = MaterialTheme.typography.labelMedium,
                    color = tokens.textPrimary
                )
                Slider(
                    value = settings.temperature,
                    onValueChange = { v -> onUpdate { it.copy(temperature = v) } },
                    valueRange = 0.1f..1.5f,
                    colors = SliderDefaults.colors(
                        thumbColor = tokens.primaryAction,
                        activeTrackColor = tokens.primaryAction,
                        inactiveTrackColor = tokens.surfaceElevated
                    )
                )

                Text(
                    text = "Top-P Nucleus: ${"%.2f".format(settings.topP)}",
                    style = MaterialTheme.typography.labelMedium,
                    color = tokens.textPrimary
                )
                Slider(
                    value = settings.topP,
                    onValueChange = { v -> onUpdate { it.copy(topP = v) } },
                    valueRange = 0.3f..1.0f,
                    colors = SliderDefaults.colors(
                        thumbColor = tokens.primaryAction,
                        activeTrackColor = tokens.primaryAction,
                        inactiveTrackColor = tokens.surfaceElevated
                    )
                )

                Text("Activation Wire Compression", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(
                        selected = settings.activationPrecision == ActivationPrecision.FP16,
                        onClick = { onUpdate { it.copy(activationPrecision = ActivationPrecision.FP16) } },
                        label = { Text("FP16 (8 KB)") },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = tokens.primaryAction,
                            selectedLabelColor = tokens.onPrimaryAction,
                            containerColor = tokens.surfaceElevated,
                            labelColor = tokens.textSecondary
                        )
                    )
                    FilterChip(
                        selected = settings.activationPrecision == ActivationPrecision.INT8,
                        onClick = { onUpdate { it.copy(activationPrecision = ActivationPrecision.INT8) } },
                        label = { Text("INT8 (4 KB)") },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = tokens.primaryAction,
                            selectedLabelColor = tokens.onPrimaryAction,
                            containerColor = tokens.surfaceElevated,
                            labelColor = tokens.textSecondary
                        )
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = onDismiss,
                colors = ButtonDefaults.buttonColors(
                    containerColor = tokens.primaryAction,
                    contentColor = tokens.onPrimaryAction
                ),
                shape = RoundedCornerShape(20.dp)
            ) {
                Text("Done", fontWeight = FontWeight.SemiBold)
            }
        }
    )
}

@Composable
private fun WorkspaceSettingsScreen(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    themeMode: ThemeMode,
    onSetThemeMode: (ThemeMode) -> Unit,
    onOpenCluster: () -> Unit,
    onOpenMetrics: () -> Unit,
    onOpenClusterSetup: () -> Unit,
    onOpenModelSwitcher: () -> Unit,
    onOpenSampling: () -> Unit,
    onClearConversation: () -> Unit,
    onShutdownCluster: () -> Unit,
    isBatteryOptimizationExempt: Boolean = true,
    onRequestBatteryOptimizationExemption: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    val h = state.health

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(18.dp)
    ) {
        // Appearance (System / Light / Dark)
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = "APPEARANCE",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                modifier = Modifier.padding(horizontal = 4.dp)
            )
            Surface(
                color = tokens.surfaceCard,
                shape = RoundedCornerShape(16.dp),
                border = BorderStroke(0.5.dp, tokens.borderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(6.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    ThemeMode.entries.forEach { mode ->
                        val selected = themeMode == mode
                        val icon = when (mode) {
                            ThemeMode.SYSTEM -> Icons.Rounded.BrightnessAuto
                            ThemeMode.LIGHT -> Icons.Rounded.LightMode
                            ThemeMode.DARK -> Icons.Rounded.DarkMode
                        }
                        Surface(
                            onClick = { onSetThemeMode(mode) },
                            color = if (selected) tokens.primaryAction else Color.Transparent,
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Row(
                                modifier = Modifier.padding(vertical = 10.dp, horizontal = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.Center
                            ) {
                                Icon(
                                    imageVector = icon,
                                    contentDescription = null,
                                    tint = if (selected) tokens.onPrimaryAction else tokens.textSecondary,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = mode.label,
                                    style = MaterialTheme.typography.labelMedium,
                                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                                    color = if (selected) tokens.onPrimaryAction else tokens.textSecondary,
                                    maxLines = 1
                                )
                            }
                        }
                    }
                }
            }
        }

        // Cluster & Metrics (moved from bottom tabs)
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = "CLUSTER & TELEMETRY",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                modifier = Modifier.padding(horizontal = 4.dp)
            )
            Surface(
                color = tokens.surfaceCard,
                shape = RoundedCornerShape(16.dp),
                border = BorderStroke(0.5.dp, tokens.borderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                    SettingsRowItem(
                        icon = Icons.Rounded.DeviceHub,
                        title = "Cluster (${h.activeNodeCount} Active)",
                        subtitle = "${h.connectedCount} online · ${ShardPlanner.formatGb(h.totalClusterRamBytes)} free RAM",
                        onClick = onOpenCluster
                    )
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle)
                    SettingsRowItem(
                        icon = Icons.Rounded.Insights,
                        title = "Metrics & Security",
                        subtitle = "${"%.1f".format(h.currentTps)} tok/s · ${h.tlsVersion} · 100% offline",
                        onClick = onOpenMetrics
                    )
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle)
                    SettingsRowItem(
                        icon = Icons.Rounded.QrCode2,
                        title = "Pairing & Cluster Setup",
                        subtitle = "Manage devices, QR code & RAM allocation",
                        onClick = onOpenClusterSetup
                    )
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle)
                    SettingsRowItem(
                        icon = Icons.Rounded.Bolt,
                        title = "Background & Power",
                        subtitle = if (isBatteryOptimizationExempt) {
                            "Unrestricted (Multi-day background ready)"
                        } else {
                            "Optimized — tap to allow Unrestricted background"
                        },
                        onClick = onRequestBatteryOptimizationExemption
                    )
                }
            }
        }

        // Model & Inference
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = "MODEL & INFERENCE",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                modifier = Modifier.padding(horizontal = 4.dp)
            )
            Surface(
                color = tokens.surfaceCard,
                shape = RoundedCornerShape(16.dp),
                border = BorderStroke(0.5.dp, tokens.borderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                    SettingsRowItem(
                        icon = Icons.Rounded.AutoAwesome,
                        title = "AI Models",
                        subtitle = "${state.selectedModel?.modelName ?: "None"} · ${state.availableModels.size} available",
                        onClick = onOpenModelSwitcher
                    )
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle)
                    SettingsRowItem(
                        icon = Icons.Rounded.Tune,
                        title = "Sampling & Pipeline",
                        subtitle = "Temp ${"%.2f".format(state.settings.temperature)} · Top-P ${"%.2f".format(state.settings.topP)} · ${state.settings.activationPrecision}",
                        onClick = onOpenSampling
                    )
                }
            }
        }

        // Session
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = "SESSION",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                modifier = Modifier.padding(horizontal = 4.dp)
            )
            Surface(
                color = tokens.surfaceCard,
                shape = RoundedCornerShape(16.dp),
                border = BorderStroke(0.5.dp, tokens.borderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                    SettingsRowItem(
                        icon = Icons.Rounded.DeleteSweep,
                        title = "Clear Conversation",
                        subtitle = "Reset messages & KV cache",
                        onClick = onClearConversation
                    )
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle)
                    SettingsRowItem(
                        icon = Icons.Rounded.PowerSettingsNew,
                        title = "Shut Down Cluster",
                        subtitle = "Disconnect workers & return home",
                        tint = tokens.faultRed,
                        onClick = onShutdownCluster
                    )
                }
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun SettingsRowItem(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    title: String,
    subtitle: String,
    tint: Color = EdgeMeshThemeTokens.colors.textPrimary,
    onClick: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = tint,
            modifier = Modifier.size(20.dp)
        )
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleSmall,
                color = tint,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = tokens.textMuted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
        Icon(
            imageVector = Icons.Rounded.ChevronRight,
            contentDescription = null,
            tint = tokens.textMuted,
            modifier = Modifier.size(18.dp)
        )
    }
}
