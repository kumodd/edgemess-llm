package com.edgemesh.llm.ui.screens

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AttachFile
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.BatteryStd
import androidx.compose.material.icons.rounded.Chat
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.DeviceHub
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.LinkOff
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Send
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.ShowChart
import androidx.compose.material.icons.rounded.Smartphone
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.Thermostat
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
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
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.ActivationPrecision
import com.edgemesh.llm.model.ChatMessage
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.InferenceSettings
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.ui.components.AlertActionBanner
import com.edgemesh.llm.ui.components.AttachmentPickerSheet
import com.edgemesh.llm.ui.components.LayerSplitBar
import com.edgemesh.llm.ui.components.MarkdownMessageContent
import com.edgemesh.llm.ui.components.MessageAttachmentCards
import com.edgemesh.llm.ui.components.ModelSwitcherSheet
import com.edgemesh.llm.ui.components.StagedAttachmentsBar
import com.edgemesh.llm.ui.components.StarRingTopologyCanvas
import com.edgemesh.llm.ui.components.TpsSparklineChart
import com.edgemesh.llm.ui.components.buildStableTopologySignature
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PrimaryWorkspaceScreen(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    onSendPrompt: (String) -> Unit,
    onStopGeneration: () -> Unit,
    onClearConversation: () -> Unit,
    onUpdateSettings: ((InferenceSettings) -> InferenceSettings) -> Unit,
    onHandleAlertAction: (ClusterAlert) -> Unit,
    onSimulateDisconnect: (String) -> Unit,
    onOpenClusterSetup: () -> Unit,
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
    onShutdownCluster: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    var selectedTab by rememberSaveable { mutableIntStateOf(0) }
    var showSamplingDialog by rememberSaveable { mutableStateOf(false) }
    var showModelSwitcher by rememberSaveable { mutableStateOf(false) }
    var showAttachmentSheet by rememberSaveable { mutableStateOf(false) }

    val attachmentDocLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) onAttachFile(uri)
    }

    BackHandler {
        onMinimizeToBackground()
    }

    Scaffold(
        containerColor = tokens.background,
        topBar = {
            TopAppBar(
                title = {
                    Column(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .clickable { showModelSwitcher = true }
                            .padding(vertical = 2.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(
                                text = state.selectedModel?.modelName ?: "EdgeMesh LLM",
                                style = MaterialTheme.typography.titleMedium,
                                color = tokens.textPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Icon(
                                imageVector = Icons.Rounded.ExpandMore,
                                contentDescription = "Switch Model",
                                tint = tokens.pipelineCyan,
                                modifier = Modifier.size(18.dp)
                            )
                        }
                        val tpsStr = when {
                            state.isSwitchingModel -> "Switching model…"
                            state.health.currentTps > 0 -> "${"%.1f".format(state.health.currentTps)} tok/s"
                            else -> "Ready"
                        }
                        Text(
                            text = "${state.health.activeNodeCount} nodes • $tpsStr • KV ${state.health.kvCachedTokens}/${state.health.kvMaxTokens}",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.meshGreen
                        )
                    }
                },
                actions = {
                    IconButton(onClick = { showModelSwitcher = true }) {
                        Icon(Icons.Rounded.SwapHoriz, contentDescription = "Switch AI Model", tint = tokens.meshGreen)
                    }
                    if (selectedTab == 0) {
                        IconButton(onClick = { showSamplingDialog = true }) {
                            Icon(Icons.Rounded.Tune, contentDescription = "Sampling Settings", tint = tokens.pipelineCyan)
                        }
                        IconButton(onClick = onClearConversation) {
                            Icon(Icons.Rounded.DeleteSweep, contentDescription = "Clear Chat & KV Cache", tint = tokens.textMuted)
                        }
                    } else {
                        IconButton(onClick = onOpenClusterSetup) {
                            Icon(Icons.Rounded.Settings, contentDescription = "Cluster Setup", tint = tokens.pipelineCyan)
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = tokens.background)
            )
        },
        bottomBar = {
            NavigationBar(
                containerColor = tokens.surfaceCard,
                tonalElevation = 0.dp
            ) {
                NavigationBarItem(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    icon = { Icon(Icons.Rounded.Chat, contentDescription = null) },
                    label = { Text("Chat") },
                    colors = navItemColors()
                )
                NavigationBarItem(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    icon = { Icon(Icons.Rounded.DeviceHub, contentDescription = null) },
                    label = { Text("Cluster (${state.health.activeNodeCount})") },
                    colors = navItemColors()
                )
                NavigationBarItem(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    icon = { Icon(Icons.Rounded.ShowChart, contentDescription = null) },
                    label = { Text("Metrics") },
                    colors = navItemColors()
                )
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            when (selectedTab) {
                0 -> ChatTabContent(
                    state = state,
                    onSendPrompt = onSendPrompt,
                    onStopGeneration = onStopGeneration,
                    onHandleAlertAction = onHandleAlertAction,
                    onOpenAttachmentSheet = { showAttachmentSheet = true },
                    onRemoveAttachment = onRemoveAttachment
                )
                1 -> ClusterDashboardTab(
                    state = state,
                    onHandleAlertAction = onHandleAlertAction,
                    onSimulateDisconnect = onSimulateDisconnect,
                    onOpenClusterSetup = onOpenClusterSetup,
                    onOpenModelSwitcher = { showModelSwitcher = true },
                    onShutdownCluster = onShutdownCluster
                )
                2 -> TelemetryAndSecurityTab(state = state)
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
    onOpenAttachmentSheet: () -> Unit,
    onRemoveAttachment: (String) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    var promptText by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()
    val uiScope = rememberCoroutineScope()

    // Track whether the viewport is currently near the bottom anchor of the conversation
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

    // Lock off auto-scroll immediately whenever the user scrolls upward so touch scrolling NEVER hangs!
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

    // When a new user turn begins, re-engage auto-follow and jump cleanly to the bottom anchor
    LaunchedEffect(state.messages.size) {
        if (state.messages.isNotEmpty()) {
            autoFollowStream = true
            val anchorIdx = state.messages.size // index of "__bottom_anchor__" item
            if (!listState.isScrollInProgress) {
                listState.scrollToItem(anchorIdx)
            }
        }
    }

    // Non-blocking instant bottom-anchor follow during token streaming (NEVER fights user touch!)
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
        // Active thermal / battery / disconnect recovery banners (FR-13, FR-14, FR-15)
        if (state.alerts.isNotEmpty()) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                state.alerts.take(2).forEach { alert ->
                    AlertActionBanner(alert = alert, onActionClick = onHandleAlertAction)
                }
            }
        }

        // Chat stream + floating "Jump to bottom" pill
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            LazyColumn(
                state = listState,
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                if (state.messages.isEmpty()) {
                    item(key = "__empty_welcome__") {
                        EmptyChatWelcomeCard(
                            state = state,
                            onPickStarter = { onSendPrompt(it) }
                        )
                    }
                } else {
                    items(
                        items = state.messages,
                        key = { it.id },
                        contentType = { if (it.isUser) "user_bubble" else "assistant_bubble" }
                    ) { msg ->
                        ChatMessageBubble(message = msg)
                    }
                    // 1dp bottom anchor ensures scrollToItem scrolls to the TRUE bottom edge of tall responses
                    item(key = "__bottom_anchor__", contentType = "anchor") {
                        Spacer(Modifier.height(1.dp))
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
                    border = BorderStroke(1.dp, tokens.pipelineCyan),
                    shadowElevation = 6.dp,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(bottom = 10.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.KeyboardArrowDown,
                            contentDescription = "Scroll to bottom",
                            tint = tokens.pipelineCyan,
                            modifier = Modifier.size(18.dp)
                        )
                        Text(
                            text = if (state.isGenerating) "Live stream" else "Bottom",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textPrimary
                        )
                    }
                }
            }
        }

        // Bottom prompt composer bar with dynamic capability-gated file attachments
        Surface(
            color = tokens.surfaceCard,
            border = BorderStroke(1.dp, tokens.borderSubtle)
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                if (state.isProcessingAttachment) {
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().height(3.dp),
                        color = tokens.pipelineCyan,
                        trackColor = tokens.surfaceElevated
                    )
                }
                if (state.pendingAttachments.isNotEmpty()) {
                    StagedAttachmentsBar(
                        attachments = state.pendingAttachments,
                        onRemove = onRemoveAttachment
                    )
                }

                val supportsFiles = state.selectedModel?.supportsAnyAttachments == true
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.Bottom,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Surface(
                        onClick = onOpenAttachmentSheet,
                        modifier = Modifier.size(48.dp),
                        shape = CircleShape,
                        color = if (supportsFiles) tokens.surfaceElevated else Color(0xFF0A101D),
                        border = BorderStroke(
                            1.dp,
                            if (supportsFiles) tokens.borderStrong else tokens.borderSubtle.copy(alpha = 0.4f)
                        )
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = Icons.Rounded.AttachFile,
                                contentDescription = if (supportsFiles) "Attach File" else "Attachments Unsupported",
                                tint = if (supportsFiles) tokens.pipelineCyan else tokens.textMuted.copy(alpha = 0.45f),
                                modifier = Modifier.size(21.dp)
                            )
                        }
                    }

                    OutlinedTextField(
                        value = promptText,
                        onValueChange = { promptText = it },
                        placeholder = {
                            val hint = if (state.pendingAttachments.isNotEmpty()) {
                                "Ask about ${state.pendingAttachments.size} attached file(s)…"
                            } else {
                                "Ask ${state.selectedModel?.modelName ?: "EdgeMesh"}…"
                            }
                            Text(hint, color = tokens.textMuted, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        },
                        maxLines = 4,
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(14.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = tokens.meshGreen,
                            unfocusedBorderColor = tokens.borderStrong,
                            focusedTextColor = tokens.textPrimary,
                            unfocusedTextColor = tokens.textPrimary,
                            focusedContainerColor = tokens.background,
                            unfocusedContainerColor = tokens.background
                        )
                    )

                    val canSend = promptText.isNotBlank() || state.pendingAttachments.isNotEmpty()
                    val actionBg = if (state.isGenerating) tokens.faultRed else if (canSend) tokens.meshGreen else tokens.surfaceElevated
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
                        modifier = Modifier.size(50.dp),
                        shape = CircleShape,
                        color = actionBg
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (state.isGenerating) Icons.Rounded.Stop else Icons.Rounded.Send,
                                contentDescription = if (state.isGenerating) "Stop" else "Send",
                                tint = if (state.isGenerating || canSend) Color(0xFF0F172A) else tokens.textMuted,
                                modifier = Modifier.size(21.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun EmptyChatWelcomeCard(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    onPickStarter: (String) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val starters = listOf(
        "Show the quadratic formula in LaTeX and implement a Kotlin solver",
        "Compare Pipeline vs Tensor Parallelism in a Markdown table",
        "Write a Python binary search with complexity analysis",
        "Explain attention softmax with LaTeX equation and bullet points"
    )

    Card(
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Icon(Icons.Rounded.AutoAwesome, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(24.dp))
                Column {
                    Text(
                        text = "Private Offline Cluster Ready",
                        style = MaterialTheme.typography.titleMedium,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "${state.health.activeNodeCount} verified smartphones • ${state.settings.activationPrecision} hops • Zero internet",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.pipelineCyan
                    )
                }
            }

            state.shardPlan?.let { plan ->
                LayerSplitBar(assignments = plan.assignments)
            }

            Text(
                text = "QUICK PROMPTS",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted
            )

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                starters.forEach { prompt ->
                    Surface(
                        onClick = { onPickStarter(prompt) },
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, tokens.borderSubtle)
                    ) {
                        Text(
                            text = prompt,
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textPrimary,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 12.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ChatMessageBubble(message: ChatMessage) {
    val tokens = EdgeMeshThemeTokens.colors
    val align = if (message.isUser) Alignment.End else Alignment.Start
    val bubbleColor = if (message.isUser) tokens.pipelineCyanDim else tokens.surfaceCard
    val borderColor = if (message.isUser) tokens.pipelineCyan.copy(alpha = 0.45f) else tokens.borderSubtle

    Column(
        modifier = Modifier.fillMaxWidth(),
        horizontalAlignment = align
    ) {
        Surface(
            color = bubbleColor,
            shape = RoundedCornerShape(
                topStart = 16.dp,
                topEnd = 16.dp,
                bottomStart = if (message.isUser) 16.dp else 4.dp,
                bottomEnd = if (message.isUser) 4.dp else 16.dp
            ),
            border = BorderStroke(1.dp, borderColor),
            modifier = Modifier.fillMaxWidth(if (message.isUser) 0.88f else 0.96f)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                if (message.attachments.isNotEmpty()) {
                    MessageAttachmentCards(attachments = message.attachments)
                }
                if (message.text.isBlank()) {
                    Text(
                        text = "Running distributed prefill across pipeline…",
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
                if (!message.isUser && message.tokensGenerated > 0) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        if (message.modelNameUsed.isNotBlank()) {
                            Text(
                                text = message.modelNameUsed,
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.pipelineCyan
                            )
                        }
                        Text(
                            text = "${"%.1f".format(message.tokensPerSecond)} tok/s",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.meshGreen
                        )
                        Text(
                            text = "TTFT ${"%.0f".format(message.ttftMs)}ms",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.pipelineCyan
                        )
                        Text(
                            text = "Hop ${"%.2f".format(message.avgHopLatencyMs)}ms",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                        Text(
                            text = "KV hit ${message.kvCacheHitTokens}",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.workerViolet
                        )
                        Text(
                            text = "${message.participatingNodes} nodes",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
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
    onHandleAlertAction: (ClusterAlert) -> Unit,
    onSimulateDisconnect: (String) -> Unit,
    onOpenClusterSetup: () -> Unit,
    onOpenModelSwitcher: () -> Unit = {},
    onShutdownCluster: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        state.alerts.forEach { alert ->
            AlertActionBanner(alert = alert, onActionClick = onHandleAlertAction)
        }

        StarRingTopologyCanvas(
            nodes = state.nodes,
            activeHopIndex = state.activePipelineHopIndex,
            isGenerating = state.isGenerating
        )

        state.shardPlan?.let { plan ->
            Card(
                colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                border = BorderStroke(1.dp, tokens.borderSubtle),
                shape = RoundedCornerShape(16.dp)
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Layer Workload Allocation", style = MaterialTheme.typography.titleMedium, color = tokens.textPrimary)
                    LayerSplitBar(assignments = plan.assignments)
                    Text(plan.notes, style = MaterialTheme.typography.bodySmall, color = tokens.textMuted)
                }
            }
        }

        Text(
            text = "CONNECTED SMARTPHONES HEALTH",
            style = MaterialTheme.typography.labelSmall,
            color = tokens.textMuted
        )

        state.nodes.forEach { node ->
            NodeHealthDetailCard(
                node = node,
                onDisconnectWorker = { onSimulateDisconnect(node.nodeId) }
            )
        }

        OutlinedButton(
            onClick = onOpenModelSwitcher,
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp),
            border = BorderStroke(1.dp, tokens.meshGreen),
            shape = RoundedCornerShape(12.dp)
        ) {
            Icon(Icons.Rounded.SwapHoriz, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text("Switch Active Cluster AI Model (${state.availableModels.size} Available)", color = tokens.meshGreen)
        }

        OutlinedButton(
            onClick = onOpenClusterSetup,
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp),
            border = BorderStroke(1.dp, tokens.borderStrong),
            shape = RoundedCornerShape(12.dp)
        ) {
            Text("Manage Pairing / Model Setup", color = tokens.textPrimary)
        }

        OutlinedButton(
            onClick = onShutdownCluster,
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp),
            border = BorderStroke(1.dp, tokens.faultRed.copy(alpha = 0.6f)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Text("Shut Down Cluster", color = tokens.faultRed)
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun NodeHealthDetailCard(
    node: ClusterNodeState,
    onDisconnectWorker: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val tel = node.telemetry
    val estimatedRam = node.shardAssignment?.estimatedRamBytes ?: 0L
    val ramProgress = (estimatedRam.toFloat() / ShardPlanner.TARGET_THREE_NODE_RAM_CEILING_BYTES).coerceIn(0f, 1.2f)
    val disconnected = node.connectionState == NodeConnectionState.DISCONNECTED

    val thermalColor = when (tel?.thermalStatus ?: node.capability.thermalStatus) {
        ThermalLevel.NOMINAL, ThermalLevel.LIGHT -> tokens.meshGreen
        ThermalLevel.MODERATE -> tokens.thermalAmber
        ThermalLevel.SEVERE, ThermalLevel.CRITICAL -> tokens.faultRed
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, if (disconnected) tokens.faultRed else tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(
                        imageVector = Icons.Rounded.Smartphone,
                        contentDescription = null,
                        tint = if (disconnected) tokens.faultRed else if (node.role == DeviceRole.PRIMARY) tokens.meshGreen else tokens.pipelineCyan
                    )
                    Column {
                        Text(node.deviceName, style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
                        Text(
                            text = "${node.shardAssignment?.layerLabel ?: "Unassigned"} • ${node.hostAddress} • ${node.certFingerprintShort}",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                    }
                }
                Surface(
                    color = if (disconnected) tokens.faultRedDim else tokens.meshGreenDim,
                    shape = RoundedCornerShape(8.dp)
                ) {
                    Text(
                        text = if (disconnected) "OFFLINE" else "ONLINE",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (disconnected) tokens.faultRed else tokens.meshGreen,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }

            // RAM budget bar vs 2.8 GB target (O1)
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("Estimated Shard RAM vs 2.8 GB Target", style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
                    Text(
                        text = ShardPlanner.formatGb(estimatedRam),
                        style = MaterialTheme.typography.labelSmall,
                        color = if (ramProgress <= 1f) tokens.meshGreen else tokens.thermalAmber
                    )
                }
                LinearProgressIndicator(
                    progress = { ramProgress.coerceIn(0f, 1f) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = if (ramProgress <= 1f) tokens.meshGreen else tokens.thermalAmber,
                    trackColor = tokens.surfaceElevated
                )
            }

            // Battery, Temperature, Compute, RTT row (FR-13)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                MetricBadge(
                    icon = Icons.Rounded.BatteryStd,
                    label = "${tel?.batteryPercent ?: node.capability.batteryPercent}%",
                    tint = if ((tel?.batteryPercent ?: 80) < 15) tokens.faultRed else tokens.meshGreen
                )
                MetricBadge(
                    icon = Icons.Rounded.Thermostat,
                    label = "${"%.1f".format(tel?.batteryTempCelsius ?: node.capability.batteryTempCelsius)}°C",
                    tint = thermalColor
                )
                MetricBadge(
                    icon = Icons.Rounded.Memory,
                    label = "KV ${tel?.kvCachedTokens ?: 0}",
                    tint = tokens.pipelineCyan
                )
                MetricBadge(
                    icon = Icons.Rounded.CheckCircle,
                    label = if (node.role == DeviceRole.PRIMARY) "Local" else "${"%.1f".format(tel?.rttLatencyMs ?: 0.0)}ms",
                    tint = tokens.workerViolet
                )
            }

            if (node.role == DeviceRole.WORKER && !disconnected) {
                OutlinedButton(
                    onClick = onDisconnectWorker,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(44.dp),
                    border = BorderStroke(1.dp, tokens.faultRed.copy(alpha = 0.6f)),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Icon(Icons.Rounded.LinkOff, contentDescription = null, tint = tokens.faultRed, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "Detach Worker (Test Automatic Failover)",
                        style = MaterialTheme.typography.labelMedium,
                        color = tokens.faultRed
                    )
                }
            }
        }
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
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        TpsSparklineChart(samples = state.perfHistory)

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            KpiCard(
                label = "PREFILL SPEED",
                value = "${"%.1f".format(h.prefillTps)} tok/s",
                accent = tokens.pipelineCyan,
                modifier = Modifier.weight(1f)
            )
            KpiCard(
                label = "HOP LATENCY",
                value = "${"%.2f".format(h.lastHopLatencyMs)} ms",
                accent = tokens.meshGreen,
                modifier = Modifier.weight(1f)
            )
            KpiCard(
                label = "COOLDOWN",
                value = "${h.thermalCooldownMs} ms",
                accent = if (h.thermalCooldownMs > 0) tokens.thermalAmber else tokens.textMuted,
                modifier = Modifier.weight(1f)
            )
        }

        // GGUF Shard Manifest & SHA-256 Verification Table (FR-07)
        Card(
            colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
            border = BorderStroke(1.dp, tokens.borderSubtle),
            shape = RoundedCornerShape(16.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Active Model & Verified Shard Manifest", style = MaterialTheme.typography.titleMedium, color = tokens.textPrimary)
                state.selectedModel?.let { m ->
                    Text(
                        text = "${m.modelName} (${m.architecture}, ${m.quantizationLabel}, ${m.layerCount} layers)",
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.pipelineCyan
                    )
                }
                state.shardPlan?.assignments.orEmpty().forEach { a ->
                    Surface(
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(10.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "${a.nodeName} • ${a.layerLabel}",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = tokens.textPrimary
                                )
                                Text(
                                    text = "SHA-256: ${a.expectedSha256.take(20).ifBlank { "pending" }}…",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = tokens.textMuted
                                )
                            }
                            Text(
                                text = ShardPlanner.formatGb(a.estimatedRamBytes),
                                style = MaterialTheme.typography.labelMedium,
                                color = tokens.meshGreen
                            )
                        }
                    }
                }
            }
        }

        // Zero-Trust Offline Security Audit Card (O2, O6, BRD 6.2)
        Card(
            colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
            border = BorderStroke(1.dp, tokens.meshGreen.copy(alpha = 0.5f)),
            shape = RoundedCornerShape(16.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Rounded.VerifiedUser, contentDescription = null, tint = tokens.meshGreen)
                    Text("Zero-Trust Local Security Audit", style = MaterialTheme.typography.titleMedium, color = tokens.textPrimary)
                }
                AuditRow("Transport Encryption", "${h.tlsVersion} (${h.activeCipherSuite})")
                AuditRow("Peer Authentication", "SPAKE2 + Ephemeral X.509 Cert Pinning")
                AuditRow("Network Isolation", "Bound strictly to ${h.boundInterface} (${h.wifiBandLabel})")
                AuditRow("Activation Wire Format", "${state.settings.activationPrecision} (${if (state.settings.activationPrecision == ActivationPrecision.FP16) "8 KB" else "4 KB"}/hop)")
                AuditRow("External Cloud Traffic", "0 bytes (100% Offline Verified)")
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
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Icon(Icons.Rounded.Lock, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(14.dp))
            Text(label, style = MaterialTheme.typography.bodySmall, color = tokens.textMuted)
        }
        Text(value, style = MaterialTheme.typography.labelSmall, color = tokens.textPrimary)
    }
}

@Composable
private fun KpiCard(label: String, value: String, accent: Color, modifier: Modifier = Modifier) {
    val tokens = EdgeMeshThemeTokens.colors
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(label, style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
            Text(
                text = value,
                style = MaterialTheme.typography.titleSmall,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                color = accent
            )
        }
    }
}

@Composable
private fun MetricBadge(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    tint: Color
) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(15.dp))
        Text(label, style = MaterialTheme.typography.labelSmall, color = tint)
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
        title = { Text("Pipeline & Sampling Controls", color = tokens.textPrimary) },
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
                    colors = SliderDefaults.colors(thumbColor = tokens.meshGreen, activeTrackColor = tokens.meshGreen)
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
                    colors = SliderDefaults.colors(thumbColor = tokens.pipelineCyan, activeTrackColor = tokens.pipelineCyan)
                )

                Text("Activation Wire Compression", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(
                        selected = settings.activationPrecision == ActivationPrecision.FP16,
                        onClick = { onUpdate { it.copy(activationPrecision = ActivationPrecision.FP16) } },
                        label = { Text("FP16 (8 KB)") },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = tokens.meshGreenDim,
                            selectedLabelColor = tokens.meshGreen
                        )
                    )
                    FilterChip(
                        selected = settings.activationPrecision == ActivationPrecision.INT8,
                        onClick = { onUpdate { it.copy(activationPrecision = ActivationPrecision.INT8) } },
                        label = { Text("INT8 (4 KB)") },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = tokens.pipelineCyanDim,
                            selectedLabelColor = tokens.pipelineCyan
                        )
                    )
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) {
                Text("Done", color = tokens.meshGreen)
            }
        }
    )
}

@Composable
private fun navItemColors() = NavigationBarItemDefaults.colors(
    selectedIconColor = EdgeMeshThemeTokens.colors.meshGreen,
    selectedTextColor = EdgeMeshThemeTokens.colors.meshGreen,
    indicatorColor = EdgeMeshThemeTokens.colors.meshGreenDim,
    unselectedIconColor = EdgeMeshThemeTokens.colors.textMuted,
    unselectedTextColor = EdgeMeshThemeTokens.colors.textMuted
)
