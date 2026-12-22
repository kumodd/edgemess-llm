package com.edgemesh.llm.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.CloudDone
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.LightMode
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material.icons.rounded.Wifi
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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.ClusterFeasibilityStatus
import com.edgemesh.llm.cluster.ClusterModelCatalog
import com.edgemesh.llm.cluster.ClusterResourceAnalyzer
import com.edgemesh.llm.cluster.EpExecutionMode
import com.edgemesh.llm.cluster.EpPlacementPlanner
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterStage
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.ui.components.ClusterDynamicSummaryCard
import com.edgemesh.llm.ui.components.ClusterFeasibilityHeroCard
import com.edgemesh.llm.ui.components.ClusterMemoryOverviewCard
import com.edgemesh.llm.ui.components.ClusterScalingControlsCard
import com.edgemesh.llm.ui.components.CollapsibleAlertStrip
import com.edgemesh.llm.ui.components.DeviceDetailsDialog
import com.edgemesh.llm.ui.components.DiscoveredPeerItemCard
import com.edgemesh.llm.ui.components.DownloadCustomModelDialog
import com.edgemesh.llm.ui.components.DynamicClusterNodeCard
import com.edgemesh.llm.ui.components.ExpertParallelismPreviewCard
import com.edgemesh.llm.ui.components.LayerDistributionPreviewCard
import com.edgemesh.llm.ui.components.ModelCatalogOptionCard
import com.edgemesh.llm.ui.components.PairingQrCard
import com.edgemesh.llm.ui.components.buildStableTopologySignature
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import kotlinx.coroutines.launch
import java.io.File

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ClusterSetupScreen(
    state: PrimaryClusterCoordinator.CoordinatorUiState,
    networkState: WifiDirectClusterManager.NetworkState,
    onBackHome: () -> Unit,
    onCopyPairingUri: () -> Unit,
    onImportGguf: () -> Unit,
    onDownloadCustomUrl: (url: String, fileName: String?, token: String?) -> Unit = { _, _, _ -> },
    onDownloadModel: (GgufModelMetadata) -> Unit = {},
    onPauseDownload: (String) -> Unit = {},
    onCancelDownload: (String, String) -> Unit = { _, _ -> },
    onDeleteDownloadedModel: (GgufModelMetadata) -> Unit = {},
    onSelectModel: (GgufModelMetadata) -> Unit,
    onDistributeAndStart: () -> Unit,
    onOpenWorkspace: () -> Unit,
    onRequestPermissions: () -> Unit,
    onScanDevices: () -> Unit = {},
    onConnectDiscoveredPeer: (String) -> Unit = {},
    onDisconnectDevice: (String) -> Unit = {},
    onToggleParticipation: (String, NodeParticipationMode) -> Unit = { _, _ -> },
    onSetMaxDevices: (Int) -> Unit = {},
    onExpandDeviceCeiling: () -> Unit = {},
    onSetAutoSelect: (Boolean) -> Unit = {},
    onApplyRecommended: () -> Unit = {},
    onSpawnDemoPhone: () -> Unit = {},
    onHandleAlertAction: (ClusterAlert) -> Unit = {},
    onDismissAlert: (ClusterAlert) -> Unit = {},
    onCancelDistribution: () -> Unit = {},
    onToggleTheme: () -> Unit = {},
    isBatteryOptimizationExempt: Boolean = true,
    onRequestBatteryOptimizationExemption: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    var selectedFilter by rememberSaveable { mutableStateOf("All") }
    var showCustomUrlDialog by rememberSaveable { mutableStateOf(false) }
    var inspectedNodeId by rememberSaveable { mutableStateOf<String?>(null) }
    val listState = rememberLazyListState()
    val coroutineScope = rememberCoroutineScope()

    val isDistributing = state.stage == ClusterStage.DISTRIBUTING_MODEL ||
        state.stage == ClusterStage.VERIFYING_SHARDS ||
        state.stage == ClusterStage.RECOVERING_FAILOVER
    val isReady = state.stage == ClusterStage.READY || state.stage == ClusterStage.INFERRING
    val isModelOccupyingRam = isReady || isDistributing

    // Live-RAM-aware resource signature (quantized to 32 MB buckets so UI updates promptly on RAM/join/leave)
    val liveResourceKey = state.nodes.joinToString("|") { n ->
        val liveAvail = n.telemetry?.availableRamBytes?.takeIf { it > 0L } ?: n.capability.availableRamBytes
        val usedRss = n.telemetry?.usedShardRamBytes ?: 0L
        val bucketMb = liveAvail / (32L * 1024L * 1024L)
        val rssBucketMb = usedRss / (32L * 1024L * 1024L)
        val th = n.telemetry?.thermalStatus ?: n.capability.thermalStatus
        "${n.nodeId}:${n.connectionState}:${n.participationMode}:$bucketMb:$rssBucketMb:${th}:${(n.measuredLayerExecMs * 10).toInt()}"
    }
    val resourceOverview = remember(
        liveResourceKey,
        state.selectedModel,
        state.settings.maxContextTokens,
        state.clusterConfig.maxDevices,
        isModelOccupyingRam
    ) {
        ClusterResourceAnalyzer.analyze(
            nodes = state.nodes,
            model = state.selectedModel,
            requestedContextTokens = state.settings.maxContextTokens,
            maxDevices = state.clusterConfig.maxDevices,
            modelCurrentlyLoaded = isModelOccupyingRam
        )
    }

    // Heartbeat-immune topology signature so scrolling 16+ models never recomposes on 1s telemetry pings
    val rawActiveCaps = state.nodes.filter { it.isActiveParticipant }.map { node ->
        val total = node.capability.totalRamBytes.coerceAtLeast(1L)
        val rawAvail = (node.telemetry?.availableRamBytes?.takeIf { ram -> ram > 0L } ?: node.capability.availableRamBytes)
            .coerceIn(0L, total)
        val reclaimable = if (isModelOccupyingRam && node.telemetry != null) {
            (node.telemetry.usedShardRamBytes - 180_000_000L).coerceAtLeast(0L)
        } else {
            0L
        }
        node.capability.copy(availableRamBytes = (rawAvail + reclaimable).coerceIn(0L, total))
    }
    val topologySig = buildStableTopologySignature(rawActiveCaps)
    val stableActiveCaps = remember(topologySig) { rawActiveCaps }

    val fitByPath = remember(state.availableModels, topologySig, state.settings.maxContextTokens) {
        state.availableModels.associate { m ->
            m.filePath to ClusterModelCatalog.evaluateCompatibility(m, stableActiveCaps, state.settings.maxContextTokens)
        }
    }

    val filteredModels = remember(state.availableModels, selectedFilter) {
        state.availableModels.filter { ClusterModelCatalog.matchesFilter(it, selectedFilter) }
    }

    val epManifest = remember(liveResourceKey, state.selectedModel, resourceOverview.plan) {
        val sel = state.selectedModel
        if (sel != null && sel.isMoeModel && rawActiveCaps.isNotEmpty()) {
            EpPlacementPlanner.computeManifest(
                model = sel,
                shardPlan = resourceOverview.plan,
                devices = rawActiveCaps,
                mode = if (rawActiveCaps.size > 1) EpExecutionMode.ADAPTIVE else EpExecutionMode.LOCAL_ONLY
            )
        } else {
            null
        }
    }

    val activeCount = resourceOverview.activeDeviceCount.coerceAtLeast(1)
    val connectedCount = resourceOverview.onlineDeviceCount.coerceAtLeast(state.nodes.count { it.isOnline })

    Scaffold(
        containerColor = tokens.background,
        topBar = {
            Column(modifier = Modifier.fillMaxWidth()) {
                TopAppBar(
                    title = {
                        Column {
                            Text(
                                text = if (state.isLoopbackTestbed) "Multi-Phone Testbed" else "Cluster Setup",
                                style = MaterialTheme.typography.titleMedium,
                                color = tokens.textPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Text(
                                text = "$activeCount active · $connectedCount connected (max ${state.clusterConfig.maxDevices}) · ${networkState.wifiBandLabel}",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    },
                    navigationIcon = {
                        IconButton(onClick = onBackHome) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                contentDescription = "Exit Cluster",
                                tint = tokens.textPrimary
                            )
                        }
                    },
                    actions = {
                        IconButton(onClick = onToggleTheme) {
                            Icon(
                                imageVector = if (tokens.isDark) Icons.Rounded.LightMode else Icons.Rounded.DarkMode,
                                contentDescription = if (tokens.isDark) "Switch to Light Mode" else "Switch to Dark Mode",
                                tint = tokens.textSecondary
                            )
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(containerColor = tokens.background)
                )
                HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle.copy(alpha = 0.65f))
            }
        },
        bottomBar = {
            Surface(color = tokens.surfaceChrome) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                ) {
                    HorizontalDivider(thickness = 0.5.dp, color = tokens.borderSubtle)
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        if (isReady) {
                            Button(
                                onClick = onOpenWorkspace,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = 50.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = tokens.primaryAction,
                                    contentColor = tokens.onPrimaryAction
                                ),
                                shape = RoundedCornerShape(26.dp),
                                contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp)
                            ) {
                                Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(20.dp))
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    text = "Open Chat ($activeCount Active)",
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        } else {
                            val isInsufficient = resourceOverview.status == ClusterFeasibilityStatus.INSUFFICIENT
                            val isLimited = resourceOverview.status == ClusterFeasibilityStatus.LIMITED
                            val btnBg = when {
                                isInsufficient -> tokens.faultRedDim
                                isLimited -> tokens.thermalAmber
                                else -> tokens.primaryAction
                            }
                            val btnFg = when {
                                isInsufficient -> tokens.faultRed
                                isLimited -> Color(0xFF0D0D0D)
                                else -> tokens.onPrimaryAction
                            }
                            val pct = (state.distributionProgress.coerceIn(0f, 1f) * 100).toInt()
                            val btnLabel = when {
                                isDistributing && pct > 0 -> "Distributing Model ($pct%)…"
                                isDistributing -> "Distributing Model…"
                                isInsufficient -> "Insufficient RAM — Adjust Plan"
                                isLimited -> "Distribute ($activeCount Phone${if (activeCount == 1) "" else "s"} · Limited)"
                                else -> "Start Distributed Chat ($activeCount Phone${if (activeCount == 1) "" else "s"})"
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Button(
                                    onClick = onDistributeAndStart,
                                    enabled = !isDistributing && state.selectedModel != null && state.nodes.isNotEmpty(),
                                    modifier = Modifier
                                        .weight(1f)
                                        .heightIn(min = 50.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = btnBg,
                                        contentColor = btnFg
                                    ),
                                    shape = RoundedCornerShape(26.dp),
                                    contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp)
                                ) {
                                    Icon(
                                        imageVector = if (isInsufficient) Icons.Rounded.WarningAmber else Icons.Rounded.CloudDone,
                                        contentDescription = null,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Spacer(Modifier.width(8.dp))
                                    Text(
                                        text = btnLabel,
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.SemiBold,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                                if (isDistributing) {
                                    OutlinedButton(
                                        onClick = onCancelDistribution,
                                        modifier = Modifier.heightIn(min = 50.dp),
                                        border = BorderStroke(0.5.dp, tokens.borderStrong),
                                        shape = RoundedCornerShape(26.dp),
                                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
                                    ) {
                                        Text(
                                            text = "Cancel",
                                            style = MaterialTheme.typography.labelLarge,
                                            color = tokens.textPrimary,
                                            maxLines = 1
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    ) { innerPadding ->
        LazyColumn(
            state = listState,
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (!isBatteryOptimizationExempt) {
                item(key = "battery_exemption_banner") {
                    Surface(
                        color = tokens.thermalAmberDim,
                        border = BorderStroke(1.dp, tokens.thermalAmber.copy(alpha = 0.55f)),
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.WarningAmber,
                                contentDescription = null,
                                tint = tokens.thermalAmber,
                                modifier = Modifier.size(20.dp)
                            )
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Allow Unrestricted Background",
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.SemiBold,
                                    color = tokens.textPrimary
                                )
                                Text(
                                    text = "Prevents Android from killing the cluster while idle.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = tokens.textSecondary
                                )
                            }
                            TextButton(onClick = onRequestBatteryOptimizationExemption) {
                                Text(
                                    text = "Allow",
                                    color = tokens.thermalAmber,
                                    fontWeight = FontWeight.SemiBold
                                )
                            }
                        }
                    }
                }
            }
            if (state.alerts.isNotEmpty()) {
                item(key = "cluster_alerts", contentType = "alert_strip") {
                    CollapsibleAlertStrip(
                        alerts = state.alerts,
                        onActionClick = onHandleAlertAction,
                        onDismiss = onDismissAlert
                    )
                }
            }

            // 1. Hero Readiness Card: Model Requirements vs Per-Device Cluster Capacity (Sufficient / Limited / Insufficient)
            item(key = "feasibility_hero", contentType = "feasibility_card") {
                val curSel = state.selectedModel
                val selKey = curSel?.let { it.catalogId.ifBlank { "custom-${File(it.filePath).name.lowercase()}" } }
                val hasActiveDl = selKey != null && state.downloads[selKey] != null
                ClusterFeasibilityHeroCard(
                    overview = resourceOverview,
                    selectedModel = curSel,
                    onDownloadModel = { curSel?.let(onDownloadModel) },
                    hasActiveDownload = hasActiveDl
                )
            }

            // 2. Cumulative RAM Pool (Total, Used, Available, Safe Budget) + Individual Device RAM Breakdown
            item(key = "cluster_memory_pool", contentType = "memory_pool_card") {
                ClusterMemoryOverviewCard(overview = resourceOverview)
            }

            // 3. Layer Distribution Preview (Split Bar + Per-Phone Layer Slices & Estimated RAM vs Safe Cap)
            item(key = "layer_dist_preview", contentType = "layer_preview_card") {
                LayerDistributionPreviewCard(overview = resourceOverview)
            }

            // 3b. Expert Parallelism (PP + EP) Status & Per-Device Sharding Preview
            item(key = "ep_preview", contentType = "ep_preview_card") {
                ExpertParallelismPreviewCard(
                    selectedModel = state.selectedModel,
                    epManifest = epManifest,
                    onBrowseMoeModels = {
                        selectedFilter = "MoE (PP+EP)"
                        var headerIdx = 0
                        if (!isBatteryOptimizationExempt) headerIdx++
                        if (state.alerts.isNotEmpty()) headerIdx++
                        headerIdx += 4 // hero, memory pool, layer preview, ep preview
                        headerIdx += 3 // net_status, dynamic_summary, scaling_controls
                        if (state.pairingPayload != null) headerIdx++
                        if (state.discoveredPeers.isNotEmpty()) headerIdx += 1 + state.discoveredPeers.size
                        headerIdx += 1 + state.nodes.size
                        coroutineScope.launch {
                            listState.animateScrollToItem(headerIdx)
                        }
                    }
                )
            }

            // 4. Private Wireless Network Status Card
            item(key = "net_status", contentType = "header_card") {
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(
                        0.5.dp,
                        if (networkState.wifiWarning != null) tokens.thermalAmber.copy(alpha = 0.6f) else tokens.borderSubtle
                    ),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(
                                modifier = Modifier.weight(1f),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(Icons.Rounded.Wifi, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(18.dp))
                                Text(
                                    text = "Private Wi-Fi Direct",
                                    style = MaterialTheme.typography.titleSmall,
                                    color = tokens.textPrimary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            Text(
                                text = networkState.boundInterfaceName,
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.meshGreen,
                                softWrap = false
                            )
                        }
                        Text(
                            text = state.statusBanner,
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textSecondary
                        )
                        if (networkState.wifiWarning != null) {
                            Text(
                                text = networkState.wifiWarning,
                                style = MaterialTheme.typography.bodySmall,
                                color = tokens.thermalAmber
                            )
                        }
                        if (!state.isLoopbackTestbed) {
                            OutlinedButton(
                                onClick = onRequestPermissions,
                                modifier = Modifier.heightIn(min = 42.dp),
                                border = BorderStroke(0.5.dp, tokens.borderStrong),
                                shape = RoundedCornerShape(12.dp),
                                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp)
                            ) {
                                Icon(Icons.Rounded.Security, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    text = "Verify Wi-Fi Direct Permissions",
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

            // Dynamic Cluster Counts & Sizing Recommendation Card
            item(key = "dynamic_summary", contentType = "summary_card") {
                ClusterDynamicSummaryCard(
                    health = state.health,
                    config = state.clusterConfig,
                    recommendation = state.sizingRecommendation,
                    onApplyRecommended = onApplyRecommended
                )
            }

            // Dynamic Cluster Controls (Scan, Auto-Select, Max Devices 2..15+)
            item(key = "scaling_controls", contentType = "controls_card") {
                ClusterScalingControlsCard(
                    config = state.clusterConfig,
                    isDiscovering = networkState.isDiscovering,
                    isLoopbackTestbed = state.isLoopbackTestbed,
                    onScanDevices = onScanDevices,
                    onAutoSelectChanged = onSetAutoSelect,
                    onMaxDevicesChanged = onSetMaxDevices,
                    onExpandCeiling = onExpandDeviceCeiling,
                    onSpawnDemoPhone = onSpawnDemoPhone
                )
            }

            // Step 1: QR & PIN Pairing Card
            state.pairingPayload?.let { payload ->
                item(key = "qr_pairing", contentType = "qr_card") {
                    PairingQrCard(
                        payload = payload,
                        onCopyPairingUri = onCopyPairingUri
                    )
                }
            }

            // Discovered Nearby Smartphones (not yet authenticated)
            if (state.discoveredPeers.isNotEmpty()) {
                item(key = "discovered_peers_label", contentType = "section_label") {
                    Text(
                        text = "DISCOVERED COMPATIBLE DEVICES (${state.discoveredPeers.size})",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.pipelineCyan
                    )
                }
                items(
                    items = state.discoveredPeers,
                    key = { "disc_${it.deviceId}" },
                    contentType = { "discovered_peer_card" }
                ) { peer ->
                    DiscoveredPeerItemCard(
                        peer = peer,
                        onConnectClick = { onConnectDiscoveredPeer(peer.deviceId) }
                    )
                }
            }

            // Step 2: Registered Cluster Nodes & Capabilities
            item(key = "nodes_label", contentType = "section_label") {
                Text(
                    text = "REGISTERED CLUSTER PHONES ($connectedCount CONNECTED • $activeCount ACTIVE / ${state.clusterConfig.maxDevices} MAX)",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textMuted
                )
            }

            items(
                items = state.nodes,
                key = { "node_${it.nodeId}" },
                contentType = { "node_card" }
            ) { node ->
                DynamicClusterNodeCard(
                    node = node,
                    onViewDetails = { inspectedNodeId = node.nodeId },
                    onToggleParticipation = {
                        val nextMode = if (node.isIdleStandby) {
                            NodeParticipationMode.ACTIVE
                        } else {
                            NodeParticipationMode.IDLE_STANDBY
                        }
                        onToggleParticipation(node.nodeId, nextMode)
                    },
                    onDisconnect = { onDisconnectDevice(node.nodeId) },
                    showRamBar = true
                )
            }

            // Step 3: Model Catalog Header + Import/Download + Filter Bar
            item(key = "model_section_header", contentType = "model_header") {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        text = "AI MODEL CATALOG (${state.availableModels.size} MODELS)",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        OutlinedButton(
                            onClick = { showCustomUrlDialog = true },
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = 42.dp),
                            border = BorderStroke(0.5.dp, tokens.borderStrong),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Rounded.Link, contentDescription = null, tint = tokens.textPrimary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Download URL", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary, maxLines = 1)
                        }
                        OutlinedButton(
                            onClick = onImportGguf,
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = 42.dp),
                            border = BorderStroke(0.5.dp, tokens.borderStrong),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Rounded.FolderOpen, contentDescription = null, tint = tokens.textPrimary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Import .gguf", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary, maxLines = 1)
                        }
                    }

                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        contentPadding = PaddingValues(vertical = 2.dp)
                    ) {
                        items(ClusterModelCatalog.FILTER_CATEGORIES, key = { it }) { cat ->
                            val active = selectedFilter == cat
                            FilterChip(
                                selected = active,
                                onClick = { selectedFilter = cat },
                                label = { Text(cat, style = MaterialTheme.typography.labelMedium) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = tokens.primaryAction,
                                    selectedLabelColor = tokens.onPrimaryAction,
                                    containerColor = tokens.surfaceCard,
                                    labelColor = tokens.textSecondary
                                ),
                                border = FilterChipDefaults.filterChipBorder(
                                    enabled = true,
                                    selected = active,
                                    borderColor = tokens.borderSubtle,
                                    selectedBorderColor = Color.Transparent
                                )
                            )
                        }
                    }
                }
            }

            // Virtualized Model Cards
            items(
                items = filteredModels,
                key = { it.filePath },
                contentType = { "setup_model_card" }
            ) { model ->
                val selected = model.filePath == state.selectedModel?.filePath
                val fit = fitByPath[model.filePath]
                    ?: ClusterModelCatalog.evaluateCompatibility(model, stableActiveCaps, state.settings.maxContextTokens)
                val dlKey = model.catalogId.ifBlank { "custom-${File(model.filePath).name.lowercase()}" }
                val dlProg = state.downloads[dlKey]
                ModelCatalogOptionCard(
                    model = model,
                    isSelected = selected,
                    precomputedFit = fit,
                    downloadProgress = dlProg,
                    onSelect = { onSelectModel(model) },
                    onDownloadClick = { onDownloadModel(model) },
                    onPauseClick = { onPauseDownload(dlKey) },
                    onCancelClick = { onCancelDownload(dlKey, dlProg?.filePath ?: model.filePath) },
                    onDeleteDownloadedClick = { onDeleteDownloadedModel(model) }
                )
            }

            item(key = "bottom_spacer") {
                Spacer(Modifier.height(12.dp))
            }
        }
    }

    if (showCustomUrlDialog) {
        DownloadCustomModelDialog(
            onDismiss = { showCustomUrlDialog = false },
            onStartDownload = { url, name, token ->
                showCustomUrlDialog = false
                onDownloadCustomUrl(url, name, token)
            }
        )
    }

    val inspectedNode = inspectedNodeId?.let { id -> state.nodes.find { it.nodeId == id } }
    if (inspectedNode != null) {
        DeviceDetailsDialog(
            node = inspectedNode,
            onDismiss = { inspectedNodeId = null }
        )
    }
}
