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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowBack
import androidx.compose.material.icons.rounded.BatteryStd
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.CloudDone
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.Smartphone
import androidx.compose.material.icons.rounded.Thermostat
import androidx.compose.material.icons.rounded.Wifi
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.ClusterModelCatalog
import com.edgemesh.llm.cluster.PrimaryClusterCoordinator
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.ClusterStage
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.ui.components.DownloadCustomModelDialog
import com.edgemesh.llm.ui.components.LayerSplitBar
import com.edgemesh.llm.ui.components.ModelCatalogOptionCard
import com.edgemesh.llm.ui.components.PairingQrCard
import com.edgemesh.llm.ui.components.buildStableTopologySignature
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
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
    onRequestPermissions: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    var selectedFilter by rememberSaveable { mutableStateOf("All") }
    var showCustomUrlDialog by rememberSaveable { mutableStateOf(false) }

    val isDistributing = state.stage == ClusterStage.DISTRIBUTING_MODEL ||
        state.stage == ClusterStage.VERIFYING_SHARDS ||
        state.stage == ClusterStage.RECOVERING_FAILOVER
    val isReady = state.stage == ClusterStage.READY || state.stage == ClusterStage.INFERRING

    // Heartbeat-immune topology signature so scrolling 16+ models never recomposes on 1s telemetry pings
    val rawOnlineCaps = state.nodes.filter { it.connectionState != NodeConnectionState.DISCONNECTED }.map { it.capability }
    val topologySig = buildStableTopologySignature(rawOnlineCaps)
    val stableOnlineCaps = remember(topologySig) { rawOnlineCaps }

    val fitByPath = remember(state.availableModels, topologySig, state.settings.maxContextTokens) {
        state.availableModels.associate { m ->
            m.filePath to ClusterModelCatalog.evaluateCompatibility(m, stableOnlineCaps, state.settings.maxContextTokens)
        }
    }

    val filteredModels = remember(state.availableModels, selectedFilter) {
        state.availableModels.filter { ClusterModelCatalog.matchesFilter(it, selectedFilter) }
    }

    Scaffold(
        containerColor = tokens.background,
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(
                            text = if (state.isLoopbackTestbed) "3-Node Loopback Testbed" else "Cluster Setup",
                            style = MaterialTheme.typography.titleMedium,
                            color = tokens.textPrimary
                        )
                        Text(
                            text = "${state.nodes.size}/3 Smartphones Connected • ${networkState.wifiBandLabel}",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.pipelineCyan
                        )
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBackHome) {
                        Icon(
                            imageVector = Icons.Rounded.ArrowBack,
                            contentDescription = "Exit Cluster",
                            tint = tokens.textPrimary
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = tokens.background)
            )
        },
        bottomBar = {
            Surface(
                color = tokens.surfaceCard,
                border = BorderStroke(1.dp, tokens.borderSubtle)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    if (isReady) {
                        Button(
                            onClick = onOpenWorkspace,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.meshGreen,
                                contentColor = Color(0xFF052E16)
                            ),
                            shape = RoundedCornerShape(14.dp)
                        ) {
                            Icon(Icons.Rounded.PlayArrow, contentDescription = null)
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = "Open Distributed AI Chat",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold
                            )
                        }
                    } else {
                        Button(
                            onClick = onDistributeAndStart,
                            enabled = !isDistributing && state.selectedModel != null && state.nodes.isNotEmpty(),
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.meshGreen,
                                contentColor = Color(0xFF052E16)
                            ),
                            shape = RoundedCornerShape(14.dp)
                        ) {
                            Icon(Icons.Rounded.CloudDone, contentDescription = null)
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = if (isDistributing) {
                                    "Streaming Shards & Verifying SHA-256…"
                                } else {
                                    "Distribute Model (${state.nodes.size} Device${if (state.nodes.size > 1) "s" else ""}) & Launch"
                                },
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }
                }
            }
        }
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Private Wireless Network Status Card (FR-01)
            item(key = "net_status", contentType = "header_card") {
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(
                        1.dp,
                        if (networkState.wifiWarning != null) tokens.thermalAmber else tokens.borderSubtle
                    ),
                    shape = RoundedCornerShape(14.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Icon(Icons.Rounded.Wifi, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(18.dp))
                                Text(
                                    text = "Private Wireless Subnet",
                                    style = MaterialTheme.typography.titleSmall,
                                    color = tokens.textPrimary
                                )
                            }
                            Text(
                                text = networkState.boundInterfaceName,
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.meshGreen
                            )
                        }
                        Text(
                            text = state.statusBanner,
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textMuted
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
                                modifier = Modifier.height(40.dp),
                                border = BorderStroke(1.dp, tokens.borderStrong),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Icon(Icons.Rounded.Security, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = "Verify Nearby Wi-Fi Direct Permissions",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = tokens.textPrimary
                                )
                            }
                        }
                    }
                }
            }

            // Step 1: QR & PIN Pairing Card (FR-03)
            state.pairingPayload?.let { payload ->
                item(key = "qr_pairing", contentType = "qr_card") {
                    PairingQrCard(
                        payload = payload,
                        onCopyPairingUri = onCopyPairingUri
                    )
                }
            }

            // Step 2: Connected Cluster Nodes & Capabilities (FR-04)
            item(key = "nodes_label", contentType = "section_label") {
                Text(
                    text = "CLUSTER NODES (${state.nodes.size} / 3 MAX)",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textMuted
                )
            }

            items(
                items = state.nodes,
                key = { "node_${it.nodeId}" },
                contentType = { "node_card" }
            ) { node ->
                SetupNodeCard(node = node)
            }

            // Step 3: Active Model Summary + Workload Split Preview + Filter Bar
            item(key = "model_section_header", contentType = "model_header") {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        text = "AI MODEL CATALOG & AUTOMATIC WORKLOAD SPLIT (${state.availableModels.size} MODELS)",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )

                    Card(
                        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                        border = BorderStroke(1.dp, tokens.borderSubtle),
                        shape = RoundedCornerShape(16.dp)
                    ) {
                        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = state.selectedModel?.modelName ?: "No Model Selected",
                                        style = MaterialTheme.typography.titleMedium,
                                        color = tokens.textPrimary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    state.selectedModel?.let { m ->
                                        val statusTag = if (m.isDownloaded) "Ready Offline" else "Cloud Download Available"
                                        Text(
                                            text = "${m.parameterLabel} • ${m.quantizationLabel} • ${m.layerCount}L • $statusTag",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = if (m.isDownloaded) tokens.meshGreen else tokens.pipelineCyan
                                        )
                                    }
                                }
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                OutlinedButton(
                                    onClick = { showCustomUrlDialog = true },
                                    modifier = Modifier.weight(1f).height(40.dp),
                                    border = BorderStroke(1.dp, tokens.pipelineCyan.copy(alpha = 0.7f)),
                                    shape = RoundedCornerShape(10.dp)
                                ) {
                                    Icon(Icons.Rounded.Link, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("Download URL", style = MaterialTheme.typography.labelMedium, color = tokens.pipelineCyan)
                                }
                                OutlinedButton(
                                    onClick = onImportGguf,
                                    modifier = Modifier.weight(1f).height(40.dp),
                                    border = BorderStroke(1.dp, tokens.borderStrong),
                                    shape = RoundedCornerShape(10.dp)
                                ) {
                                    Icon(Icons.Rounded.FolderOpen, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("Import .gguf", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary)
                                }
                            }

                            val curSel = state.selectedModel
                            if (curSel != null && !curSel.isDownloaded && curSel.downloadUrl.isNotBlank()) {
                                val selKey = curSel.catalogId.ifBlank { "custom-${File(curSel.filePath).name.lowercase()}" }
                                val selDl = state.downloads[selKey]
                                if (selDl == null) {
                                    Button(
                                        onClick = { onDownloadModel(curSel) },
                                        modifier = Modifier.fillMaxWidth().height(40.dp),
                                        colors = ButtonDefaults.buttonColors(
                                            containerColor = tokens.pipelineCyan,
                                            contentColor = Color(0xFF082F49)
                                        ),
                                        shape = RoundedCornerShape(10.dp)
                                    ) {
                                        Icon(Icons.Rounded.CloudDownload, contentDescription = null, modifier = Modifier.size(17.dp))
                                        Spacer(Modifier.width(6.dp))
                                        Text(
                                            text = "Download Real Weights (${ShardPlanner.formatGb(curSel.downloadSizeBytes)})",
                                            style = MaterialTheme.typography.labelLarge,
                                            fontWeight = FontWeight.Bold
                                        )
                                    }
                                }
                            }

                            state.shardPlan?.let { plan ->
                                LayerSplitBar(assignments = plan.assignments)
                                Text(
                                    text = plan.notes,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = if (plan.exceedsThreeNodeTarget) tokens.thermalAmber else tokens.meshGreen
                                )
                            }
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
                                    selectedContainerColor = tokens.meshGreenDim,
                                    selectedLabelColor = tokens.meshGreen,
                                    containerColor = tokens.surfaceCard,
                                    labelColor = tokens.textPrimary
                                )
                            )
                        }
                    }
                }
            }

            // Virtualized Model Cards — only visible items are composed while scrolling!
            items(
                items = filteredModels,
                key = { it.filePath },
                contentType = { "setup_model_card" }
            ) { model ->
                val selected = model.filePath == state.selectedModel?.filePath
                val fit = fitByPath[model.filePath]
                    ?: ClusterModelCatalog.evaluateCompatibility(model, stableOnlineCaps, state.settings.maxContextTokens)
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
}

@Composable
private fun SetupNodeCard(node: ClusterNodeState) {
    val tokens = EdgeMeshThemeTokens.colors
    val cap = node.capability

    Card(
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(
            1.dp,
            if (node.shardVerifiedSha256) tokens.meshGreen.copy(alpha = 0.6f) else tokens.borderSubtle
        ),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(
                        imageVector = Icons.Rounded.Smartphone,
                        contentDescription = null,
                        tint = if (node.role == DeviceRole.PRIMARY) tokens.meshGreen else tokens.pipelineCyan,
                        modifier = Modifier.size(20.dp)
                    )
                    Column {
                        Text(
                            text = node.deviceName,
                            style = MaterialTheme.typography.titleSmall,
                            color = tokens.textPrimary
                        )
                        Text(
                            text = "${if (node.role == DeviceRole.PRIMARY) "Primary Orchestrator" else "Supporting Worker"} • ${node.hostAddress}",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                    }
                }

                if (node.shardVerifiedSha256) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        Icon(Icons.Rounded.CheckCircle, contentDescription = "Verified", tint = tokens.meshGreen, modifier = Modifier.size(16.dp))
                        Text("SHA-256 OK", style = MaterialTheme.typography.labelSmall, color = tokens.meshGreen)
                    }
                } else {
                    Text(
                        text = node.connectionState.name,
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.pipelineCyan
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                MiniMetric(Icons.Rounded.Memory, "Free ${ShardPlanner.formatGb(cap.availableRamBytes)}")
                MiniMetric(Icons.Rounded.Smartphone, "${"%.1f".format(cap.benchmarkGflops)} GF (S=${"%.1f".format(cap.capabilityScore)})")
                MiniMetric(Icons.Rounded.BatteryStd, "${cap.batteryPercent}%")
                MiniMetric(Icons.Rounded.Thermostat, "${"%.1f".format(cap.batteryTempCelsius)}°C")
            }

            if (node.connectionState == NodeConnectionState.RECEIVING_SHARD ||
                node.connectionState == NodeConnectionState.VERIFYING_SHARD
            ) {
                LinearProgressIndicator(
                    progress = { node.transferProgress.coerceIn(0f, 1f) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp),
                    color = tokens.pipelineCyan,
                    trackColor = tokens.surfaceElevated
                )
            }
        }
    }
}

@Composable
private fun MiniMetric(icon: androidx.compose.ui.graphics.vector.ImageVector, text: String) {
    val tokens = EdgeMeshThemeTokens.colors
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(3.dp)) {
        Icon(icon, contentDescription = null, tint = tokens.textMuted, modifier = Modifier.size(13.dp))
        Text(text = text, style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
    }
}
