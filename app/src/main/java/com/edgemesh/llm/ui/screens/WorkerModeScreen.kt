package com.edgemesh.llm.ui.screens

import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.BatteryStd
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.LightMode
import androidx.compose.material.icons.rounded.LinkOff
import androidx.compose.material.icons.rounded.BatteryAlert
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.QrCodeScanner
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Thermostat
import androidx.compose.material.icons.rounded.WifiFind
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.cluster.WorkerNodeEngine
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.network.WifiDirectClusterManager
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.ui.components.WorkerQrScannerDialog
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun WorkerModeScreen(
    workerState: WorkerNodeEngine.WorkerUiState,
    discoveredPeers: List<WifiDirectClusterManager.DiscoveredPeer>,
    onBackHome: () -> Unit,
    onRefreshDiscovery: () -> Unit,
    onConnectViaUri: (String) -> Unit,
    onConnectManual: (host: String, pin: String, clusterId: String, port: Int) -> Unit,
    onConnectWifiDirectPeer: (String) -> Unit,
    onDisconnect: () -> Unit,
    onToggleTheme: () -> Unit = {},
    isBatteryOptimizationExempt: Boolean = true,
    onRequestBatteryOptimizationExemption: () -> Unit = {}
) {
    val tokens = EdgeMeshThemeTokens.colors
    val clipboard = LocalClipboardManager.current
    val context = LocalContext.current

    var showQrScanner by rememberSaveable { mutableStateOf(false) }
    var pairingUriInput by rememberSaveable { mutableStateOf("") }
    var hostInput by rememberSaveable { mutableStateOf("192.168.49.1") }
    var clusterIdInput by rememberSaveable { mutableStateOf("") }
    var pinInput by rememberSaveable { mutableStateOf("") }
    var portInput by rememberSaveable { mutableStateOf(PairingPayload.DEFAULT_CONTROL_PORT.toString()) }

    val isPaired = workerState.isSessionActive || workerState.connectionState in setOf(
        NodeConnectionState.AUTHENTICATED,
        NodeConnectionState.RECEIVING_SHARD,
        NodeConnectionState.VERIFYING_SHARD,
        NodeConnectionState.READY,
        NodeConnectionState.PROCESSING
    )

    BackHandler(enabled = isPaired) {
        onBackHome()
    }

    Scaffold(
        containerColor = tokens.background,
        topBar = {
            Column(modifier = Modifier.fillMaxWidth()) {
                TopAppBar(
                    title = {
                        Column {
                            Text(
                                text = "Worker Mode",
                                style = MaterialTheme.typography.titleMedium,
                                color = tokens.textPrimary
                            )
                            Text(
                                text = if (isPaired) "Foreground Engine Active · TLS 1.3" else "Join a nearby Primary cluster",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted
                            )
                        }
                    },
                    navigationIcon = {
                        IconButton(onClick = onBackHome) {
                            Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "Back", tint = tokens.textPrimary)
                        }
                    },
                    actions = {
                        if (!isPaired) {
                            IconButton(onClick = onRefreshDiscovery) {
                                Icon(Icons.Rounded.Refresh, contentDescription = "Scan", tint = tokens.textSecondary)
                            }
                        }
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
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            if (!isBatteryOptimizationExempt) {
                Surface(
                    color = tokens.thermalAmberDim,
                    border = BorderStroke(1.dp, tokens.thermalAmber.copy(alpha = 0.55f)),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.BatteryAlert,
                                contentDescription = null,
                                tint = tokens.thermalAmber,
                                modifier = Modifier.size(20.dp)
                            )
                            Text(
                                text = "Background Survival Disabled",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.SemiBold,
                                color = tokens.textPrimary
                            )
                        }
                        Text(
                            text = "Android will kill Worker Mode after a few minutes unless battery optimization is set to Unrestricted for multi-day operation.",
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textSecondary
                        )
                        Button(
                            onClick = onRequestBatteryOptimizationExemption,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.thermalAmber,
                                contentColor = Color(0xFF0D0D0D)
                            ),
                            shape = RoundedCornerShape(20.dp),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = "Allow Unrestricted Background",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }
            }

            if (isPaired) {
                // Active Supporting Node Dashboard
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(0.5.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(20.dp)
                ) {
                    Column(modifier = Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            val isStandby = workerState.assignment == null && !workerState.isGenerating
                            val headerLabel = when {
                                workerState.isAutoReconnecting ->
                                    "Reconnecting (${workerState.reconnectAttempt}/${workerState.maxReconnectAttempts})"
                                workerState.isGenerating && workerState.inferencePhase == "PREFILL" ->
                                    "PREFILLING"
                                workerState.isGenerating ->
                                    "GENERATING"
                                isStandby && workerState.connectionState == NodeConnectionState.AUTHENTICATED ->
                                    "IDLE STANDBY"
                                else -> workerState.connectionState.name
                            }
                            Row(
                                modifier = Modifier.weight(1f),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.CheckCircle,
                                    contentDescription = null,
                                    tint = if (workerState.isAutoReconnecting) tokens.thermalAmber else tokens.meshGreen,
                                    modifier = Modifier.size(20.dp)
                                )
                                Text(
                                    text = headerLabel,
                                    style = MaterialTheme.typography.titleMedium,
                                    color = if (workerState.isGenerating) tokens.meshGreen else tokens.textPrimary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            val layerPill = workerState.assignment?.let { a ->
                                "${a.layerLabel} · ${a.layerCount}L"
                            } ?: "0 Layers (Standby)"
                            Surface(color = tokens.surfaceElevated, shape = CircleShape) {
                                Text(
                                    text = layerPill,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = tokens.textSecondary,
                                    softWrap = false,
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp)
                                )
                            }
                        }

                        val activeAssignment = workerState.assignment
                        if (workerState.assignedModelName.isNotBlank() || activeAssignment != null) {
                            Surface(
                                color = tokens.surfaceElevated,
                                shape = RoundedCornerShape(14.dp)
                            ) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 12.dp, vertical = 10.dp),
                                    verticalArrangement = Arrangement.spacedBy(3.dp)
                                ) {
                                    Text(
                                        text = workerState.assignedModelName.ifBlank { "Distributed Model" },
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.SemiBold,
                                        color = tokens.textPrimary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    if (activeAssignment != null) {
                                        Text(
                                            text = "Hosting ${activeAssignment.layerLabel} (${activeAssignment.layerCount} layers) · Est. ${ShardPlanner.formatGb(activeAssignment.estimatedRamBytes)}",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = tokens.textSecondary,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                }
                            }
                        }

                        Text(
                            text = workerState.statusMessage,
                            style = MaterialTheme.typography.bodyMedium,
                            color = tokens.textSecondary
                        )

                        if (workerState.connectionState == NodeConnectionState.RECEIVING_SHARD) {
                            LinearProgressIndicator(
                                progress = { workerState.transferProgress.coerceIn(0f, 1f) },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(CircleShape),
                                color = tokens.primaryAction,
                                trackColor = tokens.surfaceElevated
                            )
                        } else if (workerState.isGenerating) {
                            LinearProgressIndicator(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(3.dp)
                                    .clip(CircleShape),
                                color = tokens.meshGreen,
                                trackColor = tokens.surfaceElevated
                            )
                        }

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(IntrinsicSize.Min),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            WorkerStatTile(
                                label = "TOKENS",
                                value = if (workerState.isGenerating) {
                                    "+${workerState.currentTurnTokens}"
                                } else {
                                    workerState.tokensProcessed.toString()
                                },
                                accent = if (workerState.isGenerating) tokens.meshGreen else tokens.textPrimary,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                            WorkerStatTile(
                                label = "SPEED",
                                value = "${"%.1f".format(workerState.clusterTps)} t/s",
                                accent = if (workerState.isGenerating && workerState.clusterTps > 0.0) tokens.meshGreen else tokens.textPrimary,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                            WorkerStatTile(
                                label = "KV CACHE",
                                value = "${workerState.kvCachedTokens}/${workerState.kvMaxTokens}",
                                accent = tokens.textPrimary,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                        }

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(IntrinsicSize.Min),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            WorkerStatTile(
                                label = "STEP MS",
                                value = if (workerState.lastForwardMs >= 100.0) {
                                    "${"%.0f".format(workerState.lastForwardMs)} ms"
                                } else {
                                    "${"%.1f".format(workerState.lastForwardMs)} ms"
                                },
                                accent = tokens.textPrimary,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                            WorkerStatTile(
                                label = "RPC I/O",
                                value = formatWorkerBytes(workerState.rpcBytesTransferred),
                                accent = if (workerState.activeRpcStreams > 0) tokens.meshGreen else tokens.textPrimary,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                            WorkerStatTile(
                                label = "APP RAM",
                                value = if (workerState.workerRssBytes > 0L) {
                                    ShardPlanner.formatGb(workerState.workerRssBytes)
                                } else {
                                    "—"
                                },
                                accent = tokens.textPrimary,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                        }

                        workerState.telemetry?.let { t ->
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Icon(Icons.Rounded.BatteryStd, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(16.dp))
                                    Text("${t.batteryPercent}%", style = MaterialTheme.typography.labelMedium, color = tokens.textSecondary)
                                }
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Icon(Icons.Rounded.Thermostat, contentDescription = null, tint = tokens.thermalAmber, modifier = Modifier.size(16.dp))
                                    Text("${"%.1f".format(t.batteryTempCelsius)}°C (${t.thermalStatus})", style = MaterialTheme.typography.labelMedium, color = tokens.textSecondary)
                                }
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Icon(Icons.Rounded.Memory, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(16.dp))
                                    Text("Free ${ShardPlanner.formatGb(t.availableRamBytes)}", style = MaterialTheme.typography.labelMedium, color = tokens.textSecondary)
                                }
                            }
                        }

                        if (workerState.verifiedSha256.isNotBlank()) {
                            Text(
                                text = "SHA-256: ${workerState.verifiedSha256.take(24)}… · mmap ${workerState.mmapBytes / 1024} KB",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = tokens.textMuted
                            )
                        }

                        Surface(
                            color = tokens.surfaceChrome,
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                Icon(Icons.Rounded.Bolt, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(18.dp))
                                Text(
                                    text = if (isBatteryOptimizationExempt) {
                                        "Unrestricted battery + WakeLock & low-latency Wi-Fi lock active for multi-day background operation."
                                    } else {
                                        "WakeLock & Wi-Fi lock active. Enable Unrestricted battery above so Android doesn't kill this worker."
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = tokens.textSecondary
                                )
                            }
                        }

                        Button(
                            onClick = onDisconnect,
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.faultRedDim,
                                contentColor = tokens.faultRed
                            ),
                            shape = RoundedCornerShape(24.dp),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
                        ) {
                            Icon(Icons.Rounded.LinkOff, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Leave Cluster", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Medium)
                        }
                    }
                }
            } else {
                // Discovery & Secure Pairing Form
                if (!workerState.errorMessage.isNullOrBlank()) {
                    Surface(
                        color = tokens.faultRedDim,
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Text(
                            text = workerState.errorMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.faultRed,
                            modifier = Modifier.padding(14.dp)
                        )
                    }
                }

                // Zero-Touch Camera QR Scanner Card
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(0.5.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(18.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Icon(Icons.Rounded.QrCodeScanner, contentDescription = null, tint = tokens.textPrimary, modifier = Modifier.size(22.dp))
                            Column {
                                Text(
                                    text = "Instant QR Pairing",
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.SemiBold,
                                    color = tokens.textPrimary
                                )
                                Text(
                                    text = "Scan the Primary phone's QR code to auto-pair via TLS 1.3",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = tokens.textMuted
                                )
                            }
                        }
                        Button(
                            onClick = { showQrScanner = true },
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.primaryAction,
                                contentColor = tokens.onPrimaryAction
                            ),
                            shape = RoundedCornerShape(24.dp),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp)
                        ) {
                            Icon(Icons.Rounded.QrCodeScanner, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Scan Primary QR Code", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }

                // Nearby Discovered Clusters
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(0.5.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(Icons.Rounded.WifiFind, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(18.dp))
                            Text("Nearby Clusters", style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
                        }
                        if (discoveredPeers.isEmpty()) {
                            Text(
                                text = "Scanning Wi-Fi Direct & local private subnet (_edgemesh._tcp)…",
                                style = MaterialTheme.typography.bodySmall,
                                color = tokens.textMuted
                            )
                        } else {
                            discoveredPeers.forEach { peer ->
                                Surface(
                                    onClick = {
                                        if (peer.source == WifiDirectClusterManager.PeerSource.LOCAL_NSD) {
                                            hostInput = peer.address
                                            portInput = peer.port.toString()
                                            clusterIdInput = peer.displayName.removePrefix("EdgeMesh-")
                                        } else {
                                            onConnectWifiDirectPeer(peer.address)
                                        }
                                    },
                                    color = tokens.surfaceElevated,
                                    shape = RoundedCornerShape(12.dp)
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(12.dp),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
                                            Text(peer.displayName, style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
                                            Text("${peer.address} · ${peer.statusLabel}", style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
                                        }
                                        Text(
                                            text = "Select",
                                            style = MaterialTheme.typography.labelMedium,
                                            color = tokens.textPrimary,
                                            fontWeight = FontWeight.Medium,
                                            maxLines = 1,
                                            softWrap = false
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                // Option A: Paste QR Pairing URI
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(0.5.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(Icons.Rounded.Lock, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(18.dp))
                            Text("Pair via Pairing URI", style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
                        }
                        OutlinedTextField(
                            value = pairingUriInput,
                            onValueChange = { pairingUriInput = it },
                            label = { Text("edgemesh://pair?...") },
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth(),
                            colors = textFieldColors()
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(
                                onClick = {
                                    clipboard.getText()?.text?.let { pairingUriInput = it }
                                },
                                modifier = Modifier.heightIn(min = 46.dp),
                                border = BorderStroke(0.5.dp, tokens.borderStrong),
                                shape = RoundedCornerShape(23.dp)
                            ) {
                                Icon(Icons.Rounded.ContentPaste, contentDescription = null, tint = tokens.textPrimary, modifier = Modifier.size(17.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Paste", color = tokens.textPrimary)
                            }
                            Button(
                                onClick = { onConnectViaUri(pairingUriInput) },
                                enabled = pairingUriInput.isNotBlank(),
                                modifier = Modifier
                                    .weight(1f)
                                    .heightIn(min = 46.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = tokens.primaryAction,
                                    contentColor = tokens.onPrimaryAction
                                ),
                                shape = RoundedCornerShape(23.dp)
                            ) {
                                Text("Authenticate & Join", fontWeight = FontWeight.SemiBold, maxLines = 1)
                            }
                        }
                    }
                }

                // Option B: Manual IP + 6-Digit SPAKE2 PIN
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(0.5.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("Pair Manually with PIN", style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(
                                value = hostInput,
                                onValueChange = { hostInput = it },
                                label = { Text("Primary IP") },
                                singleLine = true,
                                modifier = Modifier.weight(2f),
                                colors = textFieldColors()
                            )
                            OutlinedTextField(
                                value = portInput,
                                onValueChange = { portInput = it.filter(Char::isDigit).take(5) },
                                label = { Text("Port") },
                                singleLine = true,
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                                modifier = Modifier.weight(1f),
                                colors = textFieldColors()
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(
                                value = clusterIdInput,
                                onValueChange = { clusterIdInput = it },
                                label = { Text("Cluster ID") },
                                singleLine = true,
                                modifier = Modifier.weight(1f),
                                colors = textFieldColors()
                            )
                            OutlinedTextField(
                                value = pinInput,
                                onValueChange = { pinInput = it.filter(Char::isDigit).take(6) },
                                label = { Text("6-Digit PIN") },
                                singleLine = true,
                                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                                modifier = Modifier.weight(1f),
                                colors = textFieldColors()
                            )
                        }
                        Button(
                            onClick = {
                                onConnectManual(
                                    hostInput,
                                    pinInput,
                                    clusterIdInput,
                                    portInput.toIntOrNull() ?: PairingPayload.DEFAULT_CONTROL_PORT
                                )
                            },
                            enabled = hostInput.isNotBlank() && pinInput.length == 6,
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 46.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.primaryAction,
                                contentColor = tokens.onPrimaryAction
                            ),
                            shape = RoundedCornerShape(23.dp)
                        ) {
                            Text("Join with SPAKE2 PIN", fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }
                    }
                }
            }
        }
    }

    if (showQrScanner) {
        WorkerQrScannerDialog(
            onDismiss = { showQrScanner = false },
            onPairingUriScanned = { scannedUri ->
                showQrScanner = false
                pairingUriInput = scannedUri
                onConnectViaUri(scannedUri)
            },
            onInvalidQrMessage = { msg ->
                Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
            }
        )
    }
}

@Composable
private fun WorkerStatTile(
    label: String,
    value: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    Surface(
        modifier = modifier,
        color = tokens.surfaceElevated,
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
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
                fontWeight = FontWeight.SemiBold,
                color = accent,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

private fun formatWorkerBytes(bytes: Long): String {
    if (bytes <= 0L) return "0 KB"
    val kb = bytes / 1024.0
    if (kb < 1024.0) return "${"%.0f".format(kb)} KB"
    val mb = kb / 1024.0
    if (mb < 1024.0) return "${"%.1f".format(mb)} MB"
    val gb = mb / 1024.0
    return "${"%.2f".format(gb)} GB"
}

@Composable
private fun textFieldColors() = OutlinedTextFieldDefaults.colors(
    focusedBorderColor = EdgeMeshThemeTokens.colors.primaryAction,
    unfocusedBorderColor = EdgeMeshThemeTokens.colors.borderStrong,
    focusedTextColor = EdgeMeshThemeTokens.colors.textPrimary,
    unfocusedTextColor = EdgeMeshThemeTokens.colors.textPrimary,
    focusedLabelColor = EdgeMeshThemeTokens.colors.textPrimary,
    unfocusedLabelColor = EdgeMeshThemeTokens.colors.textMuted
)
