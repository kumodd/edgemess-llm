package com.edgemesh.llm.ui.screens

import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowBack
import androidx.compose.material.icons.rounded.BatteryStd
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.LinkOff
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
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
    onDisconnect: () -> Unit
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
            TopAppBar(
                title = {
                    Column {
                        Text(
                            text = "Supporting Device (Worker)",
                            style = MaterialTheme.typography.titleMedium,
                            color = tokens.textPrimary
                        )
                        Text(
                            text = if (isPaired) "Foreground Engine Active • TLS 1.3" else "Join a nearby Primary cluster",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (isPaired) tokens.meshGreen else tokens.pipelineCyan
                        )
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBackHome) {
                        Icon(Icons.Rounded.ArrowBack, contentDescription = "Back", tint = tokens.textPrimary)
                    }
                },
                actions = {
                    if (!isPaired) {
                        IconButton(onClick = onRefreshDiscovery) {
                            Icon(Icons.Rounded.Refresh, contentDescription = "Scan", tint = tokens.pipelineCyan)
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = tokens.background)
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            if (isPaired) {
                // Active Supporting Node Dashboard (Minimal Interaction per BRD 4.2)
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(1.dp, tokens.meshGreen.copy(alpha = 0.65f)),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Icon(
                                    imageVector = Icons.Rounded.CheckCircle,
                                    contentDescription = null,
                                    tint = if (workerState.isAutoReconnecting) tokens.thermalAmber else tokens.meshGreen
                                )
                                Text(
                                    text = if (workerState.isAutoReconnecting) "RECONNECTING (#${workerState.reconnectAttempt})" else workerState.connectionState.name,
                                    style = MaterialTheme.typography.titleMedium,
                                    color = if (workerState.isAutoReconnecting) tokens.thermalAmber else tokens.meshGreen
                                )
                            }
                            Surface(color = tokens.pipelineCyanDim, shape = RoundedCornerShape(8.dp)) {
                                Text(
                                    text = workerState.assignment?.layerLabel ?: "Awaiting Plan",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = tokens.pipelineCyan,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                )
                            }
                        }

                        Text(
                            text = workerState.statusMessage,
                            style = MaterialTheme.typography.bodyMedium,
                            color = tokens.textPrimary
                        )

                        if (workerState.connectionState == NodeConnectionState.RECEIVING_SHARD) {
                            LinearProgressIndicator(
                                progress = { workerState.transferProgress.coerceIn(0f, 1f) },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(8.dp),
                                color = tokens.pipelineCyan,
                                trackColor = tokens.surfaceElevated
                            )
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            WorkerStatTile(
                                label = "TOKENS RUN",
                                value = workerState.tokensProcessed.toString(),
                                accent = tokens.meshGreen,
                                modifier = Modifier.weight(1f)
                            )
                            WorkerStatTile(
                                label = "LOCAL KV-CACHE",
                                value = "${workerState.kvCachedTokens}/${workerState.kvMaxTokens}",
                                accent = tokens.pipelineCyan,
                                modifier = Modifier.weight(1f)
                            )
                            WorkerStatTile(
                                label = "FORWARD MS",
                                value = "${"%.1f".format(workerState.lastForwardMs)}",
                                accent = tokens.workerViolet,
                                modifier = Modifier.weight(1f)
                            )
                        }

                        workerState.telemetry?.let { t ->
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Icon(Icons.Rounded.BatteryStd, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(16.dp))
                                    Text("${t.batteryPercent}%", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary)
                                }
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Icon(Icons.Rounded.Thermostat, contentDescription = null, tint = tokens.thermalAmber, modifier = Modifier.size(16.dp))
                                    Text("${"%.1f".format(t.batteryTempCelsius)}°C (${t.thermalStatus})", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary)
                                }
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Icon(Icons.Rounded.Memory, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(16.dp))
                                    Text("Free ${ShardPlanner.formatGb(t.availableRamBytes)}", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary)
                                }
                            }
                        }

                        if (workerState.verifiedSha256.isNotBlank()) {
                            Text(
                                text = "SHA-256 Verified: ${workerState.verifiedSha256.take(24)}… • mmap ${workerState.mmapBytes / 1024} KB",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted
                            )
                        }

                        Surface(
                            color = tokens.surfaceElevated,
                            shape = RoundedCornerShape(10.dp)
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(Icons.Rounded.Bolt, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(18.dp))
                                Text(
                                    text = "WakeLock & Low-Latency Wi-Fi Lock active. Keep screen off or docked—no interaction needed.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = tokens.textMuted
                                )
                            }
                        }

                        OutlinedButton(
                            onClick = onDisconnect,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp),
                            border = BorderStroke(1.dp, tokens.faultRed),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Rounded.LinkOff, contentDescription = null, tint = tokens.faultRed, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Leave Cluster Safely", color = tokens.faultRed, style = MaterialTheme.typography.titleSmall)
                        }
                    }
                }
            } else {
                // Discovery & Secure Pairing Form (FR-02, FR-03)
                if (!workerState.errorMessage.isNullOrBlank()) {
                    Surface(
                        color = tokens.faultRedDim,
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, tokens.faultRed)
                    ) {
                        Text(
                            text = workerState.errorMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textPrimary,
                            modifier = Modifier.padding(12.dp)
                        )
                    }
                }

                // Zero-Touch Built-In Camera QR Scanner Card (Fastest Recommended Path)
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(1.5.dp, tokens.meshGreen.copy(alpha = 0.75f)),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Icon(Icons.Rounded.QrCodeScanner, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(24.dp))
                            Column {
                                Text(
                                    text = "Instant QR Code Pairing",
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.Bold,
                                    color = tokens.textPrimary
                                )
                                Text(
                                    text = "Scan the Primary phone's QR code to auto-configure IP, TLS 1.3 pin & SPAKE2 auth",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = tokens.pipelineCyan
                                )
                            }
                        }
                        Button(
                            onClick = { showQrScanner = true },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.meshGreen,
                                contentColor = Color(0xFF052E16)
                            ),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Rounded.QrCodeScanner, contentDescription = null, modifier = Modifier.size(20.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Scan Primary QR Code", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        }
                    }
                }

                // Nearby Discovered Clusters
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(1.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(Icons.Rounded.WifiFind, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(18.dp))
                            Text("Nearby Discovered Clusters", style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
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
                                    shape = RoundedCornerShape(10.dp),
                                    border = BorderStroke(1.dp, tokens.borderSubtle)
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
                                            Text("${peer.address} • ${peer.statusLabel}", style = MaterialTheme.typography.labelSmall, color = tokens.pipelineCyan)
                                        }
                                        Text(
                                            text = "Select",
                                            style = MaterialTheme.typography.labelMedium,
                                            color = tokens.meshGreen,
                                            maxLines = 1,
                                            softWrap = false
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                // Option A: Paste QR Pairing URI (full TLS 1.3 cert fingerprint pinning!)
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(1.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(Icons.Rounded.Lock, contentDescription = null, tint = tokens.meshGreen, modifier = Modifier.size(18.dp))
                            Text("Pair via QR / Pairing URI (Recommended)", style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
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
                                modifier = Modifier.height(48.dp),
                                border = BorderStroke(1.dp, tokens.borderStrong),
                                shape = RoundedCornerShape(12.dp)
                            ) {
                                Icon(Icons.Rounded.ContentPaste, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("Paste", color = tokens.textPrimary)
                            }
                            Button(
                                onClick = { onConnectViaUri(pairingUriInput) },
                                enabled = pairingUriInput.isNotBlank(),
                                modifier = Modifier
                                    .weight(1f)
                                    .height(48.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = tokens.meshGreen,
                                    contentColor = Color(0xFF052E16)
                                ),
                                shape = RoundedCornerShape(12.dp)
                            ) {
                                Text("Authenticate & Join", fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                }

                // Option B: Manual IP + 6-Digit SPAKE2 PIN
                Card(
                    colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                    border = BorderStroke(1.dp, tokens.borderSubtle),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("Pair Manually with 6-Digit PIN", style = MaterialTheme.typography.titleSmall, color = tokens.textPrimary)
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
                                .height(48.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.pipelineCyan,
                                contentColor = Color(0xFF082F49)
                            ),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Text("Join Cluster with SPAKE2 PIN", fontWeight = FontWeight.Bold)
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
        shape = RoundedCornerShape(10.dp)
    ) {
        Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(text = label, style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
            Text(
                text = value,
                style = MaterialTheme.typography.titleMedium,
                fontFamily = FontFamily.Monospace,
                color = accent
            )
        }
    }
}

@Composable
private fun textFieldColors() = OutlinedTextFieldDefaults.colors(
    focusedBorderColor = EdgeMeshThemeTokens.colors.pipelineCyan,
    unfocusedBorderColor = EdgeMeshThemeTokens.colors.borderStrong,
    focusedTextColor = EdgeMeshThemeTokens.colors.textPrimary,
    unfocusedTextColor = EdgeMeshThemeTokens.colors.textPrimary,
    focusedLabelColor = EdgeMeshThemeTokens.colors.pipelineCyan,
    unfocusedLabelColor = EdgeMeshThemeTokens.colors.textMuted
)
