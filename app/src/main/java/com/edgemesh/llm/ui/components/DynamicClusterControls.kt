package com.edgemesh.llm.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.BatteryStd
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.LinkOff
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.PauseCircleOutline
import androidx.compose.material.icons.rounded.PlayCircleOutline
import androidx.compose.material.icons.rounded.Radar
import androidx.compose.material.icons.rounded.Remove
import androidx.compose.material.icons.rounded.Smartphone
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.Thermostat
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.ClusterConfig
import com.edgemesh.llm.model.ClusterHealthSummary
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.ClusterSizingRecommendation
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.DiscoveredPeerNode
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.NodeParticipationMode
import com.edgemesh.llm.model.ThermalLevel
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Displays live multi-phone cluster counters (Discovered, Connected, Active, Idle, Disconnected,
 * Current Size, Recommended Size) and latency-aware cluster sizing guidance.
 */
@Composable
fun ClusterDynamicSummaryCard(
    health: ClusterHealthSummary,
    config: ClusterConfig,
    recommendation: ClusterSizingRecommendation,
    onApplyRecommended: () -> Unit,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Multi-Phone Cluster",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = tokens.textPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                Surface(
                    color = tokens.meshGreenDim,
                    shape = CircleShape
                ) {
                    Text(
                        text = "Ideal: ${recommendation.recommendedClusterSize} Phone${if (recommendation.recommendedClusterSize == 1) "" else "s"}",
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.meshGreen,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
            }

            // Row 1: Found | Linked | Active | Idle | Offline
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                CountStatChip("Found", health.discoveredCount.toString(), tokens.textPrimary, Modifier.weight(1f))
                CountStatChip("Linked", health.connectedCount.toString(), tokens.textPrimary, Modifier.weight(1f))
                CountStatChip("Active", health.activeNodeCount.toString(), tokens.meshGreen, Modifier.weight(1f))
                CountStatChip("Idle", health.idleNodeCount.toString(), tokens.textSecondary, Modifier.weight(1f))
                CountStatChip(
                    "Offline",
                    health.disconnectedCount.toString(),
                    if (health.disconnectedCount > 0) tokens.faultRed else tokens.textMuted,
                    Modifier.weight(1f)
                )
            }

            // Row 2: Active Cluster Size vs Max + Pooled RAM + Est Speed (weight(1f) prevents vertical wrapping)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Size ${health.activeNodeCount}/${config.maxDevices} · Free RAM ${ShardPlanner.formatGb(health.totalClusterRamBytes)}",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                if (recommendation.predictedTokensPerSec > 0.0) {
                    Text(
                        text = "~${"%.1f".format(recommendation.predictedTokensPerSec)} tok/s",
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.meshGreen,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            if (recommendation.rationale.isNotBlank()) {
                Text(
                    text = recommendation.rationale,
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textMuted
                )
            }

            if (!recommendation.latencyWarningMessage.isNullOrBlank()) {
                Surface(
                    color = tokens.thermalAmberDim.copy(alpha = 0.75f),
                    shape = RoundedCornerShape(12.dp)
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.WarningAmber,
                            contentDescription = null,
                            tint = tokens.thermalAmber,
                            modifier = Modifier.size(18.dp)
                        )
                        Text(
                            text = recommendation.latencyWarningMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textPrimary,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
            }

            if (!config.autoSelectOptimalDevices && health.connectedCount > 1 &&
                health.activeNodeCount != recommendation.recommendedClusterSize
            ) {
                Button(
                    onClick = onApplyRecommended,
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 40.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = tokens.surfaceElevated,
                        contentColor = tokens.textPrimary
                    ),
                    shape = RoundedCornerShape(12.dp)
                ) {
                    Text(
                        text = "Use Recommended Cluster (${recommendation.recommendedClusterSize} Phones)",
                        style = MaterialTheme.typography.labelMedium,
                        color = tokens.textPrimary,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

@Composable
private fun CountStatChip(
    label: String,
    value: String,
    valueColor: Color,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    Surface(
        modifier = modifier,
        color = tokens.surfaceElevated,
        shape = RoundedCornerShape(10.dp)
    ) {
        Column(
            modifier = Modifier.padding(vertical = 6.dp, horizontal = 4.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = value,
                style = MaterialTheme.typography.titleSmall,
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold,
                color = valueColor,
                maxLines = 1
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                maxLines = 1,
                overflow = TextOverflow.Clip
            )
        }
    }
}

/**
 * Interactive Cluster Management Controls:
 * - Scan for nearby compatible phones (Wi-Fi Direct + EdgeMesh DNS-SD)
 * - Optional "+ Add Demo Phone" in Loopback Testbed mode
 * - Enable / disable Automatic Optimal Device Selection
 * - Configure Maximum Active Device Count (2..15 initially, expandable via configuration)
 */
@Composable
fun ClusterScalingControlsCard(
    config: ClusterConfig,
    isDiscovering: Boolean,
    isLoopbackTestbed: Boolean,
    onScanDevices: () -> Unit,
    onAutoSelectChanged: (Boolean) -> Unit,
    onMaxDevicesChanged: (Int) -> Unit,
    onExpandCeiling: () -> Unit,
    onSpawnDemoPhone: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val upper = config.configurableUpperBound.coerceAtLeast(15)

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedButton(
                    onClick = onScanDevices,
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 42.dp),
                    border = BorderStroke(0.5.dp, tokens.borderStrong),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Radar,
                        contentDescription = null,
                        tint = tokens.textPrimary,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = if (isDiscovering) "Scanning…" else "Scan Devices",
                        style = MaterialTheme.typography.labelMedium,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                if (isLoopbackTestbed) {
                    Button(
                        onClick = onSpawnDemoPhone,
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 42.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = tokens.primaryAction,
                            contentColor = tokens.onPrimaryAction
                        ),
                        shape = RoundedCornerShape(12.dp),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp)
                    ) {
                        Icon(Icons.Rounded.Add, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "Add Demo Phone",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            // Automatic Device Selection Switch
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                    Text(
                        text = "Automatic Optimal Selection",
                        style = MaterialTheme.typography.labelLarge,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "Benchmarks RAM & hop RTT; keeps slower phones in standby",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )
                }
                Switch(
                    checked = config.autoSelectOptimalDevices,
                    onCheckedChange = onAutoSelectChanged,
                    colors = SwitchDefaults.colors(
                        checkedThumbColor = tokens.onPrimaryAction,
                        checkedTrackColor = tokens.primaryAction,
                        uncheckedThumbColor = tokens.textSecondary,
                        uncheckedTrackColor = tokens.surfaceElevated
                    )
                )
            }

            // Configurable Maximum Device Count
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Max Active Phones: ${config.maxDevices}",
                            style = MaterialTheme.typography.labelLarge,
                            color = tokens.textPrimary
                        )
                        Text(
                            text = "Min ${config.minDevices} · Target ${config.recommendedTargetDevices} · Range 2–$upper",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        FilledTonalIconButton(
                            onClick = { onMaxDevicesChanged((config.maxDevices - 1).coerceAtLeast(2)) },
                            modifier = Modifier.size(32.dp),
                            colors = IconButtonDefaults.filledTonalIconButtonColors(
                                containerColor = tokens.surfaceElevated,
                                contentColor = tokens.textPrimary
                            )
                        ) {
                            Icon(Icons.Rounded.Remove, contentDescription = "Decrease max devices", modifier = Modifier.size(16.dp))
                        }
                        FilledTonalIconButton(
                            onClick = {
                                if (config.maxDevices >= upper) {
                                    onExpandCeiling()
                                }
                                onMaxDevicesChanged(config.maxDevices + 1)
                            },
                            modifier = Modifier.size(32.dp),
                            colors = IconButtonDefaults.filledTonalIconButtonColors(
                                containerColor = tokens.surfaceElevated,
                                contentColor = tokens.textPrimary
                            )
                        ) {
                            Icon(Icons.Rounded.Add, contentDescription = "Increase max devices", modifier = Modifier.size(16.dp))
                        }
                    }
                }

                Slider(
                    value = config.maxDevices.toFloat().coerceIn(2f, upper.toFloat()),
                    onValueChange = { v -> onMaxDevicesChanged(v.roundToInt().coerceIn(2, upper)) },
                    valueRange = 2f..upper.toFloat(),
                    colors = SliderDefaults.colors(
                        thumbColor = tokens.primaryAction,
                        activeTrackColor = tokens.primaryAction,
                        inactiveTrackColor = tokens.surfaceElevated
                    )
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "More phones expand pooled RAM; extra hops add RTT.",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    TextButton(
                        onClick = onExpandCeiling,
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                    ) {
                        Text(
                            text = "Raise Limit (+10)",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textPrimary,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }
            }
        }
    }
}

/**
 * Displays a newly discovered nearby smartphone before authentication, with a 1-tap Connect button.
 */
@Composable
fun DiscoveredPeerItemCard(
    peer: DiscoveredPeerNode,
    onConnectClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(14.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                modifier = Modifier.weight(1f),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Smartphone,
                    contentDescription = null,
                    tint = tokens.textSecondary,
                    modifier = Modifier.size(20.dp)
                )
                Column {
                    Text(
                        text = peer.deviceName,
                        style = MaterialTheme.typography.titleSmall,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    val metaText = buildString {
                        append(peer.sourceLabel)
                        if (peer.address.isNotBlank()) append(" · ${peer.address}")
                        if (peer.advertisedRamBytes > 0L) append(" · ${ShardPlanner.formatGb(peer.advertisedRamBytes)}")
                        if (peer.advertisedGflops > 0.0) append(" · ${"%.1f".format(peer.advertisedGflops)} GF")
                    }
                    Text(
                        text = metaText,
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
            Button(
                onClick = onConnectClick,
                modifier = Modifier.heightIn(min = 36.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = tokens.primaryAction,
                    contentColor = tokens.onPrimaryAction
                ),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                shape = RoundedCornerShape(18.dp)
            ) {
                Icon(Icons.Rounded.Link, contentDescription = null, modifier = Modifier.size(14.dp))
                Spacer(Modifier.width(4.dp))
                Text("Connect", style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold, softWrap = false)
            }
        }
    }
}

/**
 * Rich per-device status card used across Cluster Setup & Workspace Cluster Dashboard.
 * Displays RAM, network latency, throughput, assigned layers, workload, and action buttons
 * (Details, Activate / Set Idle, Disconnect).
 */
@Composable
fun DynamicClusterNodeCard(
    node: ClusterNodeState,
    onViewDetails: () -> Unit,
    onToggleParticipation: () -> Unit,
    onDisconnect: () -> Unit,
    showRamBar: Boolean = false,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val cap = node.capability
    val tel = node.telemetry
    val disconnected = !node.isOnline
    val isIdle = node.isIdleStandby

    val (badgeBg, badgeColor, badgeText) = when {
        disconnected -> Triple(tokens.faultRedDim, tokens.faultRed, "OFFLINE")
        isIdle -> Triple(tokens.surfaceElevated, tokens.workerViolet, "IDLE STANDBY")
        node.shardVerifiedSha256 -> Triple(tokens.meshGreenDim, tokens.meshGreen, "ACTIVE • SHA-256")
        else -> Triple(tokens.pipelineCyanDim, tokens.pipelineCyan, "ACTIVE • ${node.connectionState.name.take(8)}")
    }

    val thermalColor = when (tel?.thermalStatus ?: cap.thermalStatus) {
        ThermalLevel.NOMINAL, ThermalLevel.LIGHT -> tokens.meshGreen
        ThermalLevel.MODERATE -> tokens.thermalAmber
        ThermalLevel.SEVERE, ThermalLevel.CRITICAL -> tokens.faultRed
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(
            0.5.dp,
            if (disconnected) tokens.faultRed.copy(alpha = 0.45f) else tokens.borderSubtle
        ),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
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
                    Icon(
                        imageVector = Icons.Rounded.Smartphone,
                        contentDescription = null,
                        tint = when {
                            disconnected -> tokens.faultRed
                            node.role == DeviceRole.PRIMARY -> tokens.meshGreen
                            isIdle -> tokens.textMuted
                            else -> tokens.textPrimary
                        },
                        modifier = Modifier.size(20.dp)
                    )
                    Column {
                        Text(
                            text = node.deviceName,
                            style = MaterialTheme.typography.titleSmall,
                            color = tokens.textPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        val roleTag = if (node.role == DeviceRole.PRIMARY) "Primary" else "Worker"
                        val layerTag = when {
                            isIdle -> "Standby (0L)"
                            node.shardAssignment != null -> node.shardAssignment.layerLabel
                            else -> "Pending Split"
                        }
                        Text(
                            text = "$roleTag · $layerTag · ${node.hostAddress}",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                Surface(color = badgeBg, shape = CircleShape) {
                    Text(
                        text = badgeText,
                        style = MaterialTheme.typography.labelSmall,
                        color = badgeColor,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            // Workload summary line
            Text(
                text = "Workload: ${node.workloadSummary}",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textSecondary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )

            // Tidy 2-row Hardware & Network Metrics (prevents overlapping stats or clipped battery)
            val liveAvailRam = (tel?.availableRamBytes?.takeIf { it > 0L } ?: cap.availableRamBytes)
                .coerceIn(0L, cap.totalRamBytes.coerceAtLeast(1L))
            val usedRamBytes = (cap.totalRamBytes - liveAvailRam).coerceAtLeast(0L)
            val safeDeviceBudget = ShardPlanner.safePhysicalRamBudgetBytes(node.role, liveAvailRam)
            Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(modifier = Modifier.weight(1f)) {
                        NodeMiniStat(
                            icon = Icons.Rounded.Memory,
                            label = "${ShardPlanner.formatGb(liveAvailRam)} free / ${ShardPlanner.formatGb(cap.totalRamBytes)}",
                            tint = tokens.textSecondary
                        )
                    }
                    NodeMiniStat(
                        icon = Icons.Rounded.Speed,
                        label = if (node.role == DeviceRole.PRIMARY) {
                            "${"%.1f".format(cap.benchmarkGflops)} GF"
                        } else {
                            "${"%.0f".format(node.effectiveNetworkLatencyMs)}ms · ${"%.0f".format(node.effectiveThroughputMbps)} Mbps"
                        },
                        tint = tokens.textSecondary
                    )
                }

                val totalRamFloat = cap.totalRamBytes.coerceAtLeast(1L).toFloat()
                val usedRatio = (usedRamBytes.toFloat() / totalRamFloat).coerceIn(0f, 1f)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "Used ${ShardPlanner.formatGb(usedRamBytes)} · Cap ${ShardPlanner.formatGb(safeDeviceBudget)} (${(usedRatio * 100).toInt()}%)",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    NodeMiniStat(
                        icon = Icons.Rounded.BatteryStd,
                        label = "${tel?.batteryPercent ?: cap.batteryPercent}%",
                        tint = if ((tel?.batteryPercent ?: cap.batteryPercent) < 15) tokens.faultRed else tokens.textSecondary
                    )
                    NodeMiniStat(
                        icon = Icons.Rounded.Thermostat,
                        label = "${"%.1f".format(tel?.batteryTempCelsius ?: cap.batteryTempCelsius)}°C",
                        tint = thermalColor
                    )
                }

                LinearProgressIndicator(
                    progress = { usedRatio },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(4.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = if (usedRatio > 0.85f) tokens.thermalAmber else tokens.textSecondary,
                    trackColor = tokens.surfaceElevated
                )
            }

            if (showRamBar && node.shardAssignment != null && !isIdle) {
                val estRam = node.shardAssignment.estimatedRamBytes
                val safeCap = safeDeviceBudget.coerceAtLeast(1L)
                val ratio = (estRam.toFloat() / safeCap.toFloat()).coerceIn(0f, 1.25f)
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "Model Allocation vs Safe Cap",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f)
                        )
                        Text(
                            text = "${ShardPlanner.formatGb(estRam)} / ${ShardPlanner.formatGb(safeDeviceBudget)}",
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            softWrap = false,
                            color = when {
                                estRam > safeDeviceBudget -> tokens.faultRed
                                ratio >= 0.82f -> tokens.thermalAmber
                                else -> tokens.meshGreen
                            }
                        )
                    }
                    LinearProgressIndicator(
                        progress = { ratio.coerceIn(0f, 1f) },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(5.dp)
                            .clip(RoundedCornerShape(4.dp)),
                        color = when {
                            estRam > safeDeviceBudget -> tokens.faultRed
                            ratio >= 0.82f -> tokens.thermalAmber
                            else -> tokens.meshGreen
                        },
                        trackColor = tokens.surfaceElevated
                    )
                }
            }

            if (node.connectionState == NodeConnectionState.RECEIVING_SHARD ||
                node.connectionState == NodeConnectionState.VERIFYING_SHARD
            ) {
                LinearProgressIndicator(
                    progress = { node.transferProgress.coerceIn(0f, 1f) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(5.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = tokens.primaryAction,
                    trackColor = tokens.surfaceElevated
                )
            }

            // Per-device Controls: Details | Activate / Standby | Disconnect
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedButton(
                    onClick = onViewDetails,
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 38.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                    border = BorderStroke(0.5.dp, tokens.borderStrong),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Icon(Icons.Rounded.Info, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(14.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("Details", style = MaterialTheme.typography.labelSmall, color = tokens.textPrimary, softWrap = false)
                }

                if (node.role == DeviceRole.WORKER && !disconnected) {
                    OutlinedButton(
                        onClick = onToggleParticipation,
                        modifier = Modifier
                            .weight(1.1f)
                            .heightIn(min = 38.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                        border = BorderStroke(0.5.dp, tokens.borderStrong),
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        Icon(
                            imageVector = if (isIdle) Icons.Rounded.PlayCircleOutline else Icons.Rounded.PauseCircleOutline,
                            contentDescription = null,
                            tint = if (isIdle) tokens.meshGreen else tokens.textSecondary,
                            modifier = Modifier.size(14.dp)
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = if (isIdle) "Activate" else "Set Idle",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (isIdle) tokens.meshGreen else tokens.textPrimary,
                            softWrap = false
                        )
                    }

                    Button(
                        onClick = onDisconnect,
                        modifier = Modifier
                            .weight(1.1f)
                            .heightIn(min = 38.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = tokens.faultRedDim,
                            contentColor = tokens.faultRed
                        ),
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        Icon(Icons.Rounded.LinkOff, contentDescription = null, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Drop", style = MaterialTheme.typography.labelSmall, softWrap = false)
                    }
                }
            }
        }
    }
}

@Composable
private fun NodeMiniStat(icon: ImageVector, label: String, tint: Color) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(3.dp)) {
        Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(13.dp))
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = tint, maxLines = 1)
    }
}

/**
 * Full Device Registry Inspector Modal exposing all hardware, backend, network, layer,
 * workload, and heartbeat attributes for any connected or disconnected phone.
 */
@Composable
fun DeviceDetailsDialog(
    node: ClusterNodeState,
    onDismiss: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val cap = node.capability
    val tel = node.telemetry

    val heartbeatText = if (node.lastHeartbeatMs > 0L) {
        val ageSec = ((System.currentTimeMillis() - node.lastHeartbeatMs).coerceAtLeast(0L)) / 1000.0
        val clock = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date(node.lastHeartbeatMs))
        "$clock (${"%.1f".format(ageSec)}s ago)"
    } else {
        "N/A"
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = tokens.surfaceCard,
        title = {
            Column {
                Text(
                    text = node.deviceName,
                    style = MaterialTheme.typography.titleMedium,
                    color = tokens.textPrimary
                )
                Text(
                    text = "${if (node.role == DeviceRole.PRIMARY) "Primary Orchestrator" else "Worker Node"} • ${node.nodeId}",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.pipelineCyan
                )
            }
        },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                DetailRow("Device ID", node.nodeId)
                DetailRow("Connection Status", "${node.connectionState.name} (${node.participationMode.name})")
                DetailRow("Available RAM", ShardPlanner.formatGb(tel?.availableRamBytes ?: cap.availableRamBytes))
                DetailRow("Total RAM", ShardPlanner.formatGb(cap.totalRamBytes))
                DetailRow("CPU Information", cap.resolvedCpuInfo)
                DetailRow("GPU / NPU Capabilities", cap.resolvedGpuNpuInfo)
                DetailRow("Inference Backend", cap.resolvedBackend)
                DetailRow(
                    "Estimated Compute",
                    "${"%.1f".format(cap.benchmarkGflops)} GFLOPS (Score S=${"%.2f".format(cap.capabilityScore)})"
                )
                DetailRow(
                    "Network Latency",
                    if (node.role == DeviceRole.PRIMARY) "0.0 ms (Local Host)" else "${"%.2f".format(node.effectiveNetworkLatencyMs)} ms RTT"
                )
                DetailRow(
                    "Network Throughput",
                    if (node.role == DeviceRole.PRIMARY) "${cap.wifiBandLabel} Host" else "${"%.1f".format(node.effectiveThroughputMbps)} Mbps (${cap.wifiBandLabel})"
                )
                DetailRow(
                    "Assigned Model Layers",
                    node.shardAssignment?.let { "${it.layerLabel} (${it.layerCount} layers • ${ShardPlanner.formatGb(it.estimatedRamBytes)})" }
                        ?: "None (Idle Standby)"
                )
                DetailRow("Current Workload", node.workloadSummary)
                DetailRow("Battery & Thermals", "${tel?.batteryPercent ?: cap.batteryPercent}% • ${"%.1f".format(tel?.batteryTempCelsius ?: cap.batteryTempCelsius)}°C (${tel?.thermalStatus ?: cap.thermalStatus})")
                DetailRow("TLS 1.3 Pin", "${node.tlsCipherSuite} • ${node.certFingerprintShort.ifBlank { "Local" }}")
                DetailRow("Last Heartbeat", heartbeatText)
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) {
                Text("Close", color = tokens.meshGreen, fontWeight = FontWeight.Bold)
            }
        }
    )
}

@Composable
private fun DetailRow(label: String, value: String) {
    val tokens = EdgeMeshThemeTokens.colors
    Column(modifier = Modifier.fillMaxWidth()) {
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
        Text(
            text = value,
            style = MaterialTheme.typography.bodySmall,
            color = tokens.textPrimary,
            fontWeight = FontWeight.Medium
        )
    }
}
