package com.edgemesh.llm.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.AlertSeverity
import com.edgemesh.llm.model.ClusterAlert
import com.edgemesh.llm.model.ClusterNodeState
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.NodeConnectionState
import com.edgemesh.llm.model.PerformanceSample
import com.edgemesh.llm.model.ShardAssignment
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.security.QrCodeEncoder
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin

/**
 * Renders the Primary Device's out-of-band SPAKE2 QR Code + 6-digit PIN + TLS 1.3 cert pin.
 */
@Composable
fun PairingQrCard(
    payload: PairingPayload,
    onCopyPairingUri: () -> Unit,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val uri = remember(payload) { payload.toUriString() }
    val qrMatrix = remember(uri) { QrCodeEncoder.encode(uri) }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(
                        imageVector = Icons.Rounded.Lock,
                        contentDescription = null,
                        tint = tokens.meshGreen,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "Zero-Trust SPAKE2 Pairing",
                        style = MaterialTheme.typography.titleMedium,
                        color = tokens.textPrimary
                    )
                }
                Surface(
                    color = tokens.meshGreenDim,
                    shape = RoundedCornerShape(8.dp)
                ) {
                    Text(
                        text = "TLS 1.3",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.meshGreen,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(16.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                // High-contrast QR box with quiet zone
                Box(
                    modifier = Modifier
                        .size(136.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color.White)
                        .padding(8.dp)
                ) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val cell = size.width / qrMatrix.size
                        for (y in 0 until qrMatrix.size) {
                            for (x in 0 until qrMatrix.size) {
                                if (qrMatrix.isDark(x, y)) {
                                    drawRect(
                                        color = Color(0xFF0F172A),
                                        topLeft = Offset(x * cell, y * cell),
                                        size = Size(cell + 0.5f, cell + 0.5f)
                                    )
                                }
                            }
                        }
                    }
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "6-DIGIT PAIRING PIN",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )
                    Text(
                        text = payload.pin.chunked(3).joinToString(" "),
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 26.sp,
                        letterSpacing = 2.sp,
                        color = tokens.meshGreen
                    )
                    Text(
                        text = "Cluster: ${payload.clusterId}",
                        style = MaterialTheme.typography.labelMedium,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "Host: ${payload.primaryHost}:${payload.controlPort}",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.pipelineCyan
                    )
                    Text(
                        text = "Cert: ${payload.certFingerprintSha256.take(16).chunked(4).joinToString(":")}",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            OutlinedButton(
                onClick = onCopyPairingUri,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp),
                border = BorderStroke(1.dp, tokens.borderStrong),
                shape = RoundedCornerShape(12.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.ContentCopy,
                    contentDescription = null,
                    tint = tokens.pipelineCyan,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    text = "Copy Pairing URI for Supporting Device",
                    color = tokens.textPrimary,
                    style = MaterialTheme.typography.titleSmall
                )
            }
        }
    }
}

/**
 * Proportional Transformer Layer Allocation Bar showing exact layer ranges and RAM vs < 2.8 GB target.
 */
@Composable
fun LayerSplitBar(
    assignments: List<ShardAssignment>,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    if (assignments.isEmpty()) return
    val total = assignments.sumOf { it.layerCount }.coerceAtLeast(1)
    val palette = listOf(tokens.meshGreen, tokens.pipelineCyan, tokens.workerViolet)

    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(28.dp)
                .clip(RoundedCornerShape(8.dp))
                .background(tokens.surfaceElevated),
            horizontalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            assignments.forEachIndexed { idx, a ->
                val weight = (a.layerCount.toFloat() / total).coerceAtLeast(0.08f)
                val barColor = palette[idx % palette.size]
                Box(
                    modifier = Modifier
                        .weight(weight)
                        .fillMaxSize()
                        .background(barColor.copy(alpha = 0.85f)),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = a.layerLabel,
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold,
                        color = Color(0xFF0F172A),
                        maxLines = 1
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            assignments.forEachIndexed { idx, a ->
                val dotColor = palette[idx % palette.size]
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .clip(CircleShape)
                            .background(dotColor)
                    )
                    Text(
                        text = "${if (a.role == DeviceRole.PRIMARY) "Primary" else "W$idx"}: ${a.layerCount}L (${ShardPlanner.formatGb(a.estimatedRamBytes)})",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )
                }
            }
        }
    }
}

/**
 * Star-Ring Hybrid Topology Diagram (system_design.md §1):
 * Draws Star Control Plane (dashed green TLS 1.3 links) + Pipeline Parallelism Data Ring
 * (solid cyan directional arrows highlighting the active activation hop during inference).
 */
@Composable
fun StarRingTopologyCanvas(
    nodes: List<ClusterNodeState>,
    activeHopIndex: Int,
    isGenerating: Boolean,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val activeNodes = nodes.sortedBy { if (it.role == DeviceRole.PRIMARY) 0 else 1 }.take(3)

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Star-Ring Hybrid Topology",
                    style = MaterialTheme.typography.titleMedium,
                    color = tokens.textPrimary
                )
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    LegendPill(color = tokens.meshGreen, label = "Control (TLS)")
                    LegendPill(color = tokens.pipelineCyan, label = "Pipeline Ring")
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(176.dp)
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    if (activeNodes.isEmpty()) return@Canvas
                    val w = size.width
                    val h = size.height
                    val renderCount = minOf(activeNodes.size, 3)
                    val positions = when (renderCount) {
                        1 -> listOf(Offset(w * 0.5f, h * 0.5f))
                        2 -> listOf(Offset(w * 0.25f, h * 0.5f), Offset(w * 0.75f, h * 0.5f))
                        else -> listOf(
                            Offset(w * 0.50f, h * 0.24f), // Primary top
                            Offset(w * 0.80f, h * 0.76f), // Worker 1 bottom-right
                            Offset(w * 0.20f, h * 0.76f)  // Worker 2 bottom-left
                        )
                    }

                    // 1. Star Control Plane (Primary <-> Workers dashed green lines)
                    if (positions.size >= 2) {
                        val primaryPos = positions[0]
                        for (i in 1 until positions.size) {
                            val disconnected = activeNodes[i].connectionState == NodeConnectionState.DISCONNECTED
                            drawLine(
                                color = if (disconnected) tokens.faultRed else tokens.meshGreen.copy(alpha = 0.55f),
                                start = primaryPos,
                                end = positions[i],
                                strokeWidth = 3f,
                                pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 8f), 0f)
                            )
                        }
                    }

                    // 2. Data Plane Pipeline Ring (Primary -> W1 -> W2 -> Primary directional arrows)
                    if (positions.size >= 2) {
                        for (i in positions.indices) {
                            val next = (i + 1) % positions.size
                            val isDisconnected = activeNodes[i].connectionState == NodeConnectionState.DISCONNECTED ||
                                activeNodes[next].connectionState == NodeConnectionState.DISCONNECTED
                            val isActiveHop = isGenerating && activeHopIndex == i
                            val lineColor = when {
                                isDisconnected -> tokens.faultRed.copy(alpha = 0.45f)
                                isActiveHop -> tokens.pipelineCyan
                                else -> tokens.pipelineCyan.copy(alpha = 0.45f)
                            }
                            drawDirectedEdge(
                                start = positions[i],
                                end = positions[next],
                                color = lineColor,
                                strokeWidth = if (isActiveHop) 6.5f else 3.5f,
                                nodeRadius = 32f
                            )
                        }
                    }

                    // 3. Draw nodes
                    positions.forEachIndexed { idx, center ->
                        val node = activeNodes[idx]
                        val disconnected = node.connectionState == NodeConnectionState.DISCONNECTED
                        val isActiveNode = isGenerating && activeHopIndex == idx
                        val ringColor = when {
                            disconnected -> tokens.faultRed
                            node.role == DeviceRole.PRIMARY -> tokens.meshGreen
                            idx == 1 -> tokens.pipelineCyan
                            else -> tokens.workerViolet
                        }
                        if (isActiveNode) {
                            drawCircle(
                                color = ringColor.copy(alpha = 0.25f),
                                radius = 38f,
                                center = center
                            )
                        }
                        drawCircle(
                            color = tokens.background,
                            radius = 28f,
                            center = center
                        )
                        drawCircle(
                            color = ringColor,
                            radius = 28f,
                            center = center,
                            style = Stroke(width = if (isActiveNode) 5f else 3f)
                        )
                    }
                }

                // Overlay clean Compose text labels synced with topology positions
                activeNodes.forEachIndexed { idx, node ->
                    val alignment = when {
                        activeNodes.size == 1 -> Alignment.Center
                        activeNodes.size == 2 && idx == 0 -> Alignment.CenterStart
                        activeNodes.size == 2 -> Alignment.CenterEnd
                        idx == 0 -> Alignment.TopCenter
                        idx == 1 -> Alignment.BottomEnd
                        else -> Alignment.BottomStart
                    }
                    val padModifier = when {
                        activeNodes.size == 2 && idx == 0 -> Modifier.padding(start = 18.dp)
                        activeNodes.size == 2 -> Modifier.padding(end = 18.dp)
                        idx == 0 -> Modifier.padding(top = 4.dp)
                        else -> Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    }
                    Surface(
                        modifier = Modifier
                            .align(alignment)
                            .then(padModifier),
                        color = tokens.surfaceElevated.copy(alpha = 0.92f),
                        shape = RoundedCornerShape(8.dp),
                        border = BorderStroke(
                            1.dp,
                            if (node.connectionState == NodeConnectionState.DISCONNECTED) tokens.faultRed else tokens.borderSubtle
                        )
                    ) {
                        Column(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                text = if (node.role == DeviceRole.PRIMARY) "Primary" else "Worker $idx",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.Bold,
                                color = tokens.textPrimary
                            )
                            Text(
                                text = node.shardAssignment?.layerLabel ?: node.connectionState.name.take(8),
                                style = MaterialTheme.typography.labelSmall,
                                color = if (node.connectionState == NodeConnectionState.DISCONNECTED) {
                                    tokens.faultRed
                                } else tokens.pipelineCyan
                            )
                        }
                    }
                }
            }
        }
    }
}

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawDirectedEdge(
    start: Offset,
    end: Offset,
    color: Color,
    strokeWidth: Float,
    nodeRadius: Float
) {
    val dx = end.x - start.x
    val dy = end.y - start.y
    val dist = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(1f)
    val ux = dx / dist
    val uy = dy / dist
    val p1 = Offset(start.x + ux * nodeRadius, start.y + uy * nodeRadius)
    val p2 = Offset(end.x - ux * nodeRadius, end.y - uy * nodeRadius)

    drawLine(color = color, start = p1, end = p2, strokeWidth = strokeWidth, cap = StrokeCap.Round)

    val angle = atan2(dy.toDouble(), dx.toDouble())
    val arrowLen = 14f
    val a1 = Offset(
        (p2.x - arrowLen * cos(angle - 0.45)).toFloat(),
        (p2.y - arrowLen * sin(angle - 0.45)).toFloat()
    )
    val a2 = Offset(
        (p2.x - arrowLen * cos(angle + 0.45)).toFloat(),
        (p2.y - arrowLen * sin(angle + 0.45)).toFloat()
    )
    drawLine(color = color, start = p2, end = a1, strokeWidth = strokeWidth, cap = StrokeCap.Round)
    drawLine(color = color, start = p2, end = a2, strokeWidth = strokeWidth, cap = StrokeCap.Round)
}

@Composable
private fun LegendPill(color: Color, label: String) {
    val tokens = EdgeMeshThemeTokens.colors
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Box(
            modifier = Modifier
                .size(8.dp)
                .clip(CircleShape)
                .background(color)
        )
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = tokens.textMuted)
    }
}

/**
 * Real-time Tokens/Second Sparkline Chart (FR-12) rendered natively on Compose Canvas.
 */
@Composable
fun TpsSparklineChart(
    samples: List<PerformanceSample>,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val maxTps = (samples.maxOfOrNull { it.tokensPerSecond } ?: 8.0).coerceAtLeast(8.0)
    val latestTps = samples.lastOrNull()?.tokensPerSecond ?: 0.0
    val latestHop = samples.lastOrNull()?.hopLatencyMs ?: 0.0

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text(
                        text = "Generation Throughput (TPS)",
                        style = MaterialTheme.typography.titleMedium,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "Target: 4–8 tok/s • Last hop: ${"%.2f".format(latestHop)} ms",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )
                }
                Text(
                    text = "${"%.1f".format(latestTps)} tok/s",
                    style = MaterialTheme.typography.headlineSmall,
                    fontFamily = FontFamily.Monospace,
                    color = tokens.meshGreen
                )
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(120.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(tokens.background)
                    .padding(10.dp)
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val w = size.width
                    val h = size.height
                    // Target 4-8 tok/s horizontal guide lines
                    val y4 = h * (1f - (4.0 / maxTps).toFloat().coerceIn(0f, 1f))
                    val y8 = h * (1f - (8.0 / maxTps).toFloat().coerceIn(0f, 1f))
                    drawLine(
                        color = tokens.borderSubtle,
                        start = Offset(0f, y4),
                        end = Offset(w, y4),
                        strokeWidth = 1.5f,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f))
                    )
                    drawLine(
                        color = tokens.meshGreen.copy(alpha = 0.35f),
                        start = Offset(0f, y8),
                        end = Offset(w, y8),
                        strokeWidth = 1.5f,
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f))
                    )

                    if (samples.size >= 2) {
                        val path = Path()
                        val stepX = w / (samples.size - 1).coerceAtLeast(1)
                        samples.forEachIndexed { idx, s ->
                            val x = idx * stepX
                            val norm = (s.tokensPerSecond / maxTps).toFloat().coerceIn(0f, 1f)
                            val y = h * (1f - norm)
                            if (idx == 0) path.moveTo(x, y) else path.lineTo(x, y)
                        }
                        drawPath(
                            path = path,
                            color = tokens.meshGreen,
                            style = Stroke(width = 4f, cap = StrokeCap.Round)
                        )
                    }
                }
                if (samples.size < 2) {
                    Text(
                        text = "Send a prompt in Chat to stream live pipeline telemetry",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        modifier = Modifier.align(Alignment.Center)
                    )
                }
            }
        }
    }
}

/**
 * Actionable warning/critical banner for thermal throttling, low battery, and Worker disconnects (FR-13/14/15).
 */
@Composable
fun AlertActionBanner(
    alert: ClusterAlert,
    onActionClick: (ClusterAlert) -> Unit,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val (bg, border, accent, icon) = when (alert.severity) {
        AlertSeverity.CRITICAL -> Quad(tokens.faultRedDim, tokens.faultRed, tokens.faultRed, Icons.Rounded.ErrorOutline)
        AlertSeverity.WARNING -> Quad(tokens.thermalAmberDim, tokens.thermalAmber, tokens.thermalAmber, Icons.Rounded.WarningAmber)
        AlertSeverity.INFO -> Quad(tokens.pipelineCyanDim, tokens.pipelineCyan, tokens.pipelineCyan, Icons.Rounded.Info)
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = bg.copy(alpha = 0.85f)),
        border = BorderStroke(1.dp, border),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.Top, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Icon(
                    imageVector = icon,
                    contentDescription = alert.severity.name,
                    tint = accent,
                    modifier = Modifier.size(20.dp)
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = alert.title,
                        style = MaterialTheme.typography.titleSmall,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = alert.message,
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textPrimary.copy(alpha = 0.88f)
                    )
                }
            }
            if (!alert.actionLabel.isNullOrBlank()) {
                Button(
                    onClick = { onActionClick(alert) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = accent,
                        contentColor = Color(0xFF0F172A)
                    ),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Text(
                        text = alert.actionLabel,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }
    }
}

private data class Quad<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)
