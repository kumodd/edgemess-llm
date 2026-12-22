package com.edgemesh.llm.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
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
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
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
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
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
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Lock,
                        contentDescription = null,
                        tint = tokens.meshGreen,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "Zero-Trust Pairing",
                        style = MaterialTheme.typography.titleMedium,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Surface(
                    color = tokens.meshGreenDim,
                    shape = CircleShape
                ) {
                    Text(
                        text = "TLS 1.3",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.meshGreen,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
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
                        .size(132.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(Color.White)
                        .padding(8.dp)
                ) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val cell = size.width / qrMatrix.size
                        for (y in 0 until qrMatrix.size) {
                            for (x in 0 until qrMatrix.size) {
                                if (qrMatrix.isDark(x, y)) {
                                    drawRect(
                                        color = Color(0xFF0D0D0D),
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
                    verticalArrangement = Arrangement.spacedBy(5.dp)
                ) {
                    Text(
                        text = "PAIRING PIN",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )
                    Text(
                        text = payload.pin.chunked(3).joinToString(" "),
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 26.sp,
                        letterSpacing = 2.sp,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "Cluster: ${payload.clusterId}",
                        style = MaterialTheme.typography.labelMedium,
                        color = tokens.textSecondary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = "${payload.primaryHost}:${payload.controlPort}",
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                        color = tokens.textMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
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
                    .heightIn(min = 44.dp),
                border = BorderStroke(0.5.dp, tokens.borderStrong),
                shape = RoundedCornerShape(12.dp),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.ContentCopy,
                    contentDescription = null,
                    tint = tokens.textPrimary,
                    modifier = Modifier.size(16.dp)
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    text = "Copy Pairing URI",
                    color = tokens.textPrimary,
                    style = MaterialTheme.typography.labelLarge,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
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
    val palette = listOf(
        tokens.meshGreen,
        tokens.pipelineCyan,
        tokens.workerViolet,
        tokens.thermalAmber,
        Color(0xFF38BDF8),
        Color(0xFFA3E635)
    )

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
                val weight = (a.layerCount.toFloat() / total).coerceAtLeast(0.05f)
                val barColor = palette[idx % palette.size]
                Box(
                    modifier = Modifier
                        .weight(weight)
                        .fillMaxSize()
                        .background(barColor.copy(alpha = 0.88f)),
                    contentAlignment = Alignment.Center
                ) {
                    if (assignments.size <= 6 || weight >= 0.11f) {
                        Text(
                            text = if (assignments.size <= 5) a.layerLabel else "${a.layerCount}L",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold,
                            color = Color.White,
                            maxLines = 1
                        )
                    }
                }
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            assignments.forEachIndexed { idx, a ->
                val dotColor = palette[idx % palette.size]
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .clip(CircleShape)
                            .background(dotColor)
                    )
                    Text(
                        text = "${if (a.role == DeviceRole.PRIMARY) "Primary" else "W$idx"} (${a.layerLabel}): ${a.layerCount}L • ${ShardPlanner.formatGb(a.estimatedRamBytes)}",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

/**
 * Dynamic N-Node Star-Ring Hybrid Topology Diagram:
 * Draws Star Control Plane (dashed green TLS 1.3 links) + Pipeline Parallelism Data Ring
 * (solid cyan directional arrows highlighting the active activation hop) across `1..15+` phones.
 */
@Composable
fun StarRingTopologyCanvas(
    nodes: List<ClusterNodeState>,
    activeHopIndex: Int,
    isGenerating: Boolean,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val ringNodes = remember(nodes) {
        nodes.filter { it.role == DeviceRole.PRIMARY || it.isActiveParticipant || !it.isOnline }
            .sortedWith(
                compareBy<ClusterNodeState> { if (it.role == DeviceRole.PRIMARY) 0 else 1 }
                    .thenBy { it.shardAssignment?.startLayer ?: Int.MAX_VALUE }
                    .thenBy { it.nodeId }
            )
    }
    val idleCount = remember(nodes) { nodes.count { it.isIdleStandby } }
    val ringPalette = listOf(
        tokens.meshGreen,
        tokens.pipelineCyan,
        tokens.workerViolet,
        tokens.thermalAmber,
        Color(0xFF38BDF8),
        Color(0xFFA3E635)
    )

    val canvasHeight = when {
        ringNodes.size <= 4 -> 192.dp
        ringNodes.size <= 8 -> 236.dp
        else -> 268.dp
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Cluster Topology (${ringNodes.size} Active)",
                        style = MaterialTheme.typography.titleMedium,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    if (idleCount > 0) {
                        Text(
                            text = "+$idleCount standby phone(s)",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    LegendPill(color = tokens.meshGreen, label = "Control")
                    LegendPill(color = tokens.pipelineCyan, label = "Ring")
                }
            }

            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(canvasHeight)
            ) {
                val density = LocalDensity.current
                val widthPx = with(density) { maxWidth.toPx() }
                val heightPx = with(density) { maxHeight.toPx() }
                val n = ringNodes.size

                val nodeRadiusPx = when {
                    n <= 4 -> 24f
                    n <= 8 -> 18f
                    else -> 14f
                }

                val positions = remember(n, widthPx, heightPx) {
                    when (n) {
                        0 -> emptyList()
                        1 -> listOf(Offset(widthPx * 0.5f, heightPx * 0.5f))
                        2 -> listOf(Offset(widthPx * 0.25f, heightPx * 0.5f), Offset(widthPx * 0.75f, heightPx * 0.5f))
                        else -> {
                            val cx = widthPx * 0.5f
                            val cy = heightPx * 0.51f
                            val rx = (widthPx * 0.37f).coerceAtLeast(48f)
                            val ry = (heightPx * 0.36f).coerceAtLeast(42f)
                            List(n) { idx ->
                                val theta = -PI / 2.0 + (2.0 * PI * idx.toDouble()) / n.toDouble()
                                Offset(
                                    x = (cx + rx * cos(theta)).toFloat(),
                                    y = (cy + ry * sin(theta)).toFloat()
                                )
                            }
                        }
                    }
                }

                Canvas(modifier = Modifier.fillMaxSize()) {
                    if (positions.isEmpty()) return@Canvas

                    // 1. Star Control Plane (Primary <-> Workers dashed green lines)
                    if (positions.size >= 2) {
                        val primaryPos = positions[0]
                        for (i in 1 until positions.size) {
                            val disconnected = !ringNodes[i].isOnline
                            drawLine(
                                color = if (disconnected) tokens.faultRed else tokens.meshGreen.copy(alpha = 0.45f),
                                start = primaryPos,
                                end = positions[i],
                                strokeWidth = if (n <= 6) 2.8f else 2f,
                                pathEffect = PathEffect.dashPathEffect(floatArrayOf(9f, 7f), 0f)
                            )
                        }
                    }

                    // 2. Data Plane Pipeline Ring (Primary -> W1 -> ... -> Wk -> Primary directional arrows)
                    if (positions.size >= 2) {
                        for (i in positions.indices) {
                            val next = (i + 1) % positions.size
                            val isDisconnected = !ringNodes[i].isOnline || !ringNodes[next].isOnline
                            val isActiveHop = isGenerating && activeHopIndex == i
                            val lineColor = when {
                                isDisconnected -> tokens.faultRed.copy(alpha = 0.45f)
                                isActiveHop -> tokens.pipelineCyan
                                else -> tokens.pipelineCyan.copy(alpha = 0.48f)
                            }
                            drawDirectedEdge(
                                start = positions[i],
                                end = positions[next],
                                color = lineColor,
                                strokeWidth = if (isActiveHop) 6f else if (n <= 6) 3.4f else 2.4f,
                                nodeRadius = nodeRadiusPx + 5f
                            )
                        }
                    }

                    // 3. Draw nodes
                    positions.forEachIndexed { idx, center ->
                        val node = ringNodes[idx]
                        val disconnected = !node.isOnline
                        val isActiveNode = isGenerating && activeHopIndex == idx
                        val ringColor = when {
                            disconnected -> tokens.faultRed
                            node.role == DeviceRole.PRIMARY -> tokens.meshGreen
                            else -> ringPalette[(idx % (ringPalette.size - 1)) + 1]
                        }
                        if (isActiveNode) {
                            drawCircle(
                                color = ringColor.copy(alpha = 0.25f),
                                radius = nodeRadiusPx + 9f,
                                center = center
                            )
                        }
                        drawCircle(
                            color = tokens.background,
                            radius = nodeRadiusPx,
                            center = center
                        )
                        drawCircle(
                            color = ringColor,
                            radius = nodeRadiusPx,
                            center = center,
                            style = Stroke(width = if (isActiveNode) 4.5f else 2.8f)
                        )
                    }
                }

                // Dynamic polar-positioned node labels supporting 1..15+ nodes cleanly
                val badgeWidthDp = when {
                    n <= 4 -> 82.dp
                    n <= 8 -> 66.dp
                    else -> 54.dp
                }
                val badgeHeightDp = if (n <= 8) 36.dp else 28.dp
                val halfBadgeW = with(density) { (badgeWidthDp / 2).toPx() }
                val halfBadgeH = with(density) { (badgeHeightDp / 2).toPx() }

                positions.forEachIndexed { idx, pos ->
                    val node = ringNodes[idx]
                    val offsetX = (pos.x - halfBadgeW).coerceIn(0f, (widthPx - halfBadgeW * 2).coerceAtLeast(0f))
                    val offsetY = (pos.y - halfBadgeH).coerceIn(0f, (heightPx - halfBadgeH * 2).coerceAtLeast(0f))
                    Surface(
                        modifier = Modifier
                            .offset { IntOffset(offsetX.roundToInt(), offsetY.roundToInt()) }
                            .width(badgeWidthDp),
                        color = tokens.surfaceElevated.copy(alpha = 0.92f),
                        shape = RoundedCornerShape(7.dp),
                        border = BorderStroke(
                            1.dp,
                            if (!node.isOnline) tokens.faultRed else tokens.borderSubtle
                        )
                    ) {
                        Column(
                            modifier = Modifier.padding(horizontal = 4.dp, vertical = 2.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                text = when {
                                    node.role == DeviceRole.PRIMARY -> if (n <= 6) "Primary" else "P0"
                                    n <= 5 -> "Worker $idx"
                                    else -> "W$idx"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                fontSize = if (n <= 6) 10.sp else 9.sp,
                                fontWeight = FontWeight.Bold,
                                color = tokens.textPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Text(
                                text = node.shardAssignment?.layerLabel ?: node.connectionState.name.take(5),
                                style = MaterialTheme.typography.labelSmall,
                                fontSize = if (n <= 6) 9.sp else 8.sp,
                                color = if (!node.isOnline) tokens.faultRed else tokens.pipelineCyan,
                                maxLines = 1,
                                overflow = TextOverflow.Clip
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
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Generation Throughput",
                        style = MaterialTheme.typography.titleMedium,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = "Target: 4–8 tok/s · Last hop: ${"%.2f".format(latestHop)} ms",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Text(
                    text = "${"%.1f".format(latestTps)} tok/s",
                    style = MaterialTheme.typography.headlineSmall,
                    fontFamily = FontFamily.Monospace,
                    color = tokens.meshGreen,
                    maxLines = 1,
                    softWrap = false
                )
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(120.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(tokens.surfaceChrome)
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

@Composable
fun CollapsibleAlertStrip(
    alerts: List<ClusterAlert>,
    onActionClick: (ClusterAlert) -> Unit,
    onDismiss: ((ClusterAlert) -> Unit)? = null,
    compactMode: Boolean = false,
    modifier: Modifier = Modifier
) {
    if (alerts.isEmpty()) return
    val tokens = EdgeMeshThemeTokens.colors
    var expanded by remember(alerts.size) { mutableStateOf(false) }

    val sorted = remember(alerts) {
        alerts.sortedByDescending {
            when (it.severity) {
                AlertSeverity.CRITICAL -> 2
                AlertSeverity.WARNING -> 1
                AlertSeverity.INFO -> 0
            }
        }
    }
    val visibleAlerts = if (expanded || sorted.size == 1) sorted else sorted.take(1)
    val hiddenCount = sorted.size - visibleAlerts.size

    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        visibleAlerts.forEach { alert ->
            AlertActionBanner(
                alert = alert,
                onActionClick = onActionClick,
                onDismiss = onDismiss,
                compact = compactMode
            )
        }
        if (hiddenCount > 0 || (expanded && sorted.size > 1)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End
            ) {
                TextButton(
                    onClick = { expanded = !expanded },
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 2.dp),
                    modifier = Modifier.heightIn(min = 28.dp)
                ) {
                    Text(
                        text = if (expanded) "Show fewer" else "$hiddenCount more notice${if (hiddenCount == 1) "" else "s"}",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textSecondary
                    )
                    Icon(
                        imageVector = if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                        contentDescription = null,
                        tint = tokens.textSecondary,
                        modifier = Modifier.size(16.dp)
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
    onDismiss: ((ClusterAlert) -> Unit)? = null,
    compact: Boolean = false,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val (bg, border, accent, icon) = when (alert.severity) {
        AlertSeverity.CRITICAL -> Quad(tokens.faultRedDim, tokens.faultRed, tokens.faultRed, Icons.Rounded.ErrorOutline)
        AlertSeverity.WARNING -> Quad(tokens.thermalAmberDim, tokens.thermalAmber, tokens.thermalAmber, Icons.Rounded.WarningAmber)
        AlertSeverity.INFO -> Quad(tokens.surfaceElevated, tokens.borderStrong, tokens.textSecondary, Icons.Rounded.Info)
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = bg.copy(alpha = if (alert.severity == AlertSeverity.INFO) 0.95f else 0.78f)),
        border = BorderStroke(0.5.dp, border.copy(alpha = 0.45f)),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = if (compact) 8.dp else 10.dp),
            verticalArrangement = Arrangement.spacedBy(if (compact) 4.dp else 6.dp)
        ) {
            Row(verticalAlignment = Alignment.Top, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(
                    imageVector = icon,
                    contentDescription = alert.severity.name,
                    tint = accent,
                    modifier = Modifier
                        .padding(top = 1.dp)
                        .size(if (compact) 16.dp else 18.dp)
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = alert.title,
                        style = if (compact) MaterialTheme.typography.labelLarge else MaterialTheme.typography.titleSmall,
                        color = tokens.textPrimary,
                        maxLines = if (compact) 1 else 2,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = alert.message,
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textPrimary.copy(alpha = 0.85f),
                        maxLines = if (compact) 2 else 4,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                if (alert.dismissible && onDismiss != null) {
                    IconButton(
                        onClick = { onDismiss(alert) },
                        modifier = Modifier.size(24.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = "Dismiss notice",
                            tint = tokens.textMuted,
                            modifier = Modifier.size(16.dp)
                        )
                    }
                }
            }
            if (!alert.actionLabel.isNullOrBlank()) {
                val actionBg = if (alert.severity == AlertSeverity.INFO) tokens.primaryAction else accent
                val actionFg = if (alert.severity == AlertSeverity.INFO) tokens.onPrimaryAction else Color.White
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End
                ) {
                    Button(
                        onClick = { onActionClick(alert) },
                        modifier = Modifier.heightIn(min = 34.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = actionBg,
                            contentColor = actionFg
                        ),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        Text(
                            text = alert.actionLabel,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}

private data class Quad<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)
