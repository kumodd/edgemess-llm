package com.edgemesh.llm.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Smartphone
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.ClusterFeasibilityStatus
import com.edgemesh.llm.cluster.ClusterResourceOverview
import com.edgemesh.llm.cluster.DeviceFitStatus
import com.edgemesh.llm.cluster.DeviceResourcePreview
import com.edgemesh.llm.cluster.EpExecutionMode
import com.edgemesh.llm.cluster.EpPlacementManifest
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.DeviceRole
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens

/**
 * Hero readiness card comparing Selected Model Requirements (Weights + KV Cache + Overhead)
 * against Per-Device-Verified Cluster Safe Capacity, with Sufficient / Limited / Insufficient status.
 */
@Composable
fun ClusterFeasibilityHeroCard(
    overview: ClusterResourceOverview,
    selectedModel: GgufModelMetadata?,
    onDownloadModel: () -> Unit,
    hasActiveDownload: Boolean,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val req = overview.modelRequirements

    val (accent, dimBg, statusLabel, statusIcon) = when (overview.status) {
        ClusterFeasibilityStatus.SUFFICIENT -> Quadruple(
            tokens.meshGreen,
            tokens.meshGreenDim,
            "SUFFICIENT",
            Icons.Rounded.CheckCircle
        )
        ClusterFeasibilityStatus.LIMITED -> Quadruple(
            tokens.thermalAmber,
            tokens.thermalAmberDim,
            "LIMITED",
            Icons.Rounded.WarningAmber
        )
        ClusterFeasibilityStatus.INSUFFICIENT -> Quadruple(
            tokens.faultRed,
            tokens.faultRedDim,
            "INSUFFICIENT",
            Icons.Rounded.ErrorOutline
        )
    }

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
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = selectedModel?.modelName ?: "No Model Selected",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    if (selectedModel != null) {
                        val fileStatus = if (selectedModel.isDownloaded) "Ready Offline" else "Cloud Download"
                        val epTag = if (selectedModel.isMoeModel) {
                            " · PP+EP (${selectedModel.expertCount}E Top-${selectedModel.expertUsedCount})"
                        } else ""
                        Text(
                            text = "${selectedModel.parameterLabel} · ${selectedModel.quantizationLabel} · ${selectedModel.layerCount}L$epTag · $fileStatus",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (selectedModel.isMoeModel) tokens.pipelineCyan else tokens.textMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                Surface(
                    color = dimBg,
                    shape = CircleShape
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp)
                    ) {
                        Icon(statusIcon, contentDescription = null, tint = accent, modifier = Modifier.size(14.dp))
                        Text(
                            text = statusLabel,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = accent,
                            softWrap = false
                        )
                    }
                }
            }

            if (req != null) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(IntrinsicSize.Min),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    // Left: Selected Model RAM Requirements
                    Surface(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight(),
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Text(
                                text = "MODEL NEEDS",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted
                            )
                            Text(
                                text = ShardPlanner.formatGb(req.totalRequiredBytes),
                                style = MaterialTheme.typography.titleMedium,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Bold,
                                color = tokens.textPrimary
                            )
                            MetricLine("Weights", ShardPlanner.formatGb(req.weightsBytes), tokens.textSecondary)
                            MetricLine(
                                "KV (${req.effectiveContextTokens})",
                                ShardPlanner.formatGb(req.kvCacheBytes),
                                if (req.contextWasReduced) tokens.thermalAmber else tokens.textSecondary
                            )
                            MetricLine("Overhead", ShardPlanner.formatGb(req.inferenceOverheadBytes), tokens.textSecondary)
                        }
                    }

                    // Right: Effective Cluster Capacity
                    Surface(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight(),
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Text(
                                text = "SAFE CAPACITY",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted
                            )
                            val capacityReadout = if (
                                overview.status == ClusterFeasibilityStatus.INSUFFICIENT &&
                                overview.bottleneckDeviceNames.isNotEmpty() &&
                                overview.allocatableLayerCapacity >= req.layerCount
                            ) {
                                "Cap Exceeded"
                            } else {
                                "${overview.allocatableLayerCapacity} / ${req.layerCount} L"
                            }
                            Text(
                                text = capacityReadout,
                                style = MaterialTheme.typography.titleMedium,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Bold,
                                color = accent,
                                maxLines = 1,
                                softWrap = false
                            )
                            MetricLine("Safe Cap", ShardPlanner.formatGb(overview.activeSafeBudgetBytes), tokens.meshGreen)
                            MetricLine("Raw Free", ShardPlanner.formatGb(overview.cumulativeAvailableRamBytes), tokens.textSecondary)
                            MetricLine(
                                "Phones",
                                "${overview.activeDeviceCount} active" + if (overview.standbyDeviceCount > 0) " · ${overview.standbyDeviceCount} idle" else "",
                                tokens.textSecondary
                            )
                        }
                    }
                }
            }

            // Verdict Banner
            Surface(
                color = dimBg.copy(alpha = 0.65f),
                shape = RoundedCornerShape(12.dp)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Text(
                        text = overview.headline,
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.SemiBold,
                        color = accent
                    )
                    Text(
                        text = overview.explanation,
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textPrimary
                    )
                }
            }

            if (selectedModel != null && !selectedModel.isDownloaded && selectedModel.downloadUrl.isNotBlank() && !hasActiveDownload) {
                Button(
                    onClick = onDownloadModel,
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 42.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = tokens.primaryAction,
                        contentColor = tokens.onPrimaryAction
                    ),
                    shape = RoundedCornerShape(22.dp),
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp)
                ) {
                    Icon(Icons.Rounded.CloudDownload, contentDescription = null, modifier = Modifier.size(17.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "Download Weights (${ShardPlanner.formatGb(selectedModel.downloadSizeBytes)})",
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

/**
 * Displays live cumulative RAM across all connected phones (Total, Used, Available, Safe LLM Budget)
 * alongside individual per-device memory bars.
 */
@Composable
fun ClusterMemoryOverviewCard(
    overview: ClusterResourceOverview,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val total = overview.cumulativeTotalRamBytes.coerceAtLeast(1L)
    val usedFrac = (overview.cumulativeUsedRamBytes.toFloat() / total.toFloat()).coerceIn(0f, 1f)
    val safeFrac = (overview.activeSafeBudgetBytes.toFloat() / total.toFloat()).coerceIn(0f, 1f - usedFrac)
    val reserveFrac = (1f - usedFrac - safeFrac).coerceAtLeast(0f)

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
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                ) {
                    Icon(Icons.Rounded.Memory, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(18.dp))
                    Text(
                        text = "Cluster Memory Pool",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Text(
                    text = "${overview.onlineDeviceCount} Connected",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textSecondary,
                    softWrap = false
                )
            }

            // Segmented Cumulative RAM Bar: Used | Safe LLM Budget | OS Headroom Reserve
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(10.dp)
                    .clip(RoundedCornerShape(6.dp))
                    .background(tokens.surfaceElevated)
            ) {
                if (usedFrac > 0.005f) {
                    Box(
                        modifier = Modifier
                            .weight(usedFrac.coerceAtLeast(0.01f))
                            .fillMaxHeight()
                            .background(tokens.borderStrong)
                    )
                }
                if (safeFrac > 0.005f) {
                    Box(
                        modifier = Modifier
                            .weight(safeFrac.coerceAtLeast(0.01f))
                            .fillMaxHeight()
                            .background(tokens.meshGreen)
                    )
                }
                if (reserveFrac > 0.005f) {
                    Box(
                        modifier = Modifier
                            .weight(reserveFrac.coerceAtLeast(0.01f))
                            .fillMaxHeight()
                            .background(tokens.thermalAmber.copy(alpha = 0.55f))
                    )
                }
            }

            // Cumulative Total / Used / Available Stats
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                MemoryPoolChip("Total RAM", ShardPlanner.formatGb(overview.cumulativeTotalRamBytes), tokens.textPrimary, Modifier.weight(1f))
                MemoryPoolChip("Used RAM", ShardPlanner.formatGb(overview.cumulativeUsedRamBytes), tokens.textSecondary, Modifier.weight(1f))
                MemoryPoolChip("Available", ShardPlanner.formatGb(overview.cumulativeAvailableRamBytes), tokens.textPrimary, Modifier.weight(1f))
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Safe for LLM: ${ShardPlanner.formatGb(overview.activeSafeBudgetBytes)}",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.meshGreen,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = "OS / Idle: ${ShardPlanner.formatGb(overview.osReservedRamBytes)}",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textMuted,
                    maxLines = 1,
                    softWrap = false
                )
            }

            if (overview.devicePreviews.isNotEmpty()) {
                HorizontalDivider(color = tokens.borderSubtle)
                Text(
                    text = "PER-DEVICE RAM BREAKDOWN",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textMuted
                )
                overview.devicePreviews.forEach { dev ->
                    DeviceMemoryRow(dev)
                }
            }
        }
    }
}

@Composable
private fun DeviceMemoryRow(dev: DeviceResourcePreview) {
    val tokens = EdgeMeshThemeTokens.colors
    val total = dev.totalRamBytes.coerceAtLeast(1L).toFloat()
    val usedFrac = (dev.usedRamBytes.toFloat() / total).coerceIn(0f, 1f)
    val plannedFrac = if (dev.isActive && dev.estimatedAllocationBytes > 0L) {
        (dev.estimatedAllocationBytes.toFloat() / total).coerceIn(0f, (1f - usedFrac).coerceAtLeast(0f))
    } else 0f

    val statusColor = when (dev.fitStatus) {
        DeviceFitStatus.COMFORTABLE -> tokens.meshGreen
        DeviceFitStatus.TIGHT -> tokens.thermalAmber
        DeviceFitStatus.OVER_LIMIT -> tokens.faultRed
        DeviceFitStatus.STANDBY -> tokens.workerViolet
        DeviceFitStatus.OFFLINE -> tokens.textMuted
    }

    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                modifier = Modifier.weight(1f).padding(end = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Icon(Icons.Rounded.Smartphone, contentDescription = null, tint = statusColor, modifier = Modifier.size(14.dp))
                Text(
                    text = "${dev.deviceName} (${if (dev.role == DeviceRole.PRIMARY) "Primary" else "Worker"})",
                    style = MaterialTheme.typography.labelMedium,
                    color = tokens.textPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Text(
                text = "${ShardPlanner.formatGb(dev.availableRamBytes)} free / ${ShardPlanner.formatGb(dev.totalRamBytes)}",
                style = MaterialTheme.typography.labelSmall,
                color = statusColor
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(tokens.surfaceElevated)
        ) {
            if (usedFrac > 0.005f) {
                Box(
                    modifier = Modifier
                        .weight(usedFrac.coerceAtLeast(0.01f))
                        .fillMaxHeight()
                        .background(tokens.borderStrong)
                )
            }
            if (plannedFrac > 0.005f) {
                Box(
                    modifier = Modifier
                        .weight(plannedFrac.coerceAtLeast(0.01f))
                        .fillMaxHeight()
                        .background(statusColor)
                )
            }
            val rem = (1f - usedFrac - plannedFrac).coerceAtLeast(0f)
            if (rem > 0.005f) {
                Spacer(modifier = Modifier.weight(rem.coerceAtLeast(0.01f)))
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Used ${ShardPlanner.formatGb(dev.usedRamBytes)} · Cap ${ShardPlanner.formatGb(dev.safeBudgetBytes)}",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            if (dev.isActive && dev.estimatedAllocationBytes > 0L) {
                Text(
                    text = "Plan ~${ShardPlanner.formatGb(dev.estimatedAllocationBytes)}",
                    style = MaterialTheme.typography.labelSmall,
                    color = statusColor,
                    maxLines = 1,
                    softWrap = false
                )
            } else {
                Text(
                    text = dev.statusDetail,
                    style = MaterialTheme.typography.labelSmall,
                    color = statusColor,
                    maxLines = 1,
                    softWrap = false
                )
            }
        }
    }
}

/**
 * Preview of exact transformer layer distribution across phones with per-device RAM fit indicators.
 */
@Composable
fun LayerDistributionPreviewCard(
    overview: ClusterResourceOverview,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val plan = overview.plan
    val req = overview.modelRequirements
    val palette = listOf(
        tokens.meshGreen,
        tokens.pipelineCyan,
        tokens.workerViolet,
        tokens.thermalAmber,
        Color(0xFF38BDF8),
        Color(0xFFA3E635)
    )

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
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                ) {
                    Icon(Icons.Rounded.Layers, contentDescription = null, tint = tokens.textSecondary, modifier = Modifier.size(18.dp))
                    Text(
                        text = "Layer Distribution",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                if (req != null) {
                    Surface(
                        color = if (req.contextWasReduced) tokens.thermalAmberDim else tokens.surfaceElevated,
                        shape = CircleShape
                    ) {
                        Text(
                            text = "Q8_0 · ${req.effectiveContextTokens} ctx",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (req.contextWasReduced) tokens.thermalAmber else tokens.textSecondary,
                            softWrap = false,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
                        )
                    }
                }
            }

            if (plan != null && plan.assignments.isNotEmpty()) {
                LayerSplitBar(assignments = plan.assignments)

                val activePreviews = overview.devicePreviews.filter {
                    it.isActive && (it.assignedLayerCount > 0 || it.includesEmbeddingAndHead)
                }
                activePreviews.forEachIndexed { idx, dev ->
                    val swatch = palette[idx % palette.size]
                    val fitColor = when (dev.fitStatus) {
                        DeviceFitStatus.COMFORTABLE -> tokens.meshGreen
                        DeviceFitStatus.TIGHT -> tokens.thermalAmber
                        DeviceFitStatus.OVER_LIMIT -> tokens.faultRed
                        else -> tokens.textMuted
                    }
                    val fitLabel = when (dev.fitStatus) {
                        DeviceFitStatus.COMFORTABLE -> "OK"
                        DeviceFitStatus.TIGHT -> "TIGHT"
                        DeviceFitStatus.OVER_LIMIT -> "OVER CAP"
                        DeviceFitStatus.STANDBY -> "IDLE"
                        DeviceFitStatus.OFFLINE -> "OFFLINE"
                    }

                    Surface(
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(
                            1.dp,
                            if (dev.fitStatus == DeviceFitStatus.OVER_LIMIT) tokens.faultRed.copy(alpha = 0.65f) else Color.Transparent
                        )
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Row(
                                    modifier = Modifier.weight(1f).padding(end = 6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                                ) {
                                    Box(modifier = Modifier.size(10.dp).clip(CircleShape).background(swatch))
                                    Text(
                                        text = dev.deviceName,
                                        style = MaterialTheme.typography.titleSmall,
                                        color = tokens.textPrimary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        modifier = Modifier.weight(1f, fill = false)
                                    )
                                    if (dev.includesEmbeddingAndHead) {
                                        Surface(color = tokens.meshGreenDim, shape = RoundedCornerShape(6.dp)) {
                                            Text(
                                                text = "Embed+Head",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = tokens.meshGreen,
                                                maxLines = 1,
                                                softWrap = false,
                                                modifier = Modifier.padding(horizontal = 5.dp, vertical = 1.dp)
                                            )
                                        }
                                    }
                                }

                                Surface(
                                    color = fitColor.copy(alpha = 0.16f),
                                    shape = RoundedCornerShape(6.dp)
                                ) {
                                    Text(
                                        text = fitLabel,
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.Bold,
                                        color = fitColor,
                                        maxLines = 1,
                                        softWrap = false,
                                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                    )
                                }
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = if (dev.assignedLayerCount <= 0) {
                                        "Embed + Head only"
                                    } else {
                                        "L${dev.assignedStartLayer}–L${dev.assignedEndLayer} (${dev.assignedLayerCount}L)"
                                    },
                                    style = MaterialTheme.typography.labelMedium,
                                    color = tokens.textSecondary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f)
                                )
                                Text(
                                    text = "${ShardPlanner.formatGb(dev.estimatedAllocationBytes)} / ${ShardPlanner.formatGb(dev.safeBudgetBytes)} safe",
                                    style = MaterialTheme.typography.labelMedium,
                                    fontFamily = FontFamily.Monospace,
                                    color = fitColor,
                                    maxLines = 1,
                                    softWrap = false
                                )
                            }

                            LinearProgressIndicator(
                                progress = { dev.utilizationOfSafeBudget.coerceIn(0f, 1f) },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(5.dp)
                                    .clip(RoundedCornerShape(4.dp)),
                                color = fitColor,
                                trackColor = tokens.surfaceCard
                            )

                            Text(
                                text = "Weights ${ShardPlanner.formatGb(dev.estimatedWeightsBytes)} • KV ${ShardPlanner.formatGb(dev.estimatedKvBytes)} • Overhead ${ShardPlanner.formatGb(dev.estimatedOverheadBytes)} (${dev.statusDetail})",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            } else {
                Text(
                    text = "Select a model and at least one phone to preview layer allocation.",
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textMuted
                )
            }
        }
    }
}

@Composable
private fun MetricLine(label: String, value: String, valueColor: Color) {
    val tokens = EdgeMeshThemeTokens.colors
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = tokens.textMuted,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f).padding(end = 4.dp)
        )
        Text(
            text = value,
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
            color = valueColor,
            maxLines = 1
        )
    }
}

@Composable
private fun MemoryPoolChip(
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
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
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
                maxLines = 1
            )
        }
    }
}

private data class Quadruple<A, B, C, D>(
    val first: A,
    val second: B,
    val third: C,
    val fourth: D
)

/**
 * Displays Hybrid Pipeline Parallelism + Expert Parallelism (PP + EP) status and per-device
 * MoE expert sharding preview directly on Cluster Setup.
 */
@Composable
fun ExpertParallelismPreviewCard(
    selectedModel: GgufModelMetadata?,
    epManifest: EpPlacementManifest?,
    onBrowseMoeModels: () -> Unit,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val isMoe = selectedModel?.isMoeModel == true && epManifest != null

    val (badgeText, badgeColor, badgeBg) = when {
        !isMoe -> Triple("Dense · PP Only", tokens.textSecondary, tokens.surfaceElevated)
        !epManifest!!.fitsInClusterRam -> Triple("OVER CAP", tokens.faultRed, tokens.faultRedDim)
        epManifest.mode == EpExecutionMode.ADAPTIVE -> Triple("ADAPTIVE EP", tokens.pipelineCyan, tokens.pipelineCyan.copy(alpha = 0.16f))
        epManifest.mode == EpExecutionMode.LOCAL_ONLY -> Triple("LOCAL EP", tokens.meshGreen, tokens.meshGreenDim)
        else -> Triple("PP + EP READY", tokens.meshGreen, tokens.meshGreenDim)
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(
            0.5.dp,
            if (isMoe && epManifest!!.fitsInClusterRam) tokens.pipelineCyan.copy(alpha = 0.45f)
            else if (isMoe) tokens.faultRed.copy(alpha = 0.55f)
            else tokens.borderSubtle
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
                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                ) {
                    Icon(
                        Icons.Rounded.Memory,
                        contentDescription = null,
                        tint = if (isMoe) tokens.pipelineCyan else tokens.textSecondary,
                        modifier = Modifier.size(18.dp)
                    )
                    Text(
                        text = "Expert Parallelism (PP + EP)",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Surface(color = badgeBg, shape = CircleShape) {
                    Text(
                        text = badgeText,
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = badgeColor,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
                    )
                }
            }

            if (isMoe && epManifest != null && selectedModel != null) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    MemoryPoolChip(
                        label = "EXPERTS",
                        value = "${epManifest.nExperts}",
                        valueColor = tokens.pipelineCyan,
                        modifier = Modifier.weight(1f)
                    )
                    MemoryPoolChip(
                        label = "ACTIVE",
                        value = "Top-${epManifest.nExpertUsed}",
                        valueColor = tokens.meshGreen,
                        modifier = Modifier.weight(1f)
                    )
                    MemoryPoolChip(
                        label = "SHARED",
                        value = if (selectedModel.hasSharedExpert) "Yes" else "No",
                        valueColor = tokens.textPrimary,
                        modifier = Modifier.weight(1f)
                    )
                    MemoryPoolChip(
                        label = "FULL DUP",
                        value = "0%",
                        valueColor = tokens.meshGreen,
                        modifier = Modifier.weight(1f)
                    )
                }

                epManifest.deviceBudgets.forEach { b ->
                    val avgPrimaryPerLayer = (b.assignedPrimaryExpertsTotal / epManifest.nLayers.coerceAtLeast(1))
                    val util = if (b.safeRamBudgetBytes > 0L) {
                        (b.totalPlannedBytes.toFloat() / b.safeRamBudgetBytes.toFloat()).coerceIn(0f, 1f)
                    } else 1f
                    val devColor = when {
                        b.totalPlannedBytes > b.safeRamBudgetBytes -> tokens.faultRed
                        util >= 0.90f -> tokens.thermalAmber
                        else -> tokens.meshGreen
                    }
                    Surface(
                        color = tokens.surfaceElevated,
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Column(
                            modifier = Modifier.fillMaxWidth().padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = b.deviceName,
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.SemiBold,
                                    color = tokens.textPrimary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f)
                                )
                                Text(
                                    text = "$avgPrimaryPerLayer/${epManifest.nExperts} exp/L" +
                                        if (b.assignedReplicaExpertsTotal > 0) " · +${b.assignedReplicaExpertsTotal} rep" else "",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    color = tokens.pipelineCyan,
                                    softWrap = false
                                )
                            }
                            LinearProgressIndicator(
                                progress = { util },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(5.dp)
                                    .clip(RoundedCornerShape(4.dp)),
                                color = devColor,
                                trackColor = tokens.surfaceCard
                            )
                            Text(
                                text = "Experts ${ShardPlanner.formatGb(b.assignedExpertBytes)} • Total ${ShardPlanner.formatGb(b.totalPlannedBytes)} / ${ShardPlanner.formatGb(b.safeRamBudgetBytes)} safe",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = devColor,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }

                Surface(
                    color = badgeBg.copy(alpha = 0.65f),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Text(
                        text = epManifest.constraintReport,
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textPrimary,
                        modifier = Modifier.fillMaxWidth().padding(10.dp)
                    )
                }
            } else {
                Text(
                    text = "Current model is dense (Pipeline Parallelism only). Select a MoE model to enable distributed Expert Parallelism.",
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textSecondary
                )
                OutlinedButton(
                    onClick = onBrowseMoeModels,
                    modifier = Modifier.fillMaxWidth().heightIn(min = 40.dp),
                    border = BorderStroke(0.5.dp, tokens.pipelineCyan.copy(alpha = 0.6f)),
                    shape = RoundedCornerShape(12.dp)
                ) {
                    Text(
                        text = "Browse MoE (PP+EP) Models",
                        style = MaterialTheme.typography.labelLarge,
                        color = tokens.pipelineCyan,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }
        }
    }
}
