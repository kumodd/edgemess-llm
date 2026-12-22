package com.edgemesh.llm.ui.components

import android.graphics.BitmapFactory
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.Code
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Description
import androidx.compose.material.icons.rounded.DownloadDone
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.TableChart
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.AlertDialog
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
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.cluster.ClusterModelCatalog
import com.edgemesh.llm.cluster.ModelDownloadManager
import com.edgemesh.llm.cluster.ShardPlanner
import com.edgemesh.llm.model.AttachmentCategory
import com.edgemesh.llm.model.ChatAttachment
import com.edgemesh.llm.model.DeviceCapability
import com.edgemesh.llm.model.DownloadStatus
import com.edgemesh.llm.model.GgufModelMetadata
import com.edgemesh.llm.model.ModelDownloadProgress
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import java.io.File

/**
 * Computes a coarse topology signature (`nodeCount + 250MB RAM bucket`) so 1-second Worker
 * heartbeats never invalidate model card compatibility state during user scrolling.
 */
fun buildStableTopologySignature(nodes: List<DeviceCapability>): String {
    if (nodes.isEmpty()) return "0:0"
    val ramBuckets = nodes.sumOf { it.availableRamBytes / 250_000_000L }
    return "${nodes.size}:$ramBuckets"
}

/**
 * Lightweight, single-pass AI Model Discovery Card engineered for zero-jank 120fps LazyColumn flings,
 * featuring real-time download status (`Downloaded`, `Download`, `Pause`/`Resume`/`Cancel`, `Delete`).
 */
@Composable
fun ModelCatalogOptionCard(
    model: GgufModelMetadata,
    isSelected: Boolean,
    precomputedFit: ClusterModelCatalog.ModelClusterFit,
    downloadProgress: ModelDownloadProgress? = null,
    onSelect: () -> Unit,
    onDownloadClick: (() -> Unit)? = null,
    onPauseClick: (() -> Unit)? = null,
    onCancelClick: (() -> Unit)? = null,
    onDeleteDownloadedClick: (() -> Unit)? = null,
    switchButtonLabel: String? = null,
    onSwitchClick: (() -> Unit)? = null
) {
    val tokens = EdgeMeshThemeTokens.colors

    val fitColor = when (precomputedFit.status) {
        ClusterModelCatalog.FitStatus.OPTIMAL -> tokens.meshGreen
        ClusterModelCatalog.FitStatus.COMPATIBLE -> tokens.pipelineCyan
        ClusterModelCatalog.FitStatus.CONSTRAINED -> tokens.thermalAmber
    }

    val dlStatus = downloadProgress?.status
    val isDownloadingNow = dlStatus == DownloadStatus.DOWNLOADING || dlStatus == DownloadStatus.QUEUED
    val isVerifyingNow = dlStatus == DownloadStatus.VERIFYING
    val isPausedOrFailed = dlStatus == DownloadStatus.PAUSED || dlStatus == DownloadStatus.FAILED

    val specLine = remember(model.filePath, model.parameterLabel, model.quantizationLabel, model.layerCount, model.contextLabel, model.expertCount, model.expertUsedCount) {
        val epSpec = if (model.isMoeModel) " • ${model.expertCount}E Top-${model.expertUsedCount}" else ""
        "${model.parameterLabel} • ${model.quantizationLabel} • ${model.layerCount}L$epSpec • RAM ~${ShardPlanner.formatGb(model.estimatedTotalWeightsBytes)} • Ctx ${model.contextLabel}"
    }
    val capsLine = remember(model.filePath, model.capabilities) {
        model.capabilities.joinToString("  •  ") { it.label }
    }
    val attachLine = remember(model.filePath, model.supportedAttachments) {
        if (model.supportedAttachments.isEmpty()) {
            "Inputs: Text prompts only (attachments disabled)"
        } else {
            "Inputs: Text + " + model.supportedAttachments.joinToString(", ") { it.displayTitle }
        }
    }

    val sizeLabel = remember(model.filePath, model.downloadSizeBytes, model.fileSizeBytes) {
        val bytes = model.downloadSizeBytes.takeIf { it > 0L } ?: model.fileSizeBytes
        ShardPlanner.formatGb(bytes)
    }

    Surface(
        onClick = onSelect,
        color = if (isSelected) tokens.surfaceElevated else tokens.surfaceCard,
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(
            width = if (isSelected) 1.dp else 0.5.dp,
            color = if (isSelected) tokens.textPrimary.copy(alpha = 0.65f) else tokens.borderSubtle
        ),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            // Row 1: Full-width Model Name + compact file size (never squashes title to "Ge...")
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    if (isSelected) {
                        Icon(
                            imageVector = Icons.Rounded.CheckCircle,
                            contentDescription = "Active",
                            tint = tokens.meshGreen,
                            modifier = Modifier.size(16.dp)
                        )
                    } else if (model.isDownloaded) {
                        Icon(
                            imageVector = Icons.Rounded.DownloadDone,
                            contentDescription = "Downloaded",
                            tint = tokens.textPrimary,
                            modifier = Modifier.size(16.dp)
                        )
                    }
                    Text(
                        text = model.modelName,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f, fill = false)
                    )
                    if (model.isMoeModel) {
                        Text(
                            text = "PP+EP · ${model.expertCount}E",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = tokens.pipelineCyan,
                            maxLines = 1,
                            softWrap = false,
                            modifier = Modifier
                                .clip(CircleShape)
                                .background(tokens.pipelineCyan.copy(alpha = 0.14f))
                                .padding(horizontal = 7.dp, vertical = 2.dp)
                        )
                    }
                }
                Text(
                    text = sizeLabel,
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = tokens.textMuted,
                    maxLines = 1,
                    softWrap = false
                )
            }

            // Row 2: Family label + compact fit & download status pills
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (model.familyLabel.isNotBlank()) {
                    Text(
                        text = model.familyLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                } else {
                    Spacer(Modifier.weight(1f))
                }

                Text(
                    text = precomputedFit.badgeLabel,
                    style = MaterialTheme.typography.labelSmall,
                    color = fitColor,
                    maxLines = 1,
                    softWrap = false,
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(fitColor.copy(alpha = 0.14f))
                        .padding(horizontal = 8.dp, vertical = 3.dp)
                )

                val dlBadgeText = when {
                    model.isDownloaded -> "Offline"
                    isDownloadingNow -> "${(downloadProgress.progressFraction * 100).toInt()}%"
                    isVerifyingNow -> "Verifying"
                    dlStatus == DownloadStatus.PAUSED -> "Paused ${(downloadProgress.progressFraction * 100).toInt()}%"
                    dlStatus == DownloadStatus.FAILED -> "Retry"
                    else -> "Cloud"
                }
                val dlBadgeColor = when {
                    model.isDownloaded -> tokens.meshGreen
                    isDownloadingNow || isVerifyingNow -> tokens.pipelineCyan
                    dlStatus == DownloadStatus.FAILED -> tokens.faultRed
                    else -> tokens.textSecondary
                }
                Text(
                    text = dlBadgeText,
                    style = MaterialTheme.typography.labelSmall,
                    color = dlBadgeColor,
                    maxLines = 1,
                    softWrap = false,
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(tokens.surfaceChrome)
                        .padding(horizontal = 8.dp, vertical = 3.dp)
                )
            }

            if (model.summaryDescription.isNotBlank()) {
                Text(
                    text = model.summaryDescription,
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textSecondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }

            // Quiet monospace spec strip
            Text(
                text = specLine,
                style = MaterialTheme.typography.labelSmall,
                fontFamily = FontFamily.Monospace,
                color = tokens.textSecondary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(tokens.surfaceChrome)
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            )

            Text(
                text = "$capsLine  ·  $attachLine",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )

            // Active / Paused / Failed Download Progress & Controls
            if (isDownloadingNow || isVerifyingNow) {
                val dl = downloadProgress
                val prog = dl.progressFraction
                LinearProgressIndicator(
                    progress = { if (isVerifyingNow) 1f else prog },
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 2.dp)
                        .height(5.dp)
                        .clip(CircleShape),
                    color = tokens.primaryAction,
                    trackColor = tokens.surfaceChrome
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val dlStr = ShardPlanner.formatGb(dl.bytesDownloaded)
                    val totStr = if (dl.totalBytes > 0L) ShardPlanner.formatGb(dl.totalBytes) else sizeLabel
                    val speedStr = if (isVerifyingNow) "Checking GGUF…" else ModelDownloadManager.formatSpeed(dl.speedBytesPerSec)
                    Text(
                        text = "$dlStr / $totStr · $speedStr",
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                        color = tokens.textSecondary,
                        modifier = Modifier.weight(1f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    if (!isVerifyingNow && onPauseClick != null) {
                        OutlinedButton(
                            onClick = onPauseClick,
                            modifier = Modifier.heightIn(min = 34.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            border = BorderStroke(0.5.dp, tokens.borderStrong),
                            shape = RoundedCornerShape(10.dp)
                        ) {
                            Icon(Icons.Rounded.Pause, contentDescription = "Pause", tint = tokens.textPrimary, modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Pause", style = MaterialTheme.typography.labelSmall, color = tokens.textPrimary, softWrap = false)
                        }
                    }
                    if (!isVerifyingNow && onCancelClick != null) {
                        IconButton(onClick = onCancelClick, modifier = Modifier.size(32.dp)) {
                            Icon(Icons.Rounded.Close, contentDescription = "Cancel Download", tint = tokens.faultRed, modifier = Modifier.size(16.dp))
                        }
                    }
                }
            } else if (isPausedOrFailed) {
                val dl = downloadProgress
                if (dlStatus == DownloadStatus.FAILED && !dl.errorMessage.isNullOrBlank()) {
                    Text(
                        text = dl.errorMessage,
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.faultRed
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth().padding(top = 2.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (onDownloadClick != null) {
                        Button(
                            onClick = onDownloadClick,
                            modifier = Modifier.weight(1f).heightIn(min = 40.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = tokens.primaryAction,
                                contentColor = tokens.onPrimaryAction
                            ),
                            shape = RoundedCornerShape(20.dp),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp)
                        ) {
                            Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = if (dl.bytesDownloaded > 0L) {
                                    "Resume (${ShardPlanner.formatGb(dl.bytesDownloaded)})"
                                } else {
                                    "Retry ($sizeLabel)"
                                },
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1
                            )
                        }
                    }
                    if (onCancelClick != null) {
                        OutlinedButton(
                            onClick = onCancelClick,
                            modifier = Modifier.heightIn(min = 40.dp),
                            border = BorderStroke(0.5.dp, tokens.faultRed.copy(alpha = 0.6f)),
                            shape = RoundedCornerShape(20.dp)
                        ) {
                            Text("Discard", style = MaterialTheme.typography.labelSmall, color = tokens.faultRed, softWrap = false)
                        }
                    }
                }
            } else if (!model.isDownloaded && model.downloadUrl.isNotBlank() && onDownloadClick != null) {
                Button(
                    onClick = onDownloadClick,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 2.dp)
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
                        text = if (switchButtonLabel != null) {
                            "Download & Activate ($sizeLabel)"
                        } else {
                            "Download ($sizeLabel)"
                        },
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            } else if (model.isDownloaded && (switchButtonLabel != null || (!isSelected && onDeleteDownloadedClick != null))) {
                Row(
                    modifier = Modifier.fillMaxWidth().padding(top = 2.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (switchButtonLabel != null && onSwitchClick != null) {
                        Button(
                            onClick = onSwitchClick,
                            modifier = Modifier.weight(1f).heightIn(min = 42.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (isSelected) tokens.surfaceChrome else tokens.primaryAction,
                                contentColor = if (isSelected) tokens.meshGreen else tokens.onPrimaryAction
                            ),
                            border = if (isSelected) BorderStroke(0.5.dp, tokens.meshGreen.copy(alpha = 0.6f)) else null,
                            shape = RoundedCornerShape(22.dp),
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp)
                        ) {
                            Text(
                                text = if (isSelected) "Active on Cluster" else switchButtonLabel,
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    } else {
                        Spacer(Modifier.weight(1f))
                    }

                    if (!isSelected && onDeleteDownloadedClick != null) {
                        OutlinedButton(
                            onClick = onDeleteDownloadedClick,
                            modifier = Modifier.heightIn(min = 42.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                            border = BorderStroke(0.5.dp, tokens.borderStrong),
                            shape = RoundedCornerShape(22.dp)
                        ) {
                            Icon(Icons.Rounded.DeleteOutline, contentDescription = "Delete local weights", tint = tokens.faultRed, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Free", style = MaterialTheme.typography.labelSmall, color = tokens.textSecondary, softWrap = false)
                        }
                    }
                }
            }
        }
    }
}

/**
 * Virtualized (`LazyColumn`) Live Model Discovery, Download Manager & Switcher Sheet.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelSwitcherSheet(
    availableModels: List<GgufModelMetadata>,
    selectedModel: GgufModelMetadata?,
    onlineNodes: List<DeviceCapability>,
    requestedContext: Int,
    isSwitching: Boolean,
    downloads: Map<String, ModelDownloadProgress>,
    freeStorageBytes: Long,
    onDismiss: () -> Unit,
    onSwitchModel: (GgufModelMetadata) -> Unit,
    onDownloadModel: (GgufModelMetadata, Boolean) -> Unit,
    onDownloadCustomUrl: (url: String, fileName: String?, token: String?) -> Unit,
    onPauseDownload: (String) -> Unit,
    onCancelDownload: (String, String) -> Unit,
    onDeleteDownloadedModel: (GgufModelMetadata) -> Unit,
    onImportGguf: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var selectedFilter by rememberSaveable { mutableStateOf("All") }
    var showCustomUrlDialog by rememberSaveable { mutableStateOf(false) }

    val topologySig = buildStableTopologySignature(onlineNodes)
    val snapshotNodes = remember(topologySig) { onlineNodes }
    val totalClusterRam = remember(topologySig) { snapshotNodes.sumOf { it.availableRamBytes } }

    val fitByPath = remember(availableModels, topologySig, requestedContext) {
        availableModels.associate { m ->
            m.filePath to ClusterModelCatalog.evaluateCompatibility(m, snapshotNodes, requestedContext)
        }
    }

    val filteredModels = remember(availableModels, selectedFilter) {
        availableModels.filter { ClusterModelCatalog.matchesFilter(it, selectedFilter) }
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = tokens.surfaceCard
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 700.dp)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Cluster AI Models (${filteredModels.size}/${availableModels.size})",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = tokens.textPrimary
                        )
                        val freeDiskStr = if (freeStorageBytes > 0L) " · ${ShardPlanner.formatGb(freeStorageBytes)} free" else ""
                        Text(
                            text = "${snapshotNodes.size} phone(s) · ${ShardPlanner.formatGb(totalClusterRam)} RAM$freeDiskStr",
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                    }
                }

                // Import local .gguf or Download from custom HTTPS URL
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        onClick = { showCustomUrlDialog = true },
                        modifier = Modifier.weight(1f).heightIn(min = 42.dp),
                        border = BorderStroke(0.5.dp, tokens.borderStrong),
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Icon(Icons.Rounded.Link, contentDescription = null, tint = tokens.textPrimary, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Download URL", style = MaterialTheme.typography.labelMedium, color = tokens.textPrimary, maxLines = 1)
                    }
                    OutlinedButton(
                        onClick = {
                            onDismiss()
                            onImportGguf()
                        },
                        modifier = Modifier.weight(1f).heightIn(min = 42.dp),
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
                                containerColor = tokens.surfaceElevated,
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

                if (isSwitching) {
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().height(3.dp),
                        color = tokens.primaryAction,
                        trackColor = tokens.surfaceElevated
                    )
                }
            }

            Spacer(Modifier.height(6.dp))

            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f, fill = false),
                contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 4.dp, bottom = 28.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                items(
                    items = filteredModels,
                    key = { it.filePath },
                    contentType = { "catalog_model_card" }
                ) { model ->
                    val isCurrent = model.filePath == selectedModel?.filePath
                    val fit = fitByPath[model.filePath]
                        ?: ClusterModelCatalog.evaluateCompatibility(model, snapshotNodes, requestedContext)
                    val dlKey = model.catalogId.ifBlank { "custom-${File(model.filePath).name.lowercase()}" }
                    val dlProg = downloads[dlKey]

                    ModelCatalogOptionCard(
                        model = model,
                        isSelected = isCurrent,
                        precomputedFit = fit,
                        downloadProgress = dlProg,
                        onSelect = {
                            if (model.isDownloaded && !isCurrent) {
                                onSwitchModel(model)
                                onDismiss()
                            } else if (!model.isDownloaded && dlProg == null) {
                                onDownloadModel(model, true)
                            }
                        },
                        onDownloadClick = {
                            onDownloadModel(model, true)
                        },
                        onPauseClick = {
                            onPauseDownload(dlKey)
                        },
                        onCancelClick = {
                            onCancelDownload(dlKey, dlProg?.filePath ?: model.filePath)
                        },
                        onDeleteDownloadedClick = {
                            onDeleteDownloadedModel(model)
                        },
                        switchButtonLabel = "Use Model (${snapshotNodes.size.coerceAtLeast(1)} Phone${if (snapshotNodes.size == 1) "" else "s"})",
                        onSwitchClick = {
                            if (!isCurrent) {
                                onSwitchModel(model)
                                onDismiss()
                            }
                        }
                    )
                }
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

/**
 * Dialog allowing users to download any custom open-weight `.gguf` file from Hugging Face or
 * any HTTPS endpoint, with optional Bearer token for gated repos.
 */
@Composable
fun DownloadCustomModelDialog(
    onDismiss: () -> Unit,
    onStartDownload: (url: String, fileName: String?, bearerToken: String?) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    var urlInput by rememberSaveable { mutableStateOf("") }
    var nameInput by rememberSaveable { mutableStateOf("") }
    var tokenInput by rememberSaveable { mutableStateOf("") }

    val fieldColors = OutlinedTextFieldDefaults.colors(
        focusedBorderColor = tokens.primaryAction,
        unfocusedBorderColor = tokens.borderStrong,
        focusedTextColor = tokens.textPrimary,
        unfocusedTextColor = tokens.textPrimary,
        focusedLabelColor = tokens.textPrimary,
        unfocusedLabelColor = tokens.textMuted
    )

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = tokens.surfaceCard,
        title = {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Rounded.CloudDownload, contentDescription = null, tint = tokens.textPrimary)
                Text("Download GGUF URL", color = tokens.textPrimary)
            }
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = "Paste a direct HTTPS `.gguf` link or Hugging Face `/blob/` / `/resolve/` URL. Downloads support HTTP Range pause & resume.",
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textMuted
                )
                OutlinedTextField(
                    value = urlInput,
                    onValueChange = { urlInput = it },
                    label = { Text("HTTPS GGUF URL") },
                    placeholder = { Text("https://huggingface.co/.../model-Q4_K_M.gguf") },
                    singleLine = true,
                    colors = fieldColors,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = nameInput,
                    onValueChange = { nameInput = it },
                    label = { Text("Save filename (optional)") },
                    placeholder = { Text("auto-detected from URL") },
                    singleLine = true,
                    colors = fieldColors,
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = tokenInput,
                    onValueChange = { tokenInput = it },
                    label = { Text("HF Access Token (optional, for gated repos)") },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    colors = fieldColors,
                    modifier = Modifier.fillMaxWidth()
                )
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    onStartDownload(
                        urlInput.trim(),
                        nameInput.trim().takeIf { it.isNotBlank() },
                        tokenInput.trim().takeIf { it.isNotBlank() }
                    )
                },
                enabled = urlInput.trim().startsWith("https://", ignoreCase = true),
                colors = ButtonDefaults.buttonColors(
                    containerColor = tokens.primaryAction,
                    contentColor = tokens.onPrimaryAction
                ),
                shape = RoundedCornerShape(20.dp)
            ) {
                Text("Download", fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = tokens.textMuted)
            }
        }
    )
}

/**
 * Capability-aware File Attachment Picker Sheet: dynamically enables or disables PDF/DOCX/TXT,
 * CSV/JSON, Source Code, and Vision Images based on the currently selected cluster model.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AttachmentPickerSheet(
    selectedModel: GgufModelMetadata?,
    availableModels: List<GgufModelMetadata>,
    onDismiss: () -> Unit,
    onPickCategoryMimeTypes: (Array<String>) -> Unit,
    onQuickSwitchToVisionModel: (GgufModelMetadata) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val supported = selectedModel?.supportedAttachments.orEmpty().toSet()
    val visionCandidate = remember(availableModels) {
        availableModels.firstOrNull { it.isDownloaded && it.supportsVisionImages }
            ?: availableModels.firstOrNull { it.catalogId == "gemma-4-e2b-it" }
            ?: availableModels.firstOrNull { it.supportsVisionImages }
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = tokens.surfaceCard
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 28.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Rounded.AutoAwesome, contentDescription = null, tint = tokens.textPrimary)
                Column {
                    Text(
                        text = "Attach File to Prompt",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "${selectedModel?.modelName ?: "None"} · 100% offline",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textMuted
                    )
                }
            }

            if (selectedModel != null && !selectedModel.supportsAnyAttachments) {
                Surface(
                    color = tokens.thermalAmberDim,
                    shape = RoundedCornerShape(12.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(Icons.Rounded.WarningAmber, contentDescription = null, tint = tokens.thermalAmber)
                        Text(
                            text = "${selectedModel.modelName} is an ultra-light text-only profile. Switch to Gemma 4 or Qwen3 to enable PDF, DOCX, CSV, or Image uploads.",
                            style = MaterialTheme.typography.bodySmall,
                            color = tokens.textPrimary
                        )
                    }
                }
            }

            AttachmentCategory.entries.forEach { category ->
                val enabled = category in supported
                val icon = when (category) {
                    AttachmentCategory.DOCUMENT -> Icons.Rounded.Description
                    AttachmentCategory.STRUCTURED_DATA -> Icons.Rounded.TableChart
                    AttachmentCategory.SOURCE_CODE -> Icons.Rounded.Code
                    AttachmentCategory.IMAGE -> Icons.Rounded.Image
                }
                val mimes = when (category) {
                    AttachmentCategory.DOCUMENT -> arrayOf(
                        "application/pdf",
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        "text/plain",
                        "text/markdown"
                    )
                    AttachmentCategory.STRUCTURED_DATA -> arrayOf("text/csv", "text/comma-separated-values", "application/json", "text/plain")
                    AttachmentCategory.SOURCE_CODE -> arrayOf("*/*")
                    AttachmentCategory.IMAGE -> arrayOf("image/*")
                }

                Surface(
                    onClick = {
                        if (enabled) {
                            onDismiss()
                            onPickCategoryMimeTypes(mimes)
                        }
                    },
                    enabled = enabled,
                    color = if (enabled) tokens.surfaceElevated else tokens.surfaceChrome,
                    shape = RoundedCornerShape(14.dp),
                    border = BorderStroke(
                        0.5.dp,
                        if (enabled) tokens.borderStrong else tokens.borderSubtle.copy(alpha = 0.4f)
                    ),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(14.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(
                            modifier = Modifier.weight(1f),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            Icon(
                                imageVector = if (enabled) icon else Icons.Rounded.Lock,
                                contentDescription = null,
                                tint = if (enabled) tokens.textPrimary else tokens.textMuted.copy(alpha = 0.5f),
                                modifier = Modifier.size(22.dp)
                            )
                            Column {
                                Text(
                                    text = category.displayTitle,
                                    style = MaterialTheme.typography.titleSmall,
                                    color = if (enabled) tokens.textPrimary else tokens.textMuted.copy(alpha = 0.6f)
                                )
                                Text(
                                    text = if (enabled) {
                                        "Supported: ${category.formatsLabel}"
                                    } else if (category == AttachmentCategory.IMAGE) {
                                        "Disabled — ${selectedModel?.modelName ?: "Active model"} lacks Vision"
                                    } else {
                                        "Disabled for ${selectedModel?.modelName ?: "this model"}"
                                    },
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (enabled) tokens.textMuted else tokens.thermalAmber.copy(alpha = 0.85f)
                                )
                            }
                        }

                        if (!enabled && category == AttachmentCategory.IMAGE && visionCandidate != null) {
                            OutlinedButton(
                                onClick = {
                                    onDismiss()
                                    onQuickSwitchToVisionModel(visionCandidate)
                                },
                                border = BorderStroke(0.5.dp, tokens.borderStrong),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Text("Enable Vision", style = MaterialTheme.typography.labelSmall, color = tokens.textPrimary)
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * Horizontal row of staged file attachments above the Chat prompt composer.
 */
@Composable
fun StagedAttachmentsBar(
    attachments: List<ChatAttachment>,
    onRemove: (String) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        attachments.forEach { att ->
            Surface(
                color = tokens.surfaceCard,
                shape = RoundedCornerShape(12.dp),
                border = BorderStroke(0.5.dp, tokens.borderStrong)
            ) {
                Row(
                    modifier = Modifier.padding(start = 10.dp, end = 4.dp, top = 6.dp, bottom = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        imageVector = when (att.category) {
                            AttachmentCategory.IMAGE -> Icons.Rounded.Image
                            AttachmentCategory.STRUCTURED_DATA -> Icons.Rounded.TableChart
                            AttachmentCategory.SOURCE_CODE -> Icons.Rounded.Code
                            AttachmentCategory.DOCUMENT -> Icons.Rounded.Description
                        },
                        contentDescription = null,
                        tint = tokens.textPrimary,
                        modifier = Modifier.size(16.dp)
                    )
                    Column {
                        Text(
                            text = att.fileName,
                            style = MaterialTheme.typography.labelMedium,
                            color = tokens.textPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = att.summaryLabel,
                            style = MaterialTheme.typography.labelSmall,
                            color = tokens.textMuted
                        )
                    }
                    IconButton(
                        onClick = { onRemove(att.id) },
                        modifier = Modifier.size(24.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = "Remove attachment",
                            tint = tokens.textMuted,
                            modifier = Modifier.size(14.dp)
                        )
                    }
                }
            }
        }
    }
}

/**
 * Renders attached files & inline image thumbnails inside a sent ChatMessageBubble.
 */
@Composable
fun MessageAttachmentCards(attachments: List<ChatAttachment>) {
    val tokens = EdgeMeshThemeTokens.colors
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        attachments.forEach { att ->
            Card(
                colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
                border = BorderStroke(0.5.dp, tokens.borderStrong),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    if (att.category == AttachmentCategory.IMAGE && att.localPreviewPath.isNotBlank()) {
                        val bmp = remember(att.localPreviewPath) {
                            val f = File(att.localPreviewPath)
                            if (f.exists()) BitmapFactory.decodeFile(f.absolutePath)?.asImageBitmap() else null
                        }
                        if (bmp != null) {
                            Image(
                                bitmap = bmp,
                                contentDescription = att.fileName,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(140.dp)
                                    .clip(RoundedCornerShape(8.dp))
                            )
                        }
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = when (att.category) {
                                AttachmentCategory.IMAGE -> Icons.Rounded.Image
                                AttachmentCategory.STRUCTURED_DATA -> Icons.Rounded.TableChart
                                AttachmentCategory.SOURCE_CODE -> Icons.Rounded.Code
                                AttachmentCategory.DOCUMENT -> Icons.Rounded.Description
                            },
                            contentDescription = null,
                            tint = tokens.textPrimary,
                            modifier = Modifier.size(18.dp)
                        )
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = att.fileName,
                                style = MaterialTheme.typography.labelLarge,
                                color = tokens.textPrimary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Text(
                                text = att.summaryLabel,
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.textMuted
                            )
                        }
                    }
                }
            }
        }
    }
}
