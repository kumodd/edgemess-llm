package com.edgemesh.llm.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowForward
import androidx.compose.material.icons.rounded.DevicesOther
import androidx.compose.material.icons.rounded.Hub
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Science
import androidx.compose.material.icons.rounded.WifiOff
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens

@Composable
fun RoleSelectionScreen(
    onCreateCluster: () -> Unit,
    onJoinCluster: () -> Unit,
    onLaunchLoopbackTestbed: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors

    Scaffold(
        containerColor = tokens.background
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            // Brand header
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(tokens.meshGreenDim),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Hub,
                        contentDescription = null,
                        tint = tokens.meshGreen,
                        modifier = Modifier.size(28.dp)
                    )
                }
                Column {
                    Text(
                        text = "EdgeMesh LLM",
                        style = MaterialTheme.typography.headlineLarge,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "Distributed Multi-Device Private AI",
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textMuted
                    )
                }
            }

            // Trust & Privacy Guarantees Strip (O2, O6)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                TrustChip(
                    icon = Icons.Rounded.WifiOff,
                    text = "100% Offline",
                    tint = tokens.meshGreen,
                    modifier = Modifier.weight(1f)
                )
                TrustChip(
                    icon = Icons.Rounded.Lock,
                    text = "SPAKE2 + TLS 1.3",
                    tint = tokens.pipelineCyan,
                    modifier = Modifier.weight(1f)
                )
                TrustChip(
                    icon = Icons.Rounded.Memory,
                    text = "< 2.8 GB / Phone",
                    tint = tokens.workerViolet,
                    modifier = Modifier.weight(1f)
                )
            }

            Text(
                text = "Pool 2–15+ Android smartphones over private 5/6 GHz Wi-Fi Direct to run frontier quantized language models locally with zero cloud dependency.",
                style = MaterialTheme.typography.bodyMedium,
                color = tokens.textMuted
            )

            Spacer(Modifier.height(4.dp))

            Text(
                text = "CHOOSE DEVICE ROLE",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted
            )

            RoleOptionCard(
                title = "Create New Cluster (Primary)",
                subtitle = "Host the chat interface, discover & pair nearby Android phones dynamically (2–15+ configurable), slice GGUF weights, and orchestrate the pipeline ring.",
                badge = "ORCHESTRATOR",
                icon = Icons.Rounded.Hub,
                accentColor = tokens.meshGreen,
                onClick = onCreateCluster
            )

            RoleOptionCard(
                title = "Join Existing Cluster (Worker)",
                subtitle = "Contribute this smartphone's RAM and ARM NEON compute as a supporting pipeline node with minimal interaction.",
                badge = "SUPPORTING NODE",
                icon = Icons.Rounded.DevicesOther,
                accentColor = tokens.pipelineCyan,
                onClick = onJoinCluster
            )

            Spacer(Modifier.height(4.dp))

            Text(
                text = "SINGLE-DEVICE EVALUATION",
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textMuted
            )

            RoleOptionCard(
                title = "Multi-Phone Local Loopback Testbed",
                subtitle = "Launch 1 Primary + dynamic real TLS 1.3 Worker engines over local loopback (scale from 3 up to 15+ nodes live) to test SPAKE2 pairing, sharding, chat, and failover on one phone.",
                badge = "DEMO CLUSTER",
                icon = Icons.Rounded.Science,
                accentColor = tokens.workerViolet,
                onClick = onLaunchLoopbackTestbed
            )

            Spacer(Modifier.height(8.dp))

            Surface(
                modifier = Modifier.fillMaxWidth(),
                color = tokens.surfaceCard,
                shape = RoundedCornerShape(12.dp),
                border = BorderStroke(1.dp, tokens.borderSubtle)
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = "Zero-Cloud Architecture",
                        style = MaterialTheme.typography.titleSmall,
                        color = tokens.textPrimary
                    )
                    Text(
                        text = "Sockets bind strictly to local P2P / private LAN interfaces. Prompts, KV-cache tensors, and GGUF model shards never leave your devices.",
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textMuted
                    )
                }
            }
        }
    }
}

@Composable
private fun TrustChip(
    icon: ImageVector,
    text: String,
    tint: Color,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    Surface(
        modifier = modifier,
        color = tokens.surfaceCard,
        shape = RoundedCornerShape(10.dp),
        border = BorderStroke(1.dp, tokens.borderSubtle)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = tint,
                modifier = Modifier.size(14.dp)
            )
            Spacer(Modifier.width(5.dp))
            Text(
                text = text,
                style = MaterialTheme.typography.labelSmall,
                color = tokens.textPrimary,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun RoleOptionCard(
    title: String,
    subtitle: String,
    badge: String,
    icon: ImageVector,
    accentColor: Color,
    onClick: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    Card(
        onClick = onClick,
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = tokens.surfaceCard),
        border = BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
        shape = RoundedCornerShape(16.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(48.dp)
                    .clip(CircleShape)
                    .background(accentColor.copy(alpha = 0.16f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = accentColor,
                    modifier = Modifier.size(26.dp)
                )
            }

            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = badge,
                    style = MaterialTheme.typography.labelSmall,
                    color = accentColor,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium,
                    color = tokens.textPrimary
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textMuted
                )
            }

            Icon(
                imageVector = Icons.Rounded.ArrowForward,
                contentDescription = "Continue",
                tint = tokens.textMuted,
                modifier = Modifier.size(20.dp)
            )
        }
    }
}
