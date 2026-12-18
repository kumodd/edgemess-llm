package com.edgemesh.llm.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.rounded.DarkMode
import androidx.compose.material.icons.rounded.DevicesOther
import androidx.compose.material.icons.rounded.Hub
import androidx.compose.material.icons.rounded.LightMode
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Science
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens

@Composable
fun RoleSelectionScreen(
    onCreateCluster: () -> Unit,
    onJoinCluster: () -> Unit,
    onLaunchLoopbackTestbed: () -> Unit,
    onToggleTheme: () -> Unit = {}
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
                .padding(horizontal = 24.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            Box(
                modifier = Modifier.fillMaxWidth(),
                contentAlignment = Alignment.CenterEnd
            ) {
                IconButton(onClick = onToggleTheme) {
                    Icon(
                        imageVector = if (tokens.isDark) Icons.Rounded.LightMode else Icons.Rounded.DarkMode,
                        contentDescription = if (tokens.isDark) "Switch to Light Mode" else "Switch to Dark Mode",
                        tint = tokens.textSecondary
                    )
                }
            }

            // Centered ChatGPT-inspired welcome hero
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Box(
                    modifier = Modifier
                        .size(56.dp)
                        .clip(CircleShape)
                        .background(tokens.surfaceElevated),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Hub,
                        contentDescription = null,
                        tint = tokens.textPrimary,
                        modifier = Modifier.size(28.dp)
                    )
                }

                Text(
                    text = "EdgeMesh",
                    style = MaterialTheme.typography.headlineLarge,
                    color = tokens.textPrimary,
                    textAlign = TextAlign.Center
                )

                Text(
                    text = "Run large language models across your Android phones, 100% offline.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = tokens.textSecondary,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 8.dp)
                )

                Spacer(Modifier.height(12.dp))

                // Primary & Worker role selection cards (whisper-quiet borders, clean hierarchy)
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    RoleActionCard(
                        title = "Create Cluster",
                        subtitle = "Host models, pool nearby phones over Wi-Fi Direct, and start chatting.",
                        icon = Icons.Rounded.Hub,
                        badgeBackground = tokens.primaryAction,
                        badgeContentColor = tokens.onPrimaryAction,
                        onClick = onCreateCluster
                    )

                    RoleActionCard(
                        title = "Join as Worker",
                        subtitle = "Contribute this phone's RAM and compute layers with zero setup.",
                        icon = Icons.Rounded.DevicesOther,
                        badgeBackground = tokens.surfaceElevated,
                        badgeContentColor = tokens.textPrimary,
                        onClick = onJoinCluster
                    )
                }

                Spacer(Modifier.height(6.dp))

                // Subtle secondary sandbox trigger
                OutlinedButton(
                    onClick = onLaunchLoopbackTestbed,
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp),
                    shape = RoundedCornerShape(24.dp),
                    border = BorderStroke(0.5.dp, tokens.borderSubtle),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 12.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Science,
                        contentDescription = null,
                        tint = tokens.textSecondary,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = "Try Local Loopback Sandbox",
                        style = MaterialTheme.typography.labelLarge,
                        color = tokens.textSecondary
                    )
                }
            }

            Spacer(Modifier.height(28.dp))

            // Whisper-quiet privacy footer
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                modifier = Modifier.padding(bottom = 8.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Lock,
                    contentDescription = null,
                    tint = tokens.textMuted,
                    modifier = Modifier.size(14.dp)
                )
                Text(
                    text = "TLS 1.3 · SPAKE2 · Zero cloud traffic",
                    style = MaterialTheme.typography.labelSmall,
                    color = tokens.textMuted
                )
            }
        }
    }
}

@Composable
private fun RoleActionCard(
    title: String,
    subtitle: String,
    icon: ImageVector,
    badgeBackground: Color,
    badgeContentColor: Color,
    onClick: () -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    Surface(
        onClick = onClick,
        modifier = Modifier.fillMaxWidth(),
        color = tokens.surfaceCard,
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        shape = RoundedCornerShape(18.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(44.dp)
                    .clip(CircleShape)
                    .background(badgeBackground),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = badgeContentColor,
                    modifier = Modifier.size(22.dp)
                )
            }

            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = tokens.textPrimary
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = tokens.textSecondary
                )
            }

            Icon(
                imageVector = Icons.AutoMirrored.Rounded.ArrowForward,
                contentDescription = "Continue",
                tint = tokens.textMuted,
                modifier = Modifier.size(18.dp)
            )
        }
    }
}
