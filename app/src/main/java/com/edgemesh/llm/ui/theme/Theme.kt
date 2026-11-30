package com.edgemesh.llm.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

@Immutable
data class EdgeMeshTokens(
    val background: Color = Color(0xFF0F172A),
    val surfaceCard: Color = Color(0xFF1B2336),
    val surfaceElevated: Color = Color(0xFF272F42),
    val borderSubtle: Color = Color(0xFF334155),
    val borderStrong: Color = Color(0xFF475569),
    val textPrimary: Color = Color(0xFFF8FAFC),
    val textMuted: Color = Color(0xFF94A3B8),
    val meshGreen: Color = Color(0xFF22C55E),
    val meshGreenDim: Color = Color(0xFF14532D),
    val pipelineCyan: Color = Color(0xFF38BDF8),
    val pipelineCyanDim: Color = Color(0xFF0C4A6E),
    val workerViolet: Color = Color(0xFFA78BFA),
    val thermalAmber: Color = Color(0xFFF59E0B),
    val thermalAmberDim: Color = Color(0xFF78350F),
    val faultRed: Color = Color(0xFFEF4444),
    val faultRedDim: Color = Color(0xFF7F1D1D)
)

val LocalEdgeMeshTokens = staticCompositionLocalOf { EdgeMeshTokens() }

private val EdgeMeshDarkScheme = darkColorScheme(
    primary = Color(0xFF22C55E),
    onPrimary = Color(0xFF052E16),
    primaryContainer = Color(0xFF14532D),
    onPrimaryContainer = Color(0xFFDCFCE7),
    secondary = Color(0xFF38BDF8),
    onSecondary = Color(0xFF082F49),
    secondaryContainer = Color(0xFF0C4A6E),
    onSecondaryContainer = Color(0xFFE0F2FE),
    tertiary = Color(0xFFA78BFA),
    onTertiary = Color(0xFF2E1065),
    background = Color(0xFF0F172A),
    onBackground = Color(0xFFF8FAFC),
    surface = Color(0xFF1B2336),
    onSurface = Color(0xFFF8FAFC),
    surfaceVariant = Color(0xFF272F42),
    onSurfaceVariant = Color(0xFF94A3B8),
    outline = Color(0xFF475569),
    outlineVariant = Color(0xFF334155),
    error = Color(0xFFEF4444),
    onError = Color(0xFF450A0A),
    errorContainer = Color(0xFF7F1D1D),
    onErrorContainer = Color(0xFFFEE2E2)
)

val EdgeMeshTypography = Typography(
    headlineLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 26.sp,
        lineHeight = 32.sp,
        letterSpacing = (-0.5).sp
    ),
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp
    ),
    titleSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 21.sp
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 17.sp
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Normal,
        fontSize = 11.sp,
        lineHeight = 14.sp
    )
)

@Composable
fun EdgeMeshTheme(content: @Composable () -> Unit) {
    val tokens = EdgeMeshTokens()
    CompositionLocalProvider(LocalEdgeMeshTokens provides tokens) {
        MaterialTheme(
            colorScheme = EdgeMeshDarkScheme,
            typography = EdgeMeshTypography,
            content = content
        )
    }
}

object EdgeMeshThemeTokens {
    val colors: EdgeMeshTokens
        @Composable get() = LocalEdgeMeshTokens.current
}
