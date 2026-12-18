package com.edgemesh.llm.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

enum class ThemeMode(val label: String) {
    SYSTEM("System"),
    LIGHT("Light"),
    DARK("Dark")
}

@Immutable
data class EdgeMeshTokens(
    val isDark: Boolean = true,
    val background: Color = Color(0xFF212121),
    val surfaceChrome: Color = Color(0xFF171717),
    val surfaceCard: Color = Color(0xFF262626),
    val surfaceElevated: Color = Color(0xFF2F2F2F),
    val borderSubtle: Color = Color(0xFF333333),
    val borderStrong: Color = Color(0xFF444444),
    val textPrimary: Color = Color(0xFFECECEC),
    val textSecondary: Color = Color(0xFFB4B4B4),
    val textMuted: Color = Color(0xFF8E8E8E),
    val primaryAction: Color = Color(0xFFFFFFFF),
    val onPrimaryAction: Color = Color(0xFF0D0D0D),
    val disabledAction: Color = Color(0xFF424242),
    val onDisabledAction: Color = Color(0xFF212121),
    val meshGreen: Color = Color(0xFF10A37F),
    val meshGreenDim: Color = Color(0xFF152E28),
    val pipelineCyan: Color = Color(0xFF60A5FA),
    val pipelineCyanDim: Color = Color(0xFF1D2B3F),
    val workerViolet: Color = Color(0xFFA78BFA),
    val thermalAmber: Color = Color(0xFFF59E0B),
    val thermalAmberDim: Color = Color(0xFF332613),
    val faultRed: Color = Color(0xFFEF4444),
    val faultRedDim: Color = Color(0xFF351A1C)
)

val DarkEdgeMeshTokens = EdgeMeshTokens(isDark = true)

val LightEdgeMeshTokens = EdgeMeshTokens(
    isDark = false,
    background = Color(0xFFFFFFFF),
    surfaceChrome = Color(0xFFF9F9F9),
    surfaceCard = Color(0xFFF7F7F8),
    surfaceElevated = Color(0xFFEFEFEF),
    borderSubtle = Color(0xFFE5E5E5),
    borderStrong = Color(0xFFD1D5DB),
    textPrimary = Color(0xFF0D0D0D),
    textSecondary = Color(0xFF5D5D5D),
    textMuted = Color(0xFF8E8E8E),
    primaryAction = Color(0xFF0D0D0D),
    onPrimaryAction = Color(0xFFFFFFFF),
    disabledAction = Color(0xFFD7D7D7),
    onDisabledAction = Color(0xFFFFFFFF),
    meshGreen = Color(0xFF10A37F),
    meshGreenDim = Color(0xFFE6F6F1),
    pipelineCyan = Color(0xFF2563EB),
    pipelineCyanDim = Color(0xFFEFF6FF),
    workerViolet = Color(0xFF7C3AED),
    thermalAmber = Color(0xFFD97706),
    thermalAmberDim = Color(0xFFFEF3C7),
    faultRed = Color(0xFFDC2626),
    faultRedDim = Color(0xFFFEE2E2)
)

val LocalEdgeMeshTokens = staticCompositionLocalOf { DarkEdgeMeshTokens }

private val EdgeMeshDarkScheme = darkColorScheme(
    primary = Color(0xFFFFFFFF),
    onPrimary = Color(0xFF0D0D0D),
    primaryContainer = Color(0xFF2F2F2F),
    onPrimaryContainer = Color(0xFFECECEC),
    secondary = Color(0xFF10A37F),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFF152E28),
    onSecondaryContainer = Color(0xFFECECEC),
    tertiary = Color(0xFFA78BFA),
    onTertiary = Color(0xFF1E1B4B),
    background = Color(0xFF212121),
    onBackground = Color(0xFFECECEC),
    surface = Color(0xFF262626),
    onSurface = Color(0xFFECECEC),
    surfaceVariant = Color(0xFF2F2F2F),
    onSurfaceVariant = Color(0xFF8E8E8E),
    outline = Color(0xFF444444),
    outlineVariant = Color(0xFF333333),
    error = Color(0xFFEF4444),
    onError = Color(0xFF450A0A),
    errorContainer = Color(0xFF351A1C),
    onErrorContainer = Color(0xFFFEE2E2)
)

private val EdgeMeshLightScheme = lightColorScheme(
    primary = Color(0xFF0D0D0D),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFEFEFEF),
    onPrimaryContainer = Color(0xFF0D0D0D),
    secondary = Color(0xFF10A37F),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE6F6F1),
    onSecondaryContainer = Color(0xFF0D0D0D),
    tertiary = Color(0xFF7C3AED),
    onTertiary = Color(0xFFFFFFFF),
    background = Color(0xFFFFFFFF),
    onBackground = Color(0xFF0D0D0D),
    surface = Color(0xFFF7F7F8),
    onSurface = Color(0xFF0D0D0D),
    surfaceVariant = Color(0xFFEFEFEF),
    onSurfaceVariant = Color(0xFF5D5D5D),
    outline = Color(0xFFD1D5DB),
    outlineVariant = Color(0xFFE5E5E5),
    error = Color(0xFFDC2626),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFEE2E2),
    onErrorContainer = Color(0xFF7F1D1D)
)

val EdgeMeshTypography = Typography(
    headlineLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 28.sp,
        lineHeight = 34.sp,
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
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 22.sp
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 13.sp,
        lineHeight = 19.sp
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.5.sp,
        lineHeight = 17.sp
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 11.5.sp,
        lineHeight = 15.sp
    )
)

@Composable
fun EdgeMeshTheme(
    themeMode: ThemeMode = ThemeMode.SYSTEM,
    content: @Composable () -> Unit
) {
    val isDark = when (themeMode) {
        ThemeMode.DARK -> true
        ThemeMode.LIGHT -> false
        ThemeMode.SYSTEM -> isSystemInDarkTheme()
    }
    val tokens = if (isDark) DarkEdgeMeshTokens else LightEdgeMeshTokens
    val scheme = if (isDark) EdgeMeshDarkScheme else EdgeMeshLightScheme
    CompositionLocalProvider(LocalEdgeMeshTokens provides tokens) {
        MaterialTheme(
            colorScheme = scheme,
            typography = EdgeMeshTypography,
            content = content
        )
    }
}

object EdgeMeshThemeTokens {
    val colors: EdgeMeshTokens
        @Composable get() = LocalEdgeMeshTokens.current
}
