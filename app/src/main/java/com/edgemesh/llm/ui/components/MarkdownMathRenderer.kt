package com.edgemesh.llm.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CheckBox
import androidx.compose.material.icons.rounded.CheckBoxOutlineBlank
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Functions
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Lightbulb
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.BaselineShift
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import kotlinx.coroutines.delay

/**
 * Offline, 60fps streaming-ready Markdown, Syntax-Highlighted Code, GFM Table, and LaTeX/KaTeX
 * Mathematical Equation Renderer built natively for Jetpack Compose.
 */
object MarkdownMathParser {

    enum class TableAlign { LEFT, CENTER, RIGHT }

    sealed class Block {
        data class Heading(val level: Int, val text: String) : Block()
        data class Paragraph(val text: String) : Block()
        data class CodeBlock(val language: String, val code: String, val isClosed: Boolean = true) : Block()
        data class MathBlock(val latex: String) : Block()
        data class BulletList(val items: List<ListItem>) : Block()
        data class OrderedList(val items: List<OrderedItem>) : Block()
        data class BlockQuote(val alertType: String?, val content: String) : Block()
        data class Table(
            val headers: List<String>,
            val alignments: List<TableAlign>,
            val rows: List<List<String>>
        ) : Block()
        data object ThematicBreak : Block()
    }

    data class ListItem(val indentLevel: Int, val checked: Boolean?, val text: String)
    data class OrderedItem(val number: Int, val indentLevel: Int, val text: String)

    private val headingRegex = Regex("^(#{1,6})\\s+(.+?)\\s*$")
    private val hrRegex = Regex("^\\s*(?:[-]{3,}|[*]{3,}|[_]{3,})\\s*$")
    private val bulletRegex = Regex("^(\\s*)[-*+]\\s+(?:\\[([ xX])\\]\\s+)?(.+)$")
    private val orderedRegex = Regex("^(\\s*)(\\d+)[.)]\\s+(.+)$")
    private val tableSepCellRegex = Regex("^:?-{2,}:?$")
    private val envStartRegex = Regex("^\\\\begin\\{(aligned|align\\*?|equation\\*?|bmatrix|pmatrix|vmatrix|matrix|cases)\\}")

    fun parseBlocks(markdown: String): List<Block> {
        if (markdown.isBlank()) return emptyList()
        val lines = markdown.replace("\r\n", "\n").split('\n')
        val blocks = mutableListOf<Block>()
        var i = 0

        while (i < lines.size) {
            val line = lines[i]
            val trimmed = line.trim()

            if (trimmed.isEmpty()) {
                i++
                continue
            }

            // 1. Fenced code block (``` or ~~~), supports unclosed streaming fences
            if (trimmed.startsWith("```") || trimmed.startsWith("~~~")) {
                val fence = trimmed.take(3)
                val lang = trimmed.substring(3).trim().split(Regex("\\s+")).firstOrNull().orEmpty()
                i++
                val codeLines = mutableListOf<String>()
                var closed = false
                while (i < lines.size) {
                    if (lines[i].trim().startsWith(fence)) {
                        closed = true
                        i++
                        break
                    }
                    codeLines += lines[i]
                    i++
                }
                blocks += Block.CodeBlock(language = lang, code = codeLines.joinToString("\n"), isClosed = closed)
                continue
            }

            // 2. Display Math block: $$ ... $$ or \[ ... \] or \begin{...}...\end{...}
            if (trimmed.startsWith("$$")) {
                if (trimmed.length > 4 && trimmed.endsWith("$$")) {
                    blocks += Block.MathBlock(trimmed.substring(2, trimmed.length - 2).trim())
                    i++
                    continue
                }
                val firstRemainder = trimmed.removePrefix("$$").trim()
                val mathLines = mutableListOf<String>()
                if (firstRemainder.isNotEmpty()) mathLines += firstRemainder
                i++
                while (i < lines.size) {
                    val cur = lines[i].trim()
                    if (cur.endsWith("$$")) {
                        val beforeClose = cur.removeSuffix("$$").trim()
                        if (beforeClose.isNotEmpty()) mathLines += beforeClose
                        i++
                        break
                    }
                    mathLines += lines[i]
                    i++
                }
                blocks += Block.MathBlock(mathLines.joinToString("\n").trim())
                continue
            }

            if (trimmed.startsWith("\\[")) {
                if (trimmed.endsWith("\\]") && trimmed.length > 4) {
                    blocks += Block.MathBlock(trimmed.substring(2, trimmed.length - 2).trim())
                    i++
                    continue
                }
                val firstRem = trimmed.removePrefix("\\[").trim()
                val mathLines = mutableListOf<String>()
                if (firstRem.isNotEmpty()) mathLines += firstRem
                i++
                while (i < lines.size) {
                    val cur = lines[i].trim()
                    if (cur.endsWith("\\]")) {
                        val before = cur.removeSuffix("\\]").trim()
                        if (before.isNotEmpty()) mathLines += before
                        i++
                        break
                    }
                    mathLines += lines[i]
                    i++
                }
                blocks += Block.MathBlock(mathLines.joinToString("\n").trim())
                continue
            }

            val envMatch = envStartRegex.find(trimmed)
            if (envMatch != null) {
                val envName = envMatch.groupValues[1]
                val endTag = "\\end{$envName}"
                val mathLines = mutableListOf<String>()
                while (i < lines.size) {
                    mathLines += lines[i]
                    if (lines[i].contains(endTag)) {
                        i++
                        break
                    }
                    i++
                }
                blocks += Block.MathBlock(mathLines.joinToString("\n").trim())
                continue
            }

            // 3. Thematic break
            if (hrRegex.matches(trimmed)) {
                blocks += Block.ThematicBreak
                i++
                continue
            }

            // 4. ATX Heading (# .. ######)
            val hMatch = headingRegex.matchEntire(trimmed)
            if (hMatch != null) {
                blocks += Block.Heading(
                    level = hMatch.groupValues[1].length.coerceIn(1, 6),
                    text = hMatch.groupValues[2]
                )
                i++
                continue
            }

            // 5. GFM Pipe Table
            if (trimmed.contains('|') && i + 1 < lines.size && isTableSeparatorLine(lines[i + 1])) {
                val headers = splitTableCells(trimmed)
                val aligns = parseTableAlignments(lines[i + 1], headers.size)
                i += 2
                val rows = mutableListOf<List<String>>()
                while (i < lines.size && lines[i].trim().isNotEmpty() && lines[i].contains('|')) {
                    val cells = splitTableCells(lines[i].trim())
                    val normalized = List(headers.size) { col -> cells.getOrElse(col) { "" } }
                    rows += normalized
                    i++
                }
                blocks += Block.Table(headers = headers, alignments = aligns, rows = rows)
                continue
            }

            // 6. Blockquote / Callout (> [!NOTE] ...)
            if (trimmed.startsWith(">")) {
                val quoteLines = mutableListOf<String>()
                while (i < lines.size && lines[i].trim().startsWith(">")) {
                    quoteLines += lines[i].trim().removePrefix(">").removePrefix(" ")
                    i++
                }
                var alertType: String? = null
                if (quoteLines.isNotEmpty()) {
                    val first = quoteLines[0].trim()
                    val calloutMatch = Regex("^\\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\\]\\s*(.*)$", RegexOption.IGNORE_CASE)
                        .matchEntire(first)
                    if (calloutMatch != null) {
                        alertType = calloutMatch.groupValues[1].uppercase()
                        val rest = calloutMatch.groupValues[2].trim()
                        if (rest.isEmpty()) quoteLines.removeAt(0) else quoteLines[0] = rest
                    }
                }
                blocks += Block.BlockQuote(alertType = alertType, content = quoteLines.joinToString("\n").trim())
                continue
            }

            // 7. Bullet / Task List
            if (bulletRegex.matches(line)) {
                val items = mutableListOf<ListItem>()
                while (i < lines.size) {
                    val m = bulletRegex.matchEntire(lines[i]) ?: break
                    val indent = m.groupValues[1].length / 2
                    val checkToken = m.groupValues[2]
                    val checked = when {
                        checkToken.isEmpty() -> null
                        checkToken.equals("x", ignoreCase = true) -> true
                        else -> false
                    }
                    items += ListItem(indentLevel = indent.coerceIn(0, 3), checked = checked, text = m.groupValues[3].trim())
                    i++
                }
                blocks += Block.BulletList(items)
                continue
            }

            // 8. Ordered List
            if (orderedRegex.matches(line)) {
                val items = mutableListOf<OrderedItem>()
                while (i < lines.size) {
                    val m = orderedRegex.matchEntire(lines[i]) ?: break
                    val indent = m.groupValues[1].length / 2
                    val num = m.groupValues[2].toIntOrNull() ?: (items.size + 1)
                    items += OrderedItem(number = num, indentLevel = indent.coerceIn(0, 3), text = m.groupValues[3].trim())
                    i++
                }
                blocks += Block.OrderedList(items)
                continue
            }

            // 9. Paragraph (collect contiguous plain/inline lines)
            val paraLines = mutableListOf<String>()
            while (i < lines.size) {
                val cur = lines[i]
                val curTrim = cur.trim()
                if (curTrim.isEmpty() ||
                    curTrim.startsWith("```") ||
                    curTrim.startsWith("~~~") ||
                    curTrim.startsWith("$$") ||
                    curTrim.startsWith("\\[") ||
                    envStartRegex.containsMatchIn(curTrim) ||
                    hrRegex.matches(curTrim) ||
                    headingRegex.matches(curTrim) ||
                    curTrim.startsWith(">") ||
                    bulletRegex.matches(cur) ||
                    orderedRegex.matches(cur) ||
                    (curTrim.contains('|') && i + 1 < lines.size && isTableSeparatorLine(lines[i + 1]))
                ) {
                    break
                }
                paraLines += cur
                i++
            }
            if (paraLines.isNotEmpty()) {
                blocks += Block.Paragraph(paraLines.joinToString("\n"))
            } else {
                i++
            }
        }

        return blocks
    }

    private fun isTableSeparatorLine(line: String): Boolean {
        val trimmed = line.trim()
        if (!trimmed.contains('|') || !trimmed.contains('-')) return false
        val cells = splitTableCells(trimmed)
        return cells.isNotEmpty() && cells.all { tableSepCellRegex.matches(it.trim()) }
    }

    private fun splitTableCells(line: String): List<String> {
        val stripped = line.trim().removePrefix("|").removeSuffix("|")
        return stripped.split('|').map { it.trim() }
    }

    private fun parseTableAlignments(sepLine: String, count: Int): List<TableAlign> {
        val raw = splitTableCells(sepLine)
        return List(count) { idx ->
            val cell = raw.getOrElse(idx) { "" }.trim()
            when {
                cell.startsWith(":") && cell.endsWith(":") -> TableAlign.CENTER
                cell.endsWith(":") -> TableAlign.RIGHT
                else -> TableAlign.LEFT
            }
        }
    }
}

/**
 * Converts LaTeX / KaTeX math expressions into typographically styled AnnotatedStrings and
 * structured equation segments (stacked fractions, matrices, baseline-shifted super/subscripts,
 * Greek symbols, operators, and Blackboard Bold sets) completely offline.
 */
object LatexMathFormatter {

    data class TopLevelFraction(val prefix: String, val numerator: String, val denominator: String, val suffix: String)

    private val symbolMap = mapOf(
        "\\alpha" to "α", "\\beta" to "β", "\\gamma" to "γ", "\\delta" to "δ",
        "\\epsilon" to "ϵ", "\\varepsilon" to "ε", "\\zeta" to "ζ", "\\eta" to "η",
        "\\theta" to "θ", "\\vartheta" to "ϑ", "\\iota" to "ι", "\\kappa" to "κ",
        "\\lambda" to "λ", "\\mu" to "μ", "\\nu" to "ν", "\\xi" to "ξ",
        "\\pi" to "π", "\\rho" to "ρ", "\\sigma" to "σ", "\\tau" to "τ",
        "\\upsilon" to "υ", "\\phi" to "ϕ", "\\varphi" to "φ", "\\chi" to "χ",
        "\\psi" to "ψ", "\\omega" to "ω",
        "\\Gamma" to "Γ", "\\Delta" to "Δ", "\\Theta" to "Θ", "\\Lambda" to "Λ",
        "\\Xi" to "Ξ", "\\Pi" to "Π", "\\Sigma" to "Σ", "\\Phi" to "Φ",
        "\\Psi" to "Ψ", "\\Omega" to "Ω",
        "\\sum" to "∑", "\\prod" to "∏", "\\int" to "∫", "\\oint" to "∮",
        "\\partial" to "∂", "\\nabla" to "∇", "\\infty" to "∞",
        "\\pm" to "±", "\\mp" to "∓", "\\times" to "×", "\\cdot" to "·", "\\div" to "÷",
        "\\neq" to "≠", "\\ne" to "≠", "\\leq" to "≤", "\\le" to "≤",
        "\\geq" to "≥", "\\ge" to "≥", "\\approx" to "≈", "\\equiv" to "≡",
        "\\sim" to "∼", "\\propto" to "∝", "\\ll" to "≪", "\\gg" to "≫",
        "\\in" to "∈", "\\notin" to "∉", "\\subset" to "⊂", "\\subseteq" to "⊆",
        "\\supset" to "⊃", "\\supseteq" to "⊇", "\\cup" to "∪", "\\cap" to "∩",
        "\\emptyset" to "∅", "\\forall" to "∀", "\\exists" to "∃", "\\neg" to "¬",
        "\\land" to "∧", "\\lor" to "∨", "\\oplus" to "⊕", "\\otimes" to "⊗",
        "\\rightarrow" to "→", "\\to" to "→", "\\leftarrow" to "←",
        "\\Rightarrow" to "⇒", "\\implies" to "⟹", "\\Leftarrow" to "⇐",
        "\\leftrightarrow" to "↔", "\\Leftrightarrow" to "⇔", "\\iff" to "⟺",
        "\\mapsto" to "↦", "\\uparrow" to "↑", "\\downarrow" to "↓",
        "\\dots" to "…", "\\ldots" to "…", "\\cdots" to "⋯", "\\vdots" to "⋮",
        "\\therefore" to "∴", "\\because" to "∵", "\\angle" to "∠", "\\perp" to "⊥",
        "\\parallel" to "∥", "\\triangle" to "△", "\\circ" to "∘", "\\star" to "⋆",
        "\\lfloor" to "⌊", "\\rfloor" to "⌋", "\\lceil" to "⌈", "\\rceil" to "⌉",
        "\\langle" to "⟨", "\\rangle" to "⟩",
        "\\quad" to "  ", "\\qquad" to "    ", "\\," to " ", "\\;" to " ", "\\:" to " ", "\\!" to ""
    )

    private val blackboardMap = mapOf(
        "R" to "ℝ", "N" to "ℕ", "Z" to "ℤ", "Q" to "ℚ", "C" to "ℂ", "E" to "𝔼", "P" to "ℙ"
    )

    private val functionNames = setOf(
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "sup", "inf", "max", "min",
        "arg", "argmax", "argmin", "det", "dim", "ker", "gcd", "mod", "softmax"
    )

    /**
     * Detects a single primary `\frac{num}{den}` in a display equation so we can render a true
     * stacked horizontal fraction bar (e.g., `x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}`).
     */
    fun extractTopLevelFraction(latex: String): TopLevelFraction? {
        val clean = latex.trim()
        if (clean.contains('\n') || clean.contains("\\begin{")) return null
        val fracMatch = Regex("\\\\d?frac\\s*\\{").find(clean) ?: return null
        val numOpen = fracMatch.range.last
        val (numContent, afterNum) = readBraceGroup(clean, numOpen) ?: return null
        var ws = afterNum
        while (ws < clean.length && clean[ws].isWhitespace()) ws++
        if (ws >= clean.length || clean[ws] != '{') return null
        val (denContent, afterDen) = readBraceGroup(clean, ws) ?: return null
        val prefix = clean.substring(0, fracMatch.range.first).trim()
        val suffix = clean.substring(afterDen).trim()
        // Only promote to stacked bar if suffix doesn't contain another top-level fraction
        if (suffix.contains("\\frac") || suffix.contains("\\dfrac")) return null
        return TopLevelFraction(prefix, numContent, denContent, suffix)
    }

    fun formatMathAnnotated(
        latex: String,
        mathColor: Color,
        operatorColor: Color
    ): AnnotatedString = buildAnnotatedString {
        val normalized = preprocessEnvironments(latex.trim())
        appendMathTokens(normalized, mathColor, operatorColor)
    }

    private fun preprocessEnvironments(input: String): String {
        var s = input
            .replace("\\left(", "(")
            .replace("\\right)", ")")
            .replace("\\left[", "[")
            .replace("\\right]", "]")
            .replace("\\left\\{", "{")
            .replace("\\right\\}", "}")
            .replace("\\left|", "|")
            .replace("\\right|", "|")
            .replace("\\left.", "")
            .replace("\\right.", "")

        // Aligned / cases / matrix environments
        val envRegex = Regex("\\\\begin\\{(aligned|align\\*?|equation\\*?|bmatrix|pmatrix|vmatrix|matrix|cases)\\}([\\s\\S]*?)\\\\end\\{\\1\\}")
        s = envRegex.replace(s) { m ->
            val env = m.groupValues[1]
            val body = m.groupValues[2].trim()
            val rows = body.split(Regex("\\\\\\\\\\s*")).map { it.trim() }.filter { it.isNotEmpty() }
            when (env) {
                "bmatrix", "pmatrix", "vmatrix", "matrix" -> {
                    val (lDelim, rDelim) = when (env) {
                        "bmatrix" -> "[" to "]"
                        "pmatrix" -> "(" to ")"
                        "vmatrix" -> "|" to "|"
                        else -> "" to ""
                    }
                    rows.joinToString("\n") { row ->
                        val cols = row.split("&").joinToString("   ") { it.trim() }
                        "$lDelim $cols $rDelim".trim()
                    }
                }
                "cases" -> rows.joinToString("\n") { row ->
                    "{ " + row.split("&").joinToString("   if ") { it.trim() }
                }
                else -> rows.joinToString("\n") { row ->
                    row.replace("&", " ").replace(Regex("\\s{2,}"), " ").trim()
                }
            }
        }
        return s
    }

    private fun AnnotatedString.Builder.appendMathTokens(
        expr: String,
        mathColor: Color,
        operatorColor: Color,
        scaleEm: Double = 1.0,
        shift: BaselineShift = BaselineShift.None
    ) {
        var i = 0
        val baseStyle = SpanStyle(
            color = mathColor,
            fontSize = if (scaleEm != 1.0) scaleEm.em else androidx.compose.ui.unit.TextUnit.Unspecified,
            baselineShift = shift
        )
        while (i < expr.length) {
            val ch = expr[i]
            when {
                ch == '\\' -> {
                    // Escaped braces or spacing
                    if (i + 1 < expr.length && expr[i + 1] in charArrayOf('{', '}', '%', '_', '&', '#', '$')) {
                        withStyle(baseStyle) { append(expr[i + 1]) }
                        i += 2
                        continue
                    }
                    if (i + 1 < expr.length && expr[i + 1] in charArrayOf(',', ';', ':', '!')) {
                        val key = expr.substring(i, i + 2)
                        withStyle(baseStyle) { append(symbolMap[key] ?: " ") }
                        i += 2
                        continue
                    }
                    if (i + 1 < expr.length && expr[i + 1] == '\\') {
                        append("\n")
                        i += 2
                        continue
                    }
                    // Read command name
                    var end = i + 1
                    while (end < expr.length && expr[end].isLetter()) end++
                    val cmd = expr.substring(i, end)
                    val cmdName = cmd.removePrefix("\\")
                    i = end

                    when (cmdName) {
                        "frac", "dfrac", "tfrac" -> {
                            while (i < expr.length && expr[i].isWhitespace()) i++
                            val numGroup = if (i < expr.length && expr[i] == '{') readBraceGroup(expr, i) else null
                            if (numGroup != null) {
                                i = numGroup.second
                                while (i < expr.length && expr[i].isWhitespace()) i++
                                val denGroup = if (i < expr.length && expr[i] == '{') readBraceGroup(expr, i) else null
                                if (denGroup != null) {
                                    i = denGroup.second
                                    val simpleNum = numGroup.first.length <= 3
                                    val simpleDen = denGroup.first.length <= 3
                                    if (!simpleNum) withStyle(baseStyle.copy(color = operatorColor)) { append("(") }
                                    appendMathTokens(numGroup.first, mathColor, operatorColor, scaleEm, shift)
                                    if (!simpleNum) withStyle(baseStyle.copy(color = operatorColor)) { append(")") }
                                    withStyle(baseStyle.copy(color = operatorColor, fontWeight = FontWeight.Bold)) { append(" / ") }
                                    if (!simpleDen) withStyle(baseStyle.copy(color = operatorColor)) { append("(") }
                                    appendMathTokens(denGroup.first, mathColor, operatorColor, scaleEm, shift)
                                    if (!simpleDen) withStyle(baseStyle.copy(color = operatorColor)) { append(")") }
                                    continue
                                }
                            }
                        }
                        "sqrt" -> {
                            var rootIndex: String? = null
                            if (i < expr.length && expr[i] == '[') {
                                val closeBr = expr.indexOf(']', i + 1)
                                if (closeBr > i) {
                                    rootIndex = expr.substring(i + 1, closeBr)
                                    i = closeBr + 1
                                }
                            }
                            if (!rootIndex.isNullOrBlank()) {
                                appendMathTokens(rootIndex, operatorColor, operatorColor, scaleEm * 0.72, BaselineShift.Superscript)
                            }
                            withStyle(baseStyle.copy(color = operatorColor, fontWeight = FontWeight.Bold)) { append("√") }
                            if (i < expr.length && expr[i] == '{') {
                                val grp = readBraceGroup(expr, i)
                                if (grp != null) {
                                    i = grp.second
                                    val needsParens = grp.first.length > 2
                                    if (needsParens) withStyle(baseStyle.copy(color = operatorColor)) { append("(") }
                                    appendMathTokens(grp.first, mathColor, operatorColor, scaleEm, shift)
                                    if (needsParens) withStyle(baseStyle.copy(color = operatorColor)) { append(")") }
                                    continue
                                }
                            }
                        }
                        "text", "textrm", "mathrm", "operatorname" -> {
                            if (i < expr.length && expr[i] == '{') {
                                val grp = readBraceGroup(expr, i)
                                if (grp != null) {
                                    i = grp.second
                                    withStyle(baseStyle.copy(fontStyle = FontStyle.Normal)) { append(grp.first) }
                                    continue
                                }
                            }
                        }
                        "mathbf", "boldsymbol" -> {
                            if (i < expr.length && expr[i] == '{') {
                                val grp = readBraceGroup(expr, i)
                                if (grp != null) {
                                    i = grp.second
                                    withStyle(baseStyle.copy(fontWeight = FontWeight.Bold)) {
                                        appendMathTokens(grp.first, mathColor, operatorColor, scaleEm, shift)
                                    }
                                    continue
                                }
                            }
                        }
                        "mathbb" -> {
                            if (i < expr.length && expr[i] == '{') {
                                val grp = readBraceGroup(expr, i)
                                if (grp != null) {
                                    i = grp.second
                                    val mapped = blackboardMap[grp.first.trim()] ?: grp.first
                                    withStyle(baseStyle.copy(fontWeight = FontWeight.Bold)) { append(mapped) }
                                    continue
                                }
                            }
                        }
                        "hat", "bar", "vec", "tilde" -> {
                            val combining = when (cmdName) {
                                "hat" -> "\u0302"
                                "bar" -> "\u0304"
                                "vec" -> "\u20D7"
                                else -> "\u0303"
                            }
                            if (i < expr.length && expr[i] == '{') {
                                val grp = readBraceGroup(expr, i)
                                if (grp != null) {
                                    i = grp.second
                                    withStyle(baseStyle.copy(fontStyle = FontStyle.Italic)) {
                                        append(grp.first)
                                        append(combining)
                                    }
                                    continue
                                }
                            }
                        }
                        else -> {
                            val sym = symbolMap[cmd]
                            if (sym != null) {
                                withStyle(baseStyle.copy(color = if (cmdName in setOf("sum", "prod", "int", "oint")) operatorColor else mathColor)) {
                                    append(sym)
                                }
                            } else if (cmdName in functionNames) {
                                withStyle(baseStyle.copy(fontStyle = FontStyle.Normal, fontWeight = FontWeight.Medium)) {
                                    append(cmdName)
                                }
                            } else {
                                withStyle(baseStyle) { append(cmdName) }
                            }
                        }
                    }
                }

                ch == '^' || ch == '_' -> {
                    val isSup = ch == '^'
                    val subShift = if (isSup) BaselineShift.Superscript else BaselineShift.Subscript
                    val subScale = (scaleEm * 0.76).coerceAtLeast(0.62)
                    i++
                    if (i < expr.length && expr[i] == '{') {
                        val grp = readBraceGroup(expr, i)
                        if (grp != null) {
                            i = grp.second
                            appendMathTokens(grp.first, mathColor, operatorColor, subScale, subShift)
                            continue
                        }
                    }
                    if (i < expr.length) {
                        if (expr[i] == '\\') {
                            var end = i + 1
                            while (end < expr.length && expr[end].isLetter()) end++
                            val subCmd = expr.substring(i, end)
                            i = end
                            appendMathTokens(subCmd, mathColor, operatorColor, subScale, subShift)
                        } else {
                            val token = expr[i].toString()
                            i++
                            appendMathTokens(token, mathColor, operatorColor, subScale, subShift)
                        }
                    }
                }

                ch == '{' || ch == '}' -> {
                    i++
                }

                ch in charArrayOf('+', '-', '=', '<', '>', '/', '*', '(', ')', '[', ']') -> {
                    val displayOp = if (ch == '-') "−" else ch.toString()
                    withStyle(baseStyle.copy(color = operatorColor)) { append(displayOp) }
                    i++
                }

                ch.isLetter() -> {
                    withStyle(baseStyle.copy(fontStyle = FontStyle.Italic)) { append(ch) }
                    i++
                }

                else -> {
                    withStyle(baseStyle) { append(ch) }
                    i++
                }
            }
        }
    }

    fun readBraceGroup(s: String, openIdx: Int): Pair<String, Int>? {
        if (openIdx >= s.length || s[openIdx] != '{') return null
        var depth = 0
        var i = openIdx
        while (i < s.length) {
            if (s[i] == '\\' && i + 1 < s.length) {
                i += 2
                continue
            }
            if (s[i] == '{') depth++
            else if (s[i] == '}') {
                depth--
                if (depth == 0) {
                    return s.substring(openIdx + 1, i) to (i + 1)
                }
            }
            i++
        }
        return s.substring(openIdx + 1) to s.length
    }
}

/**
 * Multi-language lexical syntax highlighter for fenced code blocks in chat.
 */
object CodeSyntaxHighlighter {

    private val commonKeywords = setOf(
        "fun", "val", "var", "class", "object", "interface", "data", "sealed", "enum", "when",
        "if", "else", "for", "while", "do", "return", "break", "continue", "try", "catch", "finally",
        "throw", "import", "package", "private", "public", "protected", "internal", "override",
        "suspend", "inline", "reified", "companion", "init", "by", "where", "in", "is", "as",
        "def", "lambda", "yield", "from", "with", "async", "await", "pass", "raise", "except",
        "elif", "global", "nonlocal", "assert", "del", "True", "False", "None", "self",
        "function", "const", "let", "export", "default", "new", "this", "super", "extends",
        "implements", "static", "void", "int", "long", "float", "double", "bool", "boolean",
        "char", "struct", "namespace", "template", "typename", "auto", "constexpr", "nullptr",
        "fn", "mut", "pub", "impl", "trait", "match", "use", "mod", "crate", "move",
        "SELECT", "FROM", "WHERE", "JOIN", "LEFT", "INNER", "GROUP", "BY", "ORDER", "INSERT",
        "UPDATE", "DELETE", "CREATE", "TABLE", "LIMIT", "AND", "OR", "NOT", "NULL", "true", "false", "null"
    )

    private val darkKeywordColor = Color(0xFFC084FC)
    private val darkStringColor = Color(0xFF4ADE80)
    private val darkCommentColor = Color(0xFF8E8E8E)
    private val darkNumberColor = Color(0xFFFB923C)
    private val darkTypeColor = Color(0xFF60A5FA)
    private val darkFuncColor = Color(0xFFFACC15)
    private val darkDefaultCodeColor = Color(0xFFECECEC)

    private val lightKeywordColor = Color(0xFF7C3AED)
    private val lightStringColor = Color(0xFF059669)
    private val lightCommentColor = Color(0xFF6B7280)
    private val lightNumberColor = Color(0xFFC2410C)
    private val lightTypeColor = Color(0xFF0284C7)
    private val lightFuncColor = Color(0xFFB45309)
    private val lightDefaultCodeColor = Color(0xFF1F2937)

    fun highlight(code: String, language: String, isDark: Boolean = true): AnnotatedString = buildAnnotatedString {
        val keywordColor = if (isDark) darkKeywordColor else lightKeywordColor
        val stringColor = if (isDark) darkStringColor else lightStringColor
        val commentColor = if (isDark) darkCommentColor else lightCommentColor
        val numberColor = if (isDark) darkNumberColor else lightNumberColor
        val typeColor = if (isDark) darkTypeColor else lightTypeColor
        val funcColor = if (isDark) darkFuncColor else lightFuncColor
        val defaultCodeColor = if (isDark) darkDefaultCodeColor else lightDefaultCodeColor
        val lang = language.lowercase()
        val hashComments = lang in setOf("py", "python", "sh", "bash", "zsh", "yaml", "yml", "toml", "r", "ruby", "dockerfile")
        val sqlComments = lang == "sql"

        var i = 0
        while (i < code.length) {
            val ch = code[i]

            // 1. Block comment /* ... */
            if (!hashComments && i + 1 < code.length && ch == '/' && code[i + 1] == '*') {
                val end = code.indexOf("*/", i + 2).let { if (it < 0) code.length else it + 2 }
                withStyle(SpanStyle(color = commentColor, fontStyle = FontStyle.Italic)) {
                    append(code.substring(i, end))
                }
                i = end
                continue
            }

            // 2. Single-line comments (//, #, --)
            val isLineComment = (!hashComments && i + 1 < code.length && ch == '/' && code[i + 1] == '/') ||
                (hashComments && ch == '#') ||
                (sqlComments && i + 1 < code.length && ch == '-' && code[i + 1] == '-') ||
                (ch == '#' && (i == 0 || code[i - 1] == '\n') && code.startsWith("#include", i).not() && code.startsWith("#define", i).not() && lang.isEmpty())

            if (isLineComment) {
                val end = code.indexOf('\n', i).let { if (it < 0) code.length else it }
                withStyle(SpanStyle(color = commentColor, fontStyle = FontStyle.Italic)) {
                    append(code.substring(i, end))
                }
                i = end
                continue
            }

            // 3. C/C++ preprocessor (#include, #define)
            if (ch == '#' && (lang in setOf("c", "cpp", "c++", "h", "hpp"))) {
                val end = code.indexOf('\n', i).let { if (it < 0) code.length else it }
                withStyle(SpanStyle(color = keywordColor)) {
                    append(code.substring(i, end))
                }
                i = end
                continue
            }

            // 4. Triple-quoted strings (""" or ''')
            if (i + 2 < code.length &&
                ((ch == '"' && code[i + 1] == '"' && code[i + 2] == '"') ||
                    (ch == '\'' && code[i + 1] == '\'' && code[i + 2] == '\''))
            ) {
                val delim = code.substring(i, i + 3)
                val end = code.indexOf(delim, i + 3).let { if (it < 0) code.length else it + 3 }
                withStyle(SpanStyle(color = stringColor)) {
                    append(code.substring(i, end))
                }
                i = end
                continue
            }

            // 5. Quoted strings ("...", '...', `...`)
            if (ch == '"' || ch == '\'' || ch == '`') {
                var j = i + 1
                while (j < code.length && code[j] != ch && code[j] != '\n') {
                    if (code[j] == '\\' && j + 1 < code.length) j += 2 else j++
                }
                if (j < code.length && code[j] == ch) j++
                withStyle(SpanStyle(color = stringColor)) {
                    append(code.substring(i, j))
                }
                i = j
                continue
            }

            // 6. Annotations / Decorators (@Composable, @dataclass)
            if (ch == '@' && i + 1 < code.length && code[i + 1].isLetter()) {
                var j = i + 1
                while (j < code.length && (code[j].isLetterOrDigit() || code[j] == '_')) j++
                withStyle(SpanStyle(color = typeColor)) {
                    append(code.substring(i, j))
                }
                i = j
                continue
            }

            // 7. Numeric literals
            if (ch.isDigit() && (i == 0 || !code[i - 1].isLetterOrDigit())) {
                var j = i
                while (j < code.length && (code[j].isLetterOrDigit() || code[j] == '.' || code[j] == '_')) j++
                withStyle(SpanStyle(color = numberColor)) {
                    append(code.substring(i, j))
                }
                i = j
                continue
            }

            // 8. Identifiers, Keywords, Types, Function calls
            if (ch.isLetter() || ch == '_') {
                var j = i
                while (j < code.length && (code[j].isLetterOrDigit() || code[j] == '_')) j++
                val word = code.substring(i, j)
                val nextChar = code.getOrNull(j)
                val color = when {
                    word in commonKeywords -> keywordColor
                    word.first().isUpperCase() && word.any { it.isLowerCase() } -> typeColor
                    nextChar == '(' -> funcColor
                    else -> defaultCodeColor
                }
                val weight = if (word in commonKeywords) FontWeight.SemiBold else FontWeight.Normal
                withStyle(SpanStyle(color = color, fontWeight = weight)) {
                    append(word)
                }
                i = j
                continue
            }

            withStyle(SpanStyle(color = defaultCodeColor)) {
                append(ch)
            }
            i++
        }
    }
}

/**
 * Top-level composable rendering rich Markdown, syntax-highlighted code blocks, GFM tables,
 * callout quotes, and LaTeX/KaTeX equations inside EdgeMesh chat bubbles.
 */
@Composable
fun MarkdownMessageContent(
    markdown: String,
    textColor: Color,
    isStreaming: Boolean = false,
    modifier: Modifier = Modifier
) {
    val blocks = remember(markdown) { MarkdownMathParser.parseBlocks(markdown) }
    val tokens = EdgeMeshThemeTokens.colors

    val content: @Composable () -> Unit = {
        Column(
            modifier = modifier.fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (blocks.isEmpty()) {
                Text(
                    text = markdown,
                    style = MaterialTheme.typography.bodyMedium,
                    color = textColor
                )
            } else {
                blocks.forEach { block ->
                    when (block) {
                        is MarkdownMathParser.Block.Heading -> HeadingView(block, textColor)
                        is MarkdownMathParser.Block.Paragraph -> InlineMarkdownText(
                            raw = block.text,
                            textColor = textColor,
                            style = MaterialTheme.typography.bodyMedium.copy(lineHeight = 22.sp)
                        )
                        is MarkdownMathParser.Block.CodeBlock -> CodeBlockCard(block)
                        is MarkdownMathParser.Block.MathBlock -> LatexEquationCard(block.latex)
                        is MarkdownMathParser.Block.BulletList -> BulletListView(block, textColor)
                        is MarkdownMathParser.Block.OrderedList -> OrderedListView(block, textColor)
                        is MarkdownMathParser.Block.BlockQuote -> BlockQuoteCard(block, textColor)
                        is MarkdownMathParser.Block.Table -> MarkdownTableCard(block, textColor)
                        MarkdownMathParser.Block.ThematicBreak -> HorizontalDivider(
                            color = tokens.borderStrong,
                            thickness = 1.dp,
                            modifier = Modifier.padding(vertical = 4.dp)
                        )
                    }
                }
            }
        }
    }

    // Avoid expensive SelectionRegistrar layout passes while tokens are actively streaming
    if (isStreaming) {
        content()
    } else {
        SelectionContainer {
            content()
        }
    }
}

@Composable
private fun HeadingView(heading: MarkdownMathParser.Block.Heading, textColor: Color) {
    val tokens = EdgeMeshThemeTokens.colors
    val style = when (heading.level) {
        1 -> MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Bold)
        2 -> MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold)
        3 -> MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        else -> MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold)
    }
    Column(modifier = Modifier.padding(top = if (heading.level <= 2) 4.dp else 2.dp)) {
        InlineMarkdownText(raw = heading.text, textColor = textColor, style = style)
        if (heading.level <= 2) {
            Spacer(Modifier.height(4.dp))
            HorizontalDivider(color = tokens.borderSubtle, thickness = 1.dp)
        }
    }
}

@Composable
fun InlineMarkdownText(
    raw: String,
    textColor: Color,
    style: androidx.compose.ui.text.TextStyle = MaterialTheme.typography.bodyMedium,
    textAlign: TextAlign = TextAlign.Start,
    modifier: Modifier = Modifier
) {
    val tokens = EdgeMeshThemeTokens.colors
    val annotated = remember(raw, textColor, tokens.isDark) {
        buildInlineMarkdown(
            text = raw,
            baseColor = textColor,
            codeBg = tokens.surfaceElevated,
            codeFg = tokens.textPrimary,
            mathFg = tokens.textPrimary,
            mathOpFg = tokens.textSecondary,
            linkFg = tokens.pipelineCyan
        )
    }
    Text(
        text = annotated,
        style = style,
        textAlign = textAlign,
        modifier = modifier
    )
}

internal fun buildInlineMarkdown(
    text: String,
    baseColor: Color,
    codeBg: Color,
    codeFg: Color,
    mathFg: Color,
    mathOpFg: Color,
    linkFg: Color
): AnnotatedString = buildAnnotatedString {
    var i = 0
    while (i < text.length) {
        // Escaped character (e.g. \$100 literal dollar)
        if (text[i] == '\\' && i + 1 < text.length && text[i + 1] in charArrayOf('$', '*', '_', '`', '~', '[', ']')) {
            withStyle(SpanStyle(color = baseColor)) { append(text[i + 1]) }
            i += 2
            continue
        }

        // 1. Inline code `...`
        if (text[i] == '`') {
            val close = text.indexOf('`', i + 1)
            if (close > i) {
                val snippet = text.substring(i + 1, close)
                withStyle(
                    SpanStyle(
                        color = codeFg,
                        background = codeBg,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 0.92.em
                    )
                ) {
                    append(" $snippet ")
                }
                i = close + 1
                continue
            }
        }

        // 2. Explicit inline LaTeX \( ... \)
        if (text.startsWith("\\(", i)) {
            val close = text.indexOf("\\)", i + 2)
            if (close > i) {
                val latex = text.substring(i + 2, close)
                withStyle(SpanStyle(background = codeBg.copy(alpha = 0.65f))) {
                    append(" ")
                    append(LatexMathFormatter.formatMathAnnotated(latex, mathFg, mathOpFg))
                    append(" ")
                }
                i = close + 2
                continue
            }
        }

        // 3. Inline math $...$ (avoid matching plain currency like "$100 and $200")
        if (text[i] == '$' && (i + 1 < text.length && text[i + 1] != '$' && !text[i + 1].isWhitespace())) {
            val close = findClosingInlineDollar(text, i + 1)
            if (close > i) {
                val candidate = text.substring(i + 1, close)
                val looksLikeCurrencyOnly = candidate.all { it.isDigit() || it == ',' || it == '.' } &&
                    (close + 1 < text.length && text[close + 1].isLetterOrDigit())
                if (!looksLikeCurrencyOnly) {
                    withStyle(SpanStyle(background = codeBg.copy(alpha = 0.55f))) {
                        append(LatexMathFormatter.formatMathAnnotated(candidate, mathFg, mathOpFg))
                    }
                    i = close + 1
                    continue
                }
            }
        }

        // 4. Bold + Italic ***...***
        if (text.startsWith("***", i)) {
            val close = text.indexOf("***", i + 3)
            if (close > i) {
                withStyle(SpanStyle(color = baseColor, fontWeight = FontWeight.Bold, fontStyle = FontStyle.Italic)) {
                    append(buildInlineMarkdown(text.substring(i + 3, close), baseColor, codeBg, codeFg, mathFg, mathOpFg, linkFg))
                }
                i = close + 3
                continue
            }
        }

        // 5. Bold **...** or __...__
        if (text.startsWith("**", i) || text.startsWith("__", i)) {
            val delim = text.substring(i, i + 2)
            val close = text.indexOf(delim, i + 2)
            if (close > i) {
                withStyle(SpanStyle(color = baseColor, fontWeight = FontWeight.Bold)) {
                    append(buildInlineMarkdown(text.substring(i + 2, close), baseColor, codeBg, codeFg, mathFg, mathOpFg, linkFg))
                }
                i = close + 2
                continue
            }
        }

        // 6. Strikethrough ~~...~~
        if (text.startsWith("~~", i)) {
            val close = text.indexOf("~~", i + 2)
            if (close > i) {
                withStyle(SpanStyle(color = baseColor.copy(alpha = 0.7f), textDecoration = TextDecoration.LineThrough)) {
                    append(text.substring(i + 2, close))
                }
                i = close + 2
                continue
            }
        }

        // 7. Italic *...* (require non-space inside)
        if (text[i] == '*' && i + 1 < text.length && !text[i + 1].isWhitespace()) {
            val close = text.indexOf('*', i + 1)
            if (close > i && !text[close - 1].isWhitespace() && !text.substring(i + 1, close).contains('\n')) {
                withStyle(SpanStyle(color = baseColor, fontStyle = FontStyle.Italic)) {
                    append(buildInlineMarkdown(text.substring(i + 1, close), baseColor, codeBg, codeFg, mathFg, mathOpFg, linkFg))
                }
                i = close + 1
                continue
            }
        }

        // 8. Markdown Link [label](url)
        if (text[i] == '[') {
            val closeBracket = text.indexOf(']', i + 1)
            if (closeBracket > i && closeBracket + 1 < text.length && text[closeBracket + 1] == '(') {
                val closeParen = text.indexOf(')', closeBracket + 2)
                if (closeParen > closeBracket) {
                    val label = text.substring(i + 1, closeBracket)
                    withStyle(
                        SpanStyle(
                            color = linkFg,
                            fontWeight = FontWeight.Medium,
                            textDecoration = TextDecoration.Underline
                        )
                    ) {
                        append(label)
                    }
                    i = closeParen + 1
                    continue
                }
            }
        }

        withStyle(SpanStyle(color = baseColor)) { append(text[i]) }
        i++
    }
}

private fun findClosingInlineDollar(s: String, start: Int): Int {
    var i = start
    while (i < s.length) {
        if (s[i] == '\n') return -1
        if (s[i] == '\\' && i + 1 < s.length) {
            i += 2
            continue
        }
        if (s[i] == '$' && !s[i - 1].isWhitespace()) {
            return i
        }
        i++
    }
    return -1
}

@Composable
private fun CodeBlockCard(block: MarkdownMathParser.Block.CodeBlock) {
    val tokens = EdgeMeshThemeTokens.colors
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }

    LaunchedEffect(copied) {
        if (copied) {
            delay(1800)
            copied = false
        }
    }

    val highlighted = remember(block.code, block.language, tokens.isDark) {
        CodeSyntaxHighlighter.highlight(block.code, block.language, isDark = tokens.isDark)
    }

    val codeBodyBg = if (tokens.isDark) Color(0xFF0D0D0D) else Color(0xFFF9F9F9)
    val codeHeaderBg = if (tokens.isDark) Color(0xFF2F2F2F) else Color(0xFFECECEC)

    Surface(
        color = codeBodyBg,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(codeHeaderBg)
                    .padding(horizontal = 12.dp, vertical = 7.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = block.language.ifBlank { "code" }.lowercase(),
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.SansSerif,
                    color = tokens.textSecondary
                )
                Surface(
                    onClick = {
                        clipboard.setText(AnnotatedString(block.code))
                        copied = true
                    },
                    color = Color.Transparent,
                    shape = RoundedCornerShape(6.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Icon(
                            imageVector = if (copied) Icons.Rounded.Check else Icons.Rounded.ContentCopy,
                            contentDescription = "Copy code",
                            tint = if (copied) tokens.meshGreen else tokens.textMuted,
                            modifier = Modifier.size(13.dp)
                        )
                        Text(
                            text = if (copied) "Copied" else "Copy",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (copied) tokens.meshGreen else tokens.textMuted
                        )
                    }
                }
            }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(12.dp)
            ) {
                Text(
                    text = highlighted,
                    fontFamily = FontFamily.Monospace,
                    fontSize = 12.5.sp,
                    lineHeight = 19.sp
                )
            }
        }
    }
}

@Composable
private fun LatexEquationCard(latex: String) {
    val tokens = EdgeMeshThemeTokens.colors
    val clipboard = LocalClipboardManager.current
    var copied by remember { mutableStateOf(false) }

    LaunchedEffect(copied) {
        if (copied) {
            delay(1600)
            copied = false
        }
    }

    val mathFg = tokens.textPrimary
    val opFg = tokens.textSecondary
    val topFraction = remember(latex) { LatexMathFormatter.extractTopLevelFraction(latex) }

    Surface(
        color = tokens.surfaceChrome,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Icon(
                        imageVector = Icons.Rounded.Functions,
                        contentDescription = null,
                        tint = tokens.textSecondary,
                        modifier = Modifier.size(14.dp)
                    )
                    Text(
                        text = "Equation",
                        style = MaterialTheme.typography.labelSmall,
                        color = tokens.textSecondary
                    )
                }
                Surface(
                    onClick = {
                        clipboard.setText(AnnotatedString(latex))
                        copied = true
                    },
                    color = Color.Transparent
                ) {
                    Text(
                        text = if (copied) "Copied LaTeX" else "Copy TeX",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (copied) tokens.meshGreen else tokens.textMuted
                    )
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(vertical = 4.dp),
                contentAlignment = Alignment.Center
            ) {
                if (topFraction != null) {
                    // Render KaTeX-style stacked numerator / bar / denominator layout!
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        if (topFraction.prefix.isNotEmpty()) {
                            Text(
                                text = remember(topFraction.prefix) {
                                    LatexMathFormatter.formatMathAnnotated(topFraction.prefix, mathFg, opFg)
                                },
                                fontSize = 16.sp,
                                fontFamily = FontFamily.Serif
                            )
                        }
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier.width(IntrinsicSize.Max)
                        ) {
                            Text(
                                text = remember(topFraction.numerator) {
                                    LatexMathFormatter.formatMathAnnotated(topFraction.numerator, mathFg, opFg)
                                },
                                fontSize = 15.sp,
                                fontFamily = FontFamily.Serif,
                                modifier = Modifier.padding(horizontal = 6.dp)
                            )
                            HorizontalDivider(
                                color = opFg,
                                thickness = 1.5.dp,
                                modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp)
                            )
                            Text(
                                text = remember(topFraction.denominator) {
                                    LatexMathFormatter.formatMathAnnotated(topFraction.denominator, mathFg, opFg)
                                },
                                fontSize = 15.sp,
                                fontFamily = FontFamily.Serif,
                                modifier = Modifier.padding(horizontal = 6.dp)
                            )
                        }
                        if (topFraction.suffix.isNotEmpty()) {
                            Text(
                                text = remember(topFraction.suffix) {
                                    LatexMathFormatter.formatMathAnnotated(topFraction.suffix, mathFg, opFg)
                                },
                                fontSize = 16.sp,
                                fontFamily = FontFamily.Serif
                            )
                        }
                    }
                } else {
                    val formatted = remember(latex) {
                        LatexMathFormatter.formatMathAnnotated(latex, mathFg, opFg)
                    }
                    Text(
                        text = formatted,
                        fontSize = 16.sp,
                        lineHeight = 24.sp,
                        fontFamily = FontFamily.Serif,
                        textAlign = TextAlign.Center
                    )
                }
            }
        }
    }
}

@Composable
private fun BulletListView(list: MarkdownMathParser.Block.BulletList, textColor: Color) {
    val tokens = EdgeMeshThemeTokens.colors
    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
        list.items.forEach { item ->
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = (item.indentLevel * 14).dp),
                verticalAlignment = Alignment.Top,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (item.checked != null) {
                    Icon(
                        imageVector = if (item.checked) Icons.Rounded.CheckBox else Icons.Rounded.CheckBoxOutlineBlank,
                        contentDescription = null,
                        tint = if (item.checked) tokens.meshGreen else tokens.textMuted,
                        modifier = Modifier.padding(top = 3.dp).size(16.dp)
                    )
                } else {
                    val bulletChar = when (item.indentLevel) {
                        0 -> "•"
                        1 -> "◦"
                        else -> "▪"
                    }
                    Text(
                        text = bulletChar,
                        color = tokens.textSecondary,
                        fontWeight = FontWeight.Bold,
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
                InlineMarkdownText(
                    raw = item.text,
                    textColor = textColor,
                    style = MaterialTheme.typography.bodyMedium.copy(lineHeight = 21.sp),
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }
}

@Composable
private fun OrderedListView(list: MarkdownMathParser.Block.OrderedList, textColor: Color) {
    val tokens = EdgeMeshThemeTokens.colors
    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
        list.items.forEach { item ->
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = (item.indentLevel * 14).dp),
                verticalAlignment = Alignment.Top,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "${item.number}.",
                    color = tokens.textSecondary,
                    fontWeight = FontWeight.SemiBold,
                    fontFamily = FontFamily.Monospace,
                    style = MaterialTheme.typography.bodyMedium
                )
                InlineMarkdownText(
                    raw = item.text,
                    textColor = textColor,
                    style = MaterialTheme.typography.bodyMedium.copy(lineHeight = 21.sp),
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }
}

@Composable
private fun BlockQuoteCard(quote: MarkdownMathParser.Block.BlockQuote, textColor: Color) {
    val tokens = EdgeMeshThemeTokens.colors
    val accent = when (quote.alertType) {
        "TIP" -> tokens.meshGreen
        "WARNING", "IMPORTANT" -> tokens.thermalAmber
        "CAUTION" -> tokens.faultRed
        null -> tokens.borderStrong
        else -> tokens.pipelineCyan
    }
    val icon = when (quote.alertType) {
        "TIP" -> Icons.Rounded.Lightbulb
        "WARNING", "CAUTION" -> Icons.Rounded.WarningAmber
        else -> Icons.Rounded.Info
    }

    Surface(
        color = if (quote.alertType == null) tokens.surfaceElevated else accent.copy(alpha = 0.09f),
        shape = RoundedCornerShape(topEnd = 10.dp, bottomEnd = 10.dp, topStart = 4.dp, bottomStart = 4.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(modifier = Modifier.height(IntrinsicSize.Min)) {
            Box(
                modifier = Modifier
                    .width(3.5.dp)
                    .fillMaxHeight()
                    .background(accent)
            )
            Column(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                if (quote.alertType != null) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                        Icon(icon, contentDescription = null, tint = accent, modifier = Modifier.size(15.dp))
                        Text(
                            text = quote.alertType,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold,
                            color = accent
                        )
                    }
                }
                InlineMarkdownText(
                    raw = quote.content,
                    textColor = textColor.copy(alpha = 0.92f),
                    style = MaterialTheme.typography.bodyMedium.copy(fontStyle = if (quote.alertType == null) FontStyle.Italic else FontStyle.Normal)
                )
            }
        }
    }
}

@Composable
private fun MarkdownTableCard(table: MarkdownMathParser.Block.Table, textColor: Color) {
    val tokens = EdgeMeshThemeTokens.colors
    Surface(
        color = tokens.surfaceChrome,
        shape = RoundedCornerShape(10.dp),
        border = BorderStroke(0.5.dp, tokens.borderSubtle),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier
                .horizontalScroll(rememberScrollState())
        ) {
            // Header row
            Row(
                modifier = Modifier
                    .background(tokens.surfaceElevated)
                    .padding(vertical = 8.dp)
            ) {
                table.headers.forEachIndexed { colIdx, header ->
                    val align = when (table.alignments.getOrElse(colIdx) { MarkdownMathParser.TableAlign.LEFT }) {
                        MarkdownMathParser.TableAlign.CENTER -> TextAlign.Center
                        MarkdownMathParser.TableAlign.RIGHT -> TextAlign.End
                        MarkdownMathParser.TableAlign.LEFT -> TextAlign.Start
                    }
                    InlineMarkdownText(
                        raw = header,
                        textColor = tokens.textPrimary,
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                        textAlign = align,
                        modifier = Modifier
                            .widthIn(min = 96.dp, max = 220.dp)
                            .padding(horizontal = 12.dp)
                    )
                }
            }
            HorizontalDivider(color = tokens.borderSubtle, thickness = 1.dp)

            // Body rows
            table.rows.forEachIndexed { rowIdx, row ->
                val rowBg = if (rowIdx % 2 == 1) tokens.surfaceCard else Color.Transparent
                Row(
                    modifier = Modifier
                        .background(rowBg)
                        .padding(vertical = 7.dp)
                ) {
                    row.forEachIndexed { colIdx, cell ->
                        val align = when (table.alignments.getOrElse(colIdx) { MarkdownMathParser.TableAlign.LEFT }) {
                            MarkdownMathParser.TableAlign.CENTER -> TextAlign.Center
                            MarkdownMathParser.TableAlign.RIGHT -> TextAlign.End
                            MarkdownMathParser.TableAlign.LEFT -> TextAlign.Start
                        }
                        InlineMarkdownText(
                            raw = cell,
                            textColor = textColor,
                            style = MaterialTheme.typography.bodySmall,
                            textAlign = align,
                            modifier = Modifier
                                .widthIn(min = 96.dp, max = 220.dp)
                                .padding(horizontal = 12.dp)
                        )
                    }
                }
                if (rowIdx < table.rows.lastIndex) {
                    HorizontalDivider(color = tokens.borderSubtle, thickness = 0.5.dp)
                }
            }
        }
    }
}
