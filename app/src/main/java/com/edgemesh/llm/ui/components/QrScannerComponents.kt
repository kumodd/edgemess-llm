package com.edgemesh.llm.ui.components

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.Size
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.FlashOff
import androidx.compose.material.icons.rounded.FlashOn
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.QrCodeScanner
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.edgemesh.llm.security.PairingPayload
import com.edgemesh.llm.security.QrCodeEncoder
import com.edgemesh.llm.ui.theme.EdgeMeshThemeTokens
import com.google.mlkit.vision.barcode.BarcodeScannerOptions
import com.google.mlkit.vision.barcode.BarcodeScanning
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.common.InputImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Full-screen offline CameraX + Bundled ML Kit QR Code Scanner for Supporting Devices (Workers).
 * Automatically parses `edgemesh://pair?...` QR payloads from the Primary device, triggers haptic
 * confirmation, and launches TLS 1.3 + SPAKE2 pairing immediately with zero manual typing.
 */
@Composable
fun WorkerQrScannerDialog(
    onDismiss: () -> Unit,
    onPairingUriScanned: (String) -> Unit,
    onInvalidQrMessage: (String) -> Unit
) {
    val tokens = EdgeMeshThemeTokens.colors
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    var useFrontCamera by remember { mutableStateOf(false) }
    var torchEnabled by remember { mutableStateOf(false) }
    var activeCamera by remember { mutableStateOf<Camera?>(null) }
    var scanHint by remember { mutableStateOf("Align Primary Device QR code inside the frame") }
    val consumedRef = remember { AtomicBoolean(false) }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
    }

    val galleryQrLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            scope.launch {
                val decoded = decodeQrFromImageUri(context, uri)
                if (decoded != null && PairingPayload.parseUri(decoded).isSuccess) {
                    if (consumedRef.compareAndSet(false, true)) {
                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                        onPairingUriScanned(decoded)
                    }
                } else {
                    onInvalidQrMessage("No valid EdgeMesh pairing QR found in selected image")
                }
            }
        }
    }

    LaunchedEffect(Unit) {
        if (!hasCameraPermission) {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false, dismissOnBackPress = true)
    ) {
        Surface(
            modifier = Modifier.fillMaxSize(),
            color = Color(0xFF050A14)
        ) {
            Column(modifier = Modifier.fillMaxSize()) {
                // Top scanner bar
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Icon(Icons.Rounded.QrCodeScanner, contentDescription = null, tint = tokens.meshGreen)
                        Column {
                            Text(
                                text = "Scan Cluster QR Code",
                                style = MaterialTheme.typography.titleMedium,
                                color = tokens.textPrimary,
                                fontWeight = FontWeight.Bold
                            )
                            Text(
                                text = "Auto-connects via TLS 1.3 + SPAKE2",
                                style = MaterialTheme.typography.labelSmall,
                                color = tokens.pipelineCyan
                            )
                        }
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close Scanner", tint = tokens.textPrimary)
                    }
                }

                // Viewfinder area
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp)
                        .clip(RoundedCornerShape(22.dp))
                        .background(Color(0xFF0B1324)),
                    contentAlignment = Alignment.Center
                ) {
                    if (hasCameraPermission) {
                        CameraQrPreview(
                            useFrontCamera = useFrontCamera,
                            onCameraBound = { cam ->
                                activeCamera = cam
                                torchEnabled = false
                            },
                            onRawQrDetected = { rawQr ->
                                val clean = rawQr.trim()
                                if (PairingPayload.parseUri(clean).isSuccess) {
                                    if (consumedRef.compareAndSet(false, true)) {
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                        onPairingUriScanned(clean)
                                    }
                                } else {
                                    scanHint = "Detected non-EdgeMesh QR — point at Primary Cluster Setup QR"
                                }
                            }
                        )

                        // Targeting Reticle Overlay
                        ScannerReticleOverlay()

                        // Floating camera controls (Torch & Flip)
                        Row(
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .padding(bottom = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(16.dp)
                        ) {
                            if (!useFrontCamera && activeCamera?.cameraInfo?.hasFlashUnit() == true) {
                                Surface(
                                    onClick = {
                                        val next = !torchEnabled
                                        torchEnabled = next
                                        activeCamera?.cameraControl?.enableTorch(next)
                                    },
                                    shape = CircleShape,
                                    color = Color(0xCC0F172A),
                                    border = BorderStroke(1.dp, if (torchEnabled) tokens.meshGreen else tokens.borderStrong)
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        Icon(
                                            imageVector = if (torchEnabled) Icons.Rounded.FlashOn else Icons.Rounded.FlashOff,
                                            contentDescription = "Toggle Torch",
                                            tint = if (torchEnabled) tokens.meshGreen else tokens.textPrimary,
                                            modifier = Modifier.size(18.dp)
                                        )
                                        Text(
                                            text = if (torchEnabled) "Torch On" else "Torch",
                                            style = MaterialTheme.typography.labelMedium,
                                            color = tokens.textPrimary
                                        )
                                    }
                                }
                            }

                            Surface(
                                onClick = { useFrontCamera = !useFrontCamera },
                                shape = CircleShape,
                                color = Color(0xCC0F172A),
                                border = BorderStroke(1.dp, tokens.borderStrong)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Cameraswitch,
                                        contentDescription = "Switch Camera",
                                        tint = tokens.pipelineCyan,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Text(
                                        text = "Flip Lens",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = tokens.textPrimary
                                    )
                                }
                            }
                        }
                    } else {
                        Column(
                            modifier = Modifier.padding(28.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(14.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.QrCodeScanner,
                                contentDescription = null,
                                tint = tokens.pipelineCyan,
                                modifier = Modifier.size(48.dp)
                            )
                            Text(
                                text = "Camera Access Needed for Live QR Scanning",
                                style = MaterialTheme.typography.titleMedium,
                                color = tokens.textPrimary,
                                textAlign = TextAlign.Center
                            )
                            Text(
                                text = "Camera frames are processed 100% locally on-device to read the Primary phone's TLS 1.3 + SPAKE2 pairing QR code.",
                                style = MaterialTheme.typography.bodySmall,
                                color = tokens.textMuted,
                                textAlign = TextAlign.Center
                            )
                            Button(
                                onClick = { cameraPermissionLauncher.launch(Manifest.permission.CAMERA) },
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = tokens.meshGreen,
                                    contentColor = Color(0xFF052E16)
                                ),
                                shape = RoundedCornerShape(12.dp)
                            ) {
                                Text("Grant Camera Permission", fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                }

                // Bottom hint + Scan from Image fallback
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = scanHint,
                        style = MaterialTheme.typography.bodySmall,
                        color = tokens.textMuted,
                        textAlign = TextAlign.Center
                    )
                    OutlinedButton(
                        onClick = { galleryQrLauncher.launch("image/*") },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp),
                        border = BorderStroke(1.dp, tokens.borderStrong),
                        shape = RoundedCornerShape(12.dp)
                    ) {
                        Icon(Icons.Rounded.Image, contentDescription = null, tint = tokens.pipelineCyan, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Scan QR from Saved Screenshot / Image", color = tokens.textPrimary)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalGetImage::class)
@Composable
private fun CameraQrPreview(
    useFrontCamera: Boolean,
    onCameraBound: (Camera?) -> Unit,
    onRawQrDetected: (String) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val barcodeScanner = remember {
        val options = BarcodeScannerOptions.Builder()
            .setBarcodeFormats(Barcode.FORMAT_QR_CODE)
            .build()
        BarcodeScanning.getClient(options)
    }

    DisposableEffect(lifecycleOwner, useFrontCamera) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        val listener = Runnable {
            val provider = runCatching { cameraProviderFuture.get() }.getOrNull() ?: return@Runnable
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(1280, 720))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                val mediaImage = imageProxy.image
                if (mediaImage == null) {
                    imageProxy.close()
                    return@setAnalyzer
                }
                val inputImage = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)
                barcodeScanner.process(inputImage)
                    .addOnSuccessListener { barcodes ->
                        val hit = barcodes.firstOrNull { !it.rawValue.isNullOrBlank() }?.rawValue
                        if (!hit.isNullOrBlank()) {
                            onRawQrDetected(hit)
                        }
                    }
                    .addOnCompleteListener {
                        imageProxy.close()
                    }
            }

            val selector = if (useFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }

            runCatching {
                provider.unbindAll()
                val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
                onCameraBound(cam)
            }
        }
        cameraProviderFuture.addListener(listener, ContextCompat.getMainExecutor(context))

        onDispose {
            runCatching { cameraProviderFuture.get().unbindAll() }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            runCatching { barcodeScanner.close() }
            analysisExecutor.shutdown()
        }
    }

    AndroidView(
        factory = { previewView },
        modifier = Modifier.fillMaxSize()
    )
}

@Composable
private fun ScannerReticleOverlay() {
    val tokens = EdgeMeshThemeTokens.colors
    Canvas(modifier = Modifier.size(250.dp)) {
        val stroke = 4.dp.toPx()
        val arm = 36.dp.toPx()
        val w = size.width
        val h = size.height
        val color = tokens.meshGreen

        // Top-left corner
        drawLine(color, Offset(0f, 0f), Offset(arm, 0f), strokeWidth = stroke, cap = StrokeCap.Round)
        drawLine(color, Offset(0f, 0f), Offset(0f, arm), strokeWidth = stroke, cap = StrokeCap.Round)
        // Top-right corner
        drawLine(color, Offset(w - arm, 0f), Offset(w, 0f), strokeWidth = stroke, cap = StrokeCap.Round)
        drawLine(color, Offset(w, 0f), Offset(w, arm), strokeWidth = stroke, cap = StrokeCap.Round)
        // Bottom-left corner
        drawLine(color, Offset(0f, h - arm), Offset(0f, h), strokeWidth = stroke, cap = StrokeCap.Round)
        drawLine(color, Offset(0f, h), Offset(arm, h), strokeWidth = stroke, cap = StrokeCap.Round)
        // Bottom-right corner
        drawLine(color, Offset(w - arm, h), Offset(w, h), strokeWidth = stroke, cap = StrokeCap.Round)
        drawLine(color, Offset(w, h - arm), Offset(w, h), strokeWidth = stroke, cap = StrokeCap.Round)
    }
}

private suspend fun decodeQrFromImageUri(context: android.content.Context, uri: Uri): String? =
    withContext(Dispatchers.IO) {
        val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: return@withContext null
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return@withContext null
        try {
            // Try bundled ML Kit QR scanner first
            val mlResult = runCatching {
                val scanner = BarcodeScanning.getClient(
                    BarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).build()
                )
                val codes = scanner.process(InputImage.fromBitmap(bitmap, 0)).await()
                scanner.close()
                codes.firstOrNull { !it.rawValue.isNullOrBlank() }?.rawValue
            }.getOrNull()
            if (!mlResult.isNullOrBlank()) return@withContext mlResult

            // Pure-JVM ZXing fallback
            val w = bitmap.width
            val h = bitmap.height
            val pixels = IntArray(w * h)
            bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
            QrCodeEncoder.decodeFromArgbPixels(pixels, w, h)
        } finally {
            bitmap.recycle()
        }
    }
