# Keep JNI native bridge & Kotlin model contracts
-keep class com.edgemesh.llm.inference.NativeInferenceBridge { *; }
-keep class com.edgemesh.llm.inference.NativeInferenceBridge$* { *; }
-keep class * implements com.edgemesh.llm.inference.NativeInferenceBridge$LlamaStreamCallback { *; }
-keep class com.edgemesh.llm.model.** { *; }

# Preserve @Serializable classes and generated kotlinx-serialization metadata
-keepattributes *Annotation*, InnerClasses, Signature
-keep,includedescriptorclasses class com.edgemesh.llm.**$$serializer { *; }
-keepclassmembers class com.edgemesh.llm.** {
    *** Companion;
}
-keepclasseswithmembers class com.edgemesh.llm.** {
    kotlinx.serialization.KSerializer serializer(...);
}

# Keep BouncyCastle ECDSA/X.509 dynamic provider & algorithm classes
-keep class org.bouncycastle.** { *; }
-dontwarn org.bouncycastle.**

# Keep PdfBox-Android document parsing & fontbox resources
-keep class com.tom_roush.pdfbox.** { *; }
-keep class org.apache.fontbox.** { *; }
-dontwarn com.tom_roush.**
-dontwarn org.apache.fontbox.**
-dontwarn java.awt.**
-dontwarn javax.imageio.**
-dontwarn org.w3c.**

# Silence benign compile-time annotation warnings for R8
-dontwarn com.google.errorprone.annotations.**
-dontwarn javax.annotation.**
