#include <jni.h>
#include <string>
#include <utility>
#include <vector>

#include "fp16_codec.h"
#include "gguf_parser.h"
#include "llama_engine.h"
#include "pipeline_engine.h"

namespace {

std::string jstringToStdString(JNIEnv* env, jstring jstr) {
    if (jstr == nullptr) return "";
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    std::string result(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(jstr, chars);
    return result;
}

}  // namespace

extern "C" {

JNIEXPORT jdoubleArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeRunMatmulBenchmark(
    JNIEnv* env,
    jobject /* thiz */,
    jint durationMs
) {
    auto res = edgemesh::PipelineEngineManager::instance().runMatmulBenchmark(durationMs);
    jdoubleArray arr = env->NewDoubleArray(3);
    double values[3] = {res.gflops, res.elapsedMs, res.neonAccelerated ? 1.0 : 0.0};
    env->SetDoubleArrayRegion(arr, 0, 3, values);
    return arr;
}

JNIEXPORT jstring JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeParseGgufJson(
    JNIEnv* env,
    jobject /* thiz */,
    jstring path
) {
    auto info = edgemesh::parseGgufFile(jstringToStdString(env, path));
    std::string json = edgemesh::ggufModelInfoToJson(info);
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeCreateDemoGguf(
    JNIEnv* env,
    jobject /* thiz */,
    jstring outputPath,
    jstring modelName,
    jint layerCount,
    jint embeddingLength,
    jint contextLength
) {
    bool ok = edgemesh::createDemoQuantizedGguf(
        jstringToStdString(env, outputPath),
        jstringToStdString(env, modelName),
        layerCount,
        embeddingLength,
        contextLength
    );
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeLoadShardMmap(
    JNIEnv* env,
    jobject /* thiz */,
    jstring shardPath,
    jint startLayer,
    jint endLayer,
    jint hiddenDim,
    jint maxContextTokens
) {
    return edgemesh::PipelineEngineManager::instance().loadShardMmap(
        jstringToStdString(env, shardPath),
        startLayer,
        endLayer,
        hiddenDim,
        maxContextTokens
    );
}

JNIEXPORT jbyteArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeForwardLayers(
    JNIEnv* env,
    jobject /* thiz */,
    jlong handle,
    jbyteArray inputActivation,
    jint seqPos,
    jint chunkLen,
    jboolean useInt8
) {
    jsize len = env->GetArrayLength(inputActivation);
    std::vector<uint8_t> inBuf(static_cast<size_t>(len));
    env->GetByteArrayRegion(inputActivation, 0, len, reinterpret_cast<jbyte*>(inBuf.data()));

    double elapsedMs = 0.0;
    auto outBuf = edgemesh::PipelineEngineManager::instance().forwardLayers(
        handle,
        inBuf.data(),
        inBuf.size(),
        seqPos,
        chunkLen,
        useInt8 == JNI_TRUE,
        &elapsedMs
    );

    jbyteArray result = env->NewByteArray(static_cast<jsize>(outBuf.size()));
    if (!outBuf.empty()) {
        env->SetByteArrayRegion(
            result,
            0,
            static_cast<jsize>(outBuf.size()),
            reinterpret_cast<const jbyte*>(outBuf.data())
        );
    }
    return result;
}

JNIEXPORT jbyteArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeEncodeFloatActivation(
    JNIEnv* env,
    jobject /* thiz */,
    jfloatArray floats,
    jboolean useInt8
) {
    jsize count = env->GetArrayLength(floats);
    std::vector<float> buf(static_cast<size_t>(count));
    env->GetFloatArrayRegion(floats, 0, count, buf.data());

    std::vector<uint8_t> encoded;
    if (useInt8 == JNI_TRUE) {
        encoded = edgemesh::encodeInt8Activation(buf.data(), buf.size());
    } else {
        encoded.resize(buf.size() * 2);
        edgemesh::encodeFp16Buffer(buf.data(), encoded.data(), buf.size());
    }
    jbyteArray out = env->NewByteArray(static_cast<jsize>(encoded.size()));
    env->SetByteArrayRegion(out, 0, static_cast<jsize>(encoded.size()), reinterpret_cast<const jbyte*>(encoded.data()));
    return out;
}

JNIEXPORT jfloatArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeDecodeActivationToFloat(
    JNIEnv* env,
    jobject /* thiz */,
    jbyteArray bytes,
    jint expectedCount,
    jboolean useInt8
) {
    jsize len = env->GetArrayLength(bytes);
    std::vector<uint8_t> raw(static_cast<size_t>(len));
    env->GetByteArrayRegion(bytes, 0, len, reinterpret_cast<jbyte*>(raw.data()));

    std::vector<float> decoded(static_cast<size_t>(expectedCount), 0.0f);
    if (useInt8 == JNI_TRUE) {
        edgemesh::decodeInt8Activation(raw.data(), raw.size(), decoded.data(), decoded.size());
    } else if (raw.size() >= decoded.size() * 2) {
        edgemesh::decodeFp16Buffer(raw.data(), decoded.data(), decoded.size());
    }
    jfloatArray out = env->NewFloatArray(expectedCount);
    env->SetFloatArrayRegion(out, 0, expectedCount, decoded.data());
    return out;
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeResetKvCache(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle
) {
    edgemesh::PipelineEngineManager::instance().resetKvCache(handle);
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeShrinkKvCache(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle,
    jint newMaxTokens
) {
    edgemesh::PipelineEngineManager::instance().shrinkKvCache(handle, newMaxTokens);
}

JNIEXPORT jlongArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeGetShardTelemetry(
    JNIEnv* env,
    jobject /* thiz */,
    jlong handle
) {
    auto tel = edgemesh::PipelineEngineManager::instance().getTelemetry(handle);
    jlongArray out = env->NewLongArray(7);
    jlong values[7] = {
        static_cast<jlong>(tel.startLayer),
        static_cast<jlong>(tel.endLayer),
        static_cast<jlong>(tel.kvCachedTokens),
        static_cast<jlong>(tel.kvMaxTokens),
        static_cast<jlong>(tel.mmapBytes),
        static_cast<jlong>(tel.kvCacheBytes),
        static_cast<jlong>(tel.lastForwardMs * 1000.0)
    };
    env->SetLongArrayRegion(out, 0, 7, values);
    return out;
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeUnloadShard(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle
) {
    edgemesh::PipelineEngineManager::instance().unloadShard(handle);
}

// ============================================================================
// Real llama.cpp GGUF Inference Engine JNI Bindings
// ============================================================================

JNIEXPORT jboolean JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeLoadRealLlamaModel(
    JNIEnv* env,
    jobject /* thiz */,
    jstring modelPath,
    jint nCtx,
    jint nThreads
) {
    bool ok = edgemesh::LlamaRuntimeManager::instance().loadModel(
        jstringToStdString(env, modelPath),
        nCtx,
        nThreads
    );
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeLoadRealLlamaModelDistributed(
    JNIEnv* env,
    jobject /* thiz */,
    jstring modelPath,
    jint nCtx,
    jint nThreads,
    jobjectArray rpcEndpoints,
    jint remoteLayerCount,
    jfloatArray tensorSplit,
    jboolean useQ8KvCache,
    jboolean lowRamMode,
    jobject progressCallback,
    jint epMode,
    jstring epManifestJson
) {
    edgemesh::LlamaLoadConfig cfg;
    cfg.modelPath = jstringToStdString(env, modelPath);
    cfg.nCtx = nCtx;
    cfg.nThreads = nThreads;
    cfg.remoteLayerCount = remoteLayerCount;
    cfg.useQ8KvCache = (useQ8KvCache == JNI_TRUE);
    cfg.lowRamMode = (lowRamMode == JNI_TRUE);
    cfg.epMode = static_cast<int32_t>(epMode);
    if (epManifestJson != nullptr) {
        cfg.epManifestJson = jstringToStdString(env, epManifestJson);
    }

    if (rpcEndpoints != nullptr) {
        jsize epCount = env->GetArrayLength(rpcEndpoints);
        cfg.rpcEndpoints.reserve(static_cast<size_t>(epCount));
        for (jsize i = 0; i < epCount; ++i) {
            auto jEp = static_cast<jstring>(env->GetObjectArrayElement(rpcEndpoints, i));
            std::string ep = jstringToStdString(env, jEp);
            if (!ep.empty()) cfg.rpcEndpoints.push_back(std::move(ep));
            if (jEp) env->DeleteLocalRef(jEp);
        }
    }

    if (tensorSplit != nullptr) {
        jsize splitCount = env->GetArrayLength(tensorSplit);
        cfg.tensorSplit.resize(static_cast<size_t>(splitCount));
        if (splitCount > 0) {
            env->GetFloatArrayRegion(tensorSplit, 0, splitCount, cfg.tensorSplit.data());
        }
    }

    jmethodID onProgressMethod = nullptr;
    if (progressCallback != nullptr) {
        jclass cbClass = env->GetObjectClass(progressCallback);
        if (cbClass != nullptr) {
            onProgressMethod = env->GetMethodID(cbClass, "onProgress", "(F)Z");
            env->DeleteLocalRef(cbClass);
        }
        if (onProgressMethod != nullptr) {
            cfg.onLoadProgress = [env, progressCallback, onProgressMethod](float progress) -> bool {
                jboolean keepGoing = env->CallBooleanMethod(progressCallback, onProgressMethod, static_cast<jfloat>(progress));
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    return false;
                }
                return keepGoing == JNI_TRUE;
            };
        }
    }

    bool ok = edgemesh::LlamaRuntimeManager::instance().loadModelDistributed(cfg);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeGetLastRealLlamaError(
    JNIEnv* env,
    jobject /* thiz */
) {
    std::string err = edgemesh::LlamaRuntimeManager::instance().lastError();
    return env->NewStringUTF(err.c_str());
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeShrinkRealLlamaKvCache(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jint keepRecentTokens
) {
    edgemesh::LlamaRuntimeManager::instance().shrinkContext(keepRecentTokens);
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeSetRealLlamaThermalCooldown(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong cooldownMs
) {
    edgemesh::LlamaRuntimeManager::instance().setThermalCooldownMs(static_cast<int64_t>(cooldownMs));
}

JNIEXPORT jlongArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeStartRpcWorkerServer(
    JNIEnv* env,
    jobject /* thiz */,
    jstring bindHost,
    jint port,
    jstring cacheDir,
    jint nThreads,
    jlong memLimitBytes
) {
    int32_t boundPort = 0;
    int64_t handle = edgemesh::LlamaRuntimeManager::instance().startRpcWorkerServer(
        jstringToStdString(env, bindHost),
        port,
        jstringToStdString(env, cacheDir),
        nThreads,
        static_cast<uint64_t>(std::max<jlong>(0, memLimitBytes)),
        &boundPort
    );
    jlongArray res = env->NewLongArray(2);
    jlong vals[2] = {static_cast<jlong>(handle), static_cast<jlong>(boundPort)};
    env->SetLongArrayRegion(res, 0, 2, vals);
    return res;
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeStopRpcWorkerServer(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong serverHandle
) {
    edgemesh::LlamaRuntimeManager::instance().stopRpcWorkerServer(static_cast<int64_t>(serverHandle));
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeUpdateRpcWorkerMemLimit(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong serverHandle,
    jlong memLimitBytes
) {
    edgemesh::LlamaRuntimeManager::instance().updateRpcWorkerMemLimit(
        static_cast<int64_t>(serverHandle),
        static_cast<uint64_t>(std::max<jlong>(0, memLimitBytes))
    );
}

JNIEXPORT jlong JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeGetProcessRssBytes(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    return static_cast<jlong>(edgemesh::LlamaRuntimeManager::getProcessRssBytes());
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeUpdateEpPeerTelemetry(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jint deviceIndex,
    jdouble rttMs,
    jdouble throughputMbps,
    jlong availableRamBytes,
    jint thermalLevel,
    jboolean isHealthy
) {
    edgemesh::LlamaRuntimeManager::instance().updateEpPeerTelemetry(
        static_cast<size_t>(std::max<jint>(0, deviceIndex)),
        static_cast<double>(rttMs),
        static_cast<double>(throughputMbps),
        static_cast<uint64_t>(std::max<jlong>(0, availableRamBytes)),
        static_cast<int>(thermalLevel),
        isHealthy == JNI_TRUE
    );
}

JNIEXPORT jstring JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeGetEpTelemetryJson(
    JNIEnv* env,
    jobject /* thiz */
) {
    std::string json = edgemesh::LlamaRuntimeManager::instance().getEpTelemetryJson();
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeUnloadRealLlamaModel(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    edgemesh::LlamaRuntimeManager::instance().unloadModel();
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeResetRealLlamaKvCache(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    edgemesh::LlamaRuntimeManager::instance().resetConversation();
}

JNIEXPORT void JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeAbortRealLlama(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    edgemesh::LlamaRuntimeManager::instance().requestAbort();
}

JNIEXPORT jlongArray JNICALL
Java_com_edgemesh_llm_inference_NativeInferenceBridge_nativeGenerateRealLlamaStream(
    JNIEnv* env,
    jobject /* thiz */,
    jobjectArray roles,
    jobjectArray contents,
    jfloat temperature,
    jfloat topP,
    jint maxNewTokens,
    jobject callback
) {
    jsize msgCount = env->GetArrayLength(roles);
    std::vector<std::pair<std::string, std::string>> messages;
    messages.reserve(static_cast<size_t>(msgCount));

    for (jsize i = 0; i < msgCount; ++i) {
        auto jRole = static_cast<jstring>(env->GetObjectArrayElement(roles, i));
        auto jContent = static_cast<jstring>(env->GetObjectArrayElement(contents, i));
        messages.emplace_back(jstringToStdString(env, jRole), jstringToStdString(env, jContent));
        if (jRole) env->DeleteLocalRef(jRole);
        if (jContent) env->DeleteLocalRef(jContent);
    }

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onTokenMethod = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;II)Z");

    auto stats = edgemesh::LlamaRuntimeManager::instance().generateChatStream(
        messages,
        temperature,
        topP,
        maxNewTokens,
        [&](const std::string& piece, int32_t genCount, int32_t kvUsed) -> bool {
            jstring jPiece = env->NewStringUTF(piece.c_str());
            jboolean keepGoing = env->CallBooleanMethod(
                callback,
                onTokenMethod,
                jPiece,
                static_cast<jint>(genCount),
                static_cast<jint>(kvUsed)
            );
            env->DeleteLocalRef(jPiece);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return false;
            }
            return keepGoing == JNI_TRUE;
        }
    );
    if (cbClass) env->DeleteLocalRef(cbClass);

    jlongArray res = env->NewLongArray(5);
    jlong vals[5] = {
        stats.success ? 1L : 0L,
        static_cast<jlong>(stats.promptTokens),
        static_cast<jlong>(stats.kvCacheHitTokens),
        static_cast<jlong>(stats.generatedTokens),
        static_cast<jlong>(stats.ttftMs * 1000.0)  // microseconds
    };
    env->SetLongArrayRegion(res, 0, 5, vals);
    return res;
}

}  // extern "C"
