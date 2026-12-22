cmake_minimum_required(VERSION 3.22.1)
project(edgemesh_native LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Force -O3 + ARMv8.2 dotprod/fp16 vector intrinsics even in Android Debug APK builds
# so ggml-cpu quantized GEMM/GEMV kernels run at full hardware speed (~20-35 tok/s instead of -O0).
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -DNDEBUG")
set(CMAKE_C_FLAGS_DEBUG "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O3 -DNDEBUG")

if(${ANDROID_ABI} STREQUAL "arm64-v8a")
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
endif()

# Configure upstream llama.cpp as lean static Android NDK libraries
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_TESTS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
set(GGML_RPC ON CACHE BOOL "" FORCE)

add_subdirectory(llama_cpp build-llama EXCLUDE_FROM_ALL)

add_library(
    edgemesh_native
    SHARED
    fp16_codec.h
    ep_runtime.h
    ep_runtime.cpp
    gguf_parser.h
    gguf_parser.cpp
    pipeline_engine.h
    pipeline_engine.cpp
    llama_engine.h
    llama_engine.cpp
    jni_bridge.cpp
)

target_include_directories(edgemesh_native PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/llama_cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama_cpp/ggml/include
)

target_compile_options(edgemesh_native PRIVATE
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
)

if(${ANDROID_ABI} STREQUAL "arm64-v8a")
    target_compile_definitions(edgemesh_native PRIVATE EDGEMESH_ARM64_NEON=1)
endif()

find_library(log-lib log)

target_link_libraries(
    edgemesh_native
    PRIVATE
    llama
    ggml
    ggml-base
    ggml-cpu
    ggml-rpc
    ${log-lib}
)
