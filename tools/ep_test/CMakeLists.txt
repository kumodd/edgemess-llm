cmake_minimum_required(VERSION 3.22)
project(edgemesh_ep_host_test LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(CPP_DIR "${ROOT_DIR}/app/src/main/cpp")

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
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_RPC ON CACHE BOOL "" FORCE)

add_subdirectory("${CPP_DIR}/llama_cpp" build-llama EXCLUDE_FROM_ALL)

add_executable(test_ep_e2e
    test_ep_e2e.cpp
    "${CPP_DIR}/ep_runtime.cpp"
)

target_include_directories(test_ep_e2e PRIVATE
    "${CPP_DIR}"
    "${CPP_DIR}/llama_cpp/include"
    "${CPP_DIR}/llama_cpp/ggml/include"
    "${CPP_DIR}/llama_cpp/ggml/include/ggml-rpc"
)

target_link_libraries(test_ep_e2e PRIVATE
    llama
    ggml
    ggml-base
    ggml-cpu
    ggml-rpc
)
