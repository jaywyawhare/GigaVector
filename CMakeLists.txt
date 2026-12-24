cmake_minimum_required(VERSION 3.15)
project(GigaVector VERSION 0.8.25 LANGUAGES C)

# Install directory conventions
include(GNUInstallDirs)

# Set C standard
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Build options
option(BUILD_SHARED_LIBS "Build shared library" ON)
option(BUILD_TESTS "Build test executables" ON)
option(BUILD_BENCHMARKS "Build benchmark executables" ON)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)
option(ENABLE_SANITIZERS "Enable AddressSanitizer + UBSan (use ENABLE_TSAN for thread sanitizer)" OFF)
option(ENABLE_COVERAGE "Enable code coverage" OFF)
option(ENABLE_NATIVE_OPTIMIZATIONS "Shorthand for GV_SIMD=native (-march=native -mtune=native)" OFF)
set(GV_SIMD "portable" CACHE STRING "SIMD baseline: portable | avx2 | native")
set_property(CACHE GV_SIMD PROPERTY STRINGS portable avx2 native)
option(ENABLE_HARDENING "Compile with _FORTIFY_SOURCE, stack protector and full RELRO" ON)
option(ENABLE_TCALLOC "Make the custom slab allocator the default (GV_ALLOC=libc opts out)" ON)

option(GV_NO_DISK_FLUSH "Skip disk flushes, for running the tests on a slow disk; data is then lost on power failure" OFF)
if(GV_NO_DISK_FLUSH)
    add_compile_definitions(GV_NO_DISK_FLUSH)
endif()

# Build optimised unless told otherwise
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Compiler flags
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -Wimplicit-fallthrough -Wformat-truncation -g")
elseif(MSVC)
    # Keep warnings high on MSVC, but do not inject GCC/Clang flags.
    add_compile_options(/W4)
endif()
# MSVC already has sensible per-config defaults (/O2 /Od /Zi); only set
# GCC/Clang style flags for those compilers.
if(NOT MSVC)
    set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")
    set(CMAKE_C_FLAGS_DEBUG "-O0 -g")
endif()

# Ensure objects do not request an executable stack on ELF targets only.
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT WIN32 AND NOT APPLE)
    add_compile_options(-Wa,--noexecstack)
    add_link_options(-Wl,-z,noexecstack)
endif()

if(ENABLE_NATIVE_OPTIMIZATIONS)
    set(GV_SIMD "native")
endif()
set(GV_SIMD_FLAGS "")
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    if(GV_SIMD STREQUAL "native")
        set(GV_SIMD_FLAGS -march=native -mtune=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86")
        if(GV_SIMD STREQUAL "avx2")
            set(GV_SIMD_FLAGS -mavx2 -mfma)
        else()
            set(GV_SIMD_FLAGS -msse4.2 -mpopcnt -mtune=generic)
        endif()
    endif()
endif()
add_compile_options("$<$<COMPILE_LANGUAGE:C>:${GV_SIMD_FLAGS}>")
message(STATUS "  SIMD baseline: ${GV_SIMD} (${GV_SIMD_FLAGS})")

if(ENABLE_HARDENING AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    add_compile_options(
        "$<$<AND:$<COMPILE_LANGUAGE:C>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>>:-U_FORTIFY_SOURCE;-D_FORTIFY_SOURCE=2>")
    if(NOT WIN32)
        include(CheckCCompilerFlag)
        check_c_compiler_flag(-fstack-protector-strong GV_HAS_STACK_PROTECTOR_STRONG)
        if(GV_HAS_STACK_PROTECTOR_STRONG)
            add_compile_options("$<$<COMPILE_LANGUAGE:C>:-fstack-protector-strong>")
        endif()
    endif()
    if(NOT WIN32 AND NOT APPLE)
        add_link_options(-Wl,-z,relro -Wl,-z,now)
    endif()
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-fno-semantic-interposition GV_HAS_NO_SEMANTIC_INTERPOSITION)
    if(GV_HAS_NO_SEMANTIC_INTERPOSITION)
        add_compile_options("$<$<COMPILE_LANGUAGE:C>:-fno-semantic-interposition>")
    endif()
endif()

# Custom slab allocator is on by default, matching the Makefile build.
if(ENABLE_TCALLOC)
    add_compile_definitions(GV_TCALLOC_DEFAULT_ON)
endif()

# Position Independent Code for shared libraries
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export all symbols from the DLL on MSVC (mirrors MinGW --export-all-symbols
# default so callers don't need per-symbol __declspec(dllexport) annotations).
if(WIN32 AND BUILD_SHARED_LIBS)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(MINGW)
    # Use MinGW's ANSI stdio so %zu/%z... format specifiers are recognised by
    # both the CRT and gcc's -Wformat (avoids "unknown conversion type 'z'").
    add_compile_definitions(__USE_MINGW_ANSI_STDIO=1)
    # Static-link libgcc (no transitive deps) and pthread.
    # curl, ssl, crypto etc. remain dynamic so delvewheel can bundle them all
    # (including their transitive deps: zlib, brotli, etc.) into the wheel.
    set(CMAKE_SHARED_LINKER_FLAGS
        "${CMAKE_SHARED_LINKER_FLAGS} -static-libgcc -Wl,-Bstatic -lpthread -Wl,-Bdynamic")
    set(CMAKE_EXE_LINKER_FLAGS
        "${CMAKE_EXE_LINKER_FLAGS} -static-libgcc")
endif()

# Source files
file(GLOB_RECURSE GV_SOURCE_FILES CONFIGURE_DEPENDS 
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c"
)
list(SORT GV_SOURCE_FILES)
set(SOURCES ${GV_SOURCE_FILES})

add_library(gv_build_deps INTERFACE)
target_include_directories(gv_build_deps INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

add_library(gigavector_obj OBJECT ${SOURCES})
target_link_libraries(gigavector_obj PRIVATE gv_build_deps)

add_library(GigaVector $<TARGET_OBJECTS:gigavector_obj>)
target_link_libraries(GigaVector PRIVATE gv_build_deps)

if(BUILD_SHARED_LIBS)
    set(GV_INTERNAL_KIND SHARED)
else()
    set(GV_INTERNAL_KIND STATIC)
endif()
add_library(GigaVector_internal ${GV_INTERNAL_KIND} EXCLUDE_FROM_ALL $<TARGET_OBJECTS:gigavector_obj>)
target_link_libraries(GigaVector_internal PRIVATE gv_build_deps)

foreach(gv_lib GigaVector GigaVector_internal)
    target_include_directories(${gv_lib}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/gigavector>
    )
endforeach()

# Check for libcurl (required for LLM support, webhook delivery, SSO, embeddings)
find_package(CURL)
if(CURL_FOUND)
    target_compile_definitions(gv_build_deps INTERFACE HAVE_CURL)
    target_link_libraries(gv_build_deps INTERFACE CURL::libcurl)
    message(STATUS "  LLM / Webhook / SSO / Embeddings: Enabled (libcurl found)")
else()
    message(STATUS "  LLM / Webhook / SSO / Embeddings: Disabled (libcurl not found)")
    message(WARNING "Install libcurl-dev/libcurl-devel to enable LLM, webhook delivery, SSO and embedding providers")
endif()

# Check for libmicrohttpd (required for HTTP REST server)
find_library(MICROHTTPD_LIBRARY NAMES microhttpd)
find_path(MICROHTTPD_INCLUDE_DIR NAMES microhttpd.h)
if(MICROHTTPD_LIBRARY AND MICROHTTPD_INCLUDE_DIR)
    target_compile_definitions(gv_build_deps INTERFACE HAVE_MICROHTTPD)
    target_include_directories(gv_build_deps INTERFACE ${MICROHTTPD_INCLUDE_DIR})
    target_link_libraries(gv_build_deps INTERFACE ${MICROHTTPD_LIBRARY})
    message(STATUS "  HTTP REST server: Enabled (libmicrohttpd found)")
else()
    message(STATUS "  HTTP REST server: Disabled (libmicrohttpd not found)")
    message(WARNING "Install libmicrohttpd-dev to enable the HTTP REST server")
endif()

# Check for OpenSSL (required for TLS support)
find_package(OpenSSL)
if(OPENSSL_FOUND)
    target_compile_definitions(gv_build_deps INTERFACE GV_HAVE_OPENSSL)
    target_include_directories(gv_build_deps INTERFACE ${OPENSSL_INCLUDE_DIR})
    target_link_libraries(gv_build_deps INTERFACE OpenSSL::SSL OpenSSL::Crypto)
    message(STATUS "  TLS support: Enabled (OpenSSL found)")
else()
    message(STATUS "  TLS support: Disabled (OpenSSL not found)")
    message(WARNING "Install libssl-dev/openssl-devel to enable TLS support")
endif()

# Check for ONNX Runtime (optional, for model serving)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_c_api.h
    PATH_SUFFIXES onnxruntime)
if(ONNXRUNTIME_LIBRARY AND ONNXRUNTIME_INCLUDE_DIR)
    target_compile_definitions(gv_build_deps INTERFACE GV_HAVE_ONNX)
    target_include_directories(gv_build_deps INTERFACE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(gv_build_deps INTERFACE ${ONNXRUNTIME_LIBRARY})
    message(STATUS "  ONNX model serving: Enabled (onnxruntime found)")
else()
    message(STATUS "  ONNX model serving: Disabled (onnxruntime not found)")
    message(WARNING "Install onnxruntime to enable ONNX model serving")
endif()

# Check for librdkafka (optional, for real Kafka streaming ingestion)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(RDKAFKA QUIET rdkafka)
endif()
if(NOT RDKAFKA_FOUND)
    find_library(RDKAFKA_LIBRARIES NAMES rdkafka)
    find_path(RDKAFKA_INCLUDE_DIRS NAMES librdkafka/rdkafka.h)
    if(RDKAFKA_LIBRARIES AND RDKAFKA_INCLUDE_DIRS)
        set(RDKAFKA_FOUND TRUE)
    endif()
endif()
if(RDKAFKA_FOUND)
    target_compile_definitions(gv_build_deps INTERFACE HAVE_RDKAFKA)
    target_include_directories(gv_build_deps INTERFACE ${RDKAFKA_INCLUDE_DIRS})
    target_link_libraries(gv_build_deps INTERFACE ${RDKAFKA_LIBRARIES})
    message(STATUS "  Kafka streaming: Enabled (librdkafka found)")
else()
    message(STATUS "  Kafka streaming: Disabled (librdkafka not found)")
    message(WARNING "Install librdkafka-dev to enable real Kafka streaming ingestion")
endif()

find_package(ZLIB)
if(ZLIB_FOUND)
    target_compile_definitions(gv_build_deps INTERFACE GV_HAVE_ZLIB)
    target_link_libraries(gv_build_deps INTERFACE ZLIB::ZLIB)
    message(STATUS "  PDF FlateDecode: Enabled (zlib found)")
else()
    message(STATUS "  PDF FlateDecode: Disabled (zlib not found)")
endif()

if(PkgConfig_FOUND AND NOT WIN32)
    pkg_check_modules(LIBURING QUIET liburing)
endif()
if(LIBURING_FOUND)
    target_compile_definitions(gv_build_deps INTERFACE GV_HAVE_LIBURING)
    target_include_directories(gv_build_deps INTERFACE ${LIBURING_INCLUDE_DIRS})
    target_link_libraries(gv_build_deps INTERFACE ${LIBURING_LIBRARIES})
    message(STATUS "  io_uring batched reads: Enabled (liburing found)")
else()
    message(STATUS "  io_uring batched reads: Disabled (pread fallback)")
endif()

# Check for CUDA (optional, for GPU acceleration)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    option(ENABLE_CUDA "Enable CUDA GPU acceleration" OFF)
    if(ENABLE_CUDA)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 11)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)

        target_sources(gigavector_obj PRIVATE src/specialized/gpu_kernels.cu)
        target_compile_definitions(gv_build_deps INTERFACE HAVE_CUDA)
        set_target_properties(gigavector_obj PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_ARCHITECTURES "75;80;86;89;90"
        )
        set_target_properties(GigaVector GigaVector_internal PROPERTIES
            CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        message(STATUS "  GPU Acceleration: Enabled (CUDA found)")
    else()
        message(STATUS "  GPU Acceleration: Disabled (CUDA disabled)")
    endif()
else()
    message(STATUS "  GPU Acceleration: Disabled (CUDA not found)")
endif()

# Link libraries - m and pthread are separate on POSIX; on Windows they are
# in the CRT / provided by MinGW's built-in runtime.
if(NOT WIN32)
    target_link_libraries(gv_build_deps INTERFACE m pthread)
else()
    target_link_libraries(gv_build_deps INTERFACE bcrypt ws2_32)
endif()

# Set library properties
set_target_properties(GigaVector PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(BUILD_SHARED_LIBS AND NOT WIN32 AND Python3_Interpreter_FOUND
   AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    if(APPLE)
        set(GV_EXPORT_FMT darwin)
        set(GV_EXPORT_MAP ${CMAKE_CURRENT_BINARY_DIR}/gigavector.darwin.map)
        set(GV_EXPORT_FLAG "LINKER:-exported_symbols_list,${GV_EXPORT_MAP}")
    else()
        set(GV_EXPORT_FMT gnu)
        set(GV_EXPORT_MAP ${CMAKE_CURRENT_BINARY_DIR}/gigavector.gnu.map)
        set(GV_EXPORT_FLAG "LINKER:--version-script=${GV_EXPORT_MAP}")
    endif()
    add_custom_command(
        OUTPUT ${GV_EXPORT_MAP}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_exports.py
                --cc ${CMAKE_C_COMPILER} --nm ${CMAKE_NM} --format ${GV_EXPORT_FMT}
                --root ${CMAKE_CURRENT_SOURCE_DIR} --out ${GV_EXPORT_MAP}
                $<TARGET_OBJECTS:gigavector_obj>
        DEPENDS gigavector_obj $<TARGET_OBJECTS:gigavector_obj>
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_exports.py
                ${CMAKE_CURRENT_SOURCE_DIR}/include/gigavector.h
        COMMAND_EXPAND_LISTS
        VERBATIM)
    add_custom_target(gigavector_exports DEPENDS ${GV_EXPORT_MAP})
    add_dependencies(GigaVector gigavector_exports)
    target_link_options(GigaVector PRIVATE ${GV_EXPORT_FLAG})
    set_property(TARGET GigaVector APPEND PROPERTY LINK_DEPENDS ${GV_EXPORT_MAP})
    message(STATUS "  Export list: public API only (${GV_EXPORT_MAP})")
else()
    message(STATUS "  Export list: all symbols (no Python3 / not a shared ELF/Mach-O build)")
endif()

# Install library
install(TARGETS GigaVector
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gigavector
    FILES_MATCHING PATTERN "*.h"
    PATTERN "*_internal.h" EXCLUDE
)

# Main executable
add_executable(gigavector_main main.c)
target_link_libraries(gigavector_main PRIVATE GigaVector)

# Install main executable
install(TARGETS gigavector_main
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# CLI Tools
add_executable(gvbackup tools/backup_cli.c)
target_link_libraries(gvbackup PRIVATE GigaVector)

add_executable(gvrestore tools/restore_cli.c)
target_link_libraries(gvrestore PRIVATE GigaVector)

add_executable(gvinspect tools/inspect_cli.c)
target_link_libraries(gvinspect PRIVATE GigaVector)

add_executable(gvserver tools/gvserver.c)
target_link_libraries(gvserver PRIVATE GigaVector_internal)

# Install CLI tools
install(TARGETS gvbackup gvrestore gvinspect
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Sanitizers - ASAN and TSAN are mutually exclusive; ENABLE_SANITIZERS uses ASAN+UBSAN.
# Use ENABLE_TSAN for a separate thread-sanitizer build.
option(ENABLE_TSAN "Enable ThreadSanitizer (incompatible with ASAN)" OFF)

# Collect sanitizer/coverage flags into an INTERFACE target so they are applied
# per-target via transitive linkage rather than polluting global flag variables.
add_library(gv_instrumentation_flags INTERFACE)

if(ENABLE_TSAN)
    target_compile_options(gv_instrumentation_flags INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
    target_link_options(gv_instrumentation_flags INTERFACE -fsanitize=thread)
elseif(ENABLE_SANITIZERS)
    target_compile_options(gv_instrumentation_flags INTERFACE -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer -O1)
    target_link_options(gv_instrumentation_flags INTERFACE -fsanitize=address -fsanitize=undefined)
endif()

if(ENABLE_COVERAGE)
    target_compile_options(gv_instrumentation_flags INTERFACE --coverage -O0)
    target_link_options(gv_instrumentation_flags INTERFACE --coverage)
endif()

target_link_libraries(gv_build_deps INTERFACE gv_instrumentation_flags)
target_link_libraries(GigaVector PUBLIC gv_instrumentation_flags)
target_link_libraries(GigaVector_internal PUBLIC gv_instrumentation_flags)

# Tests
if(BUILD_TESTS)
    enable_testing()

    file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.c")
    list(SORT TEST_SOURCES)

    foreach(TEST_SRC ${TEST_SOURCES})
        get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
        string(REPLACE "test_" "" TEST_NAME ${TEST_NAME})
        # Same basename in two dirs (e.g. api/test_auth.c and security/test_auth.c)
        # would collide; disambiguate the later one with its parent directory.
        if(TARGET test_${TEST_NAME})
            get_filename_component(TEST_DIR ${TEST_SRC} DIRECTORY)
            get_filename_component(TEST_DIR ${TEST_DIR} NAME)
            set(TEST_NAME "${TEST_DIR}_${TEST_NAME}")
        endif()
        # TCP server/RPC tests: in-process stubs on Windows (no POSIX sockets),
        # and on macOS their server stop-path hangs because BSD shutdown() does
        # not unblock a blocked accept(). Covered on Linux; skip on both.
        if((WIN32 OR APPLE) AND (TEST_NAME STREQUAL "repl_tcp" OR TEST_NAME STREQUAL "repl_tcp_fault" OR TEST_NAME STREQUAL "repl_checkpoint"
                      OR TEST_NAME STREQUAL "shard_rpc" OR TEST_NAME STREQUAL "graph_rpc"
                      OR TEST_NAME STREQUAL "cluster_membership" OR TEST_NAME STREQUAL "repl_raft"
                      OR TEST_NAME STREQUAL "graph_distributed" OR TEST_NAME STREQUAL "grpc"))
            continue()
        endif()
        # backup_sink drives a POSIX shell command (cp); skip on Windows only.
        if(WIN32 AND TEST_NAME STREQUAL "backup_sink")
            continue()
        endif()
        # gap_closure's graph community-detection pass hangs under MinGW winpthreads
        # (not reproducible on Linux/macOS, where it passes); skip on Windows.
        if(WIN32 AND TEST_NAME STREQUAL "gap_closure")
            continue()
        endif()
        add_executable(test_${TEST_NAME} ${TEST_SRC})
        if(WIN32)
            target_link_libraries(test_${TEST_NAME} PRIVATE GigaVector_internal)
        else()
            target_link_libraries(test_${TEST_NAME} PRIVATE GigaVector_internal m pthread)
        endif()
        if(NOT MSVC)
            target_compile_options(test_${TEST_NAME} PRIVATE -UNDEBUG)
        endif()
        add_test(NAME ${TEST_NAME} COMMAND test_${TEST_NAME})
        # Instrumented builds and the heaviest tests need headroom on small CI machines.
        if(ENABLE_SANITIZERS OR ENABLE_TSAN OR TEST_NAME MATCHES "^(ivfdisk|diskann|cold_safety|hnsw_bulk)$")
            set_tests_properties(${TEST_NAME} PROPERTIES TIMEOUT 300)
        else()
            set_tests_properties(${TEST_NAME} PROPERTIES TIMEOUT 120)
        endif()
    endforeach()

    # repl_tcp/repl_tcp_fault are excluded on WIN32 and APPLE (see socket-test
    # skip above), so only reference them for the resource lock where they exist.
    if(NOT WIN32 AND NOT APPLE)
        set_tests_properties(repl_tcp repl_tcp_fault repl_checkpoint PROPERTIES RESOURCE_LOCK gv_tcp_repl)
    endif()
    if(NOT WIN32)
        set_tests_properties(cluster PROPERTIES RESOURCE_LOCK gv_cluster_ports)
    endif()

    # Shell-based tests (skip gracefully when prerequisites are absent)
    find_program(BASH_EXECUTABLE bash)
    if(BASH_EXECUTABLE AND NOT WIN32)
        add_test(NAME corrupt_wal
            COMMAND ${BASH_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/corrupt_wal.sh)
        set_tests_properties(corrupt_wal PROPERTIES SKIP_RETURN_CODE 77)

        add_test(NAME corrupt_snapshot
            COMMAND ${BASH_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/corrupt_snapshot.sh)
        set_tests_properties(corrupt_snapshot PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

# Benchmarks
if(BUILD_BENCHMARKS)
    set(BENCHMARK_SOURCES
        benchmarks/benchmark_simd.c
        benchmarks/benchmark_compare.c
        benchmarks/benchmark_ivfpq.c
        benchmarks/benchmark_ivfpq_recall.c
    )
    
    foreach(BENCH_SRC ${BENCHMARK_SOURCES})
        get_filename_component(BENCH_NAME ${BENCH_SRC} NAME_WE)
        add_executable(${BENCH_NAME} ${BENCH_SRC})
        if(WIN32)
            target_link_libraries(${BENCH_NAME} PRIVATE GigaVector_internal)
        else()
            target_link_libraries(${BENCH_NAME} PRIVATE GigaVector_internal m)
        endif()
    endforeach()
endif()

# Python bindings (optional, requires Python development headers)
if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    
    # Note: Python bindings are typically built via setup.py
    # This section can be extended to build Python extensions directly
    message(STATUS "Python bindings should be built using: cd python && pip install .")
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "GigaVector Configuration:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  Shared library: ${BUILD_SHARED_LIBS}")
message(STATUS "  Tests: ${BUILD_TESTS}")
message(STATUS "  Benchmarks: ${BUILD_BENCHMARKS}")
message(STATUS "  Sanitizers: ${ENABLE_SANITIZERS}")
message(STATUS "  Coverage: ${ENABLE_COVERAGE}")
message(STATUS "  SIMD baseline: ${GV_SIMD}")
message(STATUS "  Hardening: ${ENABLE_HARDENING}")
message(STATUS "")
