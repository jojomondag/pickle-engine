# Modified for qwengine from fngine:cmake/Dependencies.cmake (derived from cinference). See NOTICE.
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Repository-pinned header dependencies. No configure-time downloads.
add_library(qwengine::json INTERFACE IMPORTED GLOBAL)
target_include_directories(qwengine::json INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

add_library(qwengine::httplib INTERFACE IMPORTED GLOBAL)
target_include_directories(qwengine::httplib INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
add_subdirectory(third_party/spdlog EXCLUDE_FROM_ALL)

# Internal headers: public API in include/, implementation in src/.
function(qwengine_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
endfunction()

function(qwengine_cuda_target target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
endfunction()

# Test oracles: no reassociation or contraction.
set(QWENGINE_ORACLE_FLAGS -fno-fast-math -ffp-contract=off)
