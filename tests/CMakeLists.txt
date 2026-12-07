add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
qwengine_internal_includes(test_nvfp4_moe)
target_link_libraries(test_nvfp4_moe PRIVATE
  qwengine_kernels_moe
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)

add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
qwengine_internal_includes(test_ple_and_kernels)
target_link_libraries(test_ple_and_kernels PRIVATE
  qwengine_kernels_ple
  qwengine_kernels_gr
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)
add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwengine_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE
  qwengine_text
  qwengine_speculation
  qwengine_serve_protocol)
add_test(NAME text_and_spec COMMAND test_text_and_spec)

add_executable(test_dflash2 test_dflash2.cu)
qwengine_internal_includes(test_dflash2)
target_link_libraries(test_dflash2 PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME dflash2 COMMAND test_dflash2)

add_executable(test_lm_screen test_lm_screen.cu)
qwengine_internal_includes(test_lm_screen)
target_link_libraries(test_lm_screen PRIVATE
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)
add_test(NAME lm_screen COMMAND test_lm_screen)

add_executable(test_gdn test_gdn.cu)
qwengine_internal_includes(test_gdn)
target_link_libraries(test_gdn PRIVATE
  qwengine_kernels_gdn
  qwengine_core
  CUDA::cudart)
add_test(NAME gdn COMMAND test_gdn)

add_executable(test_vision test_vision.cu)
qwengine_cuda_target(test_vision)
qwengine_internal_includes(test_vision)
target_link_libraries(test_vision PRIVATE
  qwengine_kernels_vision
  qwengine_kernels_qsa
  qwengine_text
  qwengine_serve_protocol
  qwengine_core
  CUDA::cudart)
add_test(NAME vision COMMAND test_vision)

# Exact greedy head (sup-exact-greedy): adversarial synthetic head; see the file header.
add_executable(test_greedy_exact test_greedy_exact.cu)
qwengine_internal_includes(test_greedy_exact)
target_link_libraries(test_greedy_exact PRIVATE
  qwengine_model
  qwengine_core
  CUDA::cudart)
add_test(NAME greedy_exact_sound COMMAND test_greedy_exact sound)
add_test(NAME greedy_exact_full COMMAND test_greedy_exact full)
add_test(NAME greedy_exact_screened_misses COMMAND test_greedy_exact screened)
add_test(NAME greedy_exact_margin10_misses COMMAND test_greedy_exact exact10)
