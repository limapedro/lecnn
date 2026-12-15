cmake_minimum_required(VERSION 3.20)
project(lecnn C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LECNN_WITH_VULKAN "Build Vulkan backend (requires Vulkan SDK + glslc or glslangValidator)" ON)
option(LECNN_BUILD_TESTS "Build tests" ON)
option(LECNN_BUILD_EXAMPLES "Build examples" ON)

find_package(Vulkan QUIET)
if(LECNN_WITH_VULKAN AND NOT Vulkan_FOUND)
  message(WARNING "Vulkan not found: building CPU-only. Set VULKAN_SDK or install the Vulkan SDK.")
  set(LECNN_WITH_VULKAN OFF)
endif()

set(LEC_SOURCES
  src/core/tensor.c
  src/core/graph.c
  src/core/model.c
  src/core/executor.c
  src/ops/cpu_ops.c
  src/quantization/int8.c
  src/quantization/int4.c
  src/training/training.c
)

if(LECNN_WITH_VULKAN)
  find_program(GLSLC glslc HINTS $ENV{VULKAN_SDK}/Bin)
  find_program(GLSLANG glslangValidator HINTS $ENV{VULKAN_SDK}/Bin)
  if(NOT GLSLC AND NOT GLSLANG)
    message(WARNING "No GLSL compiler found: building CPU-only.")
    set(LECNN_WITH_VULKAN OFF)
  else()
    set(GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
    file(MAKE_DIRECTORY ${GEN_DIR})
    set(SHADER_DEFS
      "convolution/conv.comp:conv_comp_spv"
      "convolution/conv_tiled.comp:conv_tiled_comp_spv"
      "convolution/conv_dil.comp:conv_dil_comp_spv"
      "convolution/conv_tiled_f16.comp:conv_tiled_f16_comp_spv"
      "convolution/conv_f16_direct.comp:conv_f16_direct_comp_spv"
      "convolution/conv_int4.comp:conv_int4_comp_spv"
      "convolution/conv_int8w.comp:conv_int8w_comp_spv"
      "gemm/gemm_coop_f16.comp:gemm_coop_f16_comp_spv"
      "gemm/gemm_coop_f16_tiled.comp:gemm_coop_f16_tiled_comp_spv"
      "gemm/gemm_coop_f16_tiled64.comp:gemm_coop_f16_tiled64_comp_spv"
      "gemm/gemm_coop_f16_tiled64k128.comp:gemm_coop_f16_tiled64k128_comp_spv"
      "gemm/gemm_coop_f16_bn128b.comp:gemm_coop_f16_bn128_comp_spv"
      "gemm/gemm_coop_f16_tile128.comp:gemm_coop_f16_tile128_comp_spv"
      "gemm/gemm_int4_coop_tiled64.comp:gemm_int4_coop_tiled64_comp_spv"
      "gemm/gemm_conv_f16_tiled64.comp:gemm_conv_f16_tiled64_comp_spv"
      "gemm/gemm_int4_conv_tiled64.comp:gemm_int4_conv_tiled64_comp_spv"
      "gemm/gemm_int8_conv_tiled64.comp:gemm_int8_conv_tiled64_comp_spv"
      "gemm/gemm_int8_conv_w32.comp:gemm_int8_conv_w32_comp_spv"
      "gemm/gemm_conv_f16_w32.comp:gemm_conv_f16_w32_comp_spv"
      "gemm/gemm_int4_conv_w32.comp:gemm_int4_conv_w32_comp_spv"
      "gemm/sgemm_conv_tiled64.comp:sgemm_conv_tiled64_comp_spv"
      "gemm/sgemm_conv_tiled128.comp:sgemm_conv_tiled128_comp_spv"
      "elementwise/dequant_i32.comp:dequant_i32_comp_spv"
      "elementwise/convert_f32_to_f16.comp:convert_f32_to_f16_comp_spv"
      "elementwise/convert_f16_to_f32.comp:convert_f16_to_f32_comp_spv"
      "elementwise/convert_i8_to_f32.comp:convert_i8_to_f32_comp_spv"
      "elementwise/convert_f32_to_i8.comp:convert_f32_to_i8_comp_spv"
      "elementwise/dequant_weights.comp:dequant_weights_comp_spv"
      "elementwise/reduce_partials.comp:reduce_partials_comp_spv"
      "gemm/gradw_gemm_f16_tiled64.comp:gradw_gemm_f16_tiled64_comp_spv"
      "gemm/gradx_gemm_f16_tiled64.comp:gradx_gemm_f16_tiled64_comp_spv"
      "gemm/gradw_gemm_f16_w32.comp:gradw_gemm_f16_w32_comp_spv"
      "gemm/gradx_gemm_f16_w32.comp:gradx_gemm_f16_w32_comp_spv"
      "convolution/col2im.comp:col2im_comp_spv"
      "elementwise/reduce_bias_grad.comp:reduce_bias_grad_comp_spv"
      "gemm/gradw_sgemm.comp:gradw_sgemm_comp_spv"
      "gemm/winograd_wtransform.comp:winograd_wtransform_comp_spv"
      "gemm/winograd_dtransform.comp:winograd_dtransform_comp_spv"
      "gemm/winograd_gemm.comp:winograd_gemm_comp_spv"
      "gemm/winograd_inverse.comp:winograd_inverse_comp_spv"
      "gemm/gradx_sgemm.comp:gradx_sgemm_comp_spv"
      "elementwise/reduce_bias_grad_f32.comp:reduce_bias_grad_f32_comp_spv"
      "pixelshuffle/pixelshuffle.comp:pixelshuffle_comp_spv"
      "elementwise/relu.comp:relu_comp_spv"
      "elementwise/add.comp:add_comp_spv"
      "elementwise/mul.comp:mul_comp_spv"
      "elementwise/clamp.comp:clamp_comp_spv"
      "elementwise/bias_add.comp:bias_add_comp_spv"
      "elementwise/act.comp:act_comp_spv"
      "elementwise/pool.comp:pool_comp_spv"
      "elementwise/softmax_ch.comp:softmax_ch_comp_spv"
      "elementwise/channel_affine.comp:channel_affine_comp_spv"
      "elementwise/resize.comp:resize_comp_spv"
      "elementwise/transpose.comp:transpose_comp_spv"
      "elementwise/linear.comp:linear_comp_spv"
      "elementwise/sub.comp:sub_comp_spv"
      "elementwise/div.comp:div_comp_spv"
      "elementwise/binary_bcast.comp:binary_bcast_comp_spv"
      "elementwise/slice_ch.comp:slice_ch_comp_spv"
      "elementwise/channel_shuffle.comp:channel_shuffle_comp_spv"
      "elementwise/elementwise4.comp:elementwise4_comp_spv"
      "elementwise/gap_reduce.comp:gap_reduce_comp_spv"
      "elementwise/layernorm_ch.comp:layernorm_ch_comp_spv")
    set(GEN_HEADERS "")
    foreach(sd IN LISTS SHADER_DEFS)
      string(REPLACE ":" ";" parts "${sd}")
      list(GET parts 0 src_rel)
      list(GET parts 1 var)
      # header name from var: conv_comp_spv -> conv_comp_spv.h (vk_backend.c includes it)
      set(spv ${GEN_DIR}/${var}.spv)
      set(hdr ${GEN_DIR}/${var}.h)
      if(GLSLC)
        set(compile_cmd ${GLSLC} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src_rel} -o ${spv})
      else()
        set(compile_cmd ${GLSLANG} -V ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src_rel} -o ${spv})
      endif()
      add_custom_command(OUTPUT ${spv}
        COMMAND ${compile_cmd}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src_rel}
        COMMENT "Compiling ${src_rel} to SPIR-V")
      add_custom_command(OUTPUT ${hdr}
        COMMAND ${CMAKE_COMMAND} -DIN_SPV=${spv} -DOUT_HEADER=${hdr} -DVAR_NAME=${var}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpv.cmake
        DEPENDS ${spv} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpv.cmake)
      list(APPEND GEN_HEADERS ${hdr})
    endforeach()
    list(APPEND LEC_SOURCES src/backend/vulkan/vk_backend.c ${GEN_HEADERS})
  endif()
endif()

add_library(lecnn STATIC ${LEC_SOURCES})
target_include_directories(lecnn PUBLIC include)
if(LECNN_WITH_VULKAN)
  target_include_directories(lecnn PRIVATE ${GEN_DIR} src/backend/vulkan src/core)
  target_link_libraries(lecnn PUBLIC Vulkan::Vulkan)
  target_compile_definitions(lecnn PRIVATE LECNN_WITH_VULKAN=1)
endif()
if(LECNN_WITH_VULKAN)
  # MSVC has no libm; math functions come from CRT. GCC/MinGW needs -lm.
  if(NOT MSVC)
    target_link_libraries(lecnn PRIVATE m)
  endif()
else()
  target_include_directories(lecnn PRIVATE src/core)
  if(NOT MSVC)
    target_link_libraries(lecnn PRIVATE m)
  endif()
endif()

if(LECNN_BUILD_TESTS)
  enable_testing()
  add_executable(test_correctness tests/test_correctness.c)
  target_link_libraries(test_correctness PRIVATE lecnn)
  add_test(NAME correctness COMMAND test_correctness)
endif()
if(LECNN_BUILD_EXAMPLES)
  add_executable(espcn_demo examples/espcn.c)
  target_link_libraries(espcn_demo PRIVATE lecnn)
  add_executable(train_espcn examples/train_espcn.c)
  target_link_libraries(train_espcn PRIVATE lecnn)
  add_executable(train_esrgan examples/train_esrgan.c)
  target_link_libraries(train_esrgan PRIVATE lecnn)
  add_executable(lecnn_benchmark tools/lecnn_benchmark.c)
  target_link_libraries(lecnn_benchmark PRIVATE lecnn)
  add_executable(lecnn_run tools/lecnn_run.c)
  target_link_libraries(lecnn_run PRIVATE lecnn)
  if(LECNN_WITH_VULKAN)
    target_include_directories(lecnn_benchmark PRIVATE src/backend/vulkan src/core)
    target_link_libraries(lecnn_benchmark PRIVATE Vulkan::Vulkan)
    target_compile_definitions(lecnn_benchmark PRIVATE LECNN_WITH_VULKAN=1)
  endif()
endif()
