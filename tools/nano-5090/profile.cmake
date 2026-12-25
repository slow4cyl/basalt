# Keep profile counters out of the integer dot loop in both compiler passes.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  function(nano_profile_exclusions)
    target_compile_options(vision_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-math-errno>")
    set_property(SOURCE src/models/mistral5/prompt_mixed_avx512.cpp APPEND PROPERTY
      COMPILE_OPTIONS -fno-profile-generate -fno-profile-use -fno-lto -fno-reorder-blocks-and-partition)
  endfunction()
  cmake_language(DEFER CALL nano_profile_exclusions)
endif()
