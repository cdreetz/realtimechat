# Injected by whisper-rs-sys through CMAKE_PROJECT_INCLUDE. Keep the CPU
# baseline stable even when building on a newer AVX-512-capable host.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "This configuration targets Linux x86_64 only")
endif()
set(GGML_NATIVE OFF CACHE BOOL "Never optimize for the build host" FORCE)
foreach(flag IN ITEMS SSE42 AVX AVX2 F16C FMA BMI2)
  set(GGML_${flag} ON CACHE BOOL "Linux x86-64-v3 baseline" FORCE)
endforeach()
foreach(flag IN ITEMS AVX_VNNI AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
  set(GGML_${flag} OFF CACHE BOOL "Do not require features above x86-64-v3" FORCE)
endforeach()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Audit generated CPU flags" FORCE)
