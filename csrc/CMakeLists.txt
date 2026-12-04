cmake_minimum_required(VERSION 3.18)
project(exacutest_natives LANGUAGES CXX)

# EXN_GPU = OFF (host only), CUDA, or HIP. The GPU builds contain the host functions too.
set(EXN_GPU "OFF" CACHE STRING "GPU backend: OFF, CUDA or HIP")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Windows (MSVC): the C++ runtime linked in statically, so the DLL needs no redistributable
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

set(SOURCES src/host.cpp src/hs88.cpp src/hs67_85.cpp src/jimack.cpp src/raybends.cpp src/saro.cpp src/hielow.cpp src/colloc.cpp)
if(EXN_GPU STREQUAL "CUDA")
    # PTX only, for the lowest target: the driver compiles it for the GPU it finds when the
    # library is first loaded and caches the result, so one build serves every NVIDIA GPU
    # from Volta on. The PTX ISA is the building toolkit's, which sets the oldest driver.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 70-virtual)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    list(APPEND SOURCES src/device.cu)
elseif(EXN_GPU STREQUAL "HIP")
    enable_language(HIP)
    set_source_files_properties(src/device.cu PROPERTIES LANGUAGE HIP)
    list(APPEND SOURCES src/device.cu)
endif()

add_library(exacutest_natives SHARED ${SOURCES})
target_include_directories(exacutest_natives PUBLIC include PRIVATE src)
# No fused multiply-add contraction, on the host or the device: both then round every
# operation as written, so a device result equals the host result, which is the one compared
# with the Fortran. With contraction the device Hessian of RAYBENDS differs from the host's
# by 1e-9 relative on its worst entry.
target_compile_options(exacutest_natives PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/fp:precise /fp:contract->
    $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
if(NOT EXN_GPU STREQUAL "OFF")
    target_compile_definitions(exacutest_natives PRIVATE EXN_HAVE_DEVICE)
endif()
# The same name on every platform: libexacutest_natives.{so,dylib,dll}, in lib/ (the DLL as
# well, and its import library next to it), with every function exported
set_target_properties(exacutest_natives PROPERTIES PREFIX "lib" IMPORT_PREFIX "lib" WINDOWS_EXPORT_ALL_SYMBOLS ON)
install(TARGETS exacutest_natives LIBRARY DESTINATION lib RUNTIME DESTINATION lib ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)

# The load-and-evaluate check (test/smoke.c), next to the library so Windows finds the DLL
option(EXN_SMOKE "Build the smoke test" OFF)
if(EXN_SMOKE)
    enable_language(C)
    add_executable(exn_smoke test/smoke.c)
    target_link_libraries(exn_smoke PRIVATE exacutest_natives $<$<NOT:$<C_COMPILER_ID:MSVC>>:m>)
    set_target_properties(exacutest_natives exn_smoke PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY $<1:${CMAKE_BINARY_DIR}/out> LIBRARY_OUTPUT_DIRECTORY $<1:${CMAKE_BINARY_DIR}/out>)
endif()
