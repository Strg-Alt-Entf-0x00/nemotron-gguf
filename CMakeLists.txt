cmake_minimum_required(VERSION 3.21)

if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()

project(NemotronASR VERSION 1.0.0 LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/.dist/Release"
        CACHE PATH "Installation directory" FORCE)
endif()

include(FetchContent)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(GGML_CUDA "Build GGML with the CUDA backend" OFF)
option(GGML_METAL "Build GGML with the Metal backend" OFF)
option(GGML_BUILD_TESTS "Build GGML tests" OFF)

set(NEMOTRON_GGML_CPU_ALL_VARIANTS_DEFAULT OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86|x86_64|x64|i[3-6]86)$")
    set(NEMOTRON_GGML_CPU_ALL_VARIANTS_DEFAULT ON)
endif()
option(GGML_CPU_ALL_VARIANTS
    "Build GGML CPU variants for runtime ISA dispatch"
    ${NEMOTRON_GGML_CPU_ALL_VARIANTS_DEFAULT}
)
if(GGML_CPU_ALL_VARIANTS)
    set(BUILD_SHARED_LIBS ON CACHE BOOL "Build GGML shared libraries for backend loading" FORCE)
    set(GGML_BACKEND_DL ON CACHE BOOL "Build GGML backends as dynamic libraries" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "Build portable GGML CPU backend variants" FORCE)
endif()

if(NOT TARGET ggml::ggml)
    FetchContent_Declare(ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG v1.3.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(ggml)
endif()

if(NOT DEFINED ggml_SOURCE_DIR)
    message(FATAL_ERROR "Nemotron ASR requires GGML source headers; provide GGML through FetchContent.")
endif()

if(NOT TARGET zlibstatic)
    FetchContent_Declare(zlib
        GIT_REPOSITORY https://github.com/madler/zlib.git
        GIT_TAG v1.3.1
        GIT_SHALLOW TRUE
    )
    set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(zlib)
endif()

add_library(nemotron-asr STATIC
    src/nemotron.cpp
    src/core/rnnt_decoder.cpp
    src/core/mel.cpp
    src/core/gguf_loader.cpp
    src/core/audio_resample.cpp
)
add_library(Nemotron::ASR ALIAS nemotron-asr)

target_compile_features(nemotron-asr PUBLIC cxx_std_20)
set_target_properties(nemotron-asr PROPERTIES
    EXPORT_NAME ASR
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(nemotron-asr
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${ggml_SOURCE_DIR}/src
        ${ggml_BINARY_DIR}/src
        ${ggml_BINARY_DIR}/include
)

target_link_libraries(nemotron-asr PUBLIC ggml::ggml)

add_library(nemotron-converter STATIC
    src/converter.cpp
    src/nemo_native.cpp
)
add_library(Nemotron::Converter ALIAS nemotron-converter)
target_compile_features(nemotron-converter PUBLIC cxx_std_20)
set_target_properties(nemotron-converter PROPERTIES
    EXPORT_NAME Converter
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(nemotron-converter
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${ggml_SOURCE_DIR}/src
        ${ggml_BINARY_DIR}/src
        ${ggml_BINARY_DIR}/include
)
target_link_libraries(nemotron-converter
    PUBLIC ggml::ggml
    PRIVATE zlibstatic
)
if(WIN32)
    target_link_libraries(nemotron-converter PRIVATE bcrypt)
endif()

add_executable(nemotron-convert src/converter_main.cpp)
target_link_libraries(nemotron-convert PRIVATE Nemotron::Converter)

if(MSVC)
    target_compile_options(nemotron-asr PRIVATE /utf-8)
    target_compile_options(nemotron-converter PRIVATE /utf-8)
    target_compile_options(nemotron-convert PRIVATE /utf-8)
endif()

install(TARGETS nemotron-asr
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(TARGETS nemotron-converter nemotron-convert
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/nemotron
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
configure_package_config_file(
    cmake/NemotronASRConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NemotronASRConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NemotronASR
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NemotronASRConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/NemotronASRConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/NemotronASRConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NemotronASR
)
install(FILES README.md CHANGELOG.md LICENSE
    THIRD_PARTY_NOTICES.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/NemotronASR
)
install(FILES "${ggml_SOURCE_DIR}/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/NemotronASR/GGML
)

include(CTest)
if(BUILD_TESTING)
    add_executable(nemotron-public-api-smoke tests/public_api_smoke.cpp)
    target_link_libraries(nemotron-public-api-smoke PRIVATE Nemotron::ASR)
    if(WIN32)
        set(runtime_targets ggml ggml-base)
        foreach(cpu_variant IN ITEMS
                ggml-cpu
                ggml-cpu-x64
                ggml-cpu-sse42
                ggml-cpu-sandybridge
                ggml-cpu-haswell
                ggml-cpu-skylakex
                ggml-cpu-cannonlake
                ggml-cpu-cascadelake
                ggml-cpu-icelake
                ggml-cpu-alderlake)
            if(TARGET ${cpu_variant})
                list(APPEND runtime_targets ${cpu_variant})
            endif()
        endforeach()
        if(TARGET ggml-cuda)
            list(APPEND runtime_targets ggml-cuda)
        endif()
        if(TARGET ggml-metal)
            list(APPEND runtime_targets ggml-metal)
        endif()
        set(runtime_dlls)
        foreach(runtime_target IN LISTS runtime_targets)
            list(APPEND runtime_dlls "$<TARGET_FILE:${runtime_target}>")
        endforeach()
        add_custom_command(TARGET nemotron-public-api-smoke POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${runtime_dlls}
                "$<TARGET_FILE_DIR:nemotron-public-api-smoke>"
        )
    endif()
    add_test(NAME nemotron-public-api-smoke COMMAND nemotron-public-api-smoke)

    add_executable(nemotron-rnnt-activation-test tests/rnnt_activation.cpp)
    target_include_directories(nemotron-rnnt-activation-test PRIVATE src)
    target_link_libraries(nemotron-rnnt-activation-test PRIVATE Nemotron::ASR)
    add_test(NAME nemotron-rnnt-activation COMMAND nemotron-rnnt-activation-test)

    add_executable(nemotron-converter-safety-test tests/converter_safety.cpp)
    target_link_libraries(nemotron-converter-safety-test PRIVATE Nemotron::Converter)
    add_test(NAME nemotron-converter-safety COMMAND nemotron-converter-safety-test)
endif()
