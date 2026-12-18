# The normal Sight plugin includes Jeveration when linked to the CUDA ORT SDK.
# CPU source builds don't pull in its tokenizer or private runtime artifacts.
set(_jeveration_default OFF)
if(EXISTS "${SIGHT_ORT_LIB_DIR}/libonnxruntime_providers_cuda.so"
   AND EXISTS "${SIGHT_ORT_LIB_DIR}/libonnxruntime_providers_shared.so")
    set(_jeveration_default ON)
endif()
option(SIGHT_ENABLE_JEVERATION "Include native Jeveration with the CUDA ONNX Runtime SDK" ${_jeveration_default})
if(NOT SIGHT_ENABLE_JEVERATION)
    return()
endif()
if(NOT _jeveration_default)
    message(FATAL_ERROR "Jeveration requires a CUDA-enabled ONNX Runtime SDK with both provider libraries beside ORT")
endif()
set(SIGHT_JEVERATION_TEST_RUNTIME_DIR "" CACHE PATH "Optional local CUDA userspace library directory for Jeveration tests")
set(_jev_libpath "${SIGHT_ORT_LIB_DIR}")
if(SIGHT_JEVERATION_TEST_RUNTIME_DIR)
    if(NOT IS_DIRECTORY "${SIGHT_JEVERATION_TEST_RUNTIME_DIR}")
        message(FATAL_ERROR "Jeveration test runtime library directory does not exist")
    endif()
    string(APPEND _jev_libpath ":${SIGHT_JEVERATION_TEST_RUNTIME_DIR}")
endif()
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
include("${CMAKE_CURRENT_LIST_DIR}/jeveration-tokenizer.cmake")
sight_add_jeveration_tokenizer()
target_sources(live-latent-lab-sight PRIVATE
    src/jeveration-source.cpp
    src/jeveration-map-filter.cpp
    src/engines/jeveration_native.cpp
    src/engines/jeveration_prompt.cpp
    src/engines/jeveration_image_io.cpp)
set_property(SOURCE src/plugin-main.cpp APPEND PROPERTY COMPILE_DEFINITIONS SIGHT_HAVE_JEVERATION)
set_property(SOURCE tests/obs_sight_render_smoke.cpp APPEND PROPERTY COMPILE_DEFINITIONS SIGHT_SMOKE_EXPECT_JEVERATION)
target_link_libraries(live-latent-lab-sight PRIVATE sight_jeveration_tokenizer OpenSSL::Crypto)
install(FILES data/sight-still-map.effect DESTINATION data)

find_package(Qt6 QUIET COMPONENTS Widgets)
if(TARGET Qt6::Widgets)
    set_property(SOURCE src/jeveration-source.cpp APPEND PROPERTY COMPILE_DEFINITIONS SIGHT_JEVERATION_QT_PREVIEW)
    target_link_libraries(live-latent-lab-sight PRIVATE Qt6::Widgets)
endif()

add_executable(sight_jeveration_obs_test tests/jeveration/test_obs.cpp)
target_include_directories(sight_jeveration_obs_test PRIVATE "${SIGHT_OBS_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(sight_jeveration_obs_test PRIVATE "${SIGHT_OBS_LIBRARY}" Threads::Threads)
if(SIGHT_ENABLE_NATIVE_SD_LIVE_FILTER)
    target_compile_definitions(sight_jeveration_obs_test PRIVATE SIGHT_TEST_LIVE_SD_PRESETS)
endif()
if(SIGHT_ENABLE_NATIVE_SD_GENERATOR)
    target_compile_definitions(sight_jeveration_obs_test PRIVATE SIGHT_TEST_GENERATOR_PRESETS)
endif()
find_program(SIGHT_JEVERATION_XVFB xvfb-run)
if(SIGHT_JEVERATION_XVFB)
    if(TARGET Qt6::Widgets)
        add_executable(sight_jeveration_preview_test tests/jeveration/test_preview_obs.cpp)
        target_include_directories(sight_jeveration_preview_test PRIVATE "${SIGHT_OBS_INCLUDE}")
        target_link_libraries(sight_jeveration_preview_test PRIVATE "${SIGHT_OBS_LIBRARY}" Qt6::Widgets)
        add_test(NAME sight_jeveration_preview_obs COMMAND "${SIGHT_JEVERATION_XVFB}" -a
            "$<TARGET_FILE:sight_jeveration_preview_test>" "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_jeveration_preview_obs PROPERTIES TIMEOUT 20 RUN_SERIAL TRUE
            ENVIRONMENT "LD_LIBRARY_PATH=${_jev_libpath}")
    endif()
    set(_jev_props_config "${CMAKE_CURRENT_BINARY_DIR}/jeveration-properties-test-config")
    file(MAKE_DIRECTORY "${_jev_props_config}")
    add_test(NAME sight_generative_presets_obs COMMAND "${SIGHT_JEVERATION_XVFB}" -a
        "$<TARGET_FILE:sight_jeveration_obs_test>" "$<TARGET_FILE:live-latent-lab-sight>"
        "${CMAKE_CURRENT_SOURCE_DIR}/data" --properties)
    set_tests_properties(sight_generative_presets_obs PROPERTIES TIMEOUT 40 RUN_SERIAL TRUE
        ENVIRONMENT "SIGHT_SMOKE_MODULE_CONFIG_ROOT=${_jev_props_config};XDG_CONFIG_HOME=${_jev_props_config};LD_LIBRARY_PATH=${_jev_libpath}")
endif()

set(SIGHT_JEVERATION_TEST_MODEL "" CACHE PATH "Local pinned Jeveration model for actual OBS acceptance")
set(SIGHT_JEVERATION_TEST_RGB "" CACHE FILEPATH "Native reference RGB fixture")
if(SIGHT_JEVERATION_TEST_MODEL OR SIGHT_JEVERATION_TEST_RGB)
    if(NOT IS_DIRECTORY "${SIGHT_JEVERATION_TEST_MODEL}" OR NOT EXISTS "${SIGHT_JEVERATION_TEST_RGB}")
        message(FATAL_ERROR "Provide both real Jeveration model and RGB reference")
    endif()
    find_program(SIGHT_JEVERATION_XVFB xvfb-run)
    if(SIGHT_JEVERATION_XVFB)
        add_test(NAME sight_jeveration_obs
            COMMAND "${SIGHT_JEVERATION_XVFB}" -a "$<TARGET_FILE:sight_jeveration_obs_test>"
            "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data"
            "${SIGHT_JEVERATION_TEST_MODEL}" "${SIGHT_JEVERATION_TEST_RGB}")
        set(_jev_test_config "${CMAKE_CURRENT_BINARY_DIR}/jeveration-obs-test-config")
        file(MAKE_DIRECTORY "${_jev_test_config}")
        set_tests_properties(sight_jeveration_obs PROPERTIES TIMEOUT 240 RUN_SERIAL TRUE
            ENVIRONMENT "SIGHT_SMOKE_MODULE_CONFIG_ROOT=${_jev_test_config};XDG_CONFIG_HOME=${_jev_test_config};LD_LIBRARY_PATH=${_jev_libpath}")
    endif()
endif()
