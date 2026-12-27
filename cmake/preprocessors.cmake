# Native preprocessor suite, independent of experimental diffusion and private SDKs.
option(SIGHT_ENABLE_PREPROCESSORS "Enable native image and neural preprocessors when OpenCV is available" ON)
if(NOT SIGHT_ENABLE_PREPROCESSORS)
    return()
endif()
if(NOT SIGHT_HAVE_DENSE_FLOW)
    find_package(OpenCV QUIET COMPONENTS core imgproc)
endif()
if(NOT OpenCV_FOUND)
    message(STATUS "Sight Preprocessors omitted: OpenCV core/imgproc unavailable")
    return()
endif()
set(SIGHT_HAVE_PREPROCESSORS TRUE)
target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_PREPROCESSORS)
target_sources(live-latent-lab-sight PRIVATE
    src/preprocessors-filter.cpp src/core/preprocessors_processor.cpp
    src/core/onnx_teed_processor.cpp
    src/core/onnx_pidinet_processor.cpp
    src/core/pidinet_scribble.cpp
    src/core/onnx_hed_processor.cpp)
target_include_directories(live-latent-lab-sight SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
find_package(OpenSSL REQUIRED COMPONENTS Crypto SSL)
target_link_libraries(live-latent-lab-sight PRIVATE ${OpenCV_LIBS} OpenSSL::SSL OpenSSL::Crypto)
if(WIN32)
    target_link_libraries(live-latent-lab-sight PRIVATE ws2_32)
endif()
if(SIGHT_ENABLE_MOGE AND TARGET sight_litert_runtime)
    # Verify the exact optional MoGe export before opening it with LiteRT.
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(live-latent-lab-sight PRIVATE OpenSSL::Crypto)
    install(FILES data/sight-moge-relight.effect DESTINATION data)
endif()
add_executable(sight_preprocessors_unit_test
    tests/sight_preprocessors_unit_test.cpp
    src/core/preprocessors_processor.cpp src/core/tracking_overlay.cpp)
target_include_directories(sight_preprocessors_unit_test PRIVATE src/core src)
target_include_directories(sight_preprocessors_unit_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sight_preprocessors_unit_test PRIVATE ${OpenCV_LIBS})
target_compile_options(sight_preprocessors_unit_test PRIVATE -UNDEBUG)
add_test(NAME sight_preprocessors_unit COMMAND sight_preprocessors_unit_test)
# Use the existing OpenCV package; do not require calib3d for other modes.
if(TARGET opencv_calib3d)
    set(SIGHT_HAVE_CAMERA_GEOMETRY TRUE)
    target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_CAMERA_GEOMETRY)
    target_link_libraries(live-latent-lab-sight PRIVATE opencv_calib3d)
    target_compile_definitions(sight_preprocessors_unit_test PRIVATE SIGHT_HAVE_CAMERA_GEOMETRY)
    add_executable(sight_camera_geometry_test tests/camera_geometry_test.cpp)
    target_include_directories(sight_camera_geometry_test PRIVATE src)
    target_include_directories(sight_camera_geometry_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(sight_camera_geometry_test PRIVATE opencv_core opencv_imgproc opencv_calib3d)
    add_test(NAME sight_camera_geometry_unit COMMAND sight_camera_geometry_test)
endif()
if(SIGHT_HAVE_DENSE_FLOW)
    target_compile_definitions(sight_preprocessors_unit_test PRIVATE SIGHT_HAVE_DENSE_FLOW)
    add_executable(sight_temporal_denoise_test tests/temporal_denoise_test.cpp src/core/dense_motion.cpp)
    target_include_directories(sight_temporal_denoise_test PRIVATE src)
    target_include_directories(sight_temporal_denoise_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(sight_temporal_denoise_test PRIVATE ${OpenCV_LIBS})
    add_test(NAME sight_temporal_denoise_unit COMMAND sight_temporal_denoise_test)
endif()
# Opt-in Rust tensor preparation. OBS graphics and ONNX execution remain
# in C++. Cargo builds one dependency-free static archive and cannot reach
# the network. No runtime loader, Python, or second OBS plugin.
if(SIGHT_ENABLE_RUST_PREPROCESSOR_CORE)
    target_compile_definitions(live-latent-lab-sight PRIVATE
        SIGHT_HAVE_RUST_FRAME_CORE=1)

    add_executable(sight_rust_frame_core_abi_test
        tests/sight_rust_frame_core_abi_test.cpp)
    target_include_directories(sight_rust_frame_core_abi_test PRIVATE src)
    target_link_libraries(sight_rust_frame_core_abi_test PRIVATE
        sight_rust_frame_core dl pthread m)
    target_compile_options(sight_rust_frame_core_abi_test PRIVATE -UNDEBUG)
    add_test(NAME sight_rust_frame_core_abi
        COMMAND sight_rust_frame_core_abi_test)
endif()
if(SIGHT_PYTHON3_EXECUTABLE)
    add_test(NAME sight_native_interface_contract
        COMMAND "${SIGHT_PYTHON3_EXECUTABLE}" -m unittest discover -s tests -p test_native_interface_contract.py)
    set_tests_properties(sight_native_interface_contract PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 15)
endif()
foreach(smoke_target IN ITEMS sight_obs_effect_render_smoke sight_privacy_text_obs_smoke)
    if(TARGET ${smoke_target})
        target_compile_definitions(${smoke_target} PRIVATE SIGHT_SMOKE_EXPECT_PREPROCESSORS)
    endif()
endforeach()
if(SIGHT_XVFB_RUN)
    add_executable(sight_preprocessors_obs_smoke
        tests/sight_preprocessors_obs_smoke.cpp)
    target_include_directories(sight_preprocessors_obs_smoke PRIVATE
        "${SIGHT_OBS_INCLUDE}")
    target_link_libraries(sight_preprocessors_obs_smoke PRIVATE
        "${SIGHT_OBS_LIBRARY}" pthread)
    add_test(NAME sight_gpu_detail_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_gpu_detail_obs PROPERTIES TIMEOUT 50 ENVIRONMENT "SIGHT_GPU_DETAIL_TEST=1")
    add_test(NAME sight_preprocessors_real_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_real_obs PROPERTIES TIMEOUT 50 ENVIRONMENT "SIGHT_PREPROCESSORS_REUSE=1")
    if(SIGHT_HAVE_CAMERA_GEOMETRY)
        add_test(NAME sight_preprocessors_camera_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_camera_obs PROPERTIES TIMEOUT 50
            ENVIRONMENT "SIGHT_PREPROCESSORS_CAMERA=1")
    endif()
    if(SIGHT_HAVE_DENSE_FLOW)
        add_test(NAME sight_preprocessors_temporal_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_temporal_obs PROPERTIES TIMEOUT 50
            ENVIRONMENT "SIGHT_PREPROCESSORS_TEMPORAL=1")
    endif()
    add_test(NAME sight_preprocessors_enhancement_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_enhancement_obs PROPERTIES TIMEOUT 60
        ENVIRONMENT "SIGHT_PREPROCESSORS_ENHANCEMENT=1")
    add_test(NAME sight_preprocessors_gpu_frame_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_gpu_frame_obs PROPERTIES TIMEOUT 60
        ENVIRONMENT "SIGHT_PREPROCESSORS_GPU_FRAME=1"
        ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${CMAKE_CURRENT_BINARY_DIR}/semantic-test-runtime")
    add_test(NAME sight_preprocessors_exact_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_exact_obs PROPERTIES TIMEOUT 50
        ENVIRONMENT "SIGHT_PREPROCESSORS_EXACT=1")
    set(SIGHT_RENDERLOOM_REVISION_MODULE "" CACHE FILEPATH
        "Optional locally built Renderloom module for revision-chain smoke")
    if(SIGHT_RENDERLOOM_REVISION_MODULE)
        if(NOT EXISTS "${SIGHT_RENDERLOOM_REVISION_MODULE}")
            message(FATAL_ERROR "Renderloom module not found: ${SIGHT_RENDERLOOM_REVISION_MODULE}")
        endif()
        add_test(NAME sight_preprocessors_renderloom_exact_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_renderloom_exact_obs PROPERTIES TIMEOUT 75
            ENVIRONMENT "SIGHT_PREPROCESSORS_EXACT=1;SIGHT_PREPROCESSORS_RENDERLOOM=${SIGHT_RENDERLOOM_REVISION_MODULE}")
    endif()
    add_test(NAME sight_preprocessors_missing_model_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_missing_model_obs PROPERTIES
        TIMEOUT 40 ENVIRONMENT "SIGHT_PREPROCESSORS_BAD_MODEL_CASE=1")
    add_test(NAME sight_preprocessors_teed_missing_model_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_teed_missing_model_obs PROPERTIES
        TIMEOUT 45
        ENVIRONMENT "SIGHT_PREPROCESSORS_TEED_BAD_MODEL_CASE=1")
    add_test(NAME sight_preprocessors_hed_missing_model_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_hed_missing_model_obs PROPERTIES
        TIMEOUT 50
        ENVIRONMENT "SIGHT_PREPROCESSORS_HED_BAD_MODEL_CASE=1")
    add_test(NAME sight_preprocessors_pidinet_missing_model_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_preprocessors_pidinet_missing_model_obs PROPERTIES
        TIMEOUT 40
        ENVIRONMENT "SIGHT_PREPROCESSORS_PIDINET_BAD_MODEL_CASE=1")
endif()
# Five-output HED actual native ONNX reference-hash model test.
add_executable(sight_hed_model_test
    tests/sight_hed_model_test.cpp src/core/onnx_hed_processor.cpp
    src/core/pidinet_scribble.cpp)
target_include_directories(sight_hed_model_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SIGHT_ORT_INCLUDE}")
target_include_directories(sight_hed_model_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sight_hed_model_test PRIVATE
    "${SIGHT_ORT_LIBRARY}" ${OpenCV_LIBS})
set_target_properties(sight_hed_model_test PROPERTIES
    BUILD_RPATH "${SIGHT_ORT_LIB_DIR}")
target_compile_options(sight_hed_model_test PRIVATE -UNDEBUG)
if(SIGHT_ENABLE_RUST_PREPROCESSOR_CORE)
    target_link_libraries(sight_hed_model_test PRIVATE
        sight_rust_frame_core dl pthread m)
    target_compile_definitions(sight_hed_model_test PRIVATE
        SIGHT_HAVE_RUST_FRAME_CORE=1)
endif()
set(SIGHT_HED_MODEL "" CACHE FILEPATH
    "Optional local HED five-scale ONNX for actual model/OBS tests")
if(SIGHT_HED_MODEL)
    if(NOT EXISTS "${SIGHT_HED_MODEL}")
        message(FATAL_ERROR "HED local ONNX not found: ${SIGHT_HED_MODEL}")
    endif()
    add_test(NAME sight_hed_real_inference
        COMMAND sight_hed_model_test "${SIGHT_HED_MODEL}")
    set_tests_properties(sight_hed_real_inference PROPERTIES TIMEOUT 75)
    if(SIGHT_XVFB_RUN)
        add_test(NAME sight_preprocessors_hed_real_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_hed_real_obs PROPERTIES
            TIMEOUT 95
            ENVIRONMENT "SIGHT_PREPROCESSORS_HED_MODEL=${SIGHT_HED_MODEL}")
        add_test(NAME sight_preprocessors_hed_exact_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_hed_exact_obs PROPERTIES TIMEOUT 95
            ENVIRONMENT "SIGHT_PREPROCESSORS_HED_MODEL=${SIGHT_HED_MODEL};SIGHT_PREPROCESSORS_EXACT=1")
        if(SIGHT_RENDERLOOM_REVISION_MODULE)
            add_test(NAME sight_preprocessors_hed_renderloom_exact_obs
                COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                    "$<TARGET_FILE:live-latent-lab-sight>"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_preprocessors_hed_renderloom_exact_obs PROPERTIES TIMEOUT 120
                ENVIRONMENT "SIGHT_PREPROCESSORS_HED_MODEL=${SIGHT_HED_MODEL};SIGHT_PREPROCESSORS_EXACT=1;SIGHT_PREPROCESSORS_RENDERLOOM=${SIGHT_RENDERLOOM_REVISION_MODULE}")
        endif()
    endif()
endif()

add_executable(sight_pidinet_model_test
    tests/sight_pidinet_model_test.cpp src/core/onnx_pidinet_processor.cpp
    src/core/pidinet_scribble.cpp)
target_include_directories(sight_pidinet_model_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SIGHT_ORT_INCLUDE}")
target_link_libraries(sight_pidinet_model_test PRIVATE "${SIGHT_ORT_LIBRARY}")
target_include_directories(sight_pidinet_model_test SYSTEM PRIVATE
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sight_pidinet_model_test PRIVATE ${OpenCV_LIBS})
set_target_properties(sight_pidinet_model_test PROPERTIES
    BUILD_RPATH "${SIGHT_ORT_LIB_DIR}")
if(SIGHT_ENABLE_RUST_PREPROCESSOR_CORE)
    target_link_libraries(sight_pidinet_model_test PRIVATE
        sight_rust_frame_core dl pthread m)
    target_compile_definitions(sight_pidinet_model_test PRIVATE
        SIGHT_HAVE_RUST_FRAME_CORE=1)
endif()

set(SIGHT_PIDINET_MODEL "" CACHE FILEPATH
    "Optional local PiDiNet native ONNX checkpoint for real model/OBS tests")
if(SIGHT_PIDINET_MODEL)
    if(NOT EXISTS "${SIGHT_PIDINET_MODEL}")
        message(FATAL_ERROR "PiDiNet ONNX not found: ${SIGHT_PIDINET_MODEL}")
    endif()
    if(SIGHT_XVFB_RUN)
        add_test(NAME sight_preprocessors_pidinet_real_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_pidinet_real_obs PROPERTIES
            TIMEOUT 90
            ENVIRONMENT "SIGHT_PREPROCESSORS_PIDINET_MODEL=${SIGHT_PIDINET_MODEL}")
        add_test(NAME sight_preprocessors_pidinet_model_switch_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_pidinet_model_switch_obs PROPERTIES
            TIMEOUT 90
            ENVIRONMENT
                "SIGHT_PREPROCESSORS_PIDINET_MODEL=${SIGHT_PIDINET_MODEL};SIGHT_PREPROCESSORS_PIDINET_BAD_MODEL_CASE=1")
    endif()
    add_test(NAME sight_pidinet_real_inference
        COMMAND sight_pidinet_model_test "${SIGHT_PIDINET_MODEL}")
    set_tests_properties(sight_pidinet_real_inference PROPERTIES TIMEOUT 55)
endif()

add_executable(sight_teed_model_test
    tests/sight_teed_model_test.cpp src/core/onnx_teed_processor.cpp)
target_include_directories(sight_teed_model_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SIGHT_ORT_INCLUDE}")
target_link_libraries(sight_teed_model_test PRIVATE "${SIGHT_ORT_LIBRARY}")
set_target_properties(sight_teed_model_test PROPERTIES
    BUILD_RPATH "${SIGHT_ORT_LIB_DIR}")
if(SIGHT_ENABLE_RUST_PREPROCESSOR_CORE)
    target_link_libraries(sight_teed_model_test PRIVATE
        sight_rust_frame_core dl pthread m)
    target_compile_definitions(sight_teed_model_test PRIVATE
        SIGHT_HAVE_RUST_FRAME_CORE=1)
endif()

add_executable(sight_relay_teed_test tests/relay_teed_test.cpp src/core/onnx_teed_processor.cpp)
target_include_directories(sight_relay_teed_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SIGHT_ORT_INCLUDE}")
target_link_libraries(sight_relay_teed_test PRIVATE "${SIGHT_ORT_LIBRARY}" OpenSSL::SSL OpenSSL::Crypto)
set_target_properties(sight_relay_teed_test PROPERTIES BUILD_RPATH "${SIGHT_ORT_LIB_DIR}")
target_compile_options(sight_relay_teed_test PRIVATE -UNDEBUG)
add_executable(sight_relay_pidinet_test tests/relay_pidinet_test.cpp src/core/onnx_pidinet_processor.cpp src/core/onnx_teed_processor.cpp)
target_include_directories(sight_relay_pidinet_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SIGHT_ORT_INCLUDE}")
target_link_libraries(sight_relay_pidinet_test PRIVATE "${SIGHT_ORT_LIBRARY}" OpenSSL::SSL OpenSSL::Crypto)
set_target_properties(sight_relay_pidinet_test PROPERTIES BUILD_RPATH "${SIGHT_ORT_LIB_DIR}")
target_compile_options(sight_relay_pidinet_test PRIVATE -UNDEBUG)

if(WIN32)
    target_link_libraries(sight_relay_teed_test PRIVATE ws2_32)
    target_link_libraries(sight_relay_pidinet_test PRIVATE ws2_32)
endif()

# Model-free real TLS regression for the worker adapter. Keep separate from
# physical Android/ONNX parity tests; requires only Python and OpenSSL CLI.
find_program(SIGHT_RELAY_TEST_PYTHON NAMES python3)
find_program(SIGHT_RELAY_TEST_OPENSSL NAMES openssl)
if(SIGHT_RELAY_TEST_PYTHON AND SIGHT_RELAY_TEST_OPENSSL)
    add_executable(sight_relay_discovery_test tests/relay_discovery_test.cpp)
    target_include_directories(sight_relay_discovery_test PRIVATE src)
    target_link_libraries(sight_relay_discovery_test PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    if(WIN32)
        target_link_libraries(sight_relay_discovery_test PRIVATE ws2_32)
    endif()
    add_test(NAME sight_relay_discovery_tls
        COMMAND "${SIGHT_RELAY_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_relay_discovery.py"
            "$<TARGET_FILE:sight_relay_discovery_test>" "${SIGHT_RELAY_TEST_OPENSSL}")
    set_tests_properties(sight_relay_discovery_tls PROPERTIES TIMEOUT 45)
endif()

set(SIGHT_TEED_MODEL "" CACHE FILEPATH
    "Optional locally exported TEED ONNX checkpoint for native model/OBS tests")
if(SIGHT_TEED_MODEL)
    if(NOT EXISTS "${SIGHT_TEED_MODEL}")
        message(FATAL_ERROR "TEED model not found: ${SIGHT_TEED_MODEL}")
    endif()
    add_test(NAME sight_teed_real_inference
        COMMAND sight_teed_model_test "${SIGHT_TEED_MODEL}")
    set_tests_properties(sight_teed_real_inference PROPERTIES TIMEOUT 60)
    if(SIGHT_XVFB_RUN)
        add_test(NAME sight_preprocessors_teed_real_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_teed_real_obs PROPERTIES
            TIMEOUT 95
            ENVIRONMENT "SIGHT_PREPROCESSORS_TEED_MODEL=${SIGHT_TEED_MODEL}")
    endif()
endif()

if(SIGHT_DEPTH_MODEL AND SIGHT_XVFB_RUN)
        add_test(NAME sight_preprocessors_depth_real_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_preprocessors_depth_real_obs PROPERTIES
            TIMEOUT 95
            ENVIRONMENT "SIGHT_PREPROCESSORS_DEPTH_MODEL=${SIGHT_DEPTH_MODEL}")
endif()


# Certified staged Sketch and real downstream HED/Renderloom chains.
if(SIGHT_XVFB_RUN AND SIGHT_ANIMEGAN_MODEL AND TARGET sight_preprocessors_obs_smoke)
    add_test(NAME sight_sketch_exact_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_sketch_exact_obs PROPERTIES TIMEOUT 90
        ENVIRONMENT "SIGHT_SKETCH_EXACT_MODEL=${SIGHT_ANIMEGAN_MODEL}")
    if(SIGHT_HED_MODEL)
        add_test(NAME sight_sketch_hed_exact_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_sketch_hed_exact_obs PROPERTIES TIMEOUT 120
            ENVIRONMENT "SIGHT_SKETCH_EXACT_MODEL=${SIGHT_ANIMEGAN_MODEL};SIGHT_SKETCH_CHAIN_HED=${SIGHT_HED_MODEL}")
        if(SIGHT_RENDERLOOM_REVISION_MODULE)
            add_test(NAME sight_sketch_renderloom_hed_exact_obs
                COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                    "$<TARGET_FILE:live-latent-lab-sight>"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_sketch_renderloom_hed_exact_obs PROPERTIES TIMEOUT 180
                ENVIRONMENT "SIGHT_SKETCH_EXACT_MODEL=${SIGHT_ANIMEGAN_MODEL};SIGHT_SKETCH_CHAIN_HED=${SIGHT_HED_MODEL};SIGHT_SKETCH_CHAIN_RENDERLOOM=${SIGHT_RENDERLOOM_REVISION_MODULE}")
        endif()
    endif()
endif()

if(SIGHT_XVFB_RUN AND SIGHT_DEPTH_MODEL AND TARGET sight_preprocessors_obs_smoke)
    add_test(NAME sight_depth_exact_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_depth_exact_obs PROPERTIES TIMEOUT 90
        ENVIRONMENT "SIGHT_DEPTH_EXACT_MODEL=${SIGHT_DEPTH_MODEL}")
    if(SIGHT_HAVE_DENSE_FLOW)
        add_test(NAME sight_depth_motion_endpoints_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_depth_motion_endpoints_obs PROPERTIES TIMEOUT 120
            ENVIRONMENT "SIGHT_DEPTH_EXACT_MODEL=${SIGHT_DEPTH_MODEL};SIGHT_FLOW_ENDPOINTS=1")
    endif()
endif()

if(SIGHT_XVFB_RUN AND SIGHT_U2NET_MODEL AND TARGET sight_preprocessors_obs_smoke)
    add_test(NAME sight_cutout_exact_obs
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
            "$<TARGET_FILE:live-latent-lab-sight>"
            "${CMAKE_CURRENT_SOURCE_DIR}/data")
    set_tests_properties(sight_cutout_exact_obs PROPERTIES TIMEOUT 120
        ENVIRONMENT "SIGHT_CUTOUT_EXACT_MODEL=${SIGHT_U2NET_MODEL}")
endif()
