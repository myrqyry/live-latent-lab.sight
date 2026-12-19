# Experimental local CUDA-worker integration, deliberately excluded by default.
option(SIGHT_ENABLE_NEURAL_RENDERING "Enable experimental Small31 neural rendering filter" OFF)
if(SIGHT_ENABLE_NEURAL_RENDERING)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "Sight neural rendering worker transport requires Linux")
    endif()
    set(SIGHT_NR_RUNTIME_DIR "" CACHE PATH "Builder-provisioned private CUDA neural runtime candidate")
    if(SIGHT_NR_RUNTIME_DIR)
        if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
            message(FATAL_ERROR "Neural runtime candidate requires Linux x86_64")
        endif()
        foreach(member GRAPH-REVISION requirements.lock torch.lock python/bin/python3.12
                       python/lib/python3.12/LICENSE.txt graph/dlssnr/__init__.py
                       graph/LICENSE-OpenDLSS-NR graph/NOTICE libnr_fused.so)
            if(NOT EXISTS "${SIGHT_NR_RUNTIME_DIR}/${member}")
                message(FATAL_ERROR "Missing neural runtime member: ${member}")
            endif()
        endforeach()
        file(READ "${SIGHT_NR_RUNTIME_DIR}/GRAPH-REVISION" revision)
        string(STRIP "${revision}" revision)
        if(NOT revision STREQUAL "09befd1ef418c8d23be8db8d33cb8fa1c2b009db")
            message(FATAL_ERROR "Unqualified neural graph revision")
        endif()
        foreach(lock requirements.lock torch.lock)
            file(SHA256 "${SIGHT_NR_RUNTIME_DIR}/${lock}" actual)
            file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/tools/neural-runtime/${lock}" expected)
            if(NOT actual STREQUAL expected)
                message(FATAL_ERROR "Neural runtime lock mismatch: ${lock}")
            endif()
        endforeach()
        install(DIRECTORY "${SIGHT_NR_RUNTIME_DIR}/" DESTINATION data/neural-rendering/runtime
            USE_SOURCE_PERMISSIONS PATTERN "__pycache__" EXCLUDE PATTERN "*.pyc" EXCLUDE
            PATTERN "*.pt" EXCLUDE PATTERN "*.pth" EXCLUDE PATTERN "*.safetensors" EXCLUDE
            PATTERN "*.gguf" EXCLUDE PATTERN "*.onnx" EXCLUDE
            PATTERN "*.npz" EXCLUDE PATTERN "*.ckpt" EXCLUDE PATTERN "*.task" EXCLUDE
            PATTERN "*.tflite" EXCLUDE PATTERN "*.moc3" EXCLUDE PATTERN "*.engine" EXCLUDE PATTERN "*.plan" EXCLUDE)
        install(PROGRAMS tools/neural-runtime/run-neural DESTINATION data/neural-rendering/runtime)
    endif()
    target_sources(live-latent-lab-sight PRIVATE src/neural-rendering-filter.cpp)
    add_executable(sight_render_pressure_test tests/render-pressure-cadence-test.cpp)
    add_test(NAME sight_render_pressure_unit COMMAND sight_render_pressure_test)
    install(FILES data/sight-neural-rendering.effect DESTINATION data)
    install(FILES
        data/neural-rendering/LICENSE-OpenDLSS-NR.txt
        data/neural-rendering/UPSTREAM-NOTICE.txt
        data/neural-rendering/fused.cu
        data/neural-rendering/fused.py
        data/neural-rendering/input_conditioning.py
        data/neural-rendering/primitives.cuh
        data/neural-rendering/quantized.py
        data/neural-rendering/replay.py
        data/neural-rendering/still.py
        data/neural-rendering/worker.py
        DESTINATION data/neural-rendering)
    target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_NEURAL_RENDERING)
    if(TARGET sight_shared_runtime_settings_test)
        target_compile_definitions(sight_shared_runtime_settings_test PRIVATE SIGHT_TEST_NEURAL_MODEL_SETTINGS)
    endif()
    option(SIGHT_ENABLE_NEURAL_PREVIEW "Enable Qt neural grading comparison" ON)
    if(SIGHT_ENABLE_NEURAL_PREVIEW)
        find_package(Qt6 QUIET COMPONENTS Widgets)
        if(TARGET Qt6::Widgets)
            target_link_libraries(live-latent-lab-sight PRIVATE Qt6::Widgets ${CMAKE_DL_LIBS})
            target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_NEURAL_PREVIEW)
            set(SIGHT_HAVE_NEURAL_PREVIEW TRUE)
        endif()
    endif()
    foreach(_smoke_target IN ITEMS sight_obs_effect_render_smoke sight_privacy_text_obs_smoke)
        if(TARGET ${_smoke_target})
            target_compile_definitions(${_smoke_target} PRIVATE SIGHT_SMOKE_EXPECT_NEURAL_RENDERING)
        endif()
    endforeach()
    if(SIGHT_HAVE_DENSE_FLOW)
        add_executable(sight_neural_render_motion_test tests/neural_render_motion_test.cpp src/core/dense_motion.cpp)
        target_include_directories(sight_neural_render_motion_test PRIVATE src)
        target_include_directories(sight_neural_render_motion_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_compile_definitions(sight_neural_render_motion_test PRIVATE SIGHT_HAVE_DENSE_FLOW)
        target_link_libraries(sight_neural_render_motion_test PRIVATE opencv_core opencv_imgproc opencv_video pthread)
        add_test(NAME sight_neural_render_motion_unit COMMAND sight_neural_render_motion_test)
    endif()
    add_executable(sight_neural_render_residual_test tests/neural_render_residual_test.cpp)
    target_include_directories(sight_neural_render_residual_test PRIVATE src)
    target_link_libraries(sight_neural_render_residual_test PRIVATE pthread)
    add_test(NAME sight_neural_render_residual_unit COMMAND sight_neural_render_residual_test)
    add_executable(sight_neural_render_depth_test tests/neural_render_depth_test.cpp)
    target_include_directories(sight_neural_render_depth_test PRIVATE src "${SIGHT_OBS_INCLUDE}")
    target_link_libraries(sight_neural_render_depth_test PRIVATE "${SIGHT_OBS_LIBRARY}")
    add_test(NAME sight_neural_render_depth_unit COMMAND sight_neural_render_depth_test)
    find_program(SIGHT_NR_XVFB_RUN NAMES xvfb-run)
    if(SIGHT_NR_XVFB_RUN)
        add_executable(sight_neural_upsample_gpu_test tests/sight_neural_upsample_gpu.cpp)
        target_include_directories(sight_neural_upsample_gpu_test PRIVATE "${SIGHT_OBS_INCLUDE}")
        target_link_libraries(sight_neural_upsample_gpu_test PRIVATE "${SIGHT_OBS_LIBRARY}" pthread)
        add_test(NAME sight_neural_upsample_gpu COMMAND "${SIGHT_NR_XVFB_RUN}" -a
            "$<TARGET_FILE:sight_neural_upsample_gpu_test>" "${CMAKE_CURRENT_SOURCE_DIR}/data/sight-neural-rendering.effect")
        set_tests_properties(sight_neural_upsample_gpu PROPERTIES TIMEOUT 30)

        add_executable(sight_neural_rendering_obs_test tests/sight_neural_rendering_obs.cpp)
        target_include_directories(sight_neural_rendering_obs_test PRIVATE "${SIGHT_OBS_INCLUDE}")
        target_link_libraries(sight_neural_rendering_obs_test PRIVATE "${SIGHT_OBS_LIBRARY}" pthread ${CMAKE_DL_LIBS})
        add_library(sight_render_pressure_fixture SHARED tests/render-pressure-fixture.cpp)
        target_link_libraries(sight_render_pressure_fixture PRIVATE ${CMAKE_DL_LIBS})
        if(SIGHT_HAVE_NEURAL_PREVIEW)
            target_link_libraries(sight_neural_rendering_obs_test PRIVATE Qt6::Widgets)
            target_compile_definitions(sight_neural_rendering_obs_test PRIVATE SIGHT_HAVE_NEURAL_PREVIEW)
            add_test(NAME sight_neural_preview_registration
                COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_REGISTRATION_ONLY=1" "SIGHT_NR_PREVIEW_REGISTRATION=1"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_neural_preview_registration PROPERTIES TIMEOUT 30)
        endif()
        add_test(NAME sight_neural_rendering_registration
            COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_REGISTRATION_ONLY=1"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
            "$<TARGET_FILE:sight_neural_rendering_obs_test>"
            "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_neural_rendering_registration PROPERTIES TIMEOUT 30)
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/nr-precision-ht71.json" "{\"model\":\"legacy71\"}\n")
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/nr-precision-small31.json" "{\"model\":\"small31\"}\n")
        add_test(NAME sight_neural_precision_properties_obs
            COMMAND "${CMAKE_COMMAND}" -E env
                "SIGHT_NR_PRECISION_HT71_CONFIG=${CMAKE_CURRENT_BINARY_DIR}/nr-precision-ht71.json"
                "SIGHT_NR_PRECISION_SMALL31_CONFIG=${CMAKE_CURRENT_BINARY_DIR}/nr-precision-small31.json"
                "${SIGHT_NR_XVFB_RUN}" -a "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_neural_precision_properties_obs PROPERTIES TIMEOUT 25 RUN_SERIAL TRUE)
        set(SIGHT_NR_HT71_TEST_CONFIG "" CACHE FILEPATH "Trusted local HT71 worker test configuration")
        if(SIGHT_NR_HT71_TEST_CONFIG)
            add_test(NAME sight_neural_ht71_real_obs
                COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_HT71_TEST_CONFIG}"
                "SIGHT_NR_HT71_ONLY=1" "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_neural_ht71_real_obs PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)
        endif()
        set(SIGHT_NR_TEST_CONFIG "" CACHE FILEPATH "Trusted local Small31 worker test configuration")
        if(SIGHT_NR_TEST_CONFIG)
            if(SIGHT_HAVE_NEURAL_PREVIEW)
                foreach(mode IN ITEMS grading dock)
                    string(TOUPPER "${mode}" mode_upper)
                    add_test(NAME sight_neural_${mode}_obs
                        COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                        "SIGHT_NR_${mode_upper}_ONLY=1" "LIBGL_ALWAYS_SOFTWARE=1"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                        "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                        "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
                    set_tests_properties(sight_neural_${mode}_obs PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)
                endforeach()
            endif()
            foreach(mode IN ITEMS pressure counter_pressure adaptive_resolution)
                string(TOUPPER "${mode}" mode_upper)
                set(extra "")
                if(mode STREQUAL "counter_pressure")
                    set(extra "SIGHT_NR_PRESSURE_ONLY=1")
                endif()
                add_test(NAME sight_neural_rendering_${mode}_obs
                    COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                    "SIGHT_NR_${mode_upper}_ONLY=1" ${extra} "LIBGL_ALWAYS_SOFTWARE=1"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    env "LD_PRELOAD=$<TARGET_FILE:sight_render_pressure_fixture>"
                    "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                    "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
                set_tests_properties(sight_neural_rendering_${mode}_obs PROPERTIES TIMEOUT 150 RUN_SERIAL TRUE)
            endforeach()
            add_test(NAME sight_neural_rendering_obs
                COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_neural_rendering_obs PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
            foreach(mode IN ITEMS finishing hud)
                if(mode STREQUAL "finishing")
                    set(finish_mode "FINISH")
                else()
                    set(finish_mode "HUD")
                endif()
                add_test(NAME sight_neural_rendering_${mode}_obs
                    COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                    "SIGHT_NR_${finish_mode}_ONLY=1"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                    "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
                set_tests_properties(sight_neural_rendering_${mode}_obs PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)
            endforeach()
            if(EXISTS "${SIGHT_U2NETP_MODEL}" AND EXISTS "${SIGHT_CUTOUT_PORTRAIT}")
                add_test(NAME sight_neural_rendering_matte_obs
                    COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                    "SIGHT_NR_MATTE_ONLY=1" "SIGHT_NR_MATTE_MODEL=${SIGHT_U2NETP_MODEL}"
                    "SIGHT_NR_MATTE_IMAGE=${SIGHT_CUTOUT_PORTRAIT}" "SIGHT_ONNX_DEVICE=cpu"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                    "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
                set_tests_properties(sight_neural_rendering_matte_obs PROPERTIES TIMEOUT 90 RUN_SERIAL TRUE)
            endif()
            add_test(NAME sight_neural_rendering_custom_draw_obs
                COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                "SIGHT_NR_CUSTOM_DRAW=1"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_neural_rendering_custom_draw_obs PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
            # Exercise the packaged worker with the same relative data path
            # used by local staging tools and direct smoke invocations.
            if(SIGHT_DEPTH_MODEL)
                add_test(NAME sight_neural_rendering_combined_obs
                    COMMAND "${CMAKE_COMMAND}" -E env "SIGHT_NR_CONFIG=${SIGHT_NR_TEST_CONFIG}"
                    "SIGHT_NR_CUSTOM_DRAW=1" "SIGHT_NR_TEST_COMBINED=1"
                    "SIGHT_NR_TEST_DEPTH_MODEL=${SIGHT_DEPTH_MODEL}" "SIGHT_ONNX_DEVICE=cpu"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_neural_rendering_obs_test>"
                    "$<TARGET_FILE:live-latent-lab-sight>" data)
                set_tests_properties(sight_neural_rendering_combined_obs PROPERTIES
                    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 90 RUN_SERIAL TRUE)
            endif()


        endif()
    endif()
endif()
