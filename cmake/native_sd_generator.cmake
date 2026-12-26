# Native diffusion is part of the regular Linux Sight module. The portable
# Windows/macOS caller does not include the Linux runtime integration.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(NOT SIGHT_HAVE_DENSE_FLOW)
        message(FATAL_ERROR "The standard Linux Sight build requires OpenCV core/imgproc/video (install libopencv-dev and leave SIGHT_ENABLE_DENSE_FLOW enabled)")
    endif()
    set(SIGHT_NATIVE_SD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/libs/stable-diffusion.cpp" CACHE PATH
        "Local checkout of the pinned stable-diffusion.cpp source")
    if(NOT EXISTS "${SIGHT_NATIVE_SD_ROOT}/include/stable-diffusion.h" OR
       NOT EXISTS "${SIGHT_NATIVE_SD_ROOT}/CMakeLists.txt" OR
       NOT EXISTS "${SIGHT_NATIVE_SD_ROOT}/ggml/CMakeLists.txt")
        message(FATAL_ERROR "The standard Linux Sight build requires the pinned engine. Run: git submodule update --init --recursive")
    endif()
    if(TEST sight_release_safety)
        set_property(TEST sight_release_safety APPEND PROPERTY ENVIRONMENT
            "SIGHT_TEST_NATIVE_SD_ROOT=${SIGHT_NATIVE_SD_ROOT}")
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(SD_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    option(SD_CUDA "Enable stable-diffusion.cpp CUDA backend" OFF)
    set(SIGHT_NATIVE_SD_PREBUILT_LIBRARY "" CACHE FILEPATH
        "Local experimental SD.cpp shared build from the pinned checkout (optional)")
    if(SIGHT_NATIVE_SD_PREBUILT_LIBRARY)
        if(NOT IS_ABSOLUTE "${SIGHT_NATIVE_SD_PREBUILT_LIBRARY}" OR
           NOT EXISTS "${SIGHT_NATIVE_SD_PREBUILT_LIBRARY}")
            message(FATAL_ERROR "SIGHT_NATIVE_SD_PREBUILT_LIBRARY must be an existing absolute library path")
        endif()
        # Developer-local reuse of the exact pinned API; normal builds
        # still compile the vendored source. Keep the runtime beside OBS.
        add_library(stable-diffusion SHARED IMPORTED)
        set_target_properties(stable-diffusion PROPERTIES
            IMPORTED_LOCATION "${SIGHT_NATIVE_SD_PREBUILT_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${SIGHT_NATIVE_SD_ROOT}/include")
        install(FILES "${SIGHT_NATIVE_SD_PREBUILT_LIBRARY}" DESTINATION bin/64bit RENAME libstable-diffusion.so)
    else()
        add_subdirectory("${SIGHT_NATIVE_SD_ROOT}"
            "${CMAKE_CURRENT_BINARY_DIR}/sight-sd-native" EXCLUDE_FROM_ALL)
    endif()
    target_sources(live-latent-lab-sight PRIVATE src/image-generator-source.cpp)
    if(NOT SIGHT_HAVE_PREPROCESSORS)
        target_sources(live-latent-lab-sight PRIVATE src/core/preprocessors_processor.cpp)
    endif()
    install(FILES data/sight-generator-preview.effect DESTINATION data)
    target_include_directories(live-latent-lab-sight PRIVATE "${SIGHT_NATIVE_SD_ROOT}/include")
    target_link_libraries(live-latent-lab-sight PRIVATE stable-diffusion)
    target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_NATIVE_SD_IMAGE_SOURCE)
    if(SD_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(live-latent-lab-sight PRIVATE CUDA::cudart)
        set_source_files_properties(src/image-generator-source.cpp PROPERTIES COMPILE_DEFINITIONS SIGHT_SD_GENERATOR_CUDA_GUARD)
    endif()
    # Explicit local candidate: userspace CUDA libraries only, never the
    # host driver or full toolkit. Publication requires separate review.
    option(SIGHT_STAGE_NATIVE_SD_CUDA "Stage qualified CUDA 12.9 userspace runtime (local qualification)" OFF)
    if(SIGHT_STAGE_NATIVE_SD_CUDA)
        if(NOT SD_CUDA OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
            message(FATAL_ERROR "Native diffusion CUDA pack requires Linux x86_64 and SD_CUDA")
        endif()
        set(SIGHT_NATIVE_SD_CUDA_ROOT "" CACHE PATH "Builder-owned qualified CUDA 12.9 toolkit")
        function(sight_stage_cuda_member relative expected destination name)
            set(path "${SIGHT_NATIVE_SD_CUDA_ROOT}/${relative}")
            if(NOT EXISTS "${path}")
                message(FATAL_ERROR "Missing qualified CUDA member: ${relative}")
            endif()
            file(REAL_PATH "${path}" real)
            file(SHA256 "${real}" digest)
            if(NOT digest STREQUAL expected)
                message(FATAL_ERROR "Unqualified CUDA member: ${relative}")
            endif()
            install(FILES "${real}" DESTINATION "${destination}" RENAME "${name}")
        endfunction()
        sight_stage_cuda_member(lib64/libcudart.so.12
            381c0faae2678098eb2aef376ff04ef7129d86e28d0cc0fd2c83d4b6d75c0098 bin/64bit libcudart.so.12)
        sight_stage_cuda_member(lib64/libcublas.so.12
            6880ea769f9e1e6d3887b1ee457889ff06e7cb576c03fe82f4d6ec181a1f2a6e bin/64bit libcublas.so.12)
        sight_stage_cuda_member(lib64/libcublasLt.so.12
            f0daadb9397fbb8b695bd9c7ab5a08d845529c95c53258fdb261e96735e88a41 bin/64bit libcublasLt.so.12)
        sight_stage_cuda_member(EULA.txt
            213f2f1cc4bfecd53eb1579edc89d6e3a024ddd2f77413b69b40e2bf3c114d84 data/licenses/cuda EULA.txt)
        if(SIGHT_NATIVE_SD_PREBUILT_LIBRARY)
            find_program(SIGHT_PATCHELF patchelf REQUIRED)
            # Patch only the installed copy of the open-source engine.
            install(CODE "execute_process(COMMAND \"${SIGHT_PATCHELF}\" --set-rpath \"\$ORIGIN\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/64bit/libstable-diffusion.so\" COMMAND_ERROR_IS_FATAL ANY)")
        endif()
    endif()
    add_executable(sight_bounded_image_input_test tests/bounded-image-input-test.cpp)
    target_include_directories(sight_bounded_image_input_test PRIVATE src)
    add_test(NAME sight_bounded_image_input_unit COMMAND sight_bounded_image_input_test)
    add_executable(sight_native_sd_feedback_test tests/native_sd_feedback_test.cpp src/core/preprocessors_processor.cpp)
    target_include_directories(sight_native_sd_feedback_test PRIVATE src)
    target_include_directories(sight_native_sd_feedback_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(sight_native_sd_feedback_test PRIVATE ${OpenCV_LIBS})
    add_test(NAME sight_native_sd_feedback_unit COMMAND sight_native_sd_feedback_test)
    add_executable(sight_native_sd_exposure_test tests/native_sd_exposure_test.cpp)
    target_include_directories(sight_native_sd_exposure_test PRIVATE src)
    add_test(NAME sight_native_sd_exposure_unit COMMAND sight_native_sd_exposure_test)
    add_executable(sight_native_sd_schedule_test tests/native_sd_schedule_test.cpp)
    target_include_directories(sight_native_sd_schedule_test PRIVATE src)
    add_test(NAME sight_native_sd_schedule_unit COMMAND sight_native_sd_schedule_test)
    add_executable(sight_native_sd_preview_test tests/native_sd_preview_test.cpp)
    target_include_directories(sight_native_sd_preview_test PRIVATE src)
    add_test(NAME sight_native_sd_preview_unit COMMAND sight_native_sd_preview_test)
    if(SIGHT_HAVE_DENSE_FLOW)
        add_executable(sight_native_sd_preview_flow_test tests/native_sd_preview_flow_test.cpp src/core/dense_motion.cpp)
        target_include_directories(sight_native_sd_preview_flow_test PRIVATE src)
        target_include_directories(sight_native_sd_preview_flow_test SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_compile_definitions(sight_native_sd_preview_flow_test PRIVATE SIGHT_HAVE_DENSE_FLOW)
        target_link_libraries(sight_native_sd_preview_flow_test PRIVATE opencv_core opencv_imgproc opencv_video)
        add_test(NAME sight_native_sd_preview_flow_unit COMMAND sight_native_sd_preview_flow_test)
    endif()

    # The native static image engine has independent upstream licenses. Keep
    # notices with a staged package, not merely in source control.
    install(FILES "${SIGHT_NATIVE_SD_ROOT}/LICENSE"
        DESTINATION data/licenses/stable-diffusion.cpp)
    install(FILES "${SIGHT_NATIVE_SD_ROOT}/ggml/LICENSE"
        DESTINATION data/licenses/ggml)
    install(FILES "${SIGHT_NATIVE_SD_ROOT}/thirdparty/utf8proc/LICENSE.md"
        DESTINATION data/licenses/utf8proc)
    install(FILES "${SIGHT_NATIVE_SD_ROOT}/thirdparty/oniguruma/COPYING"
        DESTINATION data/licenses/oniguruma)

    add_executable(sight_native_sd_adapter_test tests/test_stable_diffusion_backend.cpp)
    target_include_directories(sight_native_sd_adapter_test PRIVATE src "${SIGHT_NATIVE_SD_ROOT}/include")
    target_compile_options(sight_native_sd_adapter_test PRIVATE -UNDEBUG)
    target_link_libraries(sight_native_sd_adapter_test PRIVATE stable-diffusion pthread)
    add_test(NAME sight_native_sd_adapter COMMAND sight_native_sd_adapter_test)
    add_executable(sight_native_sd_structured_test tests/sight_native_sd_structured.cpp)
    target_include_directories(sight_native_sd_structured_test PRIVATE src "${SIGHT_NATIVE_SD_ROOT}/include")
    target_link_libraries(sight_native_sd_structured_test PRIVATE stable-diffusion pthread)
    set(SIGHT_SD_TEST_MODEL "" CACHE FILEPATH "Optional local SD1.x LCM checkpoint for real CUDA acceptance")
    set(SIGHT_SD_TEST_TAE "" CACHE FILEPATH "Optional matching local TAESD for real CUDA acceptance")
    if(SD_CUDA AND EXISTS "${SIGHT_SD_TEST_MODEL}" AND EXISTS "${SIGHT_SD_TEST_TAE}")
        add_test(NAME sight_native_sd_structured_cuda
            COMMAND sight_native_sd_structured_test "${SIGHT_SD_TEST_MODEL}" "${SIGHT_SD_TEST_TAE}")
        set_tests_properties(sight_native_sd_structured_cuda PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
        set(SIGHT_SD_TEST_LORA1 "" CACHE FILEPATH "Optional local SD1 LoRA for real mixing test")
        set(SIGHT_SD_TEST_LORA2 "" CACHE FILEPATH "Optional second local SD1 LoRA for real mixing test")
        if(EXISTS "${SIGHT_SD_TEST_LORA1}" AND EXISTS "${SIGHT_SD_TEST_LORA2}")
            add_test(NAME sight_native_sd_lora_cuda
                COMMAND sight_native_sd_structured_test "${SIGHT_SD_TEST_MODEL}" "${SIGHT_SD_TEST_TAE}"
                    "${SIGHT_SD_TEST_LORA1}" "${SIGHT_SD_TEST_LORA2}")
            set_tests_properties(sight_native_sd_lora_cuda PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
        endif()

    endif()


    add_executable(sight_native_sd_options_test tests/test_sd_modern_options.cpp)
    target_include_directories(sight_native_sd_options_test PRIVATE "${SIGHT_NATIVE_SD_ROOT}/include")
    target_compile_options(sight_native_sd_options_test PRIVATE -UNDEBUG)
    target_link_libraries(sight_native_sd_options_test PRIVATE stable-diffusion)
    add_test(NAME sight_native_sd_options COMMAND sight_native_sd_options_test)

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(sight_gguf_diffusion_wire_test tests/gguf_diffusion_wire_test.cpp)
        target_include_directories(sight_gguf_diffusion_wire_test PRIVATE src)
        target_compile_options(sight_gguf_diffusion_wire_test PRIVATE -UNDEBUG)
        add_test(NAME sight_gguf_diffusion_wire COMMAND sight_gguf_diffusion_wire_test)
    endif()

    find_program(SIGHT_SD_XVFB_RUN NAMES xvfb-run)
    if(SIGHT_SD_XVFB_RUN)
        add_executable(sight_native_sd_preview_shader_test tests/native_sd_preview_shader_test.cpp)
        target_include_directories(sight_native_sd_preview_shader_test PRIVATE src "${SIGHT_OBS_INCLUDE}")
        target_link_libraries(sight_native_sd_preview_shader_test PRIVATE "${SIGHT_OBS_LIBRARY}" pthread)
        add_test(NAME sight_native_sd_preview_shader COMMAND "${SIGHT_SD_XVFB_RUN}" -a
            "$<TARGET_FILE:sight_native_sd_preview_shader_test>" "${CMAKE_CURRENT_SOURCE_DIR}/data/sight-generator-preview.effect")
        set_tests_properties(sight_native_sd_preview_shader PROPERTIES TIMEOUT 30)
        add_executable(sight_native_sd_source_obs_test tests/sight_native_sd_source_obs.cpp)
        target_include_directories(sight_native_sd_source_obs_test PRIVATE "${SIGHT_OBS_INCLUDE}")
        target_link_libraries(sight_native_sd_source_obs_test PRIVATE "${SIGHT_OBS_LIBRARY}" pthread)
        add_test(NAME sight_native_sd_source_obs
            COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                "$<TARGET_FILE:sight_native_sd_source_obs_test>"
                "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data")
        set_tests_properties(sight_native_sd_source_obs PROPERTIES TIMEOUT 40 RUN_SERIAL TRUE)

        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            set(SIGHT_GGUF_TEST_WORKER "" CACHE FILEPATH "Local pinned GGUF image worker")
            set(SIGHT_GGUF_TEST_MODEL "" CACHE FILEPATH "Local SD1 LCM GGUF fixture")
            set(SIGHT_GGUF_TEST_TAE "" CACHE FILEPATH "Local matching TAESD fixture")
            if(SIGHT_GGUF_TEST_WORKER OR SIGHT_GGUF_TEST_MODEL OR SIGHT_GGUF_TEST_TAE)
                foreach(input IN ITEMS SIGHT_GGUF_TEST_WORKER SIGHT_GGUF_TEST_MODEL SIGHT_GGUF_TEST_TAE)
                    if(NOT IS_ABSOLUTE "${${input}}" OR NOT EXISTS "${${input}}")
                        message(FATAL_ERROR "Set all three local GGUF fixtures; missing ${input}")
                    endif()
                endforeach()
                add_test(NAME sight_native_gguf_source_obs
                    COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                        "$<TARGET_FILE:sight_native_sd_source_obs_test>"
                        "$<TARGET_FILE:live-latent-lab-sight>"
                        "${CMAKE_CURRENT_SOURCE_DIR}/data")
                set_tests_properties(sight_native_gguf_source_obs PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE
                    ENVIRONMENT "SIGHT_GGUF_IMAGE_WORKER=${SIGHT_GGUF_TEST_WORKER};SIGHT_GGUF_SOURCE_TEST_MODEL=${SIGHT_GGUF_TEST_MODEL};SIGHT_GGUF_SOURCE_TEST_TAE=${SIGHT_GGUF_TEST_TAE}")
            endif()
        endif()
    endif()
endif()
