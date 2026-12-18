# The Linux portable avatar uses an independently provisioned PSD2Live ABI.
set(SIGHT_P2L_INCLUDE "" CACHE PATH "Local PSD2Live runtime header directory")
set(SIGHT_P2L_LIBRARY "" CACHE FILEPATH "Absolute local PSD2Live runtime shared library")
if(SIGHT_P2L_INCLUDE OR SIGHT_P2L_LIBRARY)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The native PSD2Live source is qualified only on Linux")
    endif()
    if(NOT EXISTS "${SIGHT_P2L_INCLUDE}/p2l_runtime.h" OR
       NOT IS_ABSOLUTE "${SIGHT_P2L_LIBRARY}" OR NOT EXISTS "${SIGHT_P2L_LIBRARY}")
        message(FATAL_ERROR "Configure both the PSD2Live header directory and the absolute runtime library path")
    endif()
    target_sources(live-latent-lab-sight PRIVATE src/native-p2lrt-source.cpp)
    if(NOT SIGHT_CUBISM_SDK_ROOT)
        target_sources(live-latent-lab-sight PRIVATE src/live2d/face_parameters.cpp)
    endif()
    target_include_directories(live-latent-lab-sight PRIVATE "${SIGHT_P2L_INCLUDE}")
    target_compile_definitions(live-latent-lab-sight PRIVATE
        SIGHT_HAVE_P2L SIGHT_P2L_LIBRARY_PATH="${SIGHT_P2L_LIBRARY}")
    if(SIGHT_XVFB_RUN)
        add_executable(sight_obs_native_p2lrt_smoke tests/obs_native_p2lrt_smoke.cpp)
        target_include_directories(sight_obs_native_p2lrt_smoke PRIVATE "${SIGHT_OBS_INCLUDE}" src)
        target_link_directories(sight_obs_native_p2lrt_smoke PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(sight_obs_native_p2lrt_smoke PRIVATE "${SIGHT_OBS_LIBRARY}" pthread "-l:live-latent-lab-sight.so")
        add_dependencies(sight_obs_native_p2lrt_smoke live-latent-lab-sight)
        target_link_options(sight_obs_native_p2lrt_smoke PRIVATE "-Wl,-rpath-link,${_semantic_ort_dir}")
        set(SIGHT_P2L_TEST_MODEL "" CACHE FILEPATH "Local portable model for the native OBS render test")
        if(SIGHT_P2L_TEST_MODEL)
            if(NOT EXISTS "${SIGHT_P2L_TEST_MODEL}")
                message(FATAL_ERROR "Portable OBS smoke model does not exist")
            endif()
            add_test(NAME sight_native_p2lrt_obs_render COMMAND "${SIGHT_XVFB_RUN}" -a
                "$<TARGET_FILE:sight_obs_native_p2lrt_smoke>" "$<TARGET_FILE:live-latent-lab-sight>"
                "${SIGHT_P2L_TEST_MODEL}" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            add_test(NAME sight_native_p2lrt_obs_head_rest COMMAND "${CMAKE_COMMAND}" -E env SIGHT_TEST_HEAD_REST=1
                "${SIGHT_XVFB_RUN}" -a "$<TARGET_FILE:sight_obs_native_p2lrt_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${SIGHT_P2L_TEST_MODEL}" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_native_p2lrt_obs_render sight_native_p2lrt_obs_head_rest PROPERTIES TIMEOUT 60
                ENVIRONMENT_MODIFICATION
                    "LD_LIBRARY_PATH=path_list_prepend:${_semantic_ort_dir};LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:live-latent-lab-sight>")
        endif()
        if(SIGHT_PYTHON3_EXECUTABLE)
            add_test(NAME sight_native_p2lrt_blend_obs
                COMMAND "${SIGHT_PYTHON3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/p2l_blend_fixture.py"
                "${SIGHT_XVFB_RUN}" "$<TARGET_FILE:sight_obs_native_p2lrt_smoke>"
                "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_native_p2lrt_blend_obs PROPERTIES TIMEOUT 120
                ENVIRONMENT_MODIFICATION
                    "LD_LIBRARY_PATH=path_list_prepend:${_semantic_ort_dir};LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:live-latent-lab-sight>")
        endif()
    endif()
endif()
