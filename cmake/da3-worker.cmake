# Optional Linux CUDA worker; do not load its ggml symbols into OBS.
set(SIGHT_DA3_ROOT "" CACHE PATH "Local pinned depth-anything.cpp checkout")
set(SIGHT_DA3_BUILD "" CACHE PATH "Existing CUDA static-library build of depth-anything.cpp")
set(SIGHT_DA3_TEST_MODEL "" CACHE FILEPATH "Local DA3-SMALL GGUF for GPU qualification")
set(SIGHT_DA3_TEST_RGB "" CACHE FILEPATH "Local 224x140 RGB24 fixture")
if(SIGHT_DA3_ROOT OR SIGHT_DA3_BUILD)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT SIGHT_DA3_ROOT OR NOT SIGHT_DA3_BUILD)
        message(FATAL_ERROR "DA3 requires Linux and both SIGHT_DA3_ROOT and SIGHT_DA3_BUILD")
    endif()
    find_package(Git REQUIRED)
    function(sight_da3_verify_revision directory revision)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${directory}" rev-parse HEAD
            RESULT_VARIABLE result OUTPUT_VARIABLE actual OUTPUT_STRIP_TRAILING_WHITESPACE)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${directory}" status --porcelain --untracked-files=no
            RESULT_VARIABLE status_result OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(NOT result EQUAL 0 OR NOT status_result EQUAL 0 OR
           NOT actual STREQUAL revision OR NOT changes STREQUAL "")
            message(FATAL_ERROR "DA3 requires a clean ${revision} checkout: ${directory}")
        endif()
    endfunction()
    sight_da3_verify_revision("${SIGHT_DA3_ROOT}" 501822cfc1bd9c859eff95d770ed870ac8da1eb6)
    sight_da3_verify_revision("${SIGHT_DA3_ROOT}/third_party/ggml" eced84c86f8b012c752c016f7fe789adea168e1e)
    find_package(CUDAToolkit 12.9 REQUIRED)
    if(NOT CUDAToolkit_VERSION_MAJOR EQUAL 12)
        message(FATAL_ERROR "The DA3 worker requires the qualified CUDA 12.x ABI")
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    set(_da3_ggml "${SIGHT_DA3_BUILD}/third_party/ggml/src")
    set(_da3_archives "${SIGHT_DA3_BUILD}/libdepthanything.a"
        "${_da3_ggml}/libggml.a" "${_da3_ggml}/libggml-cpu.a"
        "${_da3_ggml}/ggml-cuda/libggml-cuda.a" "${_da3_ggml}/libggml-base.a")
    foreach(archive IN LISTS _da3_archives)
        if(NOT EXISTS "${archive}")
            message(FATAL_ERROR "Missing DA3 archive: ${archive}")
        endif()
    endforeach()
    add_executable(sight-da3-worker tools/da3/worker.cpp)
    target_include_directories(sight-da3-worker PRIVATE src "${SIGHT_DA3_ROOT}/src"
        "${SIGHT_DA3_ROOT}/third_party/ggml/include")
    # cuBLAS loads cuBLASLt as a sibling dependency; retain a direct
    # reference so the worker's local install runpath also resolves it.
    target_link_libraries(sight-da3-worker PRIVATE ${_da3_archives} CUDA::cudart CUDA::cublas
        "-Wl,--push-state,--no-as-needed" CUDA::cublasLt "-Wl,--pop-state"
        CUDA::cuda_driver CUDA::culibos OpenMP::OpenMP_CXX dl pthread m)
    set_target_properties(sight-da3-worker PROPERTIES INSTALL_RPATH "$ORIGIN")
    target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_DA3_WORKER)
    add_dependencies(live-latent-lab-sight sight-da3-worker)
    install(TARGETS sight-da3-worker RUNTIME DESTINATION bin/64bit COMPONENT DA3Runtime)
    install(FILES "${SIGHT_DA3_ROOT}/LICENSE" DESTINATION data/licenses/depth-anything.cpp COMPONENT DA3Runtime)
    install(FILES "${SIGHT_DA3_ROOT}/third_party/ggml/LICENSE" DESTINATION data/licenses/da3-ggml COMPONENT DA3Runtime)
    if(SIGHT_DA3_TEST_MODEL AND SIGHT_DA3_TEST_RGB)
        add_executable(sight_da3_worker_test tests/da3_worker_test.cpp)
        target_include_directories(sight_da3_worker_test PRIVATE src)
        target_link_libraries(sight_da3_worker_test PRIVATE pthread)
        add_test(NAME sight_da3_worker_real COMMAND sight_da3_worker_test "$<TARGET_FILE:sight-da3-worker>"
            "${SIGHT_DA3_TEST_MODEL}" "${SIGHT_DA3_TEST_RGB}")
        set_tests_properties(sight_da3_worker_real PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)
    endif()
    if(SIGHT_DA3_TEST_MODEL AND SIGHT_XVFB_RUN)
        if(TARGET sight_obs_effect_render_smoke AND SIGHT_DEPTH_MODEL)
            add_test(NAME sight_da3_depth_camera_obs
                COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_obs_effect_render_smoke>"
                    "$<TARGET_FILE:live-latent-lab-sight>" "${SIGHT_DA3_TEST_MODEL}" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_da3_depth_camera_obs PROPERTIES TIMEOUT 65 RUN_SERIAL TRUE
                ENVIRONMENT "SIGHT_ONNX_DEVICE=cpu;SIGHT_SMOKE_DEPTH_BRIDGE=1;SIGHT_SMOKE_EFFECT=lll.sight.depth_filter;SIGHT_SMOKE_WIDTH=512;SIGHT_SMOKE_HEIGHT=512;SIGHT_SMOKE_DA3_SWITCH_V2=${SIGHT_DEPTH_MODEL}")
        endif()
        if(TARGET sight_preprocessors_obs_smoke)
            add_test(NAME sight_da3_preprocessors_obs
                COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_obs_sight_render.sh"
                    "$<TARGET_FILE:sight_preprocessors_obs_smoke>"
                    "$<TARGET_FILE:live-latent-lab-sight>" "${CMAKE_CURRENT_SOURCE_DIR}/data")
            set_tests_properties(sight_da3_preprocessors_obs PROPERTIES TIMEOUT 65 RUN_SERIAL TRUE
                ENVIRONMENT "SIGHT_PREPROCESSORS_DEPTH_MODEL=${SIGHT_DA3_TEST_MODEL}")
        endif()
    endif()
endif()
