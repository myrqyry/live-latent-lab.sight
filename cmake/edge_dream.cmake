if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(live-latent-lab-sight PRIVATE src/edge-dream/filter.cpp src/edge-dream/ipc.cpp)
    target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_EDGE_DREAM)
    foreach(smoke IN ITEMS sight_obs_effect_render_smoke sight_privacy_text_obs_smoke)
        if(TARGET ${smoke})
            target_compile_definitions(${smoke} PRIVATE SIGHT_SMOKE_EXPECT_EDGE_DREAM)
        endif()
    endforeach()
    install(PROGRAMS data/edge-dream/run-worker DESTINATION data/edge-dream COMPONENT SightEdgeDream)
    install(FILES data/edge-dream/model_worker.py data/edge-dream/sketch_gan_eval.py
        data/edge-dream/sketch.effect DESTINATION data/edge-dream COMPONENT SightEdgeDream)
    # Inject EINTR at the libc boundary while supervising a real child.
    add_executable(sight_edge_dream_ipc tests/edge-dream-ipc.cpp src/edge-dream/ipc.cpp)
    target_include_directories(sight_edge_dream_ipc PRIVATE src)
    target_link_libraries(sight_edge_dream_ipc PRIVATE Threads::Threads)
    target_link_options(sight_edge_dream_ipc PRIVATE "-Wl,--wrap=waitpid")
    add_test(NAME sight_edge_dream_ipc_eintr COMMAND sight_edge_dream_ipc)
    set_tests_properties(sight_edge_dream_ipc_eintr PROPERTIES TIMEOUT 10)
    find_program(SIGHT_EDGE_DREAM_XVFB xvfb-run)
    set(SIGHT_EDGE_DREAM_TEST_MODEL "" CACHE FILEPATH "Local pinned Edge Dream checkpoint for real OBS testing")
    set(SIGHT_EDGE_DREAM_TEST_PYTHON "" CACHE FILEPATH "Local CUDA Python interpreter for real OBS testing")
    if(SIGHT_EDGE_DREAM_TEST_MODEL AND SIGHT_EDGE_DREAM_TEST_PYTHON AND SIGHT_EDGE_DREAM_XVFB)
        foreach(mode IN ITEMS standard native_1080p)
            add_executable(sight_edge_dream_${mode}_obs tests/edge-dream-obs.cpp)
            target_include_directories(sight_edge_dream_${mode}_obs PRIVATE "${SIGHT_OBS_INCLUDE}")
            target_link_libraries(sight_edge_dream_${mode}_obs PRIVATE "${SIGHT_OBS_LIBRARY}" Threads::Threads)
            if(mode STREQUAL "native_1080p")
                target_compile_definitions(sight_edge_dream_${mode}_obs PRIVATE
                    SIGHT_TEST_SOURCE_W=1920 SIGHT_TEST_SOURCE_H=1080 SIGHT_TEST_CAPTURE_EDGE=0)
            endif()
            add_test(NAME sight_edge_dream_${mode}_obs COMMAND "${CMAKE_COMMAND}" -E env
                "SIGHT_EDGE_DREAM_PYTHON=${SIGHT_EDGE_DREAM_TEST_PYTHON}"
                "${SIGHT_EDGE_DREAM_XVFB}" -a -s "-screen 0 2048x1152x24"
                "$<TARGET_FILE:sight_edge_dream_${mode}_obs>" "$<TARGET_FILE:live-latent-lab-sight>"
                "${CMAKE_CURRENT_SOURCE_DIR}/data" "${SIGHT_EDGE_DREAM_TEST_MODEL}")
            set_tests_properties(sight_edge_dream_${mode}_obs PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
        endforeach()
    endif()
endif()
