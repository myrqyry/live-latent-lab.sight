# Optional CPU kernels, shared by VRM and image preprocessing.
option(SIGHT_ENABLE_RUST_PREPROCESSOR_CORE
    "Use the Rust frame/tensor normalization core for native ONNX Depth" OFF)
set(SIGHT_SD_LATENT_LIBRARY "" CACHE FILEPATH
    "Locally built stable-diffusion.cpp shared library with the Sight latent patch")
set(_sight_latent_from_assets OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND SIGHT_SD_LATENT_LIBRARY)
    set(_sight_latent_from_assets ON)
endif()
option(SIGHT_ENABLE_SD_LATENT_OBS "Include Linux SD1 latent graph sources when provisioned" ${_sight_latent_from_assets})
if(SIGHT_ENABLE_RUST_PREPROCESSOR_CORE OR SIGHT_ENABLE_RUST_VRM_CORE OR SIGHT_ENABLE_SD_LATENT_OBS)
    find_program(SIGHT_CARGO NAMES cargo HINTS "$ENV{HOME}/.cargo/bin")
    if(NOT SIGHT_CARGO)
        message(FATAL_ERROR
            "Rust CPU core was requested but cargo is unavailable")
    endif()
    set(SIGHT_RUST_MANIFEST
        "${CMAKE_CURRENT_SOURCE_DIR}/rust/sight-frame-core/Cargo.toml")
    set(SIGHT_RUST_TARGET
        "${CMAKE_CURRENT_BINARY_DIR}/rust-frame-core-target")
    set(SIGHT_RUST_ARCHIVE
        "${SIGHT_RUST_TARGET}/release/libsight_frame_core.a")
    add_custom_command(OUTPUT "${SIGHT_RUST_ARCHIVE}"
        COMMAND "${CMAKE_COMMAND}" -E env
            "CARGO_TARGET_DIR=${SIGHT_RUST_TARGET}"
            "${SIGHT_CARGO}" build --offline --release
                --manifest-path "${SIGHT_RUST_MANIFEST}"
        DEPENDS "${SIGHT_RUST_MANIFEST}"
            "${CMAKE_CURRENT_SOURCE_DIR}/rust/sight-frame-core/src/lib.rs"
            "${CMAKE_CURRENT_SOURCE_DIR}/rust/sight-frame-core/src/vrm.rs"
            "${CMAKE_CURRENT_SOURCE_DIR}/rust/sight-frame-core/src/sd_latent.rs"
            "${CMAKE_CURRENT_SOURCE_DIR}/rust/sight-frame-core/Cargo.lock"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Building Sight Rust CPU core (offline)"
        VERBATIM)
    add_custom_target(sight_rust_frame_core_build
        DEPENDS "${SIGHT_RUST_ARCHIVE}")
    add_library(sight_rust_frame_core STATIC IMPORTED GLOBAL)
    set_target_properties(sight_rust_frame_core PROPERTIES
        IMPORTED_LOCATION "${SIGHT_RUST_ARCHIVE}")
    add_dependencies(sight_rust_frame_core sight_rust_frame_core_build)
    target_link_libraries(live-latent-lab-sight PRIVATE
        sight_rust_frame_core dl pthread m)
endif()
if(SIGHT_ENABLE_RUST_VRM_CORE)
    target_compile_definitions(live-latent-lab-sight PRIVATE SIGHT_HAVE_RUST_VRM_CORE=1)
    target_compile_definitions(sight_vrm_asset_test PRIVATE SIGHT_HAVE_RUST_VRM_CORE=1)
    target_link_libraries(sight_vrm_asset_test PRIVATE sight_rust_frame_core dl pthread m)
endif()
