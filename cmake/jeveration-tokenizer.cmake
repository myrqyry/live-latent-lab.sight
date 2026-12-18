# Build-time Rust only. The resulting static archive is linked into the
# caller, not distributed as a separate executable or interpreter.
include_guard(GLOBAL)

set(JEVERATION_TOKENIZER_LIBRARY "" CACHE FILEPATH "Optional prebuilt native tokenizer archive")
set(JEVERATION_CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/jeveration-cargo" CACHE PATH "Cargo build output directory")
set(_jeveration_crate "${CMAKE_CURRENT_LIST_DIR}/../src/engines/jeveration_tokenizer")

function(sight_add_jeveration_tokenizer)
    if(TARGET sight_jeveration_tokenizer)
        return()
    endif()
    find_package(Threads REQUIRED)
    if(JEVERATION_TOKENIZER_LIBRARY)
        if(NOT EXISTS "${JEVERATION_TOKENIZER_LIBRARY}")
            message(FATAL_ERROR "Jeveration tokenizer archive not found")
        endif()
        set(archive "${JEVERATION_TOKENIZER_LIBRARY}")
    else()
        if(CMAKE_CROSSCOMPILING)
            message(FATAL_ERROR "Cross builds need an explicitly targeted tokenizer archive")
        endif()
        find_program(JEVERATION_CARGO cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
        set(archive "${JEVERATION_CARGO_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}sight_jeveration_tokenizer${CMAKE_STATIC_LIBRARY_SUFFIX}")
        add_custom_command(OUTPUT "${archive}"
            COMMAND "${CMAKE_COMMAND}" -E env "CARGO_TARGET_DIR=${JEVERATION_CARGO_TARGET_DIR}"
                    "${JEVERATION_CARGO}" build --release --locked
                    --manifest-path "${_jeveration_crate}/Cargo.toml"
            DEPENDS "${_jeveration_crate}/Cargo.toml" "${_jeveration_crate}/Cargo.lock"
                    "${_jeveration_crate}/src/lib.rs"
            VERBATIM)
        add_custom_target(sight_jeveration_tokenizer_build DEPENDS "${archive}")
    endif()
    add_library(sight_jeveration_tokenizer STATIC IMPORTED GLOBAL)
    set_target_properties(sight_jeveration_tokenizer PROPERTIES
        IMPORTED_LOCATION "${archive}"
        INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS}")
    if(TARGET sight_jeveration_tokenizer_build)
        add_dependencies(sight_jeveration_tokenizer sight_jeveration_tokenizer_build)
    endif()
endfunction()
