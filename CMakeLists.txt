cmake_minimum_required(VERSION 3.16)
project(cv84x6_gguf_jit VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CV84X6_ENABLE_BMLIB "Build bare libbmlib runtime and EVB tools (aarch64 EVB)" OFF)
option(CV84X6_ENABLE_SANITIZERS "Enable ASan + UBSan + LSan for host unit tests" OFF)
option(CV84X6_BUILD_TESTS "Build unit tests" ON)

set(CV84X6_SOPHON_DIR "/opt/sophon/libsophon-current" CACHE PATH "Path to libsophon installation on EVB")

# Core library: pure C++17, zero external dependencies (ISA encoder, GGUF parser/repacker, JIT generators)
add_library(cv84x6_core STATIC
    src/isa.cpp
    src/gguf.cpp
    src/jit_matmul.cpp
)
target_include_directories(cv84x6_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(cv84x6_core PRIVATE
    -Wall -Wextra -Wpedantic
)

if(CV84X6_ENABLE_SANITIZERS)
    set(SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_compile_options(cv84x6_core PUBLIC ${SAN_FLAGS})
    target_link_options(cv84x6_core PUBLIC ${SAN_FLAGS})
endif()

if(CV84X6_ENABLE_BMLIB)
    add_library(cv84x6_runtime STATIC
        src/runtime.cpp
    )
    target_include_directories(cv84x6_runtime PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CV84X6_SOPHON_DIR}/include
    )
    target_link_directories(cv84x6_runtime PUBLIC
        ${CV84X6_SOPHON_DIR}/lib
    )
    # STRICTLY link ONLY libbmlib (ZERO libbmrt, ZERO tpu-mlir)
    target_link_libraries(cv84x6_runtime PUBLIC
        cv84x6_core
        bmlib
        pthread
    )
    target_compile_options(cv84x6_runtime PRIVATE
        -Wall -Wextra -Wpedantic
    )

    add_executable(evb_verify_m1 tools/evb_verify_m1.cpp)
    target_link_libraries(evb_verify_m1 PRIVATE cv84x6_runtime)
    target_compile_options(evb_verify_m1 PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(evb_verify_m1 PROPERTIES
        BUILD_RPATH "${CV84X6_SOPHON_DIR}/lib"
        INSTALL_RPATH "${CV84X6_SOPHON_DIR}/lib"
    )
endif()

if(CV84X6_BUILD_TESTS)
    enable_testing()

    add_executable(test_isa tests/test_isa.cpp)
    target_link_libraries(test_isa PRIVATE cv84x6_core)
    target_compile_options(test_isa PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_isa COMMAND test_isa)

    add_executable(test_gguf tests/test_gguf.cpp)
    target_link_libraries(test_gguf PRIVATE cv84x6_core)
    target_compile_options(test_gguf PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_gguf COMMAND test_gguf)

    add_executable(test_jit_matmul tests/test_jit_matmul.cpp)
    target_link_libraries(test_jit_matmul PRIVATE cv84x6_core)
    target_compile_options(test_jit_matmul PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_matmul COMMAND test_jit_matmul)
endif()
