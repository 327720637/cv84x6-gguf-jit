cmake_minimum_required(VERSION 3.16)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CV84X6_VERSION_RAW)
    string(STRIP "${CV84X6_VERSION_RAW}" CV84X6_PROJECT_VERSION)
    string(REGEX REPLACE "[^0-9.].*$" "" CV84X6_CMAKE_VERSION "${CV84X6_PROJECT_VERSION}")
else()
    set(CV84X6_PROJECT_VERSION "0.1.0")
    set(CV84X6_CMAKE_VERSION "0.1.0")
endif()

project(cv84x6_gguf_jit VERSION ${CV84X6_CMAKE_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CV84X6_ENABLE_BMLIB "Build bare libbmlib runtime and EVB tools (aarch64 EVB)" OFF)
option(CV84X6_ENABLE_SANITIZERS "Enable ASan + UBSan + LSan for host unit tests" OFF)
option(CV84X6_ENABLE_TSAN "Enable ThreadSanitizer for host concurrency tests" OFF)
option(CV84X6_BUILD_TESTS "Build unit tests" ON)
option(CV84X6_BUILD_GGML_BACKEND "Build out-of-tree llama.cpp dynamic backend plugin libggml-cv84x6.so" OFF)
option(CV84X6_BUILD_SIM "Build CV84X6 full-stack simulator" OFF)

set(CV84X6_SOPHON_DIR "/opt/sophon/libsophon-current" CACHE PATH "Path to libsophon installation on EVB")
set(CV84X6_LLAMA_CPP_DIR "" CACHE PATH "Path to unmodified upstream llama.cpp source tree (v1.3.0)")
set(CV84X6_LLAMA_BUILD_DIR "" CACHE PATH "Path to llama.cpp build directory (containing bin/libggml-base.so)")
set(CV84X6_LOGITS_TEST_MODELS "" CACHE STRING "Optional list of local GGUF files for EVB logits readback tests")
set(CV84X6_GGML_DIR "" CACHE PATH "Optional override path to ggml source tree (e.g. stable-diffusion.cpp/ggml)")
set(CV84X6_GGML_INCLUDE_DIR "" CACHE PATH "Optional override for ggml/include (e.g. standalone whisper.cpp)")
set(CV84X6_GGML_SRC_DIR "" CACHE PATH "Optional override for ggml/src (containing ggml-backend-impl.h)")
set(CV84X6_GGML_LIB_DIR "" CACHE PATH "Optional override for directory containing libggml-base.so")
set(CV84X6_GGML_MAX_NAME "" CACHE STRING "Optional override for GGML_MAX_NAME (e.g. 160 for stable-diffusion.cpp)")

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Core library: pure C++17, zero external dependencies (ISA encoder, GGUF parser/repacker, JIT generators)
add_library(cv84x6_core STATIC
    src/isa.cpp
    src/jit_c2c.cpp
    src/gguf.cpp
    src/jit_matmul.cpp
    src/jit_ops.cpp
    src/jit_audio_encdec.cpp
    src/jit_tdnn.cpp
    src/jit_diffusion_2d.cpp
    src/jit_moe.cpp
    src/jit_qwen4_primitives.cpp
    src/jit_linear_hc.cpp
    src/jit_bidir_shortconv.cpp
    src/jit_loop.cpp
    src/jit_layer.cpp
    src/jit_vision_ops.cpp
    src/vision.cpp
    src/cpu_ref.cpp
    src/tokenizer.cpp
)
target_include_directories(cv84x6_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(cv84x6_core PRIVATE
    -Wall -Wextra -Wpedantic
)
target_link_libraries(cv84x6_core PUBLIC pthread)

if(CV84X6_ENABLE_SANITIZERS AND CV84X6_ENABLE_TSAN)
    message(FATAL_ERROR "CV84X6_ENABLE_SANITIZERS and CV84X6_ENABLE_TSAN cannot be enabled simultaneously")
endif()

if(CV84X6_ENABLE_SANITIZERS)
    set(SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_compile_options(cv84x6_core PUBLIC ${SAN_FLAGS})
    target_link_options(cv84x6_core PUBLIC ${SAN_FLAGS})
elseif(CV84X6_ENABLE_TSAN)
    set(TSAN_FLAGS -fsanitize=thread -fno-omit-frame-pointer -g)
    target_compile_options(cv84x6_core PUBLIC ${TSAN_FLAGS})
    target_link_options(cv84x6_core PUBLIC ${TSAN_FLAGS})
endif()

if(CV84X6_ENABLE_BMLIB)
    add_library(cv84x6_runtime STATIC
        src/runtime.cpp
        src/vision_encoder.cpp
        src/engine.cpp
    )
    target_compile_definitions(cv84x6_runtime PRIVATE CV84X6_ENABLE_BMLIB)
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
        ${CMAKE_DL_LIBS}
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

    add_executable(evb_verify_m2 tools/evb_verify_m2.cpp)
    target_link_libraries(evb_verify_m2 PRIVATE cv84x6_runtime)
    target_compile_options(evb_verify_m2 PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(evb_verify_m2 PROPERTIES
        BUILD_RPATH "${CV84X6_SOPHON_DIR}/lib"
        INSTALL_RPATH "${CV84X6_SOPHON_DIR}/lib"
    )

    add_executable(cv84x6_gguf_run tools/cv84x6_gguf_run.cpp)
    target_link_libraries(cv84x6_gguf_run PRIVATE cv84x6_runtime)
    target_compile_options(cv84x6_gguf_run PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(cv84x6_gguf_run PROPERTIES
        BUILD_RPATH "${CV84X6_SOPHON_DIR}/lib"
        INSTALL_RPATH "${CV84X6_SOPHON_DIR}/lib"
    )

    add_executable(cv84x6_silicon_fuzz tools/cv84x6_silicon_fuzz.cpp)
    target_link_libraries(cv84x6_silicon_fuzz PRIVATE cv84x6_runtime)
    target_compile_options(cv84x6_silicon_fuzz PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(cv84x6_silicon_fuzz PROPERTIES
        BUILD_RPATH "${CV84X6_SOPHON_DIR}/lib"
        INSTALL_RPATH "${CV84X6_SOPHON_DIR}/lib"
    )
endif()

if(CV84X6_BUILD_TESTS)
    enable_testing()
    add_test(NAME test_release_evb_smoke
             COMMAND python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_release_evb_smoke.py)

    # Compile the runtime directly into the isolated test, never link its
    # fault-injection symbols into cv84x6_runtime or the loadable backend.
    add_executable(test_runtime_fault_inject
        tests/test_runtime_fault_inject.cpp tests/allocation_fault.cpp src/runtime.cpp)
    target_include_directories(test_runtime_fault_inject PRIVATE src packaging/ci_bmlib_stub/include)
    target_link_libraries(test_runtime_fault_inject PRIVATE cv84x6_core ${CMAKE_DL_LIBS})
    set_target_properties(test_runtime_fault_inject PROPERTIES ENABLE_EXPORTS ON)
    target_compile_options(test_runtime_fault_inject PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_runtime_fault_inject COMMAND test_runtime_fault_inject)

    # Only the isolated fault-injection executables replace operator new.
    add_executable(test_pp_scheduler_fault tests/test_pp_scheduler_fault.cpp tests/allocation_fault.cpp)
    target_include_directories(test_pp_scheduler_fault PRIVATE src)
    target_link_libraries(test_pp_scheduler_fault PRIVATE cv84x6_core)
    target_compile_options(test_pp_scheduler_fault PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_pp_scheduler_fault COMMAND test_pp_scheduler_fault)
    set_tests_properties(test_runtime_fault_inject test_pp_scheduler_fault PROPERTIES TIMEOUT 30)

    add_executable(host_eval_ref tools/host_eval_ref.cpp)
    target_link_libraries(host_eval_ref PRIVATE cv84x6_core)
    target_compile_options(host_eval_ref PRIVATE -Wall -Wextra -Wpedantic)

    add_executable(test_isa tests/test_isa.cpp)
    target_link_libraries(test_isa PRIVATE cv84x6_core)
    target_compile_options(test_isa PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_isa COMMAND test_isa)

    add_executable(test_c2c_allreduce
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_c2c_allreduce.cpp
    )
    target_include_directories(test_c2c_allreduce PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(test_c2c_allreduce PRIVATE cv84x6_core)
    target_compile_options(test_c2c_allreduce PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_c2c_allreduce COMMAND test_c2c_allreduce)

    add_executable(test_gguf tests/test_gguf.cpp)
    target_link_libraries(test_gguf PRIVATE cv84x6_core)
    target_compile_options(test_gguf PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_gguf COMMAND test_gguf)

    add_executable(test_jit_matmul tests/test_jit_matmul.cpp)
    target_link_libraries(test_jit_matmul PRIVATE cv84x6_core)
    target_compile_options(test_jit_matmul PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_matmul COMMAND test_jit_matmul)

    add_executable(test_jit_ops_layer tests/test_jit_ops_layer.cpp)
    target_link_libraries(test_jit_ops_layer PRIVATE cv84x6_core)
    target_compile_options(test_jit_ops_layer PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_ops_layer COMMAND test_jit_ops_layer)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE cv84x6_core)
    target_compile_options(test_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_vision_and_opt tests/test_vision_and_opt.cpp)
    target_link_libraries(test_vision_and_opt PRIVATE cv84x6_core)
    target_compile_options(test_vision_and_opt PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_vision_and_opt COMMAND test_vision_and_opt)

    add_executable(test_jit_moe tests/test_jit_moe.cpp)
    target_link_libraries(test_jit_moe PRIVATE cv84x6_core)
    target_compile_options(test_jit_moe PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_moe COMMAND test_jit_moe)

    add_executable(test_qwen4_primitives tests/test_qwen4_primitives.cpp)
    target_link_libraries(test_qwen4_primitives PRIVATE cv84x6_core)
    target_compile_options(test_qwen4_primitives PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_qwen4_primitives COMMAND test_qwen4_primitives)

    add_executable(test_jit_linear_hc
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_jit_linear_hc.cpp
    )
    target_include_directories(test_jit_linear_hc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_jit_linear_hc PRIVATE cv84x6_core)
    target_compile_options(test_jit_linear_hc PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_linear_hc COMMAND test_jit_linear_hc)

    add_executable(test_isa_verifier_emu
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_isa_verifier_emu.cpp
    )
    target_include_directories(test_isa_verifier_emu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_isa_verifier_emu PRIVATE cv84x6_core)
    target_compile_options(test_isa_verifier_emu PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_isa_verifier_emu COMMAND test_isa_verifier_emu)

    add_executable(test_jit_audio_encdec
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_jit_audio_encdec.cpp
    )
    target_include_directories(test_jit_audio_encdec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_jit_audio_encdec PRIVATE cv84x6_core)
    target_compile_options(test_jit_audio_encdec PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_audio_encdec COMMAND test_jit_audio_encdec)

    add_executable(test_jit_tdnn
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_jit_tdnn.cpp
    )
    target_include_directories(test_jit_tdnn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_jit_tdnn PRIVATE cv84x6_core)
    target_compile_options(test_jit_tdnn PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_tdnn COMMAND test_jit_tdnn)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME test_convert_campplus
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_convert_campplus.py)
    endif()

    add_executable(test_jit_bidir_shortconv
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_jit_bidir_shortconv.cpp
    )
    target_include_directories(test_jit_bidir_shortconv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_jit_bidir_shortconv PRIVATE cv84x6_core)
    target_compile_options(test_jit_bidir_shortconv PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_bidir_shortconv COMMAND test_jit_bidir_shortconv)

    add_executable(test_jit_diffusion_2d
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_jit_diffusion_2d.cpp
    )
    target_include_directories(test_jit_diffusion_2d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_jit_diffusion_2d PRIVATE cv84x6_core)
    target_compile_options(test_jit_diffusion_2d PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_diffusion_2d COMMAND test_jit_diffusion_2d)

    add_executable(test_jit_loop
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_jit_loop.cpp
    )
    target_include_directories(test_jit_loop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_jit_loop PRIVATE cv84x6_core)
    target_compile_options(test_jit_loop PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_jit_loop COMMAND test_jit_loop)

    add_executable(test_vision_window_mrope
        tests/isa_verifier.cpp
        tests/isa_emulator.cpp
        tests/test_vision_window_mrope.cpp
    )
    target_include_directories(test_vision_window_mrope PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_vision_window_mrope PRIVATE cv84x6_core)
    target_compile_options(test_vision_window_mrope PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_vision_window_mrope COMMAND test_vision_window_mrope)
endif()

if(CV84X6_BUILD_GGML_BACKEND)
    if(CV84X6_GGML_INCLUDE_DIR AND EXISTS "${CV84X6_GGML_INCLUDE_DIR}/ggml-backend.h")
        set(_CV84X6_GGML_INC "${CV84X6_GGML_INCLUDE_DIR}")
        if(CV84X6_GGML_SRC_DIR)
            set(_CV84X6_GGML_SRC "${CV84X6_GGML_SRC_DIR}")
        else()
            get_filename_component(_CV84X6_GGML_ROOT "${CV84X6_GGML_INCLUDE_DIR}" DIRECTORY)
            set(_CV84X6_GGML_SRC "${_CV84X6_GGML_ROOT}/src")
        endif()
    elseif(CV84X6_GGML_DIR AND EXISTS "${CV84X6_GGML_DIR}/include/ggml-backend.h")
        set(_CV84X6_GGML_INC "${CV84X6_GGML_DIR}/include")
        set(_CV84X6_GGML_SRC "${CV84X6_GGML_DIR}/src")
    elseif(CV84X6_LLAMA_CPP_DIR AND EXISTS "${CV84X6_LLAMA_CPP_DIR}/ggml/include/ggml-backend.h")
        set(_CV84X6_GGML_INC "${CV84X6_LLAMA_CPP_DIR}/ggml/include")
        set(_CV84X6_GGML_SRC "${CV84X6_LLAMA_CPP_DIR}/ggml/src")
    else()
        message(FATAL_ERROR "CV84X6_BUILD_GGML_BACKEND=ON requires -DCV84X6_LLAMA_CPP_DIR=/path/to/llama.cpp, -DCV84X6_GGML_DIR=/path/to/ggml, or -DCV84X6_GGML_INCLUDE_DIR=/path/to/ggml/include")
    endif()

    set(CV84X6_GGML_INCLUDE_DIRS
        ${_CV84X6_GGML_INC}
        ${_CV84X6_GGML_SRC}
    )

    # Probe optional upstream GGML capabilities so one tree builds cleanly across
    # llama.cpp (API v3), whisper.cpp (API v3), stable-diffusion.cpp (API v4),
    # onnxruntime-ggml (API v2), and audio.cpp (API v2 + audio extension ops).
    set(_CV84X6_GGML_FEATURE_DEFS "")
    set(_CV84X6_GGML_PLAN_COMPAT_DEFS "")
    set(_CV84X6_GGML_HAS_AUDIO_EXT_OPS OFF)
    if(EXISTS "${_CV84X6_GGML_INC}/ggml-backend.h")
        file(READ "${_CV84X6_GGML_INC}/ggml-backend.h" _cv84x6_ggml_backend_h)
        if(_cv84x6_ggml_backend_h MATCHES "mmap_support")
            list(APPEND _CV84X6_GGML_FEATURE_DEFS CV84X6_GGML_HAS_MMAP_SUPPORT=1)
        endif()
    endif()
    if(EXISTS "${_CV84X6_GGML_INC}/ggml.h")
        file(READ "${_CV84X6_GGML_INC}/ggml.h" _cv84x6_ggml_h)
        if(_cv84x6_ggml_h MATCHES "GGML_OP_DSV4_HC_PRE")
            list(APPEND _CV84X6_GGML_FEATURE_DEFS CV84X6_GGML_HAS_DSV4_HC=1)
        else()
            list(APPEND _CV84X6_GGML_PLAN_COMPAT_DEFS
                GGML_OP_DSV4_HC_PRE=GGML_OP_COUNT
                GGML_OP_DSV4_HC_POST=GGML_OP_COUNT)
        endif()
        if(_cv84x6_ggml_h MATCHES "GGML_OP_LIGHTNING_INDEXER")
            list(APPEND _CV84X6_GGML_FEATURE_DEFS CV84X6_GGML_HAS_LIGHTNING_INDEXER=1)
        else()
            list(APPEND _CV84X6_GGML_PLAN_COMPAT_DEFS GGML_OP_LIGHTNING_INDEXER=GGML_OP_COUNT)
        endif()
        if(_cv84x6_ggml_h MATCHES "GGML_OP_TOP_K_MASK")
            list(APPEND _CV84X6_GGML_FEATURE_DEFS CV84X6_GGML_HAS_TOP_K_MASK=1)
        else()
            list(APPEND _CV84X6_GGML_PLAN_COMPAT_DEFS GGML_OP_TOP_K_MASK=GGML_OP_COUNT)
        endif()
        if(_cv84x6_ggml_h MATCHES "ggml_mul_mat_id_ext")
            list(APPEND _CV84X6_GGML_FEATURE_DEFS CV84X6_GGML_HAS_MUL_MAT_ID_EXT=1)
        endif()
        if(_cv84x6_ggml_h MATCHES "GGML_OP_SNAKE_1D" AND _cv84x6_ggml_h MATCHES "GGML_OP_GRU_SCAN")
            set(_CV84X6_GGML_HAS_AUDIO_EXT_OPS ON)
            list(APPEND _CV84X6_GGML_FEATURE_DEFS CV84X6_GGML_HAS_AUDIO_EXT_OPS=1)
        endif()
    endif()

    if(CV84X6_GGML_LIB_DIR AND EXISTS "${CV84X6_GGML_LIB_DIR}/libggml-base.so")
        set(_CV84X6_GGML_LIB_DIR "${CV84X6_GGML_LIB_DIR}")
    elseif(CV84X6_LLAMA_BUILD_DIR AND EXISTS "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml-base.so")
        set(_CV84X6_GGML_LIB_DIR "${CV84X6_LLAMA_BUILD_DIR}/bin")
    else()
        set(_CV84X6_GGML_LIB_DIR "")
    endif()

    # Pure graph pattern matcher, MTP JIT & RoPE helper (zero bmlib dependency; testable on host + EVB)
    add_library(cv84x6_ggml_plan STATIC
        src/ggml_graph_plan.cpp
        src/jit_mtp.cpp
    )
    target_include_directories(cv84x6_ggml_plan PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CV84X6_GGML_INCLUDE_DIRS}
    )
    if(CV84X6_GGML_MAX_NAME)
        target_compile_definitions(cv84x6_ggml_plan PUBLIC GGML_MAX_NAME=${CV84X6_GGML_MAX_NAME})
    endif()
    if(_CV84X6_GGML_FEATURE_DEFS)
        target_compile_definitions(cv84x6_ggml_plan PUBLIC ${_CV84X6_GGML_FEATURE_DEFS})
    endif()
    if(_CV84X6_GGML_PLAN_COMPAT_DEFS)
        target_compile_definitions(cv84x6_ggml_plan PRIVATE ${_CV84X6_GGML_PLAN_COMPAT_DEFS})
    endif()
    target_link_libraries(cv84x6_ggml_plan PUBLIC cv84x6_core)
    target_compile_options(cv84x6_ggml_plan PRIVATE -Wall -Wextra -Wpedantic)

    if(TARGET test_isa_verifier_emu AND _CV84X6_GGML_LIB_DIR)
        target_compile_definitions(test_isa_verifier_emu PRIVATE CV84X6_HAS_GGML_PLAN)
        target_link_libraries(test_isa_verifier_emu PRIVATE
            cv84x6_ggml_plan
            "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
        )
        set_property(TARGET test_isa_verifier_emu APPEND PROPERTY BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}")
    endif()

    if(TARGET test_jit_audio_encdec AND _CV84X6_GGML_LIB_DIR)
        target_compile_definitions(test_jit_audio_encdec PRIVATE CV84X6_HAS_GGML_PLAN)
        target_link_libraries(test_jit_audio_encdec PRIVATE
            cv84x6_ggml_plan
            "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
        )
        set_property(TARGET test_jit_audio_encdec APPEND PROPERTY BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}")
    endif()

    if(TARGET test_jit_tdnn AND _CV84X6_GGML_LIB_DIR)
        target_compile_definitions(test_jit_tdnn PRIVATE CV84X6_HAS_GGML_PLAN)
        target_link_libraries(test_jit_tdnn PRIVATE
            cv84x6_ggml_plan
            "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
        )
        set_property(TARGET test_jit_tdnn APPEND PROPERTY BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}")
    endif()

    if(TARGET test_jit_bidir_shortconv AND _CV84X6_GGML_LIB_DIR)
        target_compile_definitions(test_jit_bidir_shortconv PRIVATE CV84X6_HAS_GGML_PLAN)
        target_link_libraries(test_jit_bidir_shortconv PRIVATE
            cv84x6_ggml_plan
            "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
        )
        set_property(TARGET test_jit_bidir_shortconv APPEND PROPERTY BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}")
    endif()

    if(TARGET test_jit_loop AND _CV84X6_GGML_LIB_DIR)
        target_compile_definitions(test_jit_loop PRIVATE CV84X6_HAS_GGML_PLAN)
        target_link_libraries(test_jit_loop PRIVATE
            cv84x6_ggml_plan
            "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
        )
        set_property(TARGET test_jit_loop APPEND PROPERTY BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}")
    endif()

    # Out-of-tree dynamic GGML backend plugin: libggml-cv84x6.so
    # Loaded by unmodified llama.cpp / stable-diffusion.cpp via GGML_BACKEND_PATH=/path/to/libggml-cv84x6.so
    add_library(ggml-cv84x6 SHARED src/ggml_backend_cv84x6.cpp)
    # Keep plugin internals private. GGML_BACKEND_API marks the public C entry points.
    set_target_properties(ggml-cv84x6 PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_sources(ggml-cv84x6 PRIVATE
        src/backend/device.cpp
        src/backend/context.cpp
        src/backend/buffer.cpp
        src/backend/multi/sharding.cpp
        src/backend/multi/sharding_rules.cpp
        src/backend/weights.cpp
        src/backend/tensor.cpp
        src/backend/registry.cpp
        src/backend/capabilities.cpp
        src/backend/audio_ops.cpp
        src/backend/fallback.cpp
        src/backend/fallback_layout.cpp
        src/backend/fallback_math.cpp
        src/backend/fallback_attention.cpp
        src/backend/fallback_matrix.cpp
        src/backend/fallback_recurrent.cpp
        src/backend/graph_cache.cpp
        src/backend/dispatch.cpp
        src/backend/sd.cpp
        src/backend/sd_plan.cpp
        src/backend/sd_plan_fusion.cpp
        src/backend/sd_fallback.cpp
    )
    target_include_directories(ggml-cv84x6 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CV84X6_GGML_INCLUDE_DIRS}
    )
    target_compile_definitions(ggml-cv84x6 PRIVATE
        GGML_BACKEND_DL
        GGML_BACKEND_SHARED
        GGML_BACKEND_BUILD
    )
    if(CV84X6_GGML_MAX_NAME)
        target_compile_definitions(ggml-cv84x6 PRIVATE GGML_MAX_NAME=${CV84X6_GGML_MAX_NAME})
    endif()
    if(_CV84X6_GGML_FEATURE_DEFS)
        target_compile_definitions(ggml-cv84x6 PRIVATE ${_CV84X6_GGML_FEATURE_DEFS})
    endif()
    target_compile_options(ggml-cv84x6 PRIVATE -Wall -Wextra -Wpedantic)
    if(CV84X6_ENABLE_BMLIB)
        target_sources(ggml-cv84x6 PRIVATE
            src/backend/conversion.cpp
            src/backend/logits.cpp
            src/backend/sampling.cpp
            src/backend/plans.cpp
            src/backend/sequence.cpp
            src/backend/llm_batch.cpp
            src/backend/next_token.cpp
            src/backend/output_head.cpp
            src/backend/dense_plan.cpp
            src/backend/sampler_rows.cpp
            src/backend/dense.cpp
            src/backend/dense_decode.cpp
            src/backend/dense_prefill.cpp
            src/backend/dense_chunk.cpp
            src/backend/linear_hc/execute.cpp
            src/backend/loop/execute.cpp
            src/backend/multi/pp_exec.cpp
            src/backend/multi/pp_hc.cpp
            src/backend/multi/tp_exec.cpp
            src/backend/multi/tp_exec_dense.cpp
            src/backend/multi/tp_exec_moe_decode.cpp
            src/backend/multi/tp_exec_moe_prefill.cpp
            src/backend/multi/tp_exec_multidomain.cpp
            src/backend/multi/tp_exec_pmoe.cpp
            src/backend/multi/tp_hc.cpp
            src/backend/multi/tp_hc_helpers.cpp
            src/backend/multi/tp_hc_decode.cpp
            src/backend/multi/tp_hc_prefill_plan.cpp
            src/backend/multi/tp_hc_prefill.cpp
            src/backend/multi/tp_hc_prefill_host.cpp
            src/backend/moe/weights.cpp
            src/backend/moe/ops.cpp
            src/backend/moe/execute.cpp
            src/backend/moe/layers.cpp
            src/backend/moe/submit.cpp
            src/backend/moe/output.cpp
            src/backend/moe/gather.cpp
            src/backend/moe/host_route.cpp
            src/backend/moe/expert_union.cpp
            src/backend/moe/prefill.cpp
            src/backend/moe/prefill_plan.cpp
            src/backend/moe/prefill_chunk.cpp
            src/backend/moe/profile.cpp
            src/backend/qwen4.cpp
            src/backend/hc/ops.cpp
            src/backend/hc/prepare.cpp
            src/backend/hc/scratch.cpp
            src/backend/hc/qsa.cpp
            src/backend/hc/submit.cpp
            src/backend/hc/output.cpp
            src/backend/hc/decode.cpp
            src/backend/hc/decode_plan.cpp
            src/backend/hc/decode_layer.cpp
            src/backend/hc/prefill.cpp
            src/backend/hc/prefill_plan.cpp
            src/backend/hc/prefill_cached.cpp
            src/backend/hc/experts.cpp
            src/backend/hc/sparse_prefill.cpp
            src/backend/hc/projection.cpp
            src/backend/hc/sparse_attention.cpp
            src/backend/multidomain.cpp
            src/backend/multidomain_input.cpp
            src/backend/multidomain_plan.cpp
            src/backend/multidomain_prefill.cpp
            src/backend/multidomain_output.cpp
            src/backend/multidomain_moe.cpp
            src/backend/bidir.cpp
            src/backend/bidir_linear.cpp
            src/backend/bidir_plan.cpp
            src/backend/shortconv.cpp
            src/backend/shortconv_plan.cpp
            src/backend/mtp.cpp
            src/backend/mtp_inputs.cpp
            src/backend/mtp_plan.cpp
            src/backend/mtp_output.cpp
            src/backend/assistant_mtp.cpp
            src/backend/assistant_plan.cpp
            src/backend/assistant_output.cpp
            src/backend/vision.cpp
            src/backend/vision_plan.cpp
            src/backend/vision_block.cpp
            src/backend/vision_projection.cpp
            src/backend/whisper.cpp
            src/backend/whisper_encoder.cpp
            src/backend/whisper_cross_kv.cpp
            src/backend/whisper_decoder.cpp
            src/backend/conformer_encoder.cpp
            src/backend/conformer_decoder.cpp
            src/backend/tdnn_encoder.cpp
            src/backend/sd_npu.cpp
            src/backend/sd_resident.cpp
            src/backend/sd_weights.cpp
            src/backend/sd_convolution.cpp
            src/backend/sd_transformer.cpp
            src/backend/sd_ops.cpp
            src/backend/audio_npu_ops.cpp
        )
        target_compile_definitions(ggml-cv84x6 PRIVATE CV84X6_ENABLE_BMLIB)
        target_link_libraries(ggml-cv84x6 PRIVATE cv84x6_ggml_plan cv84x6_runtime)
        set_target_properties(ggml-cv84x6 PROPERTIES
            BUILD_RPATH "${CV84X6_SOPHON_DIR}/lib"
            INSTALL_RPATH "\$ORIGIN:/opt/sophon/libsophon-current/lib"
        )
    else()
        target_link_libraries(ggml-cv84x6 PRIVATE cv84x6_ggml_plan cv84x6_core)
    endif()

    if(_CV84X6_GGML_LIB_DIR)
        target_link_libraries(ggml-cv84x6 PRIVATE "${_CV84X6_GGML_LIB_DIR}/libggml-base.so")
        # Catch missing cross-unit definitions before the plugin reaches dlopen.
        # Sanitized DSOs may resolve instrumentation in the host executable.
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CV84X6_ENABLE_SANITIZERS AND NOT CV84X6_ENABLE_TSAN)
            target_link_options(ggml-cv84x6 PRIVATE "LINKER:-z,defs")
        endif()
        set_property(TARGET ggml-cv84x6 APPEND PROPERTY BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}")
    endif()

    set(_CV84X6_LIBGGML_SO "")
    if(_CV84X6_GGML_LIB_DIR)
        if(EXISTS "${_CV84X6_GGML_LIB_DIR}/libggml.so")
            set(_CV84X6_LIBGGML_SO "${_CV84X6_GGML_LIB_DIR}/libggml.so")
        else()
            file(GLOB _cv84x6_libggml_candidates "${_CV84X6_GGML_LIB_DIR}/libggml.so.*")
            list(SORT _cv84x6_libggml_candidates)
            if(_cv84x6_libggml_candidates)
                list(GET _cv84x6_libggml_candidates 0 _CV84X6_LIBGGML_SO)
            endif()
        endif()
    endif()

    if(CV84X6_BUILD_TESTS AND _CV84X6_GGML_LIB_DIR AND _CV84X6_LIBGGML_SO)
        if(CV84X6_LLAMA_BUILD_DIR AND EXISTS "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml.so")
            add_executable(test_ggml_backend tests/test_ggml_backend.cpp)
            if(CV84X6_ENABLE_BMLIB)
                target_compile_definitions(test_ggml_backend PRIVATE CV84X6_ENABLE_BMLIB)
            endif()
            target_include_directories(test_ggml_backend PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/src
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            target_link_libraries(test_ggml_backend PRIVATE
                cv84x6_ggml_plan
                "${_CV84X6_GGML_LIB_DIR}/libggml.so"
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
                "${_CV84X6_GGML_LIB_DIR}/libggml-cpu.so"
            )
            set_target_properties(test_ggml_backend PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR};${CMAKE_CURRENT_BINARY_DIR}"
            )
            target_compile_options(test_ggml_backend PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_ggml_backend
                     COMMAND test_ggml_backend "$<TARGET_FILE:ggml-cv84x6>")

            add_executable(test_multi_sharding
                tests/test_multi_sharding.cpp
                src/backend/multi/sharding_rules.cpp
            )
            target_include_directories(test_multi_sharding PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/src
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            target_link_libraries(test_multi_sharding PRIVATE
                cv84x6_core
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
            )
            set_target_properties(test_multi_sharding PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR}"
            )
            target_compile_options(test_multi_sharding PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_multi_sharding COMMAND test_multi_sharding)
        endif()

        if(CV84X6_LLAMA_BUILD_DIR AND EXISTS "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml.so")
            add_executable(test_ggml_op_parity tests/test_ggml_op_parity.cpp)
            target_link_libraries(test_ggml_op_parity PRIVATE
                cv84x6_ggml_plan
                "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml.so"
                "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml-base.so"
                "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml-cpu.so"
            )
            target_compile_options(test_ggml_op_parity PRIVATE -Wall -Wextra -Wpedantic)
            # A new advertised op or sub-op must have a successful numerical case.
            set(backend_source "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/capabilities.cpp")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${backend_source}")
            file(READ "${backend_source}" backend_code)
            string(FIND "${backend_code}" "bool cv84x6_dev_supports_op(" begin)
            string(FIND "${backend_code}" "bool cv84x6_dev_offload_op(" end)
            math(EXPR length "${end} - ${begin}")
            string(SUBSTRING "${backend_code}" ${begin} ${length} support_code)
            string(REGEX MATCHALL "case GGML_OP_[A-Z0-9_]+|GGML_(GLU|UNARY)_OP_[A-Z0-9_]+" advertised "${support_code}")
            if(NOT advertised)
                message(FATAL_ERROR "Cannot determine GGML operations for the parity test")
            endif()
            list(TRANSFORM advertised REPLACE "^case " "")
            list(REMOVE_DUPLICATES advertised)
            if(CV84X6_ENABLE_BMLIB)
                list(REMOVE_ITEM advertised GGML_OP_SLEEP)
                target_compile_definitions(test_ggml_op_parity PRIVATE CV84X6_ENABLE_BMLIB)
            endif()
            add_test(NAME test_ggml_op_parity
                     COMMAND test_ggml_op_parity "$<TARGET_FILE:ggml-cv84x6>" ${advertised})
        endif()

        if(CV84X6_ENABLE_BMLIB AND CV84X6_LOGITS_TEST_MODELS)
            add_executable(test_ggml_logits_readback tests/test_ggml_logits_readback.cpp)
            target_include_directories(test_ggml_logits_readback PRIVATE
                "${CV84X6_LLAMA_CPP_DIR}/include" ${CV84X6_GGML_INCLUDE_DIRS})
            target_link_libraries(test_ggml_logits_readback PRIVATE
                "${CV84X6_LLAMA_BUILD_DIR}/bin/libllama.so"
                "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml.so"
                "${CV84X6_LLAMA_BUILD_DIR}/bin/libggml-base.so")
            set(model_index 0)
            foreach(model IN LISTS CV84X6_LOGITS_TEST_MODELS)
                math(EXPR model_index "${model_index} + 1")
                add_test(NAME test_ggml_logits_readback_${model_index}
                         COMMAND test_ggml_logits_readback "${model}" "${CV84X6_LLAMA_BUILD_DIR}/bin")
                set_tests_properties(test_ggml_logits_readback_${model_index} PROPERTIES
                    ENVIRONMENT "GGML_BACKEND_PATH=$<TARGET_FILE:ggml-cv84x6>;CV84X6_GGML_STATS=1"
                    FAIL_REGULAR_EXPRESSION "fallback=[1-9]" RUN_SERIAL TRUE)
            endforeach()
        endif()

        if(EXISTS "${_CV84X6_GGML_LIB_DIR}/libggml-cpu.so")
            add_executable(test_jit_mtp tests/test_jit_mtp.cpp)
            target_include_directories(test_jit_mtp PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            target_link_libraries(test_jit_mtp PRIVATE
                cv84x6_ggml_plan
                "${_CV84X6_LIBGGML_SO}"
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
                "${_CV84X6_GGML_LIB_DIR}/libggml-cpu.so"
            )
            set_target_properties(test_jit_mtp PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR};${CMAKE_CURRENT_BINARY_DIR}"
            )
            target_compile_options(test_jit_mtp PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_jit_mtp
                     COMMAND test_jit_mtp "$<TARGET_FILE:ggml-cv84x6>")

            add_executable(test_sd_backend_graph tests/test_sd_backend_graph.cpp)
            target_include_directories(test_sd_backend_graph PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            if(CV84X6_GGML_MAX_NAME)
                target_compile_definitions(test_sd_backend_graph PRIVATE GGML_MAX_NAME=${CV84X6_GGML_MAX_NAME})
            endif()
            target_link_libraries(test_sd_backend_graph PRIVATE
                cv84x6_ggml_plan
                "${_CV84X6_LIBGGML_SO}"
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
                "${_CV84X6_GGML_LIB_DIR}/libggml-cpu.so"
            )
            set_target_properties(test_sd_backend_graph PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR};${CMAKE_CURRENT_BINARY_DIR}"
            )
            target_compile_options(test_sd_backend_graph PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_sd_backend_graph
                     COMMAND test_sd_backend_graph "$<TARGET_FILE:ggml-cv84x6>")

            add_executable(test_omni_pipeline_ops tests/test_omni_pipeline_ops.cpp)
            target_include_directories(test_omni_pipeline_ops PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            if(CV84X6_GGML_MAX_NAME)
                target_compile_definitions(test_omni_pipeline_ops PRIVATE GGML_MAX_NAME=${CV84X6_GGML_MAX_NAME})
            endif()
            target_link_libraries(test_omni_pipeline_ops PRIVATE
                cv84x6_ggml_plan
                "${_CV84X6_LIBGGML_SO}"
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
                "${_CV84X6_GGML_LIB_DIR}/libggml-cpu.so"
            )
            set_target_properties(test_omni_pipeline_ops PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR};${CMAKE_CURRENT_BINARY_DIR}"
            )
            target_compile_options(test_omni_pipeline_ops PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_omni_pipeline_ops
                     COMMAND test_omni_pipeline_ops "$<TARGET_FILE:ggml-cv84x6>")

            add_executable(test_vision_window_mrope_plan
                tests/isa_verifier.cpp
                tests/isa_emulator.cpp
                tests/test_vision_window_mrope.cpp
            )
            target_compile_definitions(test_vision_window_mrope_plan PRIVATE CV84X6_HAS_GGML_PLAN=1)
            target_include_directories(test_vision_window_mrope_plan PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tests
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            target_link_libraries(test_vision_window_mrope_plan PRIVATE
                cv84x6_core
                cv84x6_ggml_plan
                "${_CV84X6_LIBGGML_SO}"
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
                "${_CV84X6_GGML_LIB_DIR}/libggml-cpu.so"
            )
            set_target_properties(test_vision_window_mrope_plan PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR};${CMAKE_CURRENT_BINARY_DIR}"
            )
            target_compile_options(test_vision_window_mrope_plan PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_vision_window_mrope_plan COMMAND test_vision_window_mrope_plan)
        endif()

        if(_CV84X6_GGML_HAS_AUDIO_EXT_OPS)
            add_executable(test_audio_ops_parity tests/test_audio_ops_parity.cpp)
            target_include_directories(test_audio_ops_parity PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                ${CV84X6_GGML_INCLUDE_DIRS}
            )
            target_compile_definitions(test_audio_ops_parity PRIVATE ${_CV84X6_GGML_FEATURE_DEFS})
            target_link_libraries(test_audio_ops_parity PRIVATE
                cv84x6_ggml_plan
                "${_CV84X6_LIBGGML_SO}"
                "${_CV84X6_GGML_LIB_DIR}/libggml-base.so"
            )
            set_target_properties(test_audio_ops_parity PROPERTIES
                BUILD_RPATH "${_CV84X6_GGML_LIB_DIR};${CMAKE_CURRENT_BINARY_DIR}"
            )
            target_compile_options(test_audio_ops_parity PRIVATE -Wall -Wextra -Wpedantic)
            add_test(NAME test_audio_ops_parity
                     COMMAND test_audio_ops_parity "$<TARGET_FILE:ggml-cv84x6>" "${_CV84X6_GGML_LIB_DIR}")
        endif()
    endif()

    # The host builds in .github/workflows/ci.yml run the full CTest set.
    # Do not let a partial upstream build silently drop a required gate.
    if(CV84X6_BUILD_TESTS AND CV84X6_LLAMA_BUILD_DIR AND "$ENV{GITHUB_ACTIONS}" STREQUAL "true")
        foreach(gate IN ITEMS test_ggml_op_parity test_runtime_fault_inject test_release_evb_smoke)
            if(NOT TEST ${gate})
                message(FATAL_ERROR "Required CTest gate ${gate} is missing")
            endif()
        endforeach()
    endif()
endif()

if(CV84X6_BUILD_SIM)
    add_subdirectory(sim)
endif()
