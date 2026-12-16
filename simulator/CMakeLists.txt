cmake_minimum_required(VERSION 3.20)
project(cppanatron VERSION 0.4.0 LANGUAGES CXX)

option(CPPANATRON_BUILD_TESTS "Build cppanatron tests" OFF)
option(CPPANATRON_BUILD_PYTHON "Build the cppanatron Python extension" OFF)
option(CPPANATRON_WERROR "Treat compiler warnings as errors" ON)
set(CPPANATRON_WERROR_FLAG "")
if(CPPANATRON_WERROR)
    set(CPPANATRON_WERROR_FLAG -Werror)
endif()

add_library(cppanatron
    src/map.cpp
    src/board.cpp
    src/game.cpp
    src/dice.cpp
    src/graph_obs.cpp
    src/selfplay.cpp
    src/search_pool.cpp
    src/action_space.cpp
    src/value_player.cpp
    src/observation.cpp
    src/batch.cpp
    src/mcts.cpp
    src/fast/catan.cpp
    src/fast_game.cpp
    src/fast_search.cpp
    src/fast_opening.cpp
    src/fast_deep.cpp
    src/fast_tree.cpp
    src/fast_macro_tree.cpp
)
if(MSVC)
    target_compile_options(cppanatron PUBLIC /bigobj /utf-8 /fp:precise)
    target_compile_definitions(cppanatron PUBLIC _ENABLE_EXTENDED_ALIGNED_STORAGE)
else()
    # The fast engine uses unsigned __int128 bitboards (a GCC/Clang extension).
    set_source_files_properties(src/fast/catan.cpp PROPERTIES COMPILE_OPTIONS "-w;-ffp-contract=off")
    set_source_files_properties(src/fast_game.cpp src/fast_search.cpp src/fast_opening.cpp src/fast_deep.cpp src/fast_tree.cpp src/fast_macro_tree.cpp PROPERTIES COMPILE_OPTIONS "-Wno-pedantic")
endif()
find_package(Threads REQUIRED)
target_link_libraries(cppanatron PUBLIC Threads::Threads)
add_library(cppanatron::cppanatron ALIAS cppanatron)

target_compile_features(cppanatron PUBLIC cxx_std_20)
target_include_directories(
    cppanatron
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
set_target_properties(cppanatron PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cppanatron PRIVATE -Wall -Wextra -Wpedantic ${CPPANATRON_WERROR_FLAG})
endif()

if(CPPANATRON_BUILD_TESTS)
    enable_testing()
    add_executable(cppanatron_tests tests/test_board.cpp)
    target_link_libraries(cppanatron_tests PRIVATE cppanatron::cppanatron)
    add_test(NAME cppanatron_tests COMMAND cppanatron_tests)

    add_executable(cppanatron_action_dump tools/dump_action_space.cpp)
    target_link_libraries(cppanatron_action_dump PRIVATE cppanatron::cppanatron)

    add_executable(cppanatron_setup_dump tools/dump_setup.cpp)
    target_link_libraries(cppanatron_setup_dump PRIVATE cppanatron::cppanatron)
endif()

if(CPPANATRON_BUILD_PYTHON)
    find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT)
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_core
        NB_STATIC
        src/python/module.cpp
        src/python/types.cpp
        src/python/game.cpp
        src/python/observation.cpp
        src/python/search.cpp
        src/python/graph.cpp
        src/python/fast.cpp
    )
    if(NOT MSVC)
        set_source_files_properties(src/python/fast.cpp PROPERTIES COMPILE_OPTIONS "-Wno-pedantic")
    endif()
    target_link_libraries(_core PRIVATE cppanatron::cppanatron)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(_core PRIVATE -Wall -Wextra ${CPPANATRON_WERROR_FLAG})
    endif()

    # Import the freshly built extension as a top-level module so an installed
    # cppanatron package can never shadow it during stub generation.
    nanobind_add_stub(_core_stub
        MODULE _core
        OUTPUT _core.pyi
        MARKER_FILE py.typed
        PYTHON_PATH $<TARGET_FILE_DIR:_core>
        DEPENDS _core
    )

    install(TARGETS _core LIBRARY DESTINATION cppanatron)
    install(
        FILES
            ${CMAKE_CURRENT_BINARY_DIR}/_core.pyi
            ${CMAKE_CURRENT_BINARY_DIR}/py.typed
        DESTINATION cppanatron)
endif()
