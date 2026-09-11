cmake_minimum_required(VERSION 3.20)
project(dqlct_hpc
    VERSION 1.0.0
    DESCRIPTION "Discrete Quaternion Linear Canonical Transform — HPC C++ Implementation"
    LANGUAGES CXX
)

# ── C++ Standard ─────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Build type defaults ──────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── HPC compiler flags ──────────────────────────────────────────────────────
# Note: -ffast-math is NOT used because it breaks IEEE compliance needed for
# precise reconstruction with chirped ABCD matrices (Fractional_45deg etc.)
set(CMAKE_CXX_FLAGS_RELEASE
    "-O3 -march=native -mtune=native -flto -funroll-loops -fno-math-errno -DNDEBUG"
)
set(CMAKE_CXX_FLAGS_DEBUG
    "-g3 -O0 -fsanitize=address,undefined -fno-omit-frame-pointer -DDEBUG"
)
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO
    "-O2 -g -march=native -DNDEBUG"
)

# ── Find OpenMP ──────────────────────────────────────────────────────────────
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: version ${OpenMP_CXX_VERSION}")
else()
    message(WARNING "OpenMP not found — building single-threaded")
endif()

# ── Main executable ─────────────────────────────────────────────────────────
add_executable(dqlct_hpc
    src/main.cpp
    src/dqlct_transform.cpp
)

target_include_directories(dqlct_hpc PRIVATE include)

target_compile_options(dqlct_hpc PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(dqlct_hpc PRIVATE OpenMP::OpenMP_CXX)
endif()

# Link math library (for sincos, etc.)
target_link_libraries(dqlct_hpc PRIVATE m)

# ── Benchmark executable (legacy compatibility) ─────────────────────────────
add_executable(dqlct_benchmark
    benchmark.cpp
)
target_include_directories(dqlct_benchmark PRIVATE include)
target_compile_options(dqlct_benchmark PRIVATE
    -O3 -march=native -Wall -Wextra
)
target_link_libraries(dqlct_benchmark PRIVATE m)
if(OpenMP_CXX_FOUND)
    target_link_libraries(dqlct_benchmark PRIVATE OpenMP::OpenMP_CXX)
endif()

# ── Sonic Boom Pipeline executable ───────────────────────────────────────────
add_executable(sonic_boom
    src/sonic_boom_main.cpp
    src/dqlct_transform.cpp
)

target_include_directories(sonic_boom PRIVATE include)

target_compile_options(sonic_boom PRIVATE
    -O3 -march=native -Wall -Wextra -Wpedantic
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(sonic_boom PRIVATE OpenMP::OpenMP_CXX)
endif()

target_link_libraries(sonic_boom PRIVATE m)

# Create output directory for experiment results
file(MAKE_DIRECTORY ${CMAKE_SOURCE_DIR}/output)

# ── Install ──────────────────────────────────────────────────────────────────
install(TARGETS dqlct_hpc sonic_boom DESTINATION bin)

# ── Print configuration summary ─────────────────────────────────────────────
message(STATUS "")
message(STATUS "╔══════════════════════════════════════════════════════╗")
message(STATUS "║  DQLCT HPC C++ Build Configuration                  ║")
message(STATUS "╠══════════════════════════════════════════════════════╣")
message(STATUS "║  Build type:    ${CMAKE_BUILD_TYPE}")
message(STATUS "║  CXX compiler:  ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "║  CXX standard:  C++${CMAKE_CXX_STANDARD}")
message(STATUS "║  OpenMP:        ${OpenMP_CXX_FOUND}")
message(STATUS "╚══════════════════════════════════════════════════════╝")
message(STATUS "")

# Numerical correctness checks use runtime exceptions, also in Release builds.
include(CTest)
if(BUILD_TESTING)
    add_executable(check_core tests/check_core.cpp src/dqlct_transform.cpp)
    target_include_directories(check_core PRIVATE include)
    target_link_libraries(check_core PRIVATE m)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(check_core PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME core_numerics COMMAND check_core)
    set_tests_properties(core_numerics PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
endif()
