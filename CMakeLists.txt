cmake_minimum_required(VERSION 3.10)

project(MATMUL_CPU C Fortran)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(matmul_compile_flags INTERFACE)
target_compile_options(matmul_compile_flags INTERFACE -Wall -O3 -march=native
                                                      -mno-avx512f)

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenBLAS REQUIRED)

add_subdirectory(src)
add_subdirectory(benchmark)
add_subdirectory(app)

# option(OPENBLAS "Use OPENBLAS library" OFF) option(OPENMP "Use matmul_openmp
# implementation" OFF) option(THREADPOOL "Use matmul_threadpool implementation"
# OFF) option(LOCKFREE "Use matmul_lockfree implementation" OFF)
