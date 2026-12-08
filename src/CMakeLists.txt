set(TARGET matmul)

if((NOT DEFINED NTHREADS) OR (NTHREADS STREQUAL ""))
  message(STATUS "Default number of threads set to 8")
  set(NTHREADS 8)
endif()

add_subdirectory(core)
add_subdirectory(common)

add_library(${TARGET} 
  matmul_backend.c 
  matmul_openmp.c 
  matmul_naive.c
  matmul_threadpool.c 
  matmul_lockfree.c 
  matmul_openblas.c)

target_include_directories(
  ${TARGET}
  PUBLIC 
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE 
    ${PROJECT_SOURCE_DIR}/src/core 
    ${PROJECT_SOURCE_DIR}/src/common
    ${PROJECT_SOURCE_DIR}/src/kernels)

target_link_libraries(
  ${TARGET} 
  PUBLIC 
  kernel_core 
  kernel_common 
  matmul_compile_flags
  OpenMP::OpenMP_C 
  OpenBLAS::OpenBLAS)

target_compile_definitions(${TARGET} PRIVATE NTHREADS=${NTHREADS})

