set(TARGET kernel_common)

add_library(${TARGET} STATIC threadpool.c utils.c kernel_utils.c)

target_include_directories(${TARGET} PUBLIC "${PROJECT_SOURCE_DIR}/src/common")

target_link_libraries(${TARGET} PRIVATE matmul_compile_flags  Threads::Threads)
