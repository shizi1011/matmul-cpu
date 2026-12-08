add_library(kernel_core STATIC
    matrix.c
)

target_include_directories(kernel_core
    # PUBLIC
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(kernel_core PRIVATE matmul_compile_flags)


