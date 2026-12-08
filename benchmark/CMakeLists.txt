set(TARGET benchmark_core)

add_library(${TARGET} benchmark.c)

target_include_directories(${TARGET} PUBLIC "${PROJECT_SOURCE_DIR}/benchmark")
target_include_directories(${TARGET} PRIVATE "${PROJECT_SOURCE_DIR}/src")

target_link_libraries(${TARGET} PRIVATE matmul)
# target_link_libraries(${TARGET} PUBLIC matmul)
