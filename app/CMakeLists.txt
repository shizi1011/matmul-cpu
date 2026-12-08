add_executable(benchmark benchmark.c)
add_executable(test test.c)
add_executable(test_one test_one.c)

target_link_libraries(benchmark PRIVATE benchmark_core)

# target_link_libraries(test PRIVATE benchmark_core m OpenBLAS::OpenBLAS)
target_link_libraries(test PRIVATE matmul OpenBLAS::OpenBLAS)
target_compile_definitions(test PRIVATE $<$<BOOL:${OPENBLAS}>:OPENBLAS>)

# target_link_libraries(test_one PRIVATE benchmark_core m OpenBLAS::OpenBLAS)
target_link_libraries(test_one PRIVATE matmul OpenBLAS::OpenBLAS)
target_compile_definitions(test_one PRIVATE $<$<BOOL:${OPENBLAS}>:OPENBLAS>)
