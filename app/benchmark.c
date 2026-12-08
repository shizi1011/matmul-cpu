#include "benchmark.h"

#include <assert.h>
#include <immintrin.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/stat.h>
#include <time.h>

int main(int argc, char *argv[]) {
  srand(time(NULL));

  // BenchmarkConfig config = benchmark_default_config();
  // BenchmarkConfig *config = malloc(sizeof(BenchmarkConfig));
  BenchmarkConfig config = benchmark_default_config();

  // Parse command-line arguments
  if (!benchmark_parse_args(&config, argc, argv)) {
    return EXIT_FAILURE;
  }

  // Warmup (skip if warmup_niter == 0)
  if (config.warmup_niter > 0) {
    benchmark_warmup(&config);
  }

  // Benchmark
  benchmark_run(&config);

  return EXIT_SUCCESS;

  return 0;
}
