#pragma once

// #include "matmul_backend.h"

#include <stdbool.h>
#include <stdlib.h>

typedef struct {

  const char *backend;

  int min_size;
  int step_size;
  int num_points;

  int warmup_niter;
  int benchmark_niter;
  bool benchmark_niter_set;

  int n_iter_start;
  int n_iter_end;

  int k_size;

  const char *output_dir;

  bool validate;

} BenchmarkConfig;

typedef struct {

  int m;
  int n;
  int k;

  int num_points;

  int *n_iter;
  double *exec_time;
  int *gflops;

} BenchmarkResult;

BenchmarkConfig benchmark_default_config();
bool benchmark_parse_args(BenchmarkConfig *config, int argc, char *argv[]);
bool benchmark_validate_config(const BenchmarkConfig *config);
void benchmark_print_config(const BenchmarkConfig *config);

typedef struct {
  int n_error;
  int n_nans;
  int n_inf;
} val_stat_t;

val_stat_t benchmark_validate_result(const float *mat_res, const float *mat_ref,
                                     size_t n_elem, float eps);

void benchmark_calculate_statistics(double *times, int count,
                                    BenchmarkResult *result);

// void benchmark_warmup(MatmulBackend *backend, BenchmarkConfig *config);
//
// BenchmarkResult *benchmark_run(MatmulBackend *backend, BenchmarkConfig
// *config);

void benchmark_warmup(BenchmarkConfig *config);

BenchmarkResult *benchmark_run(BenchmarkConfig *config);
