#include "benchmark.h"
#include "matmul_backend.h"
#include "matrix.h"
#include "utils.h"
#include <string.h>

#include <assert.h>
#include <errno.h>
#include <immintrin.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

BenchmarkConfig benchmark_default_config() {

  BenchmarkConfig config = {.backend = "naive",
                            .min_size = 5000,
                            .step_size = 1000,
                            .num_points = 10,
                            .warmup_niter = 5,
                            .benchmark_niter = 0,
                            .benchmark_niter_set = false,
                            .n_iter_start = 5,
                            .n_iter_end = 3,
                            .k_size = 2000,
                            .output_dir = "benchmark_results",
                            .validate = false};
  return config;
}

static bool parse_int(const char *str, int *value) {

  char *end;
  errno = 0;

  long result = strtol(str, &end, 10);

  if (errno != 0 || end == str || *end != '\0' || result < INT_MIN ||
      result > INT_MAX) {
    return false;
  }

  *value = (int)result;
  return true;
}

// bool benchmark_parse_args(BenchmarkConfig *config, int argc, char *argv[]) {
//
//   if (argc == 1) {
//     return true;
//   }
//   // if (argc != 9 && argc != 10 && argc != 11) {
//   if (argc != 8 && argc != 9) {
//     fprintf(stderr,
//             "Usage: %s min_size step_size num_points "
//             "warmup_iter benchmark_iter k_size "
//             "output_dir \n",
//             argv[0]);
//
//     return false;
//   }
//   int *fields[] = {&config->min_size,        &config->step_size,
//                    &config->num_points,      &config->warmup_niter,
//                    &config->benchmark_niter, &config->n_iter_start,
//                    &config->n_iter_end,      &config->k_size};
//   for (int i = 0; i < 7; i++) {
//     if (!parse_int(argv[i + 1], fields[i])) {
//       fprintf(stderr, "Invalid integer: %s\n", argv[i + 1]);
//       return false;
//     }
//   }
//   config->output_dir = argv[8];
//   return benchmark_validate_config(config);
// }
//

bool benchmark_validate_config(const BenchmarkConfig *config) {
  if (!config || config->min_size <= 0 || config->step_size <= 0 ||
      config->num_points <= 0 || config->k_size <= 0 ||
      config->warmup_niter < 0 || config->benchmark_niter < 0 ||
      !config->output_dir) {
    fprintf(stderr, "Invalid benchmark configuration.\n");
    return false;
  }

  if ((long long)config->min_size +
          (long long)(config->num_points - 1) * config->step_size >
      INT_MAX) {
    fprintf(stderr, "Matrix size range overflows int.\n");
    return false;
  }

  return true;
}

bool benchmark_parse_args(BenchmarkConfig *config, int argc, char *argv[]) {
  for (int i = 1; i < argc; i++) {
    char *arg = argv[i];

    // Boolean flags
    if (strcmp(arg, "--validate") == 0) {
      config->validate = true;
      continue;
    }

    if (strcmp(arg, "--no-validate") == 0) {
      config->validate = false;
      continue;
    }

    // Help
    if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
      printf("Usage: %s [options]\n", argv[0]);
      printf("Options:\n");
      printf("  --backend=NAME\n");
      printf("  --min_size=INT\n");
      printf("  --step_size=INT\n");
      printf("  --num_points=INT\n");
      printf("  --warmup_niter=INT\n");
      printf("  --benchmark_niter=INT\n");
      printf("  --n_iter_start=INT\n");
      printf("  --n_iter_end=INT\n");
      printf("  --k_size=INT\n");
      printf("  --output_dir=PATH\n");
      printf("  --validate\n");
      printf("  --no-validate\n");
      return false;
    }

    // Key=value arguments
    char *eq = strchr(arg, '=');

    if (eq == NULL || strncmp(arg, "--", 2) != 0) {
      fprintf(stderr, "Invalid argument: %s\n", arg);
      return false;
    }

    size_t key_len = (size_t)(eq - arg);
    const char *value = eq + 1;

    // String options
    if (key_len == strlen("--backend") &&
        strncmp(arg, "--backend", key_len) == 0) {
      config->backend = value;
      continue;
    }

    if (key_len == strlen("--benchmark_niter") &&
        strncmp(arg, "--benchmark_niter", key_len) == 0) {

      if (!parse_int(value, &config->benchmark_niter)) {
        fprintf(stderr, "Invalid benchmark_niter: %s\n", value);
        return false;
      }

      config->benchmark_niter_set = true;
      continue;
    }

    if (key_len == strlen("--output_dir") &&
        strncmp(arg, "--output_dir", key_len) == 0) {
      config->output_dir = value;
      continue;
    }

    // Integer options
    struct {
      const char *name;
      int *field;
    } int_options[] = {
        {"--min_size", &config->min_size},
        {"--step_size", &config->step_size},
        {"--num_points", &config->num_points},
        {"--warmup_niter", &config->warmup_niter},
        {"--benchmark_niter", &config->benchmark_niter},
        {"--n_iter_start", &config->n_iter_start},
        {"--n_iter_end", &config->n_iter_end},
        {"--k_size", &config->k_size},
    };

    bool found = false;

    for (size_t j = 0; j < sizeof(int_options) / sizeof(int_options[0]); j++) {
      if (key_len == strlen(int_options[j].name) &&
          strncmp(arg, int_options[j].name, key_len) == 0) {

        if (!parse_int(value, int_options[j].field)) {
          fprintf(stderr, "Invalid integer for %.*s: %s\n", (int)key_len, arg,
                  value);
          return false;
        }

        found = true;
        break;
      }
    }

    if (!found) {
      fprintf(stderr, "Unknown option: %.*s\n", (int)key_len, arg);
      return false;
    }
  }

  return benchmark_validate_config(config);
}

void benchmark_print_config(const BenchmarkConfig *config) {
  printf("\n========== Configuration ==========\n");

  printf("Backend             : %s\n", config->backend);
  printf("Minimum size        : %d\n", config->min_size);
  printf("Step size           : %d\n", config->step_size);
  printf("Number of points    : %d\n", config->num_points);
  printf("K size              : %d\n", config->k_size);
  printf("Warm-up iterations  : %d\n", config->warmup_niter);
  printf("Benchmark iterations: %d\n", config->benchmark_niter);
  printf("Num iteration start : %d\n", config->n_iter_start);
  printf("Num iteration end   : %d\n", config->n_iter_end);
  printf("Benchmark iterations: %d\n", config->benchmark_niter);

  printf("Validate            : %s\n",
         config->validate ? "enabled" : "disabled");
  printf("Output directory    : %s\n", config->output_dir);

  printf("===================================\n\n");
}

val_stat_t benchmark_validate_result(const float *mat_res, const float *mat_ref,
                                     size_t n_elem, float eps) {

  val_stat_t result = {0, 0, 0};
  for (size_t i = 0; i < n_elem; i++) {
    float value = mat_res[i];
    float value_ref = mat_ref[i];
    if (isnan(value)) {
      result.n_nans += 1;
      result.n_error += 1;
      continue;
    }
    if (isinf(value)) {
      result.n_inf += 1;
      result.n_error += 1;
      continue;
    }
    if (fabsf((value - value_ref) / value_ref) > eps) {
      result.n_error += 1;
      continue;
    }
  }
  return result;
}

void benchmark_warmup(BenchmarkConfig *config) {

  const char *backend = config->backend;
  int warmup_matsize =
      config->min_size + (int)(config->num_points / 2 - 1) * config->step_size;

  int warmup_niter = config->warmup_niter;

  int m = warmup_matsize;
  int n = warmup_matsize;
  int k = warmup_matsize;

  Matrix *A = matrix_alloc(m, k, ColMajor);
  Matrix *B = matrix_alloc(n, k, ColMajor);
  Matrix *C = matrix_alloc(m, n, ColMajor);

  int divider_len = 30;
  const char *warmup_title = "Warm-up";
  int warmup_title_padding = divider_len / 2 + strlen(warmup_title) / 2;

  printfn("=", divider_len);
  printf("\n");
  printf("%*s\n", warmup_title_padding, warmup_title);
  printfn("=", divider_len);
  printf("\n");

  for (int j = 0; j < warmup_niter; j++) {
    fflush(stdout);
    printf("\rm=n=k=%i: %i / %i", warmup_matsize, j + 1, warmup_niter);
    matmul_backend_get(backend)->run(A, B, C);
    // matmul_parallel(A, B, C, m, n, k);
  }

  printf("\n\n");

  matrix_free(A);
  matrix_free(B);
  matrix_free(C);
}

BenchmarkResult *benchmark_run(BenchmarkConfig *config) {
  if (!benchmark_validate_config(config)) {
    return NULL;
  }

  const char *backend = config->backend;
  const char *output_dir = config->output_dir;

  int num_points = config->num_points;
  int min_size = config->min_size;
  int step_size = config->step_size;

  // Allocate benchmark results
  BenchmarkResult *results = malloc(sizeof(BenchmarkResult));
  if (!results) {
    perror("malloc");
    return NULL;
  }

  results->num_points = num_points;
  results->n_iter = malloc(num_points * sizeof(int));
  results->exec_time = malloc(num_points * sizeof(double));
  results->gflops = malloc(num_points * sizeof(int));

  if (!results->n_iter || !results->exec_time || !results->gflops) {
    perror("malloc");
    free(results->n_iter);
    free(results->exec_time);
    free(results->gflops);
    free(results);
    return NULL;
  }

  int divider_len = 30;

  printfn("=", divider_len);
  printf("\n");

  const char *bench_title = "Benchmark: GEMM";
  int padding = divider_len / 2 + strlen(bench_title) / 2;

  printf("%*s\n", padding, bench_title);

  printfn("=", divider_len);
  printf("\n");

  // Benchmark
  for (int i = 0; i < num_points; i++) {

    int matsize = min_size + i * step_size;

    int m = matsize;
    int n = matsize;
    int k = config->k_size;

    int n_iter;

    Matrix *A = matrix_alloc(m, k, ColMajor);
    Matrix *B = matrix_alloc(k, n, ColMajor);
    Matrix *C = matrix_alloc(m, n, ColMajor);

    matrix_init_rand(A);
    matrix_init_rand(B);

    // Determine iteration count
    if (config->benchmark_niter_set) {
      n_iter = config->benchmark_niter;
    } else {
      n_iter =
          max(1, get_niter(matsize, config->n_iter_start, config->n_iter_end,
                           min_size, min_size + (num_points - 1) * step_size));
    }

    // Run benchmark
    uint64_t start = timer();

    for (int j = 0; j < n_iter; j++) {
      matmul_backend_get(backend)->run(A, B, C);
    }

    uint64_t end = timer();

    // Calculate performance
    double exec_time = (end - start) * 1e-9 / n_iter;

    double FLOP = 2.0 * m * n * k;
    double gflops = FLOP / exec_time / 1e9;

    // Store results
    results->n_iter[i] = n_iter;
    results->exec_time[i] = exec_time;
    results->gflops[i] = (int)gflops;

    printf("Matrix size: %d\n", matsize);
    printf("Iterations : %d\n", n_iter);
    printf("Exec time  : %.6f seconds\n", exec_time);
    printf("GFLOPS     : %.2f\n", gflops);
    printf("------------------------------\n");

    matrix_free(A);
    matrix_free(B);
    matrix_free(C);
  }

  // Create output directory if necessary
  struct stat st;

  if (stat(output_dir, &st) != 0) {
    if (mkdir(output_dir, 0700) != 0) {
      perror("mkdir");

      free(results->n_iter);
      free(results->exec_time);
      free(results->gflops);
      free(results);

      return NULL;
    }
  } else if (!S_ISDIR(st.st_mode)) {
    fprintf(stderr, "%s is not a directory\n", output_dir);

    free(results->n_iter);
    free(results->exec_time);
    free(results->gflops);
    free(results);

    return NULL;
  }

  // Construct filename: output_dir/backend.txt
  int path_len = snprintf(NULL, 0, "%s/%s.txt", output_dir, backend);

  char *save_path = malloc((size_t)path_len + 1);

  if (!save_path) {
    perror("malloc");

    free(results->n_iter);
    free(results->exec_time);
    free(results->gflops);
    free(results);

    return NULL;
  }

  snprintf(save_path, (size_t)path_len + 1, "%s/%s.txt", output_dir, backend);

  // Save results
  FILE *fptr = fopen(save_path, "w");

  if (!fptr) {
    perror("fopen");
    free(save_path);

    free(results->n_iter);
    free(results->exec_time);
    free(results->gflops);
    free(results);

    return NULL;
  }

  fprintf(fptr, "# Backend: %s\n", backend);
  fprintf(fptr, "# MatrixSize NIter ExecTime GFLOPS\n");

  for (int i = 0; i < num_points; i++) {
    int matsize = min_size + i * step_size;

    fprintf(fptr, "%d %d %.9f %d\n\n", matsize, results->n_iter[i],
            results->exec_time[i], results->gflops[i]);
  }

  fclose(fptr);

  printf("\n==============================\n");
  printf("Results saved to: %s\n", save_path);
  printf("==============================\n");

  free(save_path);

  return results;
}
