#include "matmul_backend.h"
#include "matrix.h"
#include "utils.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef OPENBLAS
#include <cblas.h>
#endif

int main(int argc, char *argv[]) {

  srand(time(NULL));

  int matsize_min = 8;
  int matsize_max = 256;
  int matsize_step = 1;
  const char *backend = "naive";

  if (argc > 4) {
    matsize_min = atoi(argv[1]);
    matsize_max = atoi(argv[2]);
    matsize_step = atoi(argv[3]);
    backend = argv[4];
  }

  printf("================\n");
  printf("MINSIZE = %i\nMAXSIZE = %i\nSTEP = %i\n", matsize_min, matsize_max,
         matsize_step);
  printf("================\n");

  int n_tests = (matsize_max - matsize_min) / matsize_step;
  int n_failed = 0;

  for (int i = 0; i < n_tests; i += 1) {

    int matsize = matsize_min + i * matsize_step;
    int m = matsize, n = matsize, k = matsize;

    printf("================\n");
    printf("M = %i\nN = %i\nK = %i\n", m, n, k);
    printf("================\n");

    Matrix *A = matrix_alloc(m, k, ColMajor);
    Matrix *B = matrix_alloc(k, n, ColMajor);
    Matrix *C = matrix_alloc(m, n, ColMajor);

    Matrix *C_ref = matrix_alloc(m, n, ColMajor);

    matrix_init_rand(A);
    matrix_init_rand(B);

    matmul_backend_get(backend)->run(A, B, C);

#ifdef OPENBLAS
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, A->data,
                m, B->data, k, 0, C_ref->data, m);
#else
    matmul_backend_get("naive")->run(A, B, C_ref);
#endif

    struct val_stat_t result = validate_mat(C->data, C_ref->data, m * n, 1e-4);

    // struct val_stat_t result = validate_mat(C, C_ref, m * n, 1e-4);
    if (result.n_error > 0) {
      n_failed += 1;
      printf("Test #%i: FAILED\n", i + 1);
    } else {
      printf("Test #%i: PASSED\n", i + 1);
    }

    matrix_free(A);
    matrix_free(B);
    matrix_free(C);
    matrix_free(C_ref);
  }

  printf("=====================\n");
  printf("PASSED: %i / %i\n", n_tests - n_failed, n_tests);
}
