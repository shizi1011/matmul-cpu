#include "matmul_backend.h"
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

  int m = 1000;
  int n = 1000;
  int k = 1000;
  const char *backend = "naive";

  if (argc > 4) {
    m = atoi(argv[1]);
    n = atoi(argv[2]);
    k = atoi(argv[3]);
    backend = argv[4];
  }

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

#if defined(OPENBLAS)
  cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, A->data, m,
              B->data, k, 0, C_ref->data, m);
#else
  matmul_backend_get("naive")->run(A, B, C_ref);
#endif

  struct val_stat_t result = validate_mat(C->data, C_ref->data, m * n, 1e-4);

  if (result.n_error > 0) {
    printf("Test : FAILED\n");
  } else {
    printf("Test : PASSED\n");
  }

  matrix_free(A);
  matrix_free(B);
  matrix_free(C);
  matrix_free(C_ref);

  printf("=====================\n");
}
