#include "matmul_backend.h"

#include <assert.h>
#include <stdlib.h>

void matmul_naive(float *A, float *B, float *C, int m, int n, int k) {
#pragma omp parallel for collapse(2) num_threads(NTHREADS)
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      float accumulator = 0;
      for (int p = 0; p < k; p++) {
        accumulator += A[p * m + i] * B[j * k + p];
      }
      C[j * m + i] = accumulator;
    }
  }
}

void matmul_naive_run(const Matrix *A, const Matrix *B, Matrix *C) {

  assert(A->col == B->row);
  int M = A->row;
  int K = A->col;
  int N = B->col;

  matmul_naive(A->data, B->data, C->data, M, N, K);
}

const MatmulBackend MATMUL_BACKEND_NAIVE = {.name = "naive",
                                            .initialize = NULL,
                                            .run = matmul_naive_run,
                                            .cleanup = NULL};
