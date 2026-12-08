#include "matmul_backend.h"
#include <assert.h>

#include <cblas.h>

void matmul_openblas_run(const Matrix *A, const Matrix *B, Matrix *C) {

  assert(A->col == B->row);
  int M = A->row;
  int K = A->col;
  int N = B->col;

  cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1, A->data, M,
              B->data, K, 0, C->data, M);
}

const MatmulBackend MATMUL_BACKEND_OPENBLAS = {.name = "openblas",
                                               .initialize = NULL,
                                               .run = matmul_openblas_run,
                                               .cleanup = NULL};
