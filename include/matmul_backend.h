#pragma once

#include "matrix.h"

#define MEMALIGN 64

#ifndef NTHREADS
#define NTHREADS 8
#endif

#define MR 16
#define NR 6

#define NC 5000
#define MC 256
#define KC 512

#define min(x, y) ((x) < (y)) ? (x) : (y)
#define max(x, y) ((x) > (y) ? (x) : (y))
#define ceil_div(x, n) (((x) + (n) - 1) / (n))
#define round_up(x, n) (((x) + (n) - 1) / (n) * (n))

typedef struct MatmulBackend {

  const char *name;

  int (*initialize)(void);
  void (*run)(const Matrix *A, const Matrix *B, Matrix *C);
  void (*cleanup)(void);

} MatmulBackend;

extern const MatmulBackend MATMUL_BACKEND_NAIVE;
extern const MatmulBackend MATMUL_BACKEND_OPENMP;
extern const MatmulBackend MATMUL_BACKEND_THREADPOOL;
extern const MatmulBackend MATMUL_BACKEND_LOCKFREE;
extern const MatmulBackend MATMUL_BACKEND_OPENBLAS;

const MatmulBackend *matmul_backend_get(const char *name);

const MatmulBackend *const *matmul_backend_all(unsigned int *count);
