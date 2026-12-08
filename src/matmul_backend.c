#include "matmul_backend.h"

#include <string.h>

static const MatmulBackend *backends[] = {
    &MATMUL_BACKEND_NAIVE, &MATMUL_BACKEND_OPENMP, &MATMUL_BACKEND_THREADPOOL,
    &MATMUL_BACKEND_LOCKFREE, &MATMUL_BACKEND_OPENBLAS};
// static const MatmulBackend *backends[] = {&MATMUL_BACKEND_NAIVE};

const MatmulBackend *matmul_backend_get(const char *name) {

  unsigned int count = sizeof(backends) / sizeof(backends[0]);

  for (unsigned int i = 0; i < count; i++) {
    if (strcmp(backends[i]->name, name) == 0) {
      return backends[i];
    }
  }

  return NULL;
}

const MatmulBackend *const *matmul_backend_all(unsigned int *count) {
  *count = sizeof(backends) / sizeof(backends[0]);

  return backends;
}
