#include "matrix.h"
#include <immintrin.h>
#include <stddef.h>

Matrix *matrix_alloc(int row, int col, StrideOrder order) {

  Matrix *matrix = malloc(sizeof(Matrix));

  size_t mat_size = row * col * sizeof(float);
  {
    matrix->row = row;
    matrix->col = col;
    matrix->order = order;
    matrix->data = (float *)_mm_malloc(mat_size, MEMALIGN);
  }

  return matrix;
}

void matrix_free(Matrix *matrix) {

  _mm_free(matrix->data);

  free(matrix);
}

void matrix_init_rand(Matrix *mat) {

  size_t n_elem = mat->row * mat->col;

  for (size_t i = 0; i < n_elem; i++) {
    mat->data[i] = (rand() / (float)RAND_MAX);
  }
}
