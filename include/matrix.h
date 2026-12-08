#pragma once

#include <stdbool.h>

#define MEMALIGN 64

typedef enum StrideOrder { RowMajor = 0, ColMajor = 1 } StrideOrder;
typedef struct {

  int row;
  int col;

  float *data;

  StrideOrder order;

} Matrix;

Matrix *matrix_alloc(int row, int col, StrideOrder order);
void matrix_free(Matrix *matrix);

void matrix_init_rand(Matrix *mat);
