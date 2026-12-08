#pragma once

#include "matrix.h"

// void matmul_openmp(float *A, float *B, float *C, int M, int N, int K);
// void matmul_threadpool(float *A, float *B, float *C, int M, int N, int K);
// void matmul_naive(float *A, float *B, float *C, int m, int n, int k);
// void matmul_lockfree(float *A, float *B, float *C, int M, int N, int K);

void matmul_openmp(const Matrix *A, const Matrix *B, Matrix *C);
void matmul_threadpool(float *A, float *B, float *C, int M, int N, int K);
void matmul_naive(float *A, float *B, float *C, int m, int n, int k);
void matmul_lockfree(float *A, float *B, float *C, int M, int N, int K);
