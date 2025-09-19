#ifndef MULTIPLY_BY_TWO_CUH
#define MULTIPLY_BY_TWO_CUH

#include <cuda_runtime.h>

// CUDA核函数声明：将数组中的每个元素乘以2
__global__ void multiply_by_two_kernel(const float* input, float* output, int size);

// CUDA函数声明：将数组中的每个元素乘以2
cudaError_t multiply_by_two(const float* d_input, float* d_output, int size);

#endif // MULTIPLY_BY_TWO_CUH