#include "multiply_by_two.cuh"
#include <cuda_runtime.h>
#include <iostream>

// CUDA核函数定义：将数组中的每个元素乘以2
__global__ void multiply_by_two_kernel(const float* input, float* output, int size) {
    // 计算全局线程索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 检查边界
    if (idx < size) {
        output[idx] = input[idx] * 2.0f;
    }
}

// 主机函数：调用CUDA核函数
cudaError_t multiply_by_two(const float* d_input, float* d_output, int size) {
    // 定义块大小和网格大小
    const int block_size = 256;
    const int grid_size = (size + block_size - 1) / block_size;
    
    // 启动CUDA核函数
    multiply_by_two_kernel<<<grid_size, block_size>>>(d_input, d_output, size);
    
    // 检查核函数启动是否出错
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA kernel launch error: " << cudaGetErrorString(err) << std::endl;
        return err;
    }
    
    // 等待核函数执行完成
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA synchronization error: " << cudaGetErrorString(err) << std::endl;
        return err;
    }
    
    return cudaSuccess;
}