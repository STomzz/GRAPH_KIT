#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>

// CUDA核函数：将数组中的每个元素乘以2
__global__ void multiply_by_two_kernel(float* input, float* output, int size) {
    // 计算全局线程索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 检查边界
    if (idx < size) {
        output[idx] = input[idx] * 2.0f;
    }
}

// 简单的CUDA多流演示
void cuda_multi_stream_demo() {
    const int size = 1000000;
    const size_t bytes = size * sizeof(float);
    
    // 分配主机内存
    std::vector<float> h_input(size);
    std::vector<float> h_output(size);
    
    // 初始化输入数据
    for (int i = 0; i < size; i++) {
        h_input[i] = static_cast<float>(i);
    }
    
    // 分配GPU内存
    float *d_input, *d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);
    
    // 创建CUDA流
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);
    
    std::cout << "CUDA Multi-Stream Demo" << std::endl;
    std::cout << "=====================" << std::endl;
    std::cout << "Data size: " << size << " elements" << std::endl;
    
    // 记录开始时间
    auto start = std::chrono::high_resolution_clock::now();
    
    // 在流1中拷贝数据到GPU
    std::cout << "1. Copying data to GPU using stream 1..." << std::endl;
    cudaMemcpyAsync(d_input, h_input.data(), bytes, cudaMemcpyHostToDevice, stream1);
    
    // 在流1中执行计算
    std::cout << "2. Running multiply by two kernel using stream 1..." << std::endl;
    const int block_size = 256;
    const int grid_size = (size + block_size - 1) / block_size;
    multiply_by_two_kernel<<<grid_size, block_size, 0, stream1>>>(d_input, d_output, size);
    
    // 在流2中拷贝结果回CPU
    std::cout << "3. Copying result back to CPU using stream 2..." << std::endl;
    cudaMemcpyAsync(h_output.data(), d_output, bytes, cudaMemcpyDeviceToHost, stream2);
    
    // 同步流2（等待所有操作完成）
    cudaStreamSynchronize(stream2);
    
    // 记录结束时间
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    std::cout << "4. Computation completed in " << duration.count() << " microseconds" << std::endl;
    
    // 验证结果
    bool success = true;
    for (int i = 0; i < std::min(10, size); i++) {
        float expected = h_input[i] * 2.0f;
        if (abs(h_output[i] - expected) > 1e-5) {
            success = false;
            break;
        }
    }
    
    std::cout << "5. Verification: " << (success ? "PASSED" : "FAILED") << std::endl;
    std::cout << "   First 10 results: ";
    for (int i = 0; i < std::min(10, size); i++) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    // 清理资源
    cudaFree(d_input);
    cudaFree(d_output);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);
    
    std::cout << "\nDemo completed successfully!" << std::endl;
}

int main() {
    // 检查CUDA设备
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    if (deviceCount == 0) {
        std::cerr << "No CUDA devices found!" << std::endl;
        return -1;
    }
    
    std::cout << "Found " << deviceCount << " CUDA device(s)" << std::endl;
    
    // 设置设备
    cudaSetDevice(0);
    
    // 运行演示
    cuda_multi_stream_demo();
    
    return 0;
}