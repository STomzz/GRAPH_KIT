#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include "preprocess_kernel.h"

// Helper function to check CUDA errors
#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err) << std::endl; \
        exit(1); \
    } \
} while(0)

int main() {
    std::cout << "Testing PreprocessPlugin..." << std::endl;
    
    // Create plugin instance directly
    PreprocessPlugin plugin;
    plugin.setPluginNamespace("");
    
    std::cout << "Plugin created successfully!" << std::endl;
    
    // Test data size
    const int dataSize = 1000;
    const size_t dataBytes = dataSize * sizeof(float);
    
    // Allocate host memory
    std::vector<float> h_input(dataSize);
    std::vector<float> h_output(dataSize);
    
    // Initialize input data
    for (int i = 0; i < dataSize; i++) {
        h_input[i] = static_cast<float>(i + 1);  // Fill with 1, 2, 3, ..., 1000
    }
    
    // Allocate device memory
    float* d_input = nullptr;
    float* d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, dataBytes));
    CHECK_CUDA(cudaMalloc(&d_output, dataBytes));
    
    // Copy input data to device
    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), dataBytes, cudaMemcpyHostToDevice));
    
    // Create CUDA stream
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    
    // Set up tensor descriptions
    nvinfer1::PluginTensorDesc inputDesc, outputDesc;
    inputDesc.dims.nbDims = 1;
    inputDesc.dims.d[0] = dataSize;
    inputDesc.type = nvinfer1::DataType::kFLOAT;
    inputDesc.format = nvinfer1::TensorFormat::kLINEAR;
    
    outputDesc.dims.nbDims = 1;
    outputDesc.dims.d[0] = dataSize;
    outputDesc.type = nvinfer1::DataType::kFLOAT;
    outputDesc.format = nvinfer1::TensorFormat::kLINEAR;
    
    nvinfer1::PluginTensorDesc inputDescArray[] = {inputDesc};
    nvinfer1::PluginTensorDesc outputDescArray[] = {outputDesc};
    
    // Set up input and output pointers
    const void* inputs[] = {d_input};
    void* outputs[] = {d_output};
    
    // Execute plugin
    std::cout << "Executing plugin..." << std::endl;
    plugin.enqueue(inputDescArray, outputDescArray, inputs, outputs, nullptr, stream);
    
    // Wait for completion
    CHECK_CUDA(cudaStreamSynchronize(stream));
    
    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(h_output.data(), d_output, dataBytes, cudaMemcpyDeviceToHost));
    
    // Verify results (each input value should be multiplied by 0.8)
    bool testPassed = true;
    for (int i = 0; i < dataSize; i++) {
        float expected = h_input[i] * 0.8f;
        float actual = h_output[i];
        if (abs(actual - expected) > 1e-5) {
            std::cerr << "Mismatch at index " << i << ": expected " << expected << ", got " << actual << std::endl;
            testPassed = false;
            break;
        }
    }
    
    if (testPassed) {
        std::cout << "Test PASSED! All values correctly multiplied by 0.8" << std::endl;
        std::cout << "Sample results:" << std::endl;
        for (int i = 0; i < 10; i++) {
            std::cout << "  Input: " << h_input[i] << " -> Output: " << h_output[i] 
                      << " (Expected: " << h_input[i] * 0.8f << ")" << std::endl;
        }
    } else {
        std::cout << "Test FAILED!" << std::endl;
    }
    
    // Cleanup
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    CHECK_CUDA(cudaStreamDestroy(stream));
    
    std::cout << "Test completed." << std::endl;
    
    return testPassed ? 0 : 1;
}