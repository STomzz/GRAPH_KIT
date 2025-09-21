#include <iostream>
#include <chrono>
#include <vector>
#include <string>
#include <fstream>
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>

// Logger for TensorRT
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
};

// Helper function to read engine file
std::vector<char> readEngineFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open engine file: " << filename << std::endl;
        return {};
    }
    
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<char> buffer(size);
    file.read(buffer.data(), size);
    file.close();
    
    return buffer;
}

// Helper function to check CUDA errors
#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err) << std::endl; \
        exit(1); \
    } \
} while(0)

// Function to benchmark model inference
double benchmarkInference(nvinfer1::IExecutionContext* context, void* d_input, void* d_output, 
                         float* h_input, size_t inputSize, size_t outputSize,
                         const char* inputName, const char* outputName, int iterations) {
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(d_input, h_input, inputSize, cudaMemcpyHostToDevice));
    
    // Create CUDA stream
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    
    // Set tensor addresses
    context->setTensorAddress(inputName, d_input);
    context->setTensorAddress(outputName, d_output);
    
    // Warmup iterations
    for (int i = 0; i < 10; i++) {
        bool status = context->enqueueV3(stream);
        if (!status) {
            std::cerr << "Failed to execute inference during warmup" << std::endl;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    
    // Benchmark iterations
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < iterations; i++) {
        bool status = context->enqueueV3(stream);
        if (!status) {
            std::cerr << "Failed to execute inference during benchmark" << std::endl;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    double avg_latency_ms = duration.count() / (1000.0 * iterations);
    
    // Cleanup
    CHECK_CUDA(cudaStreamDestroy(stream));
    
    return avg_latency_ms;
}

void testModel(const std::string& engineFile, const std::string& modelName, int iterations = 1000) {
    Logger logger;
    
    // Read the engine file
    auto engineData = readEngineFile(engineFile);
    if (engineData.empty()) {
        std::cerr << "Failed to read engine file: " << engineFile << std::endl;
        return;
    }
    
    // Create TensorRT runtime
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return;
    }
    
    // Deserialize the engine
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), engineData.size());
    if (!engine) {
        std::cerr << "Failed to deserialize CUDA engine" << std::endl;
        delete runtime;
        return;
    }
    
    // Create execution context
    nvinfer1::IExecutionContext* context = engine->createExecutionContext();
    if (!context) {
        std::cerr << "Failed to create execution context" << std::endl;
        delete engine;
        delete runtime;
        return;
    }
    
    // Get input and output names
    const char* inputName = engine->getIOTensorName(0);
    const char* outputName = engine->getIOTensorName(1);
    
    // Assuming input is 1x3x32x32 and output is 1x10
    size_t inputSize = 1 * 3 * 32 * 32 * sizeof(float);
    size_t outputSize = 1 * 10 * sizeof(float);
    
    // Allocate GPU memory
    void* d_input = nullptr;
    void* d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, inputSize));
    CHECK_CUDA(cudaMalloc(&d_output, outputSize));
    
    // Allocate host memory for input
    float* h_input = new float[1 * 3 * 32 * 32];
    
    // Initialize input with random data
    for (int i = 0; i < 1 * 3 * 32 * 32; i++) {
        h_input[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    
    // Benchmark inference
    double avg_latency_ms = benchmarkInference(context, d_input, d_output, h_input, 
                                              inputSize, outputSize, inputName, outputName, iterations);
    
    std::cout << modelName << ": Average latency = " << avg_latency_ms << " ms" << std::endl;
    
    // Cleanup
    delete[] h_input;
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    
    // Destroy objects
    delete context;
    delete engine;
    delete runtime;
}

int main() {
    std::cout << "Model Performance Comparison" << std::endl;
    std::cout << "=========================" << std::endl;
    
    // Test FP32 models
    std::cout << "\nFP32 Models:" << std::endl;
    testModel("../engine/model1.engine", "Model1 (FP32)", 1000);
    testModel("../engine/model2.engine", "Model2 (FP32)", 1000);
    testModel("../engine/model3.engine", "Model3 (FP32)", 1000);
    
    // Test INT8 models
    std::cout << "\nINT8 Models:" << std::endl;
    testModel("../engine/model1_int8.engine", "Model1 (INT8)", 1000);
    testModel("../engine/model2_int8.engine", "Model2 (INT8)", 1000);
    testModel("../engine/model3_int8.engine", "Model3 (INT8)", 1000);
    
    return 0;
}