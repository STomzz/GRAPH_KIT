#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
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

int main() {
    Logger logger;
    
    // Read the engine file
    std::string engineFile = "../engine/model3.engine";
    auto engineData = readEngineFile(engineFile);
    if (engineData.empty()) {
        return -1;
    }
    
    // Create TensorRT runtime
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return -1;
    }
    
    // Deserialize the engine
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), engineData.size());
    if (!engine) {
        std::cerr << "Failed to deserialize CUDA engine" << std::endl;
        delete runtime;
        return -1;
    }
    
    // Create execution context
    nvinfer1::IExecutionContext* context = engine->createExecutionContext();
    if (!context) {
        std::cerr << "Failed to create execution context" << std::endl;
        delete engine;
        delete runtime;
        return -1;
    }
    
    // Get input and output dimensions
    int inputIndex = 0; // Assuming input is at index 0
    int outputIndex = 1; // Assuming output is at index 1
    
    // Get binding names to verify
    const char* inputName = engine->getIOTensorName(inputIndex);
    const char* outputName = engine->getIOTensorName(outputIndex);
    std::cout << "Input tensor name: " << (inputName ? inputName : "unknown") << std::endl;
    std::cout << "Output tensor name: " << (outputName ? outputName : "unknown") << std::endl;
    
    // Assuming input is 1x3x32x32 and output is 1x10
    size_t inputSize = 1 * 3 * 32 * 32 * sizeof(float);
    size_t outputSize = 1 * 10 * sizeof(float);
    
    // Allocate GPU memory
    void* d_input = nullptr;
    void* d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, inputSize));
    CHECK_CUDA(cudaMalloc(&d_output, outputSize));
    
    // Allocate host memory for input and output
    float* h_input = new float[1 * 3 * 32 * 32];
    float* h_output = new float[1 * 10];
    
    // Initialize input with random data
    for (int i = 0; i < 1 * 3 * 32 * 32; i++) {
        h_input[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(d_input, h_input, inputSize, cudaMemcpyHostToDevice));
    
    // Set input shape
    nvinfer1::Dims inputDims = engine->getTensorShape(inputName);
    context->setInputShape(inputName, inputDims);
    
    // Set tensor addresses
    context->setTensorAddress(inputName, d_input);
    context->setTensorAddress(outputName, d_output);
    
    // Prepare bindings array for executeV2
    void* bindings[2] = {d_input, d_output};
    
    // Execute inference
    bool status = context->executeV2(bindings);
    if (!status) {
        std::cerr << "Failed to execute inference" << std::endl;
    } else {
        std::cout << "Model3 inference executed successfully!" << std::endl;
    }
    
    // Copy output data back to host
    CHECK_CUDA(cudaMemcpy(h_output, d_output, outputSize, cudaMemcpyDeviceToHost));
    
    // Print output (first 5 values)
    std::cout << "Output values (first 5): ";
    for (int i = 0; i < 5 && i < 10; i++) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    // Cleanup
    delete[] h_input;
    delete[] h_output;
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    
    // Destroy objects
    delete context;
    delete engine;
    delete runtime;
    
    return 0;
}