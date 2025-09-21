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

// Warmup function to prepare CUDA graph
void warmup(nvinfer1::IExecutionContext* context, void* d_input, void* d_output, 
           const char* inputName, const char* outputName, cudaGraphExec_t& graphExec) {
    // Create CUDA stream
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    
    // Set tensor addresses before warmup
    context->setTensorAddress(inputName, d_input);
    context->setTensorAddress(outputName, d_output);
    
    // Warmup iterations
    for (int i = 0; i < 10; i++) {
        // Execute inference
        context->setTensorAddress(inputName, d_input);
        context->setTensorAddress(outputName, d_output);
        bool status = context->enqueueV3(stream);
        if (!status) {
            std::cerr << "Failed to execute inference during warmup" << std::endl;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    
    // Capture CUDA graph
    cudaGraph_t graph;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    
    // Execute inference in captured graph
    context->setTensorAddress(inputName, d_input);
    context->setTensorAddress(outputName, d_output);
    bool status = context->enqueueV3(stream);
    if (!status) {
        std::cerr << "Failed to execute inference during graph capture" << std::endl;
    }
    
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));
    
    // Cleanup
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaGraphDestroy(graph));
}

// Inference test function using CUDA graph
void inferenceTest(nvinfer1::IExecutionContext* context, void* d_input, void* d_output, 
                  float* h_input, float* h_output, size_t inputSize, size_t outputSize,
                  const char* inputName, const char* outputName, cudaGraphExec_t graphExec) {
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(d_input, h_input, inputSize, cudaMemcpyHostToDevice));
    
    // Create CUDA stream
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    
    // Set tensor addresses
    context->setTensorAddress(inputName, d_input);
    context->setTensorAddress(outputName, d_output);
    
    // Execute inference using CUDA graph
    CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    
    // Copy output data back to host
    CHECK_CUDA(cudaMemcpy(h_output, d_output, outputSize, cudaMemcpyDeviceToHost));
    
    // Print output (first 5 values)
    std::cout << "Output values (first 5): ";
    for (int i = 0; i < 5 && i < 10; i++) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    // Cleanup
    CHECK_CUDA(cudaStreamDestroy(stream));
}

int main() {
    Logger logger;
    
    // Read the engine file
    std::string engineFile = "../engine/model1.engine";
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
    
    // CUDA graph execution instance
    cudaGraphExec_t graphExec;
    
    // Warmup and create CUDA graph
    warmup(context, d_input, d_output, inputName, outputName, graphExec);
    std::cout << "Warmup completed and CUDA graph created!" << std::endl;
    
    // Run inference test
    inferenceTest(context, d_input, d_output, h_input, h_output, inputSize, outputSize, 
                  inputName, outputName, graphExec);
    std::cout << "Model1 inference with CUDA graph executed successfully!" << std::endl;
    
    // Cleanup
    delete[] h_input;
    delete[] h_output;
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    CHECK_CUDA(cudaGraphExecDestroy(graphExec));
    
    // Destroy objects
    delete context;
    delete engine;
    delete runtime;
    
    return 0;
}