#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <condition_variable>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#include <dlfcn.h>

// Include our preprocess plugin
#include "preprocess_kernel.h"

// For dynamic loading of the plugin library
extern "C" {
    nvinfer1::IPluginCreator* getPluginCreator();
}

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
#define CHECK_CUDA(call)                                                                                                   \
    do {                                                                                                                   \
        cudaError_t err = call;                                                                                            \
        if (err != cudaSuccess) {                                                                                          \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err) << std::endl; \
            exit(1);                                                                                                       \
        }                                                                                                                  \
    } while (0)

// Model context structure
struct ModelContext {
    nvinfer1::ICudaEngine* engine;
    nvinfer1::IExecutionContext* context;
    cudaGraphExec_t graphExec;
    void* d_input;
    void* d_output;
    void* d_preprocessed_input;  // Device memory for preprocessed input
    float* h_input;
    float* h_output;
    size_t inputSize;
    size_t outputSize;
    size_t batchSize;            // Size of each batch
    int numBatches;              // Number of batches
    const char* inputName;
    const char* outputName;
    cudaStream_t transportStream;   // Stream for data transport
    cudaStream_t preprocessStream;  // Stream for preprocessing
    cudaStream_t inferenceStream;   // Stream for inference
    std::vector<cudaEvent_t> transportEvents;   // Events to signal transport completion for each batch
    std::vector<cudaEvent_t> preprocessEvents;  // Events to signal preprocess completion for each batch
    int modelId;
    nvinfer1::IPluginV2DynamicExt* preprocessPlugin;  // Our custom plugin
    void* pluginLibHandle;  // Handle for dynamically loaded plugin library

    ModelContext() : engine(nullptr), context(nullptr), graphExec(nullptr), d_input(nullptr), d_output(nullptr), d_preprocessed_input(nullptr), h_input(nullptr), h_output(nullptr), inputSize(0), outputSize(0), batchSize(0), numBatches(0), inputName(nullptr), outputName(nullptr), transportStream(nullptr), preprocessStream(nullptr), inferenceStream(nullptr), modelId(0), preprocessPlugin(nullptr), pluginLibHandle(nullptr) {}
};

// Warmup function to prepare CUDA graph
void warmup(ModelContext& modelCtx) {
    // Create multiple CUDA streams
    CHECK_CUDA(cudaStreamCreate(&modelCtx.transportStream));
    CHECK_CUDA(cudaStreamCreate(&modelCtx.preprocessStream));
    CHECK_CUDA(cudaStreamCreate(&modelCtx.inferenceStream));

    // Get tensor names
    modelCtx.inputName = modelCtx.engine->getIOTensorName(0);
    modelCtx.outputName = modelCtx.engine->getIOTensorName(1);

    // Set tensor dimensions (assuming 1x3x32x32 input and 1x10 output)
    modelCtx.inputSize = 1 * 3 * 32 * 32 * sizeof(float);
    modelCtx.outputSize = 1 * 10 * sizeof(float);
    
    // Set batch processing parameters
    modelCtx.numBatches = 4;  // Process data in 4 batches
    modelCtx.batchSize = modelCtx.inputSize / modelCtx.numBatches;

    // Allocate GPU memory
    CHECK_CUDA(cudaMalloc(&modelCtx.d_input, modelCtx.inputSize));
    CHECK_CUDA(cudaMalloc(&modelCtx.d_preprocessed_input, modelCtx.inputSize));  // Memory for preprocessed data
    CHECK_CUDA(cudaMalloc(&modelCtx.d_output, modelCtx.outputSize));

    // Allocate host memory
    modelCtx.h_input = new float[modelCtx.inputSize / sizeof(float)];
    modelCtx.h_output = new float[modelCtx.outputSize / sizeof(float)];

    // Initialize input with random data
    for (size_t i = 0; i < modelCtx.inputSize / sizeof(float); i++) {
        modelCtx.h_input[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    // Create events for batch synchronization
    modelCtx.transportEvents.resize(modelCtx.numBatches);
    modelCtx.preprocessEvents.resize(modelCtx.numBatches);
    for (int i = 0; i < modelCtx.numBatches; i++) {
        CHECK_CUDA(cudaEventCreate(&modelCtx.transportEvents[i]));
        CHECK_CUDA(cudaEventCreate(&modelCtx.preprocessEvents[i]));
    }

    // Load the preprocess plugin from the shared library
    modelCtx.pluginLibHandle = dlopen("./plugin/libpreprocess_kernel.so", RTLD_LAZY);
    if (!modelCtx.pluginLibHandle) {
        std::cerr << "Failed to load plugin library: " << dlerror() << std::endl;
        exit(1);
    }

    // Get the plugin creator function
    typedef nvinfer1::IPluginCreator* (*GetPluginCreatorFunc)();
    GetPluginCreatorFunc getPluginCreator = (GetPluginCreatorFunc)dlsym(modelCtx.pluginLibHandle, "getPluginCreator");
    if (!getPluginCreator) {
        std::cerr << "Failed to get plugin creator: " << dlerror() << std::endl;
        dlclose(modelCtx.pluginLibHandle);
        exit(1);
    }

    // Get the plugin creator and create the plugin
    nvinfer1::IPluginCreator* creator = getPluginCreator();
    if (!creator) {
        std::cerr << "Failed to get plugin creator instance" << std::endl;
        dlclose(modelCtx.pluginLibHandle);
        exit(1);
    }

    // Create the plugin using the creator
    modelCtx.preprocessPlugin = creator->createPlugin("PreprocessPlugin", nullptr);
    if (!modelCtx.preprocessPlugin) {
        std::cerr << "Failed to create plugin instance" << std::endl;
        dlclose(modelCtx.pluginLibHandle);
        exit(1);
    }

    // Set tensor addresses before warmup (using d_preprocessed_input for inference)
    modelCtx.context->setTensorAddress(modelCtx.inputName, modelCtx.d_preprocessed_input);
    modelCtx.context->setTensorAddress(modelCtx.outputName, modelCtx.d_output);

    // Warmup iterations
    for (int i = 0; i < 10; i++) {
        // Simulate the new pipeline: transport -> preprocess -> inference
        // Transport phase
        CHECK_CUDA(cudaMemcpyAsync(modelCtx.d_input, modelCtx.h_input, modelCtx.inputSize, cudaMemcpyHostToDevice, modelCtx.transportStream));

        // Preprocess phase (multiply by 0.8)
        CHECK_CUDA(cudaStreamSynchronize(modelCtx.transportStream));
        
        // Use our plugin for preprocessing
        const void* inputs[] = {modelCtx.d_input};
        void* outputs[] = {modelCtx.d_preprocessed_input};
        
        nvinfer1::PluginTensorDesc inputDesc, outputDesc;
        inputDesc.dims.nbDims = 4;
        inputDesc.dims.d[0] = 1; inputDesc.dims.d[1] = 3; inputDesc.dims.d[2] = 32; inputDesc.dims.d[3] = 32;
        inputDesc.type = nvinfer1::DataType::kFLOAT;
        inputDesc.format = nvinfer1::TensorFormat::kLINEAR;
        
        outputDesc.dims.nbDims = 4;
        outputDesc.dims.d[0] = 1; outputDesc.dims.d[1] = 3; outputDesc.dims.d[2] = 32; outputDesc.dims.d[3] = 32;
        outputDesc.type = nvinfer1::DataType::kFLOAT;
        outputDesc.format = nvinfer1::TensorFormat::kLINEAR;
        
        nvinfer1::PluginTensorDesc inputDescArray[] = {inputDesc};
        nvinfer1::PluginTensorDesc outputDescArray[] = {outputDesc};
        
        modelCtx.preprocessPlugin->enqueue(
            inputDescArray, 
            outputDescArray,
            inputs, 
            outputs, 
            nullptr, 
            modelCtx.preprocessStream);

        // Inference phase
        CHECK_CUDA(cudaStreamSynchronize(modelCtx.preprocessStream));
        bool status = modelCtx.context->enqueueV3(modelCtx.inferenceStream);
        if (!status) {
            std::cerr << "Failed to execute inference during warmup for model " << modelCtx.modelId << std::endl;
        }
        CHECK_CUDA(cudaStreamSynchronize(modelCtx.inferenceStream));
    }

    // Capture CUDA graph for inference (using preprocessed input)
    cudaGraph_t graph;
    CHECK_CUDA(cudaStreamBeginCapture(modelCtx.inferenceStream, cudaStreamCaptureModeGlobal));

    // Execute inference in captured graph
    modelCtx.context->setTensorAddress(modelCtx.inputName, modelCtx.d_preprocessed_input);
    modelCtx.context->setTensorAddress(modelCtx.outputName, modelCtx.d_output);
    bool status = modelCtx.context->enqueueV3(modelCtx.inferenceStream);
    if (!status) {
        std::cerr << "Failed to execute inference during graph capture for model " << modelCtx.modelId << std::endl;
    }

    CHECK_CUDA(cudaStreamEndCapture(modelCtx.inferenceStream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&modelCtx.graphExec, graph, NULL, NULL, 0));

    // Cleanup
    CHECK_CUDA(cudaGraphDestroy(graph));

    std::cout << "Warmup completed and CUDA graph created for model " << modelCtx.modelId << std::endl;
}

// Inference function using CUDA graph with multi-stream pipeline and batch processing
void runInference(ModelContext& modelCtx) {
    // Step 1: Batch processing pipeline - Transport and preprocess data in batches
    for (int batch = 0; batch < modelCtx.numBatches; batch++) {
        size_t batchOffset = batch * modelCtx.batchSize;
        size_t currentBatchSize = (batch == modelCtx.numBatches - 1) ? 
                                  (modelCtx.inputSize - batchOffset) : modelCtx.batchSize;

        // Step 1a: Transport phase - Copy batch data to GPU using transport stream
        CHECK_CUDA(cudaMemcpyAsync(
            (char*)modelCtx.d_input + batchOffset,
            modelCtx.h_input + batchOffset / sizeof(float),
            currentBatchSize,
            cudaMemcpyHostToDevice,
            modelCtx.transportStream));

        // Record event to signal transport completion for this batch
        CHECK_CUDA(cudaEventRecord(modelCtx.transportEvents[batch], modelCtx.transportStream));

        // Step 1b: Preprocess phase - Process batch data using preprocess stream
        // Wait for transport to complete before preprocessing this batch
        CHECK_CUDA(cudaStreamWaitEvent(modelCtx.preprocessStream, modelCtx.transportEvents[batch], 0));

        // Use our plugin for preprocessing this batch (multiply by 0.8)
        const void* inputs[] = {(char*)modelCtx.d_input + batchOffset};
        void* outputs[] = {(char*)modelCtx.d_preprocessed_input + batchOffset};
        
        nvinfer1::PluginTensorDesc inputDesc, outputDesc;
        inputDesc.dims.nbDims = 1;
        inputDesc.dims.d[0] = currentBatchSize / sizeof(float);
        inputDesc.type = nvinfer1::DataType::kFLOAT;
        inputDesc.format = nvinfer1::TensorFormat::kLINEAR;
        
        outputDesc.dims.nbDims = 1;
        outputDesc.dims.d[0] = currentBatchSize / sizeof(float);
        outputDesc.type = nvinfer1::DataType::kFLOAT;
        outputDesc.format = nvinfer1::TensorFormat::kLINEAR;
        
        nvinfer1::PluginTensorDesc inputDescArray[] = {inputDesc};
        nvinfer1::PluginTensorDesc outputDescArray[] = {outputDesc};
        
        modelCtx.preprocessPlugin->enqueue(
            inputDescArray, 
            outputDescArray,
            inputs, 
            outputs, 
            nullptr, 
            modelCtx.preprocessStream);

        // Record event to signal preprocess completion for this batch
        CHECK_CUDA(cudaEventRecord(modelCtx.preprocessEvents[batch], modelCtx.preprocessStream));
    }

    // Step 2: Wait for all batches to be preprocessed
    for (int batch = 0; batch < modelCtx.numBatches; batch++) {
        CHECK_CUDA(cudaEventSynchronize(modelCtx.preprocessEvents[batch]));
    }

    // Step 3: Inference phase - Execute inference using CUDA graph
    // Set tensor addresses (using preprocessed input)
    modelCtx.context->setTensorAddress(modelCtx.inputName, modelCtx.d_preprocessed_input);
    modelCtx.context->setTensorAddress(modelCtx.outputName, modelCtx.d_output);

    // Execute inference using CUDA graph
    CHECK_CUDA(cudaGraphLaunch(modelCtx.graphExec, modelCtx.inferenceStream));

    // Copy output data back to host
    CHECK_CUDA(cudaMemcpyAsync(modelCtx.h_output, modelCtx.d_output, modelCtx.outputSize, cudaMemcpyDeviceToHost, modelCtx.inferenceStream));

    // Synchronize inference stream to ensure all operations are complete
    CHECK_CUDA(cudaStreamSynchronize(modelCtx.inferenceStream));

    std::cout << "Model " << modelCtx.modelId << " inference with CUDA graph executed successfully!" << std::endl;

    // Print output (first 5 values)
    std::cout << "Output values (first 5): ";
    for (int i = 0; i < 5 && i < 10; i++) {
        std::cout << modelCtx.h_output[i] << " ";
    }
    std::cout << std::endl;
}

// Cleanup function
void cleanup(ModelContext& modelCtx) {
    if (modelCtx.h_input)
        delete[] modelCtx.h_input;
    if (modelCtx.h_output)
        delete[] modelCtx.h_output;
    if (modelCtx.d_input)
        CHECK_CUDA(cudaFree(modelCtx.d_input));
    if (modelCtx.d_preprocessed_input)
        CHECK_CUDA(cudaFree(modelCtx.d_preprocessed_input));
    if (modelCtx.d_output)
        CHECK_CUDA(cudaFree(modelCtx.d_output));
    if (modelCtx.graphExec)
        CHECK_CUDA(cudaGraphExecDestroy(modelCtx.graphExec));
    if (modelCtx.transportStream)
        CHECK_CUDA(cudaStreamDestroy(modelCtx.transportStream));
    if (modelCtx.preprocessStream)
        CHECK_CUDA(cudaStreamDestroy(modelCtx.preprocessStream));
    if (modelCtx.inferenceStream)
        CHECK_CUDA(cudaStreamDestroy(modelCtx.inferenceStream));
    
    // Destroy events
    for (int i = 0; i < modelCtx.numBatches; i++) {
        if (i < modelCtx.transportEvents.size()) {
            CHECK_CUDA(cudaEventDestroy(modelCtx.transportEvents[i]));
        }
        if (i < modelCtx.preprocessEvents.size()) {
            CHECK_CUDA(cudaEventDestroy(modelCtx.preprocessEvents[i]));
        }
    }
    
    // Destroy plugin and close library
    if (modelCtx.preprocessPlugin) {
        modelCtx.preprocessPlugin->destroy();
        modelCtx.preprocessPlugin = nullptr;
    }
    if (modelCtx.pluginLibHandle) {
        dlclose(modelCtx.pluginLibHandle);
        modelCtx.pluginLibHandle = nullptr;
    }
    
    if (modelCtx.context)
        delete modelCtx.context;
    if (modelCtx.engine)
        delete modelCtx.engine;
}

// Initialize model
/*
 *   功能:初始化
 *   操作:读取engine -> 创建运行时 -> 反序列化engine -> 创建context -> warmup(跳转)
 */
bool initializeModel(ModelContext& modelCtx, const std::string& engineFile, int modelId) {
    Logger logger;
    modelCtx.modelId = modelId;

    // Read the engine file
    auto engineData = readEngineFile(engineFile);
    if (engineData.empty()) {
        return false;
    }

    // Create TensorRT runtime
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) {
        std::cerr << "Failed to create TensorRT runtime for model " << modelId << std::endl;
        return false;
    }

    // Deserialize the engine
    modelCtx.engine = runtime->deserializeCudaEngine(engineData.data(), engineData.size());
    if (!modelCtx.engine) {
        std::cerr << "Failed to deserialize CUDA engine for model " << modelId << std::endl;
        delete runtime;
        return false;
    }

    // Create execution context
    modelCtx.context = modelCtx.engine->createExecutionContext();
    if (!modelCtx.context) {
        std::cerr << "Failed to create execution context for model " << modelId << std::endl;
        delete modelCtx.engine;
        delete runtime;
        return false;
    }

    // Warmup and create CUDA graph
    warmup(modelCtx);

    // We need to keep the runtime alive for the engine to work properly
    // Just let it leak for simplicity in this example, or manage it properly in a real application
    // In a production application, you should properly manage the lifetime of runtime objects

    return true;
}

int main() {
    // Initialize models
    ModelContext model1Ctx, model2Ctx, model3Ctx;

    std::cout << "Initializing models..." << std::endl;

    // Initialize model 1
    if (!initializeModel(model1Ctx, "./engine/model1.engine", 1)) {
        std::cerr << "Failed to initialize model 1" << std::endl;
        return -1;
    }

    // Initialize model 2
    if (!initializeModel(model2Ctx, "./engine/model2.engine", 2)) {
        std::cerr << "Failed to initialize model 2" << std::endl;
        cleanup(model1Ctx);
        return -1;
    }

    // Initialize model 3
    if (!initializeModel(model3Ctx, "./engine/model3.engine", 3)) {
        std::cerr << "Failed to initialize model 3" << std::endl;
        cleanup(model1Ctx);
        cleanup(model2Ctx);
        return -1;
    }

    std::cout << "All models initialized successfully!" << std::endl;
    std::cout << "Commands:" << std::endl;
    std::cout << "  1 - Run model 1 inference" << std::endl;
    std::cout << "  2 - Run model 2 inference" << std::endl;
    std::cout << "  3 - Run model 3 inference" << std::endl;
    std::cout << "  q - Quit" << std::endl;

    // Main loop
    std::string input;
    while (true) {
        std::cout << "Enter command: ";
        std::getline(std::cin, input);

        if (input == "1") {
            runInference(model1Ctx);
        } else if (input == "2") {
            runInference(model2Ctx);
        } else if (input == "3") {
            runInference(model3Ctx);
        } else if (input == "q" || input == "Q") {
            std::cout << "Quitting..." << std::endl;
            break;
        } else {
            std::cout << "Invalid command. Please enter 1, 2, 3, or q." << std::endl;
        }
    }

    // Cleanup
    cleanup(model1Ctx);
    cleanup(model2Ctx);
    cleanup(model3Ctx);

    std::cout << "All resources cleaned up successfully!" << std::endl;

    return 0;
}