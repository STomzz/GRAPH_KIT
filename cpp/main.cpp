#include <iostream>
#include <fstream>
#include <vector>
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include "multiply_by_two.cuh"

// Logger for TensorRT info/warning/errors
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
};

Logger gLogger;

// 加载ONNX模型并构建TensorRT引擎
bool buildEngine(const std::string& onnxFile, const std::string& engineFile) {
    std::cout << "Building TensorRT engine from " << onnxFile << std::endl;
    
    // 创建TensorRT构建器
    auto builder = nvinfer1::createInferBuilder(gLogger);
    if (!builder) {
        std::cerr << "Failed to create TensorRT builder" << std::endl;
        return false;
    }
    
    // 创建网络定义
    auto network = builder->createNetworkV2(1U);
    if (!network) {
        std::cerr << "Failed to create network" << std::endl;
        builder->destroy();
        return false;
    }
    
    // 创建ONNX解析器
    auto parser = nvonnxparser::createParser(*network, gLogger);
    if (!parser) {
        std::cerr << "Failed to create ONNX parser" << std::endl;
        network->destroy();
        builder->destroy();
        return false;
    }
    
    // 解析ONNX文件
    if (!parser->parseFromFile(onnxFile.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "Failed to parse ONNX file" << std::endl;
        parser->destroy();
        network->destroy();
        builder->destroy();
        return false;
    }
    
    // 创建构建配置
    auto config = builder->createBuilderConfig();
    if (!config) {
        std::cerr << "Failed to create builder config" << std::endl;
        parser->destroy();
        network->destroy();
        builder->destroy();
        return false;
    }
    
    // 设置工作空间大小
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1 << 30); // 1GB
    
    // 创建优化配置文件（用于动态形状）
    auto profile = builder->createOptimizationProfile();
    for (int i = 0; i < network->getNbInputs(); ++i) {
        auto input = network->getInput(i);
        auto dims = input->getDimensions();
        
        // 设置最小、最优和最大形状
        profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMIN, dims);
        profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kOPT, dims);
        profile->setDimensions(input->getName(), nvinfer1::OptProfileSelector::kMAX, dims);
    }
    
    config->addOptimizationProfile(profile);
    
    // 构建序列化引擎
    auto serializedEngine = builder->buildSerializedNetwork(*network, *config);
    if (!serializedEngine) {
        std::cerr << "Failed to build serialized engine" << std::endl;
        config->destroy();
        parser->destroy();
        network->destroy();
        builder->destroy();
        return false;
    }
    
    // 保存引擎到文件
    std::ofstream engineFileOut(engineFile, std::ios::binary);
    if (!engineFileOut) {
        std::cerr << "Failed to open engine file for writing" << std::endl;
        serializedEngine->destroy();
        config->destroy();
        parser->destroy();
        network->destroy();
        builder->destroy();
        return false;
    }
    
    engineFileOut.write(reinterpret_cast<const char*>(serializedEngine->data()), serializedEngine->size());
    engineFileOut.close();
    
    // 清理资源
    serializedEngine->destroy();
    config->destroy();
    profile->destroy();
    parser->destroy();
    network->destroy();
    builder->destroy();
    
    std::cout << "Engine saved to " << engineFile << std::endl;
    return true;
}

// 加载TensorRT引擎
nvinfer1::ICudaEngine* loadEngine(const std::string& engineFile) {
    std::cout << "Loading TensorRT engine from " << engineFile << std::endl;
    
    // 读取引擎文件
    std::ifstream engineFileIn(engineFile, std::ios::binary | std::ios::ate);
    if (!engineFileIn) {
        std::cerr << "Failed to open engine file" << std::endl;
        return nullptr;
    }
    
    std::streamsize size = engineFileIn.tellg();
    engineFileIn.seekg(0, std::ios::beg);
    
    std::vector<char> engineData(size);
    if (!engineFileIn.read(engineData.data(), size)) {
        std::cerr << "Failed to read engine file" << std::endl;
        return nullptr;
    }
    
    engineFileIn.close();
    
    // 反序列化引擎
    auto runtime = nvinfer1::createInferRuntime(gLogger);
    if (!runtime) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return nullptr;
    }
    
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), size);
    runtime->destroy();
    
    if (!engine) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return nullptr;
    }
    
    std::cout << "Engine loaded successfully" << std::endl;
    return engine;
}

// 执行推理
bool runInference(nvinfer1::ICudaEngine* engine, const std::vector<float>& inputData, std::vector<float>& outputData) {
    // 创建执行上下文
    auto context = engine->createExecutionContext();
    if (!context) {
        std::cerr << "Failed to create execution context" << std::endl;
        return false;
    }
    
    // 创建CUDA流
    cudaStream_t computeStream, memcpyStream;
    cudaStreamCreate(&computeStream);
    cudaStreamCreate(&memcpyStream);
    
    std::cout << "Created CUDA streams" << std::endl;
    
    // 获取输入输出绑定索引
    int inputIndex = engine->getBindingIndex("input");
    int outputIndex = engine->getBindingIndex("output");
    
    // 获取输入输出维度
    auto inputDims = engine->getBindingDimensions(inputIndex);
    auto outputDims = engine->getBindingDimensions(outputIndex);
    
    // 计算输入输出大小
    size_t inputSize = sizeof(float);
    size_t outputSize = sizeof(float);
    
    for (int i = 0; i < inputDims.nbDims; ++i) {
        inputSize *= inputDims.d[i];
    }
    
    for (int i = 0; i < outputDims.nbDims; ++i) {
        outputSize *= outputDims.d[i];
    }
    
    std::cout << "Input size: " << inputSize << " bytes" << std::endl;
    std::cout << "Output size: " << outputSize << " bytes" << std::endl;
    
    // 分配GPU内存
    void* d_input = nullptr;
    void* d_output = nullptr;
    
    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);
    
    std::cout << "Allocated GPU memory" << std::endl;
    
    // 1. 使用拷贝流将数据从主机搬运到设备
    std::cout << "1. Copying input data to GPU using memcpy stream..." << std::endl;
    cudaMemcpyAsync(d_input, inputData.data(), inputSize, cudaMemcpyHostToDevice, memcpyStream);
    
    // 2. 在计算流上执行推理
    std::cout << "2. Running inference on compute stream..." << std::endl;
    void* bindings[] = {d_input, d_output};
    context->enqueueV2(bindings, computeStream, nullptr);
    
    // 3. 使用拷贝流将数据从设备搬运回主机
    std::cout << "3. Copying output data to CPU using memcpy stream..." << std::endl;
    cudaMemcpyAsync(outputData.data(), d_output, outputSize, cudaMemcpyDeviceToHost, memcpyStream);
    
    // 同步拷贝流
    cudaStreamSynchronize(memcpyStream);
    
    std::cout << "Inference completed" << std::endl;
    
    // 清理资源
    cudaFree(d_input);
    cudaFree(d_output);
    cudaStreamDestroy(computeStream);
    cudaStreamDestroy(memcpyStream);
    context->destroy();
    
    return true;
}

int main() {
    const std::string onnxFile = "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx";
    const std::string engineFile = "/home/tom/codes/cpp/demo1_graph/engine/simple_cnn.engine";
    
    // 初始化CUDA
    if (cudaSetDevice(0) != cudaSuccess) {
        std::cerr << "Failed to set CUDA device" << std::endl;
        return -1;
    }
    
    std::cout << "CUDA device initialized" << std::endl;
    
    // 构建TensorRT引擎（如果不存在）
    std::ifstream engineFileIn(engineFile);
    if (!engineFileIn.good()) {
        engineFileIn.close();
        if (!buildEngine(onnxFile, engineFile)) {
            std::cerr << "Failed to build TensorRT engine" << std::endl;
            return -1;
        }
    } else {
        engineFileIn.close();
        std::cout << "Engine file already exists" << std::endl;
    }
    
    // 加载引擎
    nvinfer1::ICudaEngine* engine = loadEngine(engineFile);
    if (!engine) {
        std::cerr << "Failed to load TensorRT engine" << std::endl;
        return -1;
    }
    
    // 准备输入数据
    std::vector<float> inputData(1 * 3 * 32 * 32); // 1x3x32x32
    std::vector<float> outputData(1 * 10); // 1x10
    
    // 初始化输入数据
    for (size_t i = 0; i < inputData.size(); ++i) {
        inputData[i] = static_cast<float>(i % 255) / 255.0f;
    }
    
    std::cout << "Input data initialized" << std::endl;
    
    // 运行推理
    if (!runInference(engine, inputData, outputData)) {
        std::cerr << "Failed to run inference" << std::endl;
        engine->destroy();
        return -1;
    }
    
    // 输出结果
    std::cout << "Inference result (first 5 values): ";
    for (int i = 0; i < 5 && i < static_cast<int>(outputData.size()); ++i) {
        std::cout << outputData[i] << " ";
    }
    std::cout << std::endl;
    
    // 清理资源
    engine->destroy();
    
    std::cout << "Demo completed successfully!" << std::endl;
    return 0;
}