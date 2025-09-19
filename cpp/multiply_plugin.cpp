#include "multiply_plugin.h"
#include "multiply_by_two.cuh"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

namespace {
    const char* PLUGIN_NAME = "MultiplyByTwo";
    const char* PLUGIN_VERSION = "1";
}

// 构造函数
MultiplyByTwoPlugin::MultiplyByTwoPlugin() {}

// 析构函数
MultiplyByTwoPlugin::~MultiplyByTwoPlugin() {}

// 获取输出信息
nvinfer1::DimsExprs MultiplyByTwoPlugin::getOutputDimensions(
    int outputIndex, 
    const nvinfer1::DimsExprs* inputs, 
    int nbInputs, 
    nvinfer1::IExprBuilder& exprBuilder) noexcept {
    
    // 输出维度与输入维度相同
    return inputs[0];
}

// 配置插件
void MultiplyByTwoPlugin::configurePlugin(
    const nvinfer1::DynamicPluginTensorDesc* in,
    int nbInputs,
    const nvinfer1::DynamicPluginTensorDesc* out,
    int nbOutputs) noexcept {
    
    // 保存输入维度信息
    mInputDims = in[0].desc.dims;
}

// 获取工作空间大小
size_t MultiplyByTwoPlugin::getWorkspaceSize(
    const nvinfer1::PluginTensorDesc* inputs,
    int nbInputs,
    const nvinfer1::PluginTensorDesc* outputs,
    int nbOutputs) const noexcept {
    
    return 0;
}

// 执行插件
int MultiplyByTwoPlugin::enqueue(
    const nvinfer1::PluginTensorDesc* inputDesc,
    const nvinfer1::PluginTensorDesc* outputDesc,
    const void* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept {
    
    // 获取输入大小
    size_t size = 1;
    for (int i = 0; i < inputDesc[0].dims.nbDims; ++i) {
        size *= inputDesc[0].dims.d[i];
    }
    
    // 调用CUDA函数
    const float* d_input = static_cast<const float*>(inputs[0]);
    float* d_output = static_cast<float*>(outputs[0]);
    
    // 在指定流上执行CUDA核函数
    const int block_size = 256;
    const int grid_size = (size + block_size - 1) / block_size;
    
    multiply_by_two_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, size);
    
    return 0;
}

// 获取序列化大小
size_t MultiplyByTwoPlugin::getSerializationSize() const noexcept {
    return 0;
}

// 序列化插件
void MultiplyByTwoPlugin::serialize(void* buffer) const noexcept {
    // 无需序列化数据
}

// 创建插件实例
nvinfer1::IPluginV2DynamicExt* MultiplyByTwoPlugin::clone() const noexcept {
    auto* plugin = new MultiplyByTwoPlugin();
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

// 设置插件命名空间
void MultiplyByTwoPlugin::setPluginNamespace(const char* pluginNamespace) noexcept {
    mNamespace = pluginNamespace;
}

// 获取插件命名空间
const char* MultiplyByTwoPlugin::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

// 获取插件类型
const char* MultiplyByTwoPlugin::getPluginType() const noexcept {
    return PLUGIN_NAME;
}

// 获取插件版本
const char* MultiplyByTwoPlugin::getPluginVersion() const noexcept {
    return PLUGIN_VERSION;
}

// 销毁插件
void MultiplyByTwoPlugin::destroy() noexcept {
    delete this;
}

// 检查格式是否支持
bool MultiplyByTwoPlugin::supportsFormatCombination(
    int pos,
    const nvinfer1::PluginTensorDesc* inOut,
    int nbInputs,
    int nbOutputs) noexcept {
    
    // 只支持FP32格式
    return inOut[pos].type == nvinfer1::DataType::kFLOAT &&
           inOut[pos].format == nvinfer1::TensorFormat::kLINEAR;
}

// 获取输出数据类型
nvinfer1::DataType MultiplyByTwoPlugin::getOutputDataType(
    int index, 
    const nvinfer1::DataType* inputTypes, 
    int nbInputs) const noexcept {
    
    return inputTypes[0];
}

// 是否支持格式组合
bool MultiplyByTwoPlugin::isOutputBroadcastAcrossBatch(
    int outputIndex, 
    const bool* inputIsBroadcasted, 
    int nbInputs) const noexcept {
    
    return false;
}

// 输入是否跨批次广播
bool MultiplyByTwoPlugin::canBroadcastInputAcrossBatch(int inputIndex) const noexcept {
    return false;
}

// 附加序列化信息
void MultiplyByTwoPlugin::attachToContext(
    cudnnContext* cudnnContext,
    cublasContext* cublasContext,
    nvinfer1::IGpuAllocator* gpuAllocator) noexcept {
    
}

// 分离上下文
void MultiplyByTwoPlugin::detachFromContext() noexcept {}

// 初始化插件
void MultiplyByTwoPlugin::initialize() noexcept {}

// 终止插件
void MultiplyByTwoPlugin::terminate() noexcept {}

// 创建插件 creator
MultiplyByTwoPluginCreator::MultiplyByTwoPluginCreator() {
    mPluginAttributes.clear();
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

// 析构函数
MultiplyByTwoPluginCreator::~MultiplyByTwoPluginCreator() {}

// 获取插件名称
const char* MultiplyByTwoPluginCreator::getPluginName() const noexcept {
    return PLUGIN_NAME;
}

// 获取插件版本
const char* MultiplyByTwoPluginCreator::getPluginVersion() const noexcept {
    return PLUGIN_VERSION;
}

// 获取字段数量
const nvinfer1::PluginFieldCollection* MultiplyByTwoPluginCreator::getFieldNames() noexcept {
    return &mFC;
}

// 创建插件
nvinfer1::IPluginV2DynamicExt* MultiplyByTwoPluginCreator::createPlugin(
    const char* name, 
    const nvinfer1::PluginFieldCollection* fc) noexcept {
    
    MultiplyByTwoPlugin* plugin = new MultiplyByTwoPlugin();
    return plugin;
}

// 反序列化插件
nvinfer1::IPluginV2DynamicExt* MultiplyByTwoPluginCreator::deserializePlugin(
    const char* name, 
    const void* serialData, 
    size_t serialLength) noexcept {
    
    return new MultiplyByTwoPlugin();
}

// 注册插件
REGISTER_TENSORRT_PLUGIN(MultiplyByTwoPluginCreator);