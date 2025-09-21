#include "preprocess_kernel.h"
#include <iostream>
#include <cuda_runtime.h>
#include <cassert>

// CUDA kernel for preprocessing (multiply by 0.8)
__global__ void preprocessKernel(const float* input, float* output, size_t size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * 0.8f;
    }
}

// Plugin implementation
PreprocessPlugin::PreprocessPlugin() : mType(nvinfer1::DataType::kFLOAT) {}

PreprocessPlugin::PreprocessPlugin(const void* data, size_t length) {
    const char* d = static_cast<const char*>(data);
    const char* a = d;
    mType = static_cast<nvinfer1::DataType>(*(const int*)d);
    d += sizeof(int);
    
    // Validate serialization size
    assert(d == a + length);
}

const char* PreprocessPlugin::getPluginType() const noexcept {
    return "PreprocessPlugin";
}

const char* PreprocessPlugin::getPluginVersion() const noexcept {
    return "1";
}

int PreprocessPlugin::getNbOutputs() const noexcept {
    return 1;
}

nvinfer1::DimsExprs PreprocessPlugin::getOutputDimensions(
    int outputIndex, 
    const nvinfer1::DimsExprs* inputs, 
    int nbInputs, 
    nvinfer1::IExprBuilder& exprBuilder) noexcept {
    return inputs[0];
}

nvinfer1::DataType PreprocessPlugin::getOutputDataType(
    int index, 
    const nvinfer1::DataType* inputTypes, 
    int nbInputs) const noexcept {
    return inputTypes[0];
}

bool PreprocessPlugin::supportsFormatCombination(
    int pos, 
    const nvinfer1::PluginTensorDesc* inOut, 
    int nbInputs, 
    int nbOutputs) noexcept {
    if (pos == 0) {
        // Input
        return (inOut[pos].type == nvinfer1::DataType::kFLOAT) && 
               (inOut[pos].format == nvinfer1::TensorFormat::kLINEAR);
    } else {
        // Output
        return (inOut[pos].type == inOut[0].type) && 
               (inOut[pos].format == inOut[0].format);
    }
}

void PreprocessPlugin::configurePlugin(
    const nvinfer1::DynamicPluginTensorDesc* in, 
    int nbInputs,
    const nvinfer1::DynamicPluginTensorDesc* out, 
    int nbOutputs) noexcept {
    mType = in[0].desc.type;
}

size_t PreprocessPlugin::getWorkspaceSize(
    const nvinfer1::PluginTensorDesc* inputs, 
    int nbInputs,
    const nvinfer1::PluginTensorDesc* outputs, 
    int nbOutputs) const noexcept {
    return 0;
}

int PreprocessPlugin::enqueue(
    const nvinfer1::PluginTensorDesc* inputDesc, 
    const nvinfer1::PluginTensorDesc* outputDesc,
    const void* const* inputs, 
    void* const* outputs, 
    void* workspace, 
    cudaStream_t stream) noexcept {
    // Get input size
    size_t size = 1;
    for (int i = 0; i < inputDesc[0].dims.nbDims; ++i) {
        size *= inputDesc[0].dims.d[i];
    }
    
    // Launch kernel
    const int blockSize = 256;
    const int gridSize = (size + blockSize - 1) / blockSize;
    
    preprocessKernel<<<gridSize, blockSize, 0, stream>>>(
        static_cast<const float*>(inputs[0]),
        static_cast<float*>(outputs[0]),
        size);
    
    return 0;
}

nvinfer1::IPluginV2DynamicExt* PreprocessPlugin::clone() const noexcept {
    PreprocessPlugin* plugin = new PreprocessPlugin();
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void PreprocessPlugin::destroy() noexcept {
    delete this;
}

size_t PreprocessPlugin::getSerializationSize() const noexcept {
    return sizeof(int); // for mType
}

void PreprocessPlugin::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    char* a = d;
    *(int*)d = static_cast<int>(mType);
    d += sizeof(int);
    
    // Validate serialization size
    assert(d == a + getSerializationSize());
}

void PreprocessPlugin::setPluginNamespace(const char* pluginNamespace) noexcept {
    mNamespace = pluginNamespace;
}

const char* PreprocessPlugin::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

// IPluginV2 methods that need to be implemented
int PreprocessPlugin::initialize() noexcept {
    return 0; // Success
}

void PreprocessPlugin::terminate() noexcept {
    // Nothing to do
}

// Plugin creator implementation
nvinfer1::PluginFieldCollection PreprocessPluginCreator::mFC{};
std::vector<nvinfer1::PluginField> PreprocessPluginCreator::mPluginAttributes;

PreprocessPluginCreator::PreprocessPluginCreator() {
    mFC.nbFields = 0;
    mFC.fields = nullptr;
}

const char* PreprocessPluginCreator::getPluginName() const noexcept {
    return "PreprocessPlugin";
}

const char* PreprocessPluginCreator::getPluginVersion() const noexcept {
    return "1";
}

const nvinfer1::PluginFieldCollection* PreprocessPluginCreator::getFieldNames() noexcept {
    return &mFC;
}

nvinfer1::IPluginV2DynamicExt* PreprocessPluginCreator::createPlugin(
    const char* name, 
    const nvinfer1::PluginFieldCollection* fc) noexcept {
    PreprocessPlugin* plugin = new PreprocessPlugin();
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

nvinfer1::IPluginV2DynamicExt* PreprocessPluginCreator::deserializePlugin(
    const char* name, 
    const void* serialData, 
    size_t serialLength) noexcept {
    PreprocessPlugin* plugin = new PreprocessPlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void PreprocessPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept {
    mNamespace = pluginNamespace;
}

const char* PreprocessPluginCreator::getPluginNamespace() const noexcept {
    return mNamespace.c_str();
}

// Export function to get the plugin creator
extern "C" nvinfer1::IPluginCreator* getPluginCreator() {
    static PreprocessPluginCreator creator;
    return &creator;
}