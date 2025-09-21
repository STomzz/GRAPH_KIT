#ifndef PREPROCESS_KERNEL_H
#define PREPROCESS_KERNEL_H

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <cassert>

// CUDA kernel for preprocessing (multiply by 0.8)
__global__ void preprocessKernel(const float* input, float* output, size_t size);

// Plugin class for preprocessing
class PreprocessPlugin : public nvinfer1::IPluginV2DynamicExt {
public:
    PreprocessPlugin();
    PreprocessPlugin(const void* data, size_t length);
    
    // IPluginV2 methods
    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    int getNbOutputs() const noexcept override;
    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, 
        const nvinfer1::DimsExprs* inputs, 
        int nbInputs, 
        nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    nvinfer1::DataType getOutputDataType(
        int index, 
        const nvinfer1::DataType* inputTypes, 
        int nbInputs) const noexcept override;
    bool supportsFormatCombination(
        int pos, 
        const nvinfer1::PluginTensorDesc* inOut, 
        int nbInputs, 
        int nbOutputs) noexcept override;
    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in, 
        int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out, 
        int nbOutputs) noexcept override;
    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, 
        int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, 
        int nbOutputs) const noexcept override;
    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc, 
        const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs, 
        void* const* outputs, 
        void* workspace, 
        cudaStream_t stream) noexcept override;
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;
    void destroy() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;
    
    // IPluginV2 methods that need to be implemented
    int initialize() noexcept override;
    void terminate() noexcept override;

private:
    std::string mNamespace;
    nvinfer1::DataType mType;
};

// Plugin creator class
class PreprocessPluginCreator : public nvinfer1::IPluginCreator {
public:
    PreprocessPluginCreator();
    
    const char* getPluginName() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override;
    nvinfer1::IPluginV2DynamicExt* createPlugin(
        const char* name, 
        const nvinfer1::PluginFieldCollection* fc) noexcept override;
    nvinfer1::IPluginV2DynamicExt* deserializePlugin(
        const char* name, 
        const void* serialData, 
        size_t serialLength) noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    static nvinfer1::PluginFieldCollection mFC;
    static std::vector<nvinfer1::PluginField> mPluginAttributes;
    std::string mNamespace;
};

// Register the plugin creator
REGISTER_TENSORRT_PLUGIN(PreprocessPluginCreator);

#endif // PREPROCESS_KERNEL_H