#ifndef MULTIPLY_PLUGIN_H
#define MULTIPLY_PLUGIN_H

#include <NvInfer.h>
#include <string>
#include <vector>

class MultiplyByTwoPlugin : public nvinfer1::IPluginV2DynamicExt {
public:
    MultiplyByTwoPlugin();
    MultiplyByTwoPlugin(const void* data, size_t length);
    ~MultiplyByTwoPlugin() override;

    // IPluginV2DynamicExt 方法
    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, 
        const nvinfer1::DimsExprs* inputs, 
        int nbInputs, 
        nvinfer1::IExprBuilder& exprBuilder) noexcept override;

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

    // IPluginV2Ext 方法
    nvinfer1::DataType getOutputDataType(
        int index, 
        const nvinfer1::DataType* inputTypes, 
        int nbInputs) const noexcept override;

    // IPluginV2 方法
    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    int getNbOutputs() const noexcept override { return 1; }
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void destroy() noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;

private:
    std::string mNamespace;
    nvinfer1::Dims mInputDims;
};

class MultiplyByTwoPluginCreator : public nvinfer1::IPluginCreator {
public:
    MultiplyByTwoPluginCreator();
    ~MultiplyByTwoPluginCreator() override;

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

private:
    static nvinfer1::PluginFieldCollection mFC;
    static std::vector<nvinfer1::PluginField> mPluginAttributes;
};

#endif // MULTIPLY_PLUGIN_H