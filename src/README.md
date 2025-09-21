# 多流协同处理架构说明

本项目实现了一个基于CUDA的多流协同处理架构，包含三个独立的处理流：运输流、前处理流和推理流。这种设计充分利用了GPU的并行处理能力，实现了流水线式的高效数据处理。

## 架构概述

```
Host端数据 → [运输流] → Device端原始数据 → [前处理流] → 预处理数据 → [推理流] → 模型推理结果
               ↓              ↓                ↓              ↓              ↓
            批次1        批次1处理       批次1完成      批次1推理      推理结果
            批次2        批次2处理       批次2完成      批次2推理
            批次3        批次3处理       批次3完成      批次3推理
            批次4        批次4处理       批次4完成      批次4推理
```

## 1. 运输流 (Transport Stream)

### 功能
运输流负责将数据从主机(Host)内存分批传输到设备(Device)内存，实现流水线式的传输处理。

### 实现细节
- 将数据分成多个批次（当前实现为4个批次）
- 使用`cudaMemcpyAsync`进行异步内存拷贝
- 每个批次传输完成后通过CUDA事件通知前处理流
- 支持批次间的流水线并行处理

### 代码示例
```cpp
// 批量处理流水线
for (int batch = 0; batch < modelCtx.numBatches; batch++) {
    size_t batchOffset = batch * modelCtx.batchSize;
    size_t currentBatchSize = (batch == modelCtx.numBatches - 1) ? 
                              (modelCtx.inputSize - batchOffset) : modelCtx.batchSize;

    // 运输阶段 - 使用运输流将批次数据从主机拷贝到设备
    CHECK_CUDA(cudaMemcpyAsync(
        (char*)modelCtx.d_input + batchOffset,
        modelCtx.h_input + batchOffset / sizeof(float),
        currentBatchSize,
        cudaMemcpyHostToDevice,
        modelCtx.transportStream));

    // 记录事件以通知前处理流该批次传输完成
    CHECK_CUDA(cudaEventRecord(modelCtx.transportEvents[batch], modelCtx.transportStream));
}
```

## 2. 前处理流 (Preprocess Stream)

### 功能
前处理流对接收到的原始数据进行预处理操作，当前实现为将所有数据元素乘以0.8。前处理流与运输流形成流水线并行处理。

### 实现细节
- 使用CUDA事件等待相应批次的运输完成
- 使用自定义CUDA内核函数`preprocessKernel`进行并行处理
- 每个批次处理完成后通过CUDA事件通知推理流
- 支持与运输流的流水线并行执行

### CUDA内核实现
```cpp
__global__ void preprocessKernel(const float* input, float* output, size_t size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * 0.8f;  // 将每个元素乘以0.8
    }
}
```

### 代码示例
```cpp
// 前处理阶段 - 等待运输完成并处理批次数据
for (int batch = 0; batch < modelCtx.numBatches; batch++) {
    size_t batchOffset = batch * modelCtx.batchSize;
    size_t currentBatchSize = (batch == modelCtx.numBatches - 1) ? 
                              (modelCtx.inputSize - batchOffset) : modelCtx.batchSize;

    // 等待该批次运输完成
    CHECK_CUDA(cudaStreamWaitEvent(modelCtx.preprocessStream, modelCtx.transportEvents[batch], 0));

    // 启动前处理内核处理该批次数据
    int blockSize = 256;
    int numElements = currentBatchSize / sizeof(float);
    int numBlocks = (numElements + blockSize - 1) / blockSize;
    
    preprocessKernel<<<numBlocks, blockSize, 0, modelCtx.preprocessStream>>>(
        (float*)modelCtx.d_input + batchOffset / sizeof(float),
        (float*)modelCtx.d_preprocessed_input + batchOffset / sizeof(float),
        numElements);

    // 记录事件以通知推理流该批次处理完成
    CHECK_CUDA(cudaEventRecord(modelCtx.preprocessEvents[batch], modelCtx.preprocessStream));
}
```

## 3. 推理流 (Inference Stream)

### 功能
推理流负责执行深度学习模型的推理操作，使用CUDA Graph技术优化推理性能。

### 架构组成

#### 3.1 CUDA Graph技术
CUDA Graph是一种优化技术，通过捕获和重放CUDA操作序列来减少CPU开销：
- **图捕获阶段**：记录CUDA操作序列
- **图实例化阶段**：创建可执行的图实例
- **图执行阶段**：高效重放操作序列

#### 3.2 推理流程
1. **Warmup阶段**：
   - 执行多次推理以"预热"GPU
   - 捕获推理操作序列构建CUDA Graph
   - 创建可重用的图执行实例

2. **推理执行阶段**：
   - 等待所有批次前处理完成后启动推理
   - 使用`cudaGraphLaunch`启动已优化的CUDA Graph
   - 异步执行模型推理
   - 将推理结果从设备内存拷贝回主机内存

### 代码实现

#### 等待所有批次处理完成
```cpp
// 等待所有批次前处理完成
for (int batch = 0; batch < modelCtx.numBatches; batch++) {
    CHECK_CUDA(cudaEventSynchronize(modelCtx.preprocessEvents[batch]));
}
```

#### Warmup和CUDA Graph构建
```cpp
// 捕获CUDA Graph
cudaGraph_t graph;
CHECK_CUDA(cudaStreamBeginCapture(modelCtx.inferenceStream, 
                                  cudaStreamCaptureModeGlobal));

// 在捕获的图中执行推理
modelCtx.context->setTensorAddress(modelCtx.inputName, 
                                   modelCtx.d_preprocessed_input);
modelCtx.context->setTensorAddress(modelCtx.outputName, 
                                   modelCtx.d_output);
bool status = modelCtx.context->enqueueV3(modelCtx.inferenceStream);

CHECK_CUDA(cudaStreamEndCapture(modelCtx.inferenceStream, &graph));
CHECK_CUDA(cudaGraphInstantiate(&modelCtx.graphExec, graph, NULL, NULL, 0));
```

#### 推理执行
```cpp
// 使用CUDA Graph执行推理
CHECK_CUDA(cudaGraphLaunch(modelCtx.graphExec, modelCtx.inferenceStream));

// 异步拷贝输出数据回主机
CHECK_CUDA(cudaMemcpyAsync(modelCtx.h_output, modelCtx.d_output, 
                          modelCtx.outputSize, cudaMemcpyDeviceToHost, 
                          modelCtx.inferenceStream));
CHECK_CUDA(cudaStreamSynchronize(modelCtx.inferenceStream));
```

## 流间协同工作

三个流通过以下方式协同工作，形成真正的流水线并行处理：

1. **流水线执行**：
   ```
   批次1: 运输 → 前处理 → 推理
   批次2: 运输 → 前处理 → 推理
   批次3: 运输 → 前处理 → 推理
   批次4: 运输 → 前处理 → 推理
   ```

2. **数据流**：
   ```
   Host内存 → (运输流) → Device原始数据 → (前处理流) → Device预处理数据 → (推理流) → 推理结果
      ↓           ↓            ↓              ↓              ↓           ↓
   批次1传输   批次1处理    批次1完成      批次1推理      批次1结果
   批次2传输   批次2处理    批次2完成      批次2推理      批次2结果
   批次3传输   批次3处理    批次3完成      批次3推理      批次3结果
   批次4传输   批次4处理    批次4完成      批次4推理      批次4结果
   ```

3. **事件同步**：
   - 使用CUDA事件实现批次间的精确同步
   - 前处理流等待运输流完成相应批次
   - 推理流等待所有批次前处理完成后执行

## 性能优势

1. **流水线并行**：运输流和前处理流可以并行处理不同批次的数据
2. **异步操作**：使用异步内存拷贝和流执行，减少CPU等待时间
3. **CUDA Graph优化**：通过图技术减少推理时的CPU开销
4. **事件同步**：精确控制批次间的依赖关系，最大化并行度
5. **内存优化**：预分配设备内存，避免重复内存分配开销

## 使用方法

运行程序后，根据提示输入相应命令：
- 输入`1`：执行模型1的推理流程
- 输入`2`：执行模型2的推理流程
- 输入`3`：执行模型3的推理流程
- 输入`q`：退出程序