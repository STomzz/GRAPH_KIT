# ONNX图分割与TensorRT多流优化完整解决方案

本项目提供了一个完整的深度学习模型优化解决方案，包括ONNX模型导出、图分割、自定义CUDA算子实现以及TensorRT多流优化技术。项目采用模块化设计，包含Python和C++/CUDA两个主要部分。

## 项目概述

本项目旨在演示如何对深度学习模型进行优化，以提高推理性能。主要技术包括：
- ONNX模型格式转换与图分割
- 自定义CUDA算子开发
- TensorRT推理引擎优化
- CUDA多流并行计算技术

## 项目结构

```
/home/tom/codes/cpp/demo1_graph/
├── python/                    # Python实现部分
│   ├── simple_cnn.py          # 多层卷积神经网络定义与ONNX导出
│   ├── graph_partition.py     # ONNX模型图分割实现
│   ├── onnx_standard_split.py # 使用ONNX标准库的图分割方法
│   ├── onnx_surgeon_example.py# 使用onnx-surgeon库的图分割示例
│   ├── demo_partition.py      # 图分割与自定义节点演示
│   ├── tensorrt_multi_stream_demo.py    # TensorRT多流技术Python演示
│   ├── tensorrt_cuda_operator_demo.py   # 包含CUDA自定义算子的TensorRT演示
│   └── custom_node_impl.py    # 自定义中间节点实现示例
├── onnx/                      # ONNX模型文件
│   ├── simple_cnn.onnx        # 完整的CNN模型
│   ├── first_subgraph.onnx    # 第一个子图（前两层卷积）
│   ├── second_subgraph.onnx   # 第二个子图（第三层卷积+全连接）
│   ├── first_subgraph_standard.onnx  # 标准方法分割的第一子图
│   └── second_subgraph_standard.onnx # 标准方法分割的第二子图
├── engine/                    # TensorRT引擎文件
│   └── simple_cnn.engine      # TensorRT优化后的推理引擎
├── cpp/                       # C++/CUDA实现部分
│   ├── standalone_demo.cu     # 独立的CUDA多流演示程序
│   ├── multiply_by_two.cu     # CUDA算子实现文件
│   ├── multiply_by_two.cuh    # CUDA算子头文件
│   ├── cuda_demo.cpp          # C++ CUDA演示程序
│   ├── multiply_plugin.cpp    # TensorRT插件实现
│   ├── multiply_plugin.h      # TensorRT插件头文件
│   ├── CMakeLists.txt         # CMake构建配置
│   └── build.sh               # 自动化构建脚本
├── build.sh                   # 项目根目录构建脚本
└── README.md                  # 项目说明文档
```

## 核心功能模块详解

### 1. Python部分 - 模型定义与图分割

#### 1.1 模型定义与导出 (`python/simple_cnn.py`)
- 定义了一个包含三层卷积层的简单CNN模型
- 使用PyTorch实现模型结构
- 将训练好的模型导出为ONNX格式
- 导出的模型保存在 `onnx/simple_cnn.onnx`

#### 1.2 图分割实现 (`python/graph_partition.py`)
- 将完整ONNX模型分割为两个子图
- 分割点位于第二层卷积后
- 第一个子图包含前两层卷积层
- 第二个子图包含第三层卷积层和全连接层
- 生成的子图保存在 `onnx/` 目录下

#### 1.3 多种分割方法实现
- `python/onnx_standard_split.py`: 使用ONNX标准库进行图分割
- `python/onnx_surgeon_example.py`: 使用onnx-surgeon库的图分割示例

#### 1.4 演示程序
- `python/demo_partition.py`: 演示图分割效果和自定义节点处理
- `python/tensorrt_multi_stream_demo.py`: TensorRT多流技术演示
- `python/tensorrt_cuda_operator_demo.py`: 包含CUDA自定义算子的完整演示

### 2. ONNX模型文件

#### 2.1 完整模型
- `onnx/simple_cnn.onnx`: 完整的CNN模型，包含三层卷积和全连接层

#### 2.2 分割后的子图
- `onnx/first_subgraph.onnx`: 包含前两层卷积的子图
- `onnx/second_subgraph.onnx`: 包含第三层卷积和全连接层的子图
- `onnx/first_subgraph_standard.onnx` 和 `onnx/second_subgraph_standard.onnx`: 使用标准方法分割的子图

### 3. TensorRT引擎文件

#### 3.1 优化后的推理引擎
- `engine/simple_cnn.engine`: 使用TensorRT优化后的推理引擎文件
- 通过trtexec工具从ONNX模型转换而来
- 包含针对特定硬件的优化

### 4. C++/CUDA部分 - 高性能计算

#### 4.1 CUDA多流演示 (`cpp/standalone_demo.cu`)
- 实现了一个独立的CUDA程序
- 演示CUDA多流技术的使用方法
- 包含自定义CUDA核函数 `multiply_by_two_kernel`
- 使用两个CUDA流实现并行数据传输和计算

#### 4.2 CUDA算子实现
- `cpp/multiply_by_two.cu`: CUDA核函数实现，将数组元素乘以2
- `cpp/multiply_by_two.cuh`: CUDA头文件，声明核函数接口

#### 4.3 TensorRT插件
- `cpp/multiply_plugin.cpp`: TensorRT插件实现，包装CUDA算子
- `cpp/multiply_plugin.h`: TensorRT插件头文件

#### 4.4 构建系统
- `cpp/CMakeLists.txt`: CMake构建配置文件
- `cpp/build.sh`: C++部分自动化构建脚本

## 技术特点

### 1. ONNX图分割技术
- 支持多种图分割方法
- 可在任意节点处分割模型
- 保持分割后子图的正确性

### 2. 自定义CUDA算子
- 实现高性能的自定义计算操作
- 可插入到模型的任意位置
- 支持TensorRT插件集成

### 3. TensorRT优化
- 利用TensorRT进行模型优化
- 生成针对特定硬件的高性能推理引擎
- 支持FP32/FP16等多种精度

### 4. CUDA多流技术
- 实现数据传输与计算的并行化
- 提高GPU利用率
- 减少整体推理时间

## 使用方法

### 完整项目构建（推荐）
```bash
# 构建整个项目（Python和C++部分）
./build.sh
```

### Python部分单独使用
```bash
# 1. 创建并导出模型
cd python
python simple_cnn.py

# 2. 图分割
python graph_partition.py

# 3. 运行演示
python tensorrt_multi_stream_demo.py
python tensorrt_cuda_operator_demo.py
```

### C++/CUDA部分单独构建
```bash
# 1. 构建C++部分
cd cpp
./build.sh

# 2. 运行演示
cd build
./cuda_demo
```

## 性能优化效果

通过本项目的优化技术，可以实现以下性能提升：
1. **模型分割**: 允许在不同设备上并行执行模型的不同部分
2. **TensorRT优化**: 通过层融合、精度优化等技术提升推理速度
3. **CUDA多流**: 实现数据传输与计算的重叠，提高GPU利用率
4. **自定义算子**: 针对特定计算模式优化，提供更高的计算效率

## 应用场景

本项目的技术可以应用于以下场景：
1. **边缘计算**: 在资源受限的设备上部署深度学习模型
2. **实时推理**: 需要低延迟响应的应用场景
3. **大规模部署**: 需要高吞吐量的推理服务
4. **自定义硬件加速**: 针对特定硬件优化的计算操作

## 总结

本项目提供了一个完整的深度学习模型优化解决方案，涵盖了从模型定义、图分割、自定义算子开发到高性能推理的全过程。通过模块化的设计和详细的文档，用户可以轻松理解和使用各项技术，并根据自己的需求进行定制和扩展。