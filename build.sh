#!/bin/bash

# 构建整个项目（Python和C++部分）

echo "Building the complete project..."
echo "==============================="

# 构建Python部分（确保ONNX模型已生成）
echo "1. Building Python part..."
cd /home/tom/codes/cpp/demo1_graph/python

# 检查ONNX模型是否存在，如果不存在则生成
if [ ! -f "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx" ]; then
    echo "Generating ONNX model..."
    python simple_cnn.py
else
    echo "ONNX model already exists"
fi

# 构建C++部分
echo "2. Building C++ part..."
cd /home/tom/codes/cpp/demo1_graph/cpp

# 清理旧的构建目录
if [ -d "build" ]; then
    echo "Cleaning previous build..."
    rm -rf build
fi

# 运行CMake配置
echo "Running CMake configuration..."
mkdir -p build
cd build
cmake ..

# 检查CMake是否成功
if [ $? -ne 0 ]; then
    echo "CMake configuration failed!"
    exit 1
fi

# 编译项目
echo "Compiling project..."
make -j$(nproc)

# 检查编译是否成功
if [ $? -eq 0 ]; then
    echo "Build successful!"
    echo "Executable location: /home/tom/codes/cpp/demo1_graph/cpp/build/cuda_demo"
    
    # 检查可执行文件是否存在
    if [ -f "cuda_demo" ]; then
        echo "C++ build completed successfully."
        echo ""
        echo "To run the C++ demo:"
        echo "  cd /home/tom/codes/cpp/demo1_graph/cpp/build"
        echo "  ./cuda_demo"
        echo ""
        echo "To run the Python demos:"
        echo "  cd /home/tom/codes/cpp/demo1_graph/python"
        echo "  python tensorrt_multi_stream_demo.py"
        echo "  python tensorrt_cuda_operator_demo.py"
    else
        echo "Error: Executable not found!"
        exit 1
    fi
else
    echo "C++ build failed!"
    exit 1
fi

echo ""
echo "Project build completed successfully!"