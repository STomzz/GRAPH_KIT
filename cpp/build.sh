#!/bin/bash

# 构建CUDA多流演示项目

echo "Building CUDA Multi-Stream Demo..."

# 创建构建目录
mkdir -p build
cd build

# 运行CMake配置
echo "Running CMake configuration..."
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
    echo "Executable location: build/cuda_demo"
    
    # 检查可执行文件是否存在
    if [ -f "cuda_demo" ]; then
        echo "Build completed successfully."
        echo ""
        echo "To run the demo:"
        echo "  cd build"
        echo "  ./cuda_demo"
    else
        echo "Error: Executable not found!"
        exit 1
    fi
else
    echo "Build failed!"
    exit 1
fi