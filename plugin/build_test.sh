#!/bin/bash

# Test script for preprocess plugin

# TensorRT paths
TENSORRT_ROOT="/home/tom/TensorRT-10.4.0.26"
CUDA_ROOT="/usr/local/cuda-12.5"

# Use nvcc for compilation (to handle CUDA code)
NVCC=nvcc
NVCCFLAGS="-std=c++14 -O3 -DNDEBUG"
INCLUDES="-I${TENSORRT_ROOT}/include -I${CUDA_ROOT}/include -I."
LIBRARIES="-L${TENSORRT_ROOT}/lib -L${CUDA_ROOT}/lib64 -L. -lnvinfer -lnvinfer_plugin -lcudart -lpreprocess_kernel"

# Compile the test file
echo "Compiling test_preprocess_plugin.cpp..."
echo "Using includes: $INCLUDES"
echo "Using libraries: $LIBRARIES"
$NVCC $NVCCFLAGS $INCLUDES $LIBRARIES test_preprocess_plugin.cpp -o test_preprocess_plugin

# Check if compilation was successful
if [ $? -eq 0 ]; then
    echo "Compilation successful! Test executable created: test_preprocess_plugin"
    
    # Set library path and run the test
    echo "Running test..."
    export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH
    ./test_preprocess_plugin
else
    echo "Compilation failed!"
    exit 1
fi