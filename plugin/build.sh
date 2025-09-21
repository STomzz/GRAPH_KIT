#!/bin/bash

# Build script for preprocess plugin

# Check if a source file is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <source_file>"
    echo "Example: $0 preprocess_kernel.cu"
    exit 1
fi

# Get the source file name
SOURCE_FILE=$1

# Check if the source file exists
if [ ! -f "$SOURCE_FILE" ]; then
    echo "Error: Source file '$SOURCE_FILE' not found!"
    exit 1
fi

# Get the base name without extension for the executable name
PLUGIN_NAME=$(basename "$SOURCE_FILE" .cu)

# Output directory
OUTPUT_DIR="."

# Full path for output
OUTPUT_PATH="$OUTPUT_DIR/lib${PLUGIN_NAME}.so"

# TensorRT paths
TENSORRT_ROOT="/home/tom/TensorRT-10.4.0.26"
CUDA_ROOT="/usr/local/cuda-12.5"

# Use nvcc for compilation
NVCC=nvcc
NVCCFLAGS="-std=c++14 -O3 -DNDEBUG --shared -Xcompiler -fPIC"
INCLUDES="-I${TENSORRT_ROOT}/include -I${CUDA_ROOT}/include"
LIBRARIES="-L${TENSORRT_ROOT}/lib -L${CUDA_ROOT}/lib64 -lnvinfer -lnvinfer_plugin -lcudart"

# Compile the source file
echo "Compiling $SOURCE_FILE with nvcc..."
echo "Using includes: $INCLUDES"
echo "Using libraries: $LIBRARIES"
$NVCC $NVCCFLAGS $INCLUDES $LIBRARIES "$SOURCE_FILE" -o "$OUTPUT_PATH"

# Check if compilation was successful
if [ $? -eq 0 ]; then
    echo "Compilation successful! Plugin created: $OUTPUT_PATH"
else
    echo "Compilation failed!"
    exit 1
fi