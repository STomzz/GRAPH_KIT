#!/bin/bash

# Check if a source file is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <source_file>"
    echo "Example: $0 multi_stream_inference.cu"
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
EXECUTABLE_NAME=$(basename "$SOURCE_FILE" .cu)

# Output directory
OUTPUT_DIR="../bin"

# Create output directory if it doesn't exist
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Creating output directory: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

# Full path for executable
EXECUTABLE_PATH="$OUTPUT_DIR/$EXECUTABLE_NAME"

# TensorRT paths
TENSORRT_ROOT="/home/tom/TensorRT-10.4.0.26"
CUDA_ROOT="/usr/local/cuda-12.5"
PLUGIN_DIR="../plugin"

# Use nvcc for compilation
NVCC=nvcc
NVCCFLAGS="-std=c++14 -O3"
INCLUDES="-I${TENSORRT_ROOT}/include -I${CUDA_ROOT}/include -I${PLUGIN_DIR}"
LIBRARIES="-L${TENSORRT_ROOT}/lib -L${CUDA_ROOT}/lib64 -L${CUDA_ROOT}/targets/x86_64-linux/lib -L${PLUGIN_DIR} -lnvinfer -lnvinfer_plugin -lnvonnxparser -lcudart -lcublas -lcudnn -lpreprocess_kernel"

# Compile the source file
echo "Compiling $SOURCE_FILE with nvcc..."
echo "Using includes: $INCLUDES"
echo "Using libraries: $LIBRARIES"
$NVCC $NVCCFLAGS $INCLUDES $LIBRARIES "$SOURCE_FILE" -o "$EXECUTABLE_PATH"

# Check if compilation was successful
if [ $? -eq 0 ]; then
    echo "Compilation successful! Executable created: $EXECUTABLE_PATH"
else
    echo "Compilation failed!"
    exit 1
fi