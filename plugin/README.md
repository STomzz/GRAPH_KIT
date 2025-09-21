# Plugin Operator Build Process

This document details the complete process for building and testing the custom TensorRT plugin operator in this directory.

## Overview

The plugin directory contains all necessary files to build a custom TensorRT plugin:

- `preprocess_kernel.cu` - The CUDA kernel implementation and TensorRT plugin wrapper
- `preprocess_kernel.h` - Header file with plugin class definitions
- `build.sh` - Script to compile the plugin into a shared library
- `build_test.sh` - Script to compile and run the test executable
- `test_preprocess_plugin.cpp` - Test program for the plugin

## Prerequisites

Before building the plugin, ensure you have:

1. NVIDIA GPU with CUDA support
2. CUDA Toolkit installed (currently configured for CUDA 12.5)
3. TensorRT installed (currently configured for TensorRT 10.4.0.26)
4. Proper environment variables set for CUDA and TensorRT paths

The build scripts are currently configured with these paths:
- TensorRT: `/home/tom/TensorRT-10.4.0.26`
- CUDA: `/usr/local/cuda-12.5`

You may need to modify the build scripts if your installation paths differ.

## Build Process

### 1. Building the Plugin Library

To build the plugin shared library (.so file), run:

```bash
./build.sh preprocess_kernel.cu
```

This script performs the following steps:
1. Validates that the source file exists
2. Uses `nvcc` (NVIDIA CUDA Compiler) to compile the source
3. Creates a shared library (`libpreprocess_kernel.so`) with the following compilation flags:
   - `-std=c++14` - C++14 standard
   - `-O3` - Optimization level 3
   - `-DNDEBUG` - Disable debug assertions
   - `--shared` - Create a shared library
   - `-Xcompiler -fPIC` - Generate position-independent code
4. Links against TensorRT and CUDA libraries:
   - `-lnvinfer` - TensorRT inference library
   - `-lnvinfer_plugin` - TensorRT plugin library
   - `-lcudart` - CUDA runtime library

The resulting shared library can be used in TensorRT engines that require this custom plugin.

### 2. Building and Running Tests

To build and test the plugin, run:

```bash
./build_test.sh
```

This script performs the following steps:
1. Compiles `test_preprocess_plugin.cpp` using `nvcc`
2. Links against the plugin library (`libpreprocess_kernel.so`) and required dependencies
3. Runs the compiled test executable

The test program:
1. Creates an instance of the PreprocessPlugin
2. Allocates GPU memory for input and output tensors
3. Initializes test data (sequence of numbers 1-1000)
4. Executes the plugin on the GPU
5. Verifies that each input value is correctly multiplied by 0.8
6. Reports whether the test passed or failed

## Plugin Implementation Details

### Kernel Function

The core of the plugin is a simple CUDA kernel that multiplies each element of the input tensor by 0.8:

```cuda
__global__ void preprocessKernel(const float* input, float* output, size_t size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * 0.8f;
    }
}
```

### Plugin Class

The `PreprocessPlugin` class implements the `nvinfer1::IPluginV2DynamicExt` interface, which allows it to be used as a custom TensorRT plugin with dynamic shapes. Key methods include:

- `getOutputDimensions` - Returns the output tensor dimensions (same as input)
- `enqueue` - Executes the CUDA kernel on the GPU
- `clone` - Creates a copy of the plugin
- `serialize`/`deserialize` - Handle plugin serialization for engine saving/loading

### Plugin Creator

The `PreprocessPluginCreator` class implements the `nvinfer1::IPluginCreator` interface, which allows TensorRT to create instances of the plugin when parsing models that use it.

## Customization

To create a different custom plugin:

1. Modify the CUDA kernel function in `preprocess_kernel.cu` to implement your desired operation
2. Update the plugin class methods if your operation requires different input/output handling
3. Adjust the test program in `test_preprocess_plugin.cpp` to verify your new functionality
4. Update the build scripts if you change library dependencies or paths

## Troubleshooting

Common issues and solutions:

1. **Compilation errors**: Check that CUDA and TensorRT paths in the build scripts match your installation
2. **Runtime errors**: Ensure that `libpreprocess_kernel.so` is in your library path when running programs that use the plugin
3. **Test failures**: Verify that your kernel implementation matches the expected behavior in the test program

To add the plugin library to your library path:
```bash
export LD_LIBRARY_PATH=/path/to/plugin/directory:$LD_LIBRARY_PATH
```