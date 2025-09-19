cmake_minimum_required(VERSION 3.10)
project(TensorRTMultiStreamDemo)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置CUDA架构
set(CMAKE_CUDA_ARCHITECTURES 75)

# 启用CUDA语言
enable_language(CUDA)

# 查找TensorRT
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES include)
    
find_library(TENSORRT_INFER_LIB nvinfer
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES lib lib64 lib/x64)
    
find_library(TENSORRT_ONNXPARSER_LIB nvonnxparser
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES lib lib64 lib/x64)

# 查找CUDA
find_package(CUDA REQUIRED)

# 包含目录
include_directories(${TENSORRT_INCLUDE_DIR})
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 创建可执行文件
add_executable(tensorrt_demo
    cpp/main.cpp
    cpp/multiply_by_two.cu
    cpp/multiply_plugin.cpp
)

# 链接库
target_link_libraries(tensorrt_demo
    ${TENSORRT_INFER_LIB}
    ${TENSORRT_ONNXPARSER_LIB}
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
)

# 设置属性
set_property(TARGET tensorrt_demo PROPERTY CUDA_SEPARABLE_COMPILATION ON)