cmake_minimum_required(VERSION 3.10)
project(TensorRTInferenceTests)

# Set C++ standard
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)

# Find TensorRT
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES include)
    
find_library(TENSORRT_LIBRARY_INFER nvinfer
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES lib lib64 lib/x64)

find_library(TENSORRT_LIBRARY_ONNXPARSER nvonnxparser
    HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
    PATH_SUFFIXES lib lib64 lib/x64)

# Check if TensorRT is found
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY_INFER)
    message(FATAL_ERROR "TensorRT not found. Please set TENSORRT_ROOT environment variable.")
endif()

# Include directories
include_directories(${TENSORRT_INCLUDE_DIR})
include_directories(${CUDA_INCLUDE_DIRS})

# Create executables
add_executable(test_model1 test_model1.cpp)
add_executable(test_model2 test_model2.cpp)
add_executable(test_model3 test_model3.cpp)

# Link libraries
target_link_libraries(test_model1 ${TENSORRT_LIBRARY_INFER} ${CUDA_LIBRARIES})
target_link_libraries(test_model2 ${TENSORRT_LIBRARY_INFER} ${CUDA_LIBRARIES})
target_link_libraries(test_model3 ${TENSORRT_LIBRARY_INFER} ${CUDA_LIBRARIES})

# Compiler flags
target_compile_definitions(test_model1 PRIVATE TENSORRT_BUILD_LIB)
target_compile_definitions(test_model2 PRIVATE TENSORRT_BUILD_LIB)
target_compile_definitions(test_model3 PRIVATE TENSORRT_BUILD_LIB)