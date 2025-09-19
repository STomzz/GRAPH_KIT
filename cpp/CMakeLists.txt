cmake_minimum_required(VERSION 3.10)
project(CudaMultiStreamDemo)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置CUDA架构
set(CMAKE_CUDA_ARCHITECTURES 89)

# 启用CUDA语言
enable_language(CUDA)

# ==========CUDA=========
find_package(CUDA REQUIRED)
if(CUDA_FOUND)
    message(STATUS "Found CUDA ${CUDA_VERSION}")
    message(STATUS "CUDA_LIBRARIES: ${CUDA_LIBRARIES}")
else()
    message(FATAL_ERROR "CUDA not found")
endif()
# CUDA包含目录
include_directories(${CUDA_INCLUDE_DIRS})

#===============TensorRT===============
include_directories(/home/tom/TensorRT-10.4.0.26/include/)
link_directories(/home/tom/TensorRT-10.4.0.26/lib/)


# 创建可执行文件
add_executable(cuda_demo
    standalone_demo.cu
)

# 链接CUDA库
target_link_libraries(cuda_demo
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
)

# 设置构建类型为Release（如果未指定）
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()