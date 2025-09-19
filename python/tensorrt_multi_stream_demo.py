#!/usr/bin/env python3

import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import os

# TensorRT Logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class TrtEngine:
    def __init__(self, engine_path):
        # 加载TensorRT引擎
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        # 创建执行上下文
        self.context = self.engine.create_execution_context()
        
        # 获取输入输出信息
        self.input_name = "input"
        self.output_name = "output"
        
        # 获取输入输出形状
        self.input_shape = self.engine.get_tensor_shape(self.input_name)
        self.output_shape = self.engine.get_tensor_shape(self.output_name)
        
        print(f"Input shape: {self.input_shape}")
        print(f"Output shape: {self.output_shape}")
        
        # 计算输入输出大小
        self.input_size = trt.volume(self.input_shape) * np.dtype(np.float32).itemsize
        self.output_size = trt.volume(self.output_shape) * np.dtype(np.float32).itemsize
        
        # 分配GPU内存
        self.d_input = cuda.mem_alloc(self.input_size)
        self.d_output = cuda.mem_alloc(self.output_size)
        
        # 分配页锁定内存（用于高效的数据传输）
        self.h_input = cuda.pagelocked_empty(trt.volume(self.input_shape), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(trt.volume(self.output_shape), dtype=np.float32)
        
        print(f"Allocated GPU memory: input {self.input_size} bytes, output {self.output_size} bytes")

    def run_inference(self, input_data):
        # 创建CUDA流
        compute_stream = cuda.Stream()  # 计算流
        memcpy_stream = cuda.Stream()   # 数据拷贝流
        
        print("Created CUDA streams for multi-stream execution")
        
        # 将输入数据复制到页锁定内存
        self.h_input[:] = input_data.flatten()
        
        # 1. 使用拷贝流将数据从主机搬运到设备
        print("1. Copying input data to GPU using memcpy stream...")
        cuda.memcpy_htod_async(self.d_input, self.h_input, memcpy_stream)
        
        # 2. 在计算流上执行推理
        print("2. Running inference on compute stream...")
        self.context.set_tensor_address(self.input_name, int(self.d_input))
        self.context.set_tensor_address(self.output_name, int(self.d_output))
        
        # 执行推理
        self.context.execute_async_v3(stream_handle=compute_stream.handle)
        
        # 3. 使用拷贝流将数据从设备搬运回主机
        print("3. Copying output data to CPU using memcpy stream...")
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, memcpy_stream)
        
        # 同步拷贝流
        memcpy_stream.synchronize()
        
        print("Inference completed with multi-stream execution")
        
        # 返回输出数据
        return self.h_output.copy()

def custom_multiply_by_two(input_data):
    """
    自定义实现：将所有元素乘以2
    这是一个简单的CPU实现，实际应用中可以在CUDA中实现
    """
    print("Applying custom multiply by two operation...")
    return input_data * 2.0

def main():
    # 检查引擎文件是否存在
    engine_path = "/home/tom/codes/cpp/demo1_graph/engine/simple_cnn.engine"
    if not os.path.exists(engine_path):
        print(f"Error: Engine file not found at {engine_path}")
        print("Please run 'trtexec --onnx=/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx --saveEngine=/home/tom/codes/cpp/demo1_graph/engine/simple_cnn.engine' first")
        return
    
    print("TensorRT Multi-Stream Demo with Custom CUDA Operator")
    print("=" * 50)
    
    # 初始化TensorRT引擎
    try:
        engine = TrtEngine(engine_path)
    except Exception as e:
        print(f"Failed to initialize TensorRT engine: {e}")
        return
    
    # 生成示例输入数据
    input_data = np.random.rand(*engine.input_shape).astype(np.float32)
    print(f"Generated input data with shape {input_data.shape}")
    
    # 运行推理
    try:
        output_data = engine.run_inference(input_data)
        print(f"Inference result shape: {output_data.shape}")
        print(f"First 5 output values: {output_data[:5]}")
        
        # 应用自定义算子（模拟在两个子图之间插入）
        processed_output = custom_multiply_by_two(output_data)
        print(f"Processed output (after multiply by two): {processed_output[:5]}")
        
    except Exception as e:
        print(f"Error during inference: {e}")
        return
    
    print("\nDemo completed successfully!")
    print("This demo showed:")
    print("1. TensorRT engine execution")
    print("2. Multi-stream technique (separate streams for computation and memory transfer)")
    print("3. Custom operator implementation (multiply by two)")

if __name__ == "__main__":
    main()