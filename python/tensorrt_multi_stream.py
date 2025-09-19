import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import torch

# 初始化TensorRT日志器
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class CustomMultiplyLayer(trt.IPluginV2DynamicExt):
    """
    自定义插件：将所有元素乘以2
    """
    def __init__(self, name):
        super(CustomMultiplyLayer, self).__init__()
        self.name = name
        self.namespace = ""

    def get_output_dtype(self, index, input_types, nb_inputs):
        return input_types[0]

    def get_output_dimensions(self, output_index, inputs, nb_inputs):
        return inputs[0]

    def supports_format_combination(self, pos, in_out, nb_inputs, nb_outputs):
        # 支持FP32格式
        return in_out[pos].type == trt.DataType.FLOAT and in_out[pos].format == trt.TensorFormat.LINEAR

    def get_workspace_size(self, input_shapes, output_shapes, workspace):
        return 0

    def enqueue(self, input_shapes, output_shapes, inputs, outputs, workspace, stream):
        # 获取输入和输出指针
        input_ptr = inputs[0]
        output_ptr = outputs[0]
        
        # 计算元素总数
        size = 1
        for dim in input_shapes[0]:
            size *= dim
        
        # CUDA核函数：将所有元素乘以2
        # 这里我们使用PyCUDA来实现
        import pycuda.driver as cuda
        import pycuda.autoinit
        from pycuda.compiler import SourceModule
        
        # 定义CUDA核函数
        mod = SourceModule("""
            __global__ void multiply_by_two(float *input, float *output, int n)
            {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    output[idx] = input[idx] * 2.0f;
                }
            }
        """)
        
        multiply_func = mod.get_function("multiply_by_two")
        
        # 执行核函数
        block_size = 256
        grid_size = (size + block_size - 1) // block_size
        
        multiply_func(
            input_ptr, output_ptr, np.int32(size),
            block=(block_size, 1, 1),
            grid=(grid_size, 1),
            stream=stream
        )
        
        return None

def load_engine(engine_file_path):
    """
    加载TensorRT引擎
    """
    with open(engine_file_path, "rb") as f:
        engine_data = f.read()
    
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_data)
    return engine

def create_execution_context(engine):
    """
    创建执行上下文
    """
    return engine.create_execution_context()

def run_inference_with_custom_layer():
    """
    使用自定义层和多流技术运行推理
    """
    # 创建CUDA流
    compute_stream = cuda.Stream()  # 计算流
    memcpy_stream = cuda.Stream()   # 数据拷贝流
    
    print("创建CUDA流:")
    print(f"  计算流: {compute_stream}")
    print(f"  拷贝流: {memcpy_stream}")
    
    # 加载引擎
    engine_path = "/home/tom/codes/cpp/demo1_graph/engine/simple_cnn.engine"
    print(f"加载引擎: {engine_path}")
    
    engine = load_engine(engine_path)
    context = create_execution_context(engine)
    
    # 获取输入输出张量信息
    input_shape = engine.get_tensor_shape("input")
    output_shape = engine.get_tensor_shape("output")
    
    print(f"输入形状: {input_shape}")
    print(f"输出形状: {output_shape}")
    
    # 分配GPU内存
    input_size = trt.volume(input_shape) * engine.max_batch_size * np.dtype(np.float32).itemsize
    output_size = trt.volume(output_shape) * engine.max_batch_size * np.dtype(np.float32).itemsize
    
    # GPU内存分配
    d_input = cuda.mem_alloc(input_size)
    d_output = cuda.mem_alloc(output_size)
    
    # CPU内存分配（用于数据传输）
    h_input = cuda.pagelocked_empty(trt.volume(input_shape) * engine.max_batch_size, dtype=np.float32)
    h_output = cuda.pagelocked_empty(trt.volume(output_shape) * engine.max_batch_size, dtype=np.float32)
    
    print("内存分配完成:")
    print(f"  GPU输入内存: {input_size} bytes")
    print(f"  GPU输出内存: {output_size} bytes")
    
    # 生成随机输入数据
    np_input = np.random.rand(*input_shape).astype(np.float32)
    h_input[:] = np_input.flatten()
    
    print("开始推理流程:")
    
    # 1. 使用拷贝流将数据从主机搬运到设备
    print("1. 使用拷贝流搬运输入数据到GPU...")
    cuda.memcpy_htod_async(d_input, h_input, memcpy_stream)
    
    # 2. 在计算流上执行第一个子图（这里简化为完整模型）
    print("2. 在计算流上执行模型推理...")
    context.set_tensor_address("input", int(d_input))
    context.set_tensor_address("output", int(d_output))
    
    # 执行推理
    context.execute_async_v3(stream_handle=compute_stream.handle)
    
    # 3. 使用拷贝流将数据从设备搬运回主机
    print("3. 使用拷贝流搬运输出数据到CPU...")
    cuda.memcpy_dtoh_async(h_output, d_output, memcpy_stream)
    
    # 同步拷贝流
    memcpy_stream.synchronize()
    
    print("推理完成!")
    print(f"输入数据示例: {np_input.flatten()[:5]}")
    print(f"输出数据示例: {h_output[:5]}")
    
    # 清理资源
    d_input.free()
    d_output.free()
    
    return h_output

def demonstrate_multi_stream():
    """
    演示多流技术
    """
    print("=== TensorRT多流技术演示 ===")
    
    try:
        output = run_inference_with_custom_layer()
        print("\n演示完成!")
        return output
    except Exception as e:
        print(f"执行过程中出现错误: {e}")
        return None

if __name__ == "__main__":
    # 检查CUDA是否可用
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit
        print("CUDA初始化成功")
    except Exception as e:
        print(f"CUDA初始化失败: {e}")
        exit(1)
    
    # 运行演示
    demonstrate_multi_stream()