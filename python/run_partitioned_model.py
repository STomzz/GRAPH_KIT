import onnx
import onnxruntime as ort
import numpy as np

def custom_intermediate_node(input_tensor):
    """
    自定义实现中间节点的处理逻辑
    这里可以添加任何自定义操作
    """
    print("执行自定义中间节点处理...")
    # 示例：添加一个小的常量值
    # 这里可以是任何操作，例如：
    # 1. 特殊的激活函数
    # 2. 自定义的归一化操作
    # 3. 特殊的数据转换等
    output_tensor = input_tensor + 0.1
    print("自定义处理完成")
    return output_tensor

# 加载子图模型
first_model_path = "/home/tom/codes/cpp/demo1_graph/onnx/first_subgraph.onnx"
second_model_path = "/home/tom/codes/cpp/demo1_graph/onnx/second_subgraph.onnx"

# 创建推理会话
first_session = ort.InferenceSession(first_model_path)
second_session = ort.InferenceSession(second_model_path)

# 创建示例输入数据
input_data = np.random.rand(1, 3, 32, 32).astype(np.float32)
print(f"输入数据形状: {input_data.shape}")

# 运行第一个子图
print("\n运行第一个子图...")
first_output = first_session.run(None, {'input': input_data})
intermediate_result = first_output[0]
print(f"第一个子图输出形状: {intermediate_result.shape}")

# 应用自定义中间节点处理
print("\n应用自定义中间节点处理...")
processed_result = custom_intermediate_node(intermediate_result)
print(f"自定义处理后形状: {processed_result.shape}")

# 运行第二个子图
print("\n运行第二个子图...")
final_output = second_session.run(None, {'intermediate_input': processed_result})
final_result = final_output[0]
print(f"最终输出形状: {final_result.shape}")

print("\n图分割和自定义节点处理完成!")

# 验证完整模型的结果
print("\n验证完整模型结果...")
full_model_path = "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx"
full_session = ort.InferenceSession(full_model_path)
full_output = full_session.run(None, {'input': input_data})
full_result = full_output[0]

print(f"完整模型输出形状: {full_result.shape}")

# 注意：由于我们在中间添加了自定义处理（+0.1），
# 所以分割后的结果与完整模型的结果会有所不同
print("\n注意：由于在中间节点添加了自定义处理（+0.1），")
print("分割后的结果与完整模型的结果会有所不同。")