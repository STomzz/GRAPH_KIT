import onnx
from onnx import helper, checker, TensorProto
import numpy as np

# 加载ONNX模型
model_path = "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx"
model = onnx.load(model_path)

# 检查模型
checker.check_model(model)
print("模型检查通过")

# 打印模型结构
print("\n模型结构:")
print(f"输入: {[inp.name for inp in model.graph.input]}")
print(f"输出: {[out.name for out in model.graph.output]}")
print(f"节点数量: {len(model.graph.node)}")

# 打印所有节点
print("\n所有节点:")
for i, node in enumerate(model.graph.node):
    print(f"{i}: {node.op_type} - {node.name}")

# 图分割示例：将模型分割为两个子图
# 假设我们想要在第二个卷积层后分割模型（节点索引为3，即conv2后的Relu）
split_point = 3

# 第一个子图：从输入到分割点
first_subgraph_nodes = model.graph.node[:split_point+1]
# 第二个子图：从分割点后到输出
second_subgraph_nodes = model.graph.node[split_point+1:]

print(f"\n在节点 {split_point} 后分割模型:")
print(f"第一个子图节点数: {len(first_subgraph_nodes)}")
print(f"第二个子图节点数: {len(second_subgraph_nodes)}")

# 获取分割点后的输出张量信息
# 我们需要找到分割点后第一个节点的输入来确定中间输出的形状
intermediate_node_input = second_subgraph_nodes[0].input[0]

# 查找中间输出的形状信息
intermediate_shape = None
for info in model.graph.value_info:
    if info.name == intermediate_node_input:
        intermediate_shape = [dim.dim_value for dim in info.type.tensor_type.shape.dim]
        break

# 如果在value_info中找不到，尝试从初始化器中查找
if intermediate_shape is None:
    for init in model.graph.initializer:
        if init.name == intermediate_node_input:
            intermediate_shape = list(init.dims)
            break

# 如果仍然找不到，使用默认形状
if intermediate_shape is None:
    intermediate_shape = [1, 128, 4, 4]  # 默认形状

print(f"中间节点形状: {intermediate_shape}")

# 创建第一个子图的输出（作为中间节点）
intermediate_output = helper.make_tensor_value_info(
    'intermediate_output',  # 中间输出名称
    TensorProto.FLOAT,  # 数据类型
    intermediate_shape  # 形状
)

# 创建第一个子图
first_graph = helper.make_graph(
    first_subgraph_nodes,
    'first_subgraph',
    model.graph.input,  # 输入
    [intermediate_output],  # 输出（原始输出+中间输出）
    model.graph.initializer[:4]  # 相关的初始化器
)

# 创建第二个子图的输入（使用中间节点的输出）
intermediate_input = helper.make_tensor_value_info(
    'intermediate_input',  # 中间输入名称
    TensorProto.FLOAT,  # 数据类型
    intermediate_shape  # 形状
)

# 收集第二个子图需要的初始化器
second_initializers = []
for init in model.graph.initializer:
    # 检查这个初始化器是否被第二个子图中的节点使用
    used_in_second = False
    for node in second_subgraph_nodes:
        if init.name in node.input:
            used_in_second = True
            break
    if used_in_second:
        second_initializers.append(init)

# 创建第二个子图
second_graph = helper.make_graph(
    second_subgraph_nodes,
    'second_subgraph',
    [intermediate_input],  # 输入（原始输入+中间输入）
    model.graph.output,  # 输出
    second_initializers  # 相关的初始化器
)

# 创建第一个子图模型
first_model = helper.make_model(first_graph, producer_name='first_subgraph')
# 设置IR版本
first_model.ir_version = model.ir_version
# 复制opset_import
first_model.opset_import.extend(model.opset_import)

# 创建第二个子图模型
second_model = helper.make_model(second_graph, producer_name='second_subgraph')
# 设置IR版本
second_model.ir_version = model.ir_version
# 复制opset_import
second_model.opset_import.extend(model.opset_import)

# 检查模型
try:
    checker.check_model(first_model)
    checker.check_model(second_model)
    print("子图模型检查通过")
except Exception as e:
    print(f"模型检查失败: {e}")
    # 即使检查失败，我们仍然保存模型以便调试

# 保存子图模型
onnx.save(first_model, "/home/tom/codes/cpp/demo1_graph/onnx/first_subgraph.onnx")
onnx.save(second_model, "/home/tom/codes/cpp/demo1_graph/onnx/second_subgraph.onnx")

print("\n子图已保存:")
print("第一个子图: /home/tom/codes/cpp/demo1_graph/onnx/first_subgraph.onnx")
print("第二个子图: /home/tom/codes/cpp/demo1_graph/onnx/second_subgraph.onnx")

# 自定义实现中间节点的示例
def custom_intermediate_node(input_tensor):
    """
    自定义实现中间节点的处理逻辑
    这里可以添加任何自定义操作
    """
    print("执行自定义中间节点处理...")
    # 示例：添加一些自定义处理
    # 这里可以是任何操作，例如：
    # 1. 特殊的激活函数
    # 2. 自定义的归一化操作
    # 3. 特殊的数据转换等
    
    # 简单示例：添加一个小的常量值
    output_tensor = input_tensor + 0.1
    print("自定义处理完成")
    return output_tensor

print("\n自定义中间节点函数已定义:")
print("函数名称: custom_intermediate_node")
print("功能: 为输入张量添加一个小的常量值(0.1)")

# 保存自定义实现
custom_code = '''
import numpy as np

def custom_intermediate_node(input_tensor):
    """
    自定义实现中间节点的处理逻辑
    这里可以添加任何自定义操作
    """
    print("执行自定义中间节点处理...")
    # 示例：添加一个小的常量值
    output_tensor = input_tensor + 0.1
    print("自定义处理完成")
    return output_tensor

# 示例使用
if __name__ == "__main__":
    # 创建一个示例输入张量
    example_input = np.random.rand(1, 64, 8, 8).astype(np.float32)
    print("输入张量形状:", example_input.shape)
    
    # 执行自定义处理
    output = custom_intermediate_node(example_input)
    print("输出张量形状:", output.shape)
'''
