import onnx
from onnx import helper, checker, TensorProto
import numpy as np

def split_onnx_model_standard(model_path, split_node_name, output_dir):
    """
    使用ONNX标准库分割模型
    
    Args:
        model_path: ONNX模型路径
        split_node_name: 分割节点名称
        output_dir: 输出目录
    """
    # 加载ONNX模型
    model = onnx.load(model_path)
    
    # 检查模型
    checker.check_model(model)
    print("模型检查通过")
    
    # 找到分割节点的索引
    split_index = -1
    for i, node in enumerate(model.graph.node):
        if node.name == split_node_name or (split_node_name in node.name):
            split_index = i
            break
    
    if split_index == -1:
        # 如果没找到确切名称，尝试按索引分割
        try:
            split_index = int(split_node_name)
            if split_index >= len(model.graph.node):
                raise ValueError("分割索引超出节点数量")
        except ValueError:
            raise ValueError(f"未找到名为 {split_node_name} 的节点")
    
    print(f"在节点索引 {split_index} 处分割模型")
    print(f"分割节点: {model.graph.node[split_index].name}")
    
    # 分割模型节点
    first_subgraph_nodes = model.graph.node[:split_index+1]
    second_subgraph_nodes = model.graph.node[split_index+1:]
    
    print(f"第一个子图节点数: {len(first_subgraph_nodes)}")
    print(f"第二个子图节点数: {len(second_subgraph_nodes)}")
    
    # 获取分割点输出张量信息
    split_node_output = first_subgraph_nodes[-1].output[0]
    
    # 查找输出张量的形状
    intermediate_shape = None
    for value_info in model.graph.value_info:
        if value_info.name == split_node_output:
            intermediate_shape = [dim.dim_value if dim.dim_value > 0 else 1 
                                for dim in value_info.type.tensor_type.shape.dim]
            break
    
    # 如果在value_info中找不到，使用默认形状
    if intermediate_shape is None:
        # 尝试从实际推理中获取形状信息
        intermediate_shape = [1, 64, 8, 8]  # 根据我们的模型设置默认值
        print(f"使用默认形状: {intermediate_shape}")
    else:
        print(f"中间节点形状: {intermediate_shape}")
    
    # 创建第一个子图的输出
    intermediate_output = helper.make_tensor_value_info(
        'intermediate_output',
        TensorProto.FLOAT,
        intermediate_shape
    )
    
    # 收集第一个子图需要的初始化器
    first_initializer_names = set()
    for node in first_subgraph_nodes:
        for input_name in node.input:
            first_initializer_names.add(input_name)
    
    first_initializers = []
    for init in model.graph.initializer:
        if init.name in first_initializer_names:
            first_initializers.append(init)
    
    # 创建第一个子图
    first_graph = helper.make_graph(
        first_subgraph_nodes,
        'first_subgraph',
        model.graph.input,
        [intermediate_output],
        first_initializers
    )
    
    # 创建第二个子图的输入
    intermediate_input = helper.make_tensor_value_info(
        'intermediate_input',
        TensorProto.FLOAT,
        intermediate_shape
    )
    
    # 收集第二个子图需要的初始化器
    second_initializer_names = set()
    for node in second_subgraph_nodes:
        for input_name in node.input:
            second_initializer_names.add(input_name)
    
    second_initializers = []
    for init in model.graph.initializer:
        if init.name in second_initializer_names:
            second_initializers.append(init)
    
    # 创建第二个子图
    second_graph = helper.make_graph(
        second_subgraph_nodes,
        'second_subgraph',
        [intermediate_input],
        model.graph.output,
        second_initializers
    )
    
    # 创建子图模型
    first_model = helper.make_model(first_graph, producer_name='first_subgraph')
    first_model.ir_version = model.ir_version
    first_model.opset_import.extend(model.opset_import)
    
    second_model = helper.make_model(second_graph, producer_name='second_subgraph')
    second_model.ir_version = model.ir_version
    second_model.opset_import.extend(model.opset_import)
    
    # 保存子图模型
    first_model_path = f"{output_dir}/first_subgraph_standard.onnx"
    second_model_path = f"{output_dir}/second_subgraph_standard.onnx"
    
    onnx.save(first_model, first_model_path)
    onnx.save(second_model, second_model_path)
    
    print(f"\n子图已保存:")
    print(f"第一个子图: {first_model_path}")
    print(f"第二个子图: {second_model_path}")
    
    return first_model_path, second_model_path

def demonstrate_standard_split():
    """
    演示使用ONNX标准库进行模型分割
    """
    print("=== 使用ONNX标准库进行模型分割 ===")
    
    model_path = "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx"
    output_dir = "/home/tom/codes/cpp/demo1_graph/onnx"
    
    try:
        # 方法1: 按节点名称分割
        print("\n方法1: 按节点名称分割")
        first_path, second_path = split_onnx_model_standard(
            model_path, "/relu2/Relu", output_dir)
        print("按节点名称分割成功")
        
    except Exception as e:
        print(f"按节点名称分割失败: {e}")
        
        # 方法2: 按节点索引分割
        print("\n方法2: 按节点索引分割")
        try:
            first_path, second_path = split_onnx_model_standard(
                model_path, "3", output_dir)  # 在索引3后分割
            print("按节点索引分割成功")
        except Exception as e2:
            print(f"按节点索引分割也失败: {e2}")
            return
    
    # 验证分割后的模型
    print("\n验证分割后的模型...")
    try:
        first_model = onnx.load(first_path)
        second_model = onnx.load(second_path)
        
        checker.check_model(first_model)
        checker.check_model(second_model)
        
        print("分割后的模型验证通过")
        print(f"第一个子图输入: {[inp.name for inp in first_model.graph.input]}")
        print(f"第一个子图输出: {[out.name for out in first_model.graph.output]}")
        print(f"第二个子图输入: {[inp.name for inp in second_model.graph.input]}")
        print(f"第二个子图输出: {[out.name for out in second_model.graph.output]}")
        
    except Exception as e:
        print(f"模型验证失败: {e}")

if __name__ == "__main__":
    demonstrate_standard_split()