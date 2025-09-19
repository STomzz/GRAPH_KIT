"""
使用onnx-surgeon进行模型分割的示例脚本
注意：需要先安装onnx-surgeon库
pip install onnx-surgeon
"""

try:
    import onnx
    import onnx_surgeon as surgeon
    import numpy as np

    def split_with_onnx_surgeon(model_path, split_node_name, output_dir):
        """
        使用onnx-surgeon库分割模型
        
        Args:
            model_path: ONNX模型路径
            split_node_name: 分割节点名称
            output_dir: 输出目录
        """
        # 加载模型
        model = onnx.load(model_path)
        print("模型加载成功")
        
        # 创建Surgeon对象
        surg = surgeon.Surgeon(model)
        
        # 找到分割节点
        split_node = None
        for node in model.graph.node:
            if split_node_name in node.name:
                split_node = node
                break
        
        if split_node is None:
            raise ValueError(f"未找到名为 {split_node_name} 的节点")
        
        print(f"在节点 {split_node.name} 处分割模型")
        
        # 使用onnx-surgeon分割模型
        # 这将创建两个子图
        first_subgraph, second_subgraph = surg.separate(
            split_node.name, 
           _outputs=["intermediate_output"]
        )
        
        # 保存子图
        first_model_path = f"{output_dir}/first_subgraph_surgeon.onnx"
        second_model_path = f"{output_dir}/second_subgraph_surgeon.onnx"
        
        onnx.save(first_subgraph, first_model_path)
        onnx.save(second_subgraph, second_model_path)
        
        print(f"子图已保存:")
        print(f"第一个子图: {first_model_path}")
        print(f"第二个子图: {second_model_path}")
        
        return first_model_path, second_model_path

    def demonstrate_surgeon_split():
        """
        演示使用onnx-surgeon进行模型分割
        """
        print("=== 使用onnx-surgeon进行模型分割 ===")
        
        model_path = "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx"
        output_dir = "/home/tom/codes/cpp/demo1_graph/onnx"
        
        try:
            first_path, second_path = split_with_onnx_surgeon(
                model_path, "/relu2/Relu", output_dir)
            print("使用onnx-surgeon分割成功")
        except Exception as e:
            print(f"使用onnx-surgeon分割失败: {e}")
            print("请确保已安装onnx-surgeon库:")
            print("pip install onnx-surgeon")

    if __name__ == "__main__":
        demonstrate_surgeon_split()

except ImportError as e:
    print("警告: 未安装onnx-surgeon库")
    print("要使用此脚本，请先安装:")
    print("pip install onnx-surgeon")
    print("")
    print("此脚本展示了如何使用onnx-surgeon进行模型分割:")
    print("- 使用Surgeon类加载和操作ONNX模型")
    print("- 使用separate方法在指定节点处分割模型")
    print("- 保存分割后的子图")