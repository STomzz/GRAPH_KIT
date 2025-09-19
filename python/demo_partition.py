import torch
import torch.onnx
import onnx
from onnx import helper, checker
import numpy as np

# 导入我们之前定义的模型
from simple_cnn import SimpleCNN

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

def demonstrate_graph_partition():
    """
    演示图分割和自定义节点的使用
    """
    print("=== 图分割和自定义节点演示 ===")
    
    # 创建模型实例
    model = SimpleCNN()
    model.eval()
    
    # 创建示例输入
    dummy_input = torch.randn(1, 3, 32, 32)
    print(f"输入数据形状: {dummy_input.shape}")
    
    # 运行完整模型
    print("\n1. 运行完整模型:")
    with torch.no_grad():
        full_output = model(dummy_input)
    print(f"完整模型输出形状: {full_output.shape}")
    
    # 模拟图分割执行
    print("\n2. 模拟图分割执行:")
    
    # 获取第一个子图的输出（在第二层卷积后）
    with torch.no_grad():
        x = dummy_input
        # 第一层
        x = model.conv1(x)
        x = model.relu1(x)
        x = model.pool(x)  # 32x32 -> 16x16
        
        # 第二层
        x = model.conv2(x)
        x = model.relu2(x)
        x = model.pool(x)  # 16x16 -> 8x8
    
    print(f"第一个子图输出形状: {x.shape}")
    
    # 应用自定义中间节点处理
    print("\n3. 应用自定义中间节点处理:")
    # 将PyTorch张量转换为NumPy数组进行自定义处理
    x_numpy = x.detach().numpy()  # 使用detach()避免梯度计算
    processed_numpy = custom_intermediate_node(x_numpy)
    # 转换回PyTorch张量
    processed_x = torch.from_numpy(processed_numpy).float()
    print(f"自定义处理后形状: {processed_x.shape}")
    
    # 继续执行第二个子图
    print("\n4. 执行第二个子图:")
    with torch.no_grad():
        # 第三层
        x = model.conv3(processed_x)
        x = model.relu3(x)
        x = model.pool(x)  # 8x8 -> 4x4
        
        # 展平并全连接
        x = x.view(-1, 128 * 4 * 4)
        final_output = model.fc(x)
    
    print(f"分割模型最终输出形状: {final_output.shape}")
    
    # 比较结果
    print("\n5. 结果比较:")
    print(f"完整模型输出前5个值: {full_output[0][:5]}")  # 显示前5个值
    print(f"分割模型输出前5个值: {final_output[0][:5]}")  # 显示前5个值
    
    # 计算差异
    diff = torch.abs(full_output - final_output).mean()
    print(f"平均差异: {diff.item()}")
    print("(差异是由于自定义中间节点添加了0.1的偏移)")

if __name__ == "__main__":
    demonstrate_graph_partition()