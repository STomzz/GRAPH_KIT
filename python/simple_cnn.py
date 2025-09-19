import torch
import torch.nn as nn
import torch.onnx

# 定义一个简单的多层卷积模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        # 第二个卷积层
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        # 第三个卷积层
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        # 全连接层
        self.fc = nn.Linear(128 * 4 * 4, 10)  # 假设输入图像大小为32x32，经过几次卷积和池化后为4x4
        
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        
    def forward(self, x):
        # 第一层
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool(x)  # 32x32 -> 16x16
        
        # 第二层
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool(x)  # 16x16 -> 8x8
        
        # 第三层
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool(x)  # 8x8 -> 4x4
        
        # 展平并全连接
        x = x.view(-1, 128 * 4 * 4)
        x = self.fc(x)
        return x

# 创建模型实例
model = SimpleCNN()

# 创建示例输入张量 (batch_size=1, channels=3, height=32, width=32)
dummy_input = torch.randn(1, 3, 32, 32)

# 设置模型为评估模式
model.eval()

# 导出模型到ONNX格式
torch.onnx.export(
    model,                          # 模型实例
    dummy_input,                    # 示例输入
    "/home/tom/codes/cpp/demo1_graph/onnx/simple_cnn.onnx",  # 输出文件路径
    export_params=True,             # 是否导出参数
    opset_version=11,               # ONNX版本
    do_constant_folding=True,       # 是否执行常量折叠优化
    input_names=['input'],          # 输入名称
    output_names=['output'],        # 输出名称
    dynamic_axes={
        'input': {0: 'batch_size'},  # 可变维度
        'output': {0: 'batch_size'}
    }
)

print("模型已成功导出到ONNX格式")