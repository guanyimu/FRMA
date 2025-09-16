import torch
import torch.nn as nn
import torch.onnx

# 定义简单的神经网络 (修改为支持 4D 输入)
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 10)
        self.fc3 = nn.Linear(10, 5)
        
    def forward(self, x):
        # 将输入展平为 (batch_size, -1)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 实例化网络
model = SimpleNN()

# 创建一个示例输入 (batch_size, channels, height, width)
# 假设我们将输入维度从 (1, 10) 改为 (1, 1, 1, 10)
dummy_input = torch.randn(1, 1, 1, 10)

# 导出模型为 ONNX 格式
torch.onnx.export(model, dummy_input, "simple_nn_fixed.onnx", 
                  input_names=['input'], output_names=['output'], 
                  opset_version=11, 
                  dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})

MYLOG("ONNX 模型已导出为 simple_nn_fixed.onnx")
