
import torch
import torch.nn as nn
import os
from algorithm.utils.folder_process import get_installed_location

# 定义一个简单的神经网络
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(5219, 20)
        self.fc2 = nn.Linear(20, 8)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 创建并保存模型
model = SimpleNet()
example_input = torch.randn(1, 5219)  # 示例输入
traced_model = torch.jit.trace(model, example_input)  # 将模型转换为TorchScript
torch.jit.save(traced_model, os.path.join(get_installed_location(), 'test', 'test_matlab', 'pt',"actor_net.pt"))  # 保存为.pt文件
