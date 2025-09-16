import torch
import os
import matlab.engine
import sys
import numpy as np

# 获取当前文件所在的绝对目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 加载整个模型（包含架构和权重）
model = torch.jit.load(os.path.join(current_dir, 'simple_net.pt'))

# 设置模型为评估模式（如果要进行推理）
model.eval()

# 创建随机输入并进行预测
input = torch.randn(100, 10)  # 假设输入是10维的


output_py = model(input).detach().cpu().numpy().astype(np.float64)

eng = matlab.engine.start_matlab()
eng.addpath(current_dir)
output_matlab = eng.load_pt(input.detach().cpu().numpy().astype(np.float64))
output_matlab = np.array(output_matlab)

# MYLOG(output_py-output_matlab.T)
MYLOG(np.max(np.abs(output_py-output_matlab.T)))
