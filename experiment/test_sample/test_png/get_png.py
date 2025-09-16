import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib

MYLOG(matplotlib.matplotlib_fname())
assert False

rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 读取CSV文件，假设文件结构为两列，第一列是均值，第二列是方差
data = pd.read_csv('reward.csv', header=None)
mean_values = data[0]
std_values = data[1]

# 定义x轴，x轴值为行数*50000
steps = np.arange(len(mean_values)) * 50000

# 创建带阴影的折线图，阴影为均值±标准差
plt.figure(figsize=(10, 6))
plt.plot(steps, mean_values, label='Mean Reward')
plt.fill_between(steps, mean_values - std_values, mean_values + std_values, color='b', alpha=0.2, label='Std Dev')

# 设置图表的标题、x轴和y轴标签
plt.title("强化学习训练托卡马克装置训练效果图", fontproperties='SimHei')
plt.xlabel("Step")
plt.ylabel("Reward")

# 添加图例
# plt.legend()

# 保存图像为PNG格式
plt.savefig('training_performance.png', dpi=300)

# 显示图表
plt.show()
