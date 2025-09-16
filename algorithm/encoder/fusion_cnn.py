import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
from algorithm.utils.basic_model import get_nn, selfAttention
import copy
import time
import math
import matplotlib.pyplot as plt
from algorithm.utils.folder_process import get_installed_location
import os
from algorithm.utils.folder_process import MYLOG


class Core_CNNModel(nn.Module):
    def __init__(self, channel, output_dim, image_size):
        super(Core_CNNModel, self).__init__()

        self.running_second_order_moment = nn.Parameter(torch.ones(1, 1), requires_grad=False)
        self.is_init = nn.Parameter(torch.zeros(1), requires_grad=False)

        # 卷积层：将输入图像处理为固定大小的特征向量
        self.conv1 = nn.Conv2d(channel, 16, kernel_size=3, padding=1)
        self.pool1 = nn.AvgPool2d(2, 2)  # 2x2 最大池化
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.AvgPool2d(2, 2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool3 = nn.AvgPool2d(2, 2)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool4 = nn.AvgPool2d(2, 2)
        self.momentum = 0.001
        
        # 全连接层
        self.fc = nn.Linear(128 * np.int(np.floor(image_size[0]/16)) * np.int(np.floor(image_size[1]/16)), output_dim)  # 将卷积输出映射到 128 维

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')  # Kaiming初始化
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.1)

    def forward(self, x):

        second_order_moment = x[x.abs()>1e-7].square().mean().reshape((1, 1))

        if self.training:
            if self.is_init.item() > 0.01:
                self.running_second_order_moment.data = (1 - self.momentum) * self.running_second_order_moment + self.momentum * second_order_moment
            else:
                self.running_second_order_moment.data = second_order_moment

                self.is_init.data = torch.ones(1).to(x.device) * 100
                MYLOG("init batchnoraml")
        
        x = x / torch.sqrt(self.running_second_order_moment + 1e-5)
        # x = torch.log(x.abs() + 1) * x.sign()
        x = x.clamp(-10, 10).detach()

        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        x = F.relu(self.conv4(x))
        x = self.pool4(x)
        
        # 扁平化（flatten）
        x = torch.flatten(x, 1)  # 扁平化操作，保持 batch_size 维度
        x = F.tanh(self.fc(x))  # 映射到固定维度
        return x


class Fusion_CNN(nn.Module):
    def __init__(self, config):
        super(Fusion_CNN, self).__init__()
        self.config = config

        self.model_list = nn.ModuleList([Core_CNNModel(1, self.config.fusion_cnn_hidden_width, self.config.fusion_2D_dim_list[i]) for i in range(len(self.config.fusion_2D_dim_list))])
        self.output = get_nn([self.config.fusion_cnn_hidden_width*len(self.config.fusion_2D_dim_list), self.config.fusion_cnn_hidden_width, self.config.fusion_cnn_hidden_width])


    def forward(self, fuison_2D):
        figure_list_1D = torch.split(fuison_2D, self.config.fusion_dim_list, dim=1)
        figure_list_2D = []

        for i in range(len(self.config.fusion_2D_dim_list)):
            figure_list_2D.append(figure_list_1D[i].reshape((-1, 1, self.config.fusion_2D_dim_list[i][1], self.config.fusion_2D_dim_list[i][0])))

        features_list = []
        for i in range(len(self.config.fusion_2D_dim_list)):
            features_list.append(self.model_list[i](figure_list_2D[i]))

        features = torch.concatenate(features_list, 1)
        features = self.output(features)

        return features
        # return torch.zeros(fuison_2D.shape[0], self.config.fusion_cnn_hidden_width).to(fuison_2D.device)



# class Fusion_CNN(nn.Module):
#     def __init__(self, config):
#         super(Fusion_CNN, self).__init__()
#         self.config = config

#         # self.model = Core_CNNModel(len(self.config.fusion_2D_dim_list), self.config.fusion_cnn_hidden_width)
#         # self.output = get_nn([self.config.fusion_cnn_hidden_width, self.config.fusion_cnn_hidden_width])

#         self.model_list = nn.ModuleList([Core_CNNModel(1, self.config.fusion_cnn_hidden_width, self.config.fusion_2D_dim_list[i]) for i in range(len(self.config.fusion_2D_dim_list))])
#         self.output = get_nn([self.config.fusion_cnn_hidden_width*len(self.config.fusion_2D_dim_list), self.config.fusion_cnn_hidden_width, self.config.fusion_cnn_hidden_width])


#     def forward(self, fuison_2D):
#         figure_list_1D = torch.split(fuison_2D, self.config.fusion_dim_list, dim=1)
#         figure_list_2D = []

#         # start = time.time()
#         for i in range(len(self.config.fusion_2D_dim_list)):
#             # h, w = self.config.fusion_2D_dim_list[i][1], self.config.fusion_2D_dim_list[i][0]
#             # image = figure_list_1D[i].reshape((-1, h, w))
#             # target_height, target_width = 41, 41
#             # pad_top = (target_height - h) // 2
#             # pad_bottom = target_height - h - pad_top
#             # pad_left = (target_width - w) // 2
#             # pad_right = target_width - w - pad_left
            
#             # # 填充图像
#             # padded_image = F.pad(image, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
   
#             # figure_list_2D.append(padded_image.unsqueeze(1))

#             figure_list_2D.append(figure_list_1D[i].reshape((-1, 1, self.config.fusion_2D_dim_list[i][1], self.config.fusion_2D_dim_list[i][0])))

#         # MYLOG(time.time() - start)

#         # if not fuison_2D.isnan().any():
#         #     random_index_list = torch.randperm(fuison_2D.shape[0])[:20]
#         #     for i in range(len(self.config.fusion_2D_dim_list)):
#         #         for j, random_index in enumerate(random_index_list):
#         #             plt.figure(figsize=(6, 6))
#         #             plt.imshow(figure_list_2D[i][j].detach().cpu().numpy(), cmap='viridis', aspect='auto')  # 使用 'viridis' 颜色映射
#         #             plt.savefig(os.path.join(get_installed_location(), 'experiment_result', 'fusion_2D_figure', f"{i}_{j}.png"))
#         #             plt.close()

#         #     MYLOG()
#         #     MYLOG()

#         # feature_vectors = [self.model_list[i](img) for i, img in enumerate(figure_list_2D)]

#         # image = torch.cat(figure_list_2D, dim=1)  # 沿着列方向拼接
#         # features = self.model(image)

#         # features = self.output(torch.relu(features))

#         # if not fuison_2D.isnan().any():
#         #     random_index_list = torch.randperm(fuison_2D.shape[0])[:5]
#         #     for i in range(len(self.config.fusion_2D_dim_list)):
#         #         for j, random_index in enumerate(random_index_list):
#         #             plt.figure(figsize=(6, 6))
#         #             plt.imshow(figure_list_2D[i][j][0].detach().cpu().numpy(), cmap='viridis', aspect='auto')  # 使用 'viridis' 颜色映射
#         #             plt.savefig(os.path.join(get_installed_location(), 'experiment_result', 'fusion_2D_figure', f"{i}_{j}.png"))
#         #             plt.close()

#         features_list = []
#         for i in range(len(self.config.fusion_2D_dim_list)):
#             features_list.append(self.model_list[i](figure_list_2D[i]))

#         features = torch.concatenate(features_list, 1)
#         features = self.output(features)

#         return features
