import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
from algorithm.utils.basic_model import *
from algorithm.encoder.attention import *
from algorithm.encoder.fusion_cnn import *
import copy
import time


class MLP_Encoder(nn.Module):
    def __init__(self, config):
        # 一定只用于state的信息提取
        super(MLP_Encoder, self).__init__()
        self.config = config

        if self.config.env_name.startswith('fusion-'):
            self.X_point_model = Attention_Encoder_no_PE(config, 6, 2)
            self.fusion_cnn = Fusion_CNN(config)
            self.linear_model = get_nn([self.config.fusion_mlp_dim, self.config.hidden_width], input_noramal=self.config.input_noramal)
        else:
            self.model = get_nn([self.config.s_dim, self.config.encoder_dim], input_noramal=self.config.input_noramal)

    def forward(self, s):
        if self.config.env_name.startswith('fusion-'):
            state, fusion_2D, mask_X_point, X_point = torch.split(s, [self.config.fusion_mlp_dim, self.config.all_2D_dim, self.config.max_nX, 6*self.config.max_nX], dim=1)
        
            X_point = X_point.reshape((s.shape[0], 6, self.config.max_nX)).permute((0, 2, 1))
            X_point_encoder = self.X_point_model(data_preprocessing(X_point), mask_X_point)
            fusion_2D_encoder = self.fusion_cnn(fusion_2D)
            linear_encoder = self.linear_model(data_preprocessing(state))

            s_encoder = torch.concatenate([linear_encoder, fusion_2D_encoder, X_point_encoder], 1)
        else:
            s_encoder = self.model(s)

        # s_encoder = s
        return torch.tanh(s_encoder)
