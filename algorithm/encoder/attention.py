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


class Attention_Encoder_no_PE(nn.Module):
    def __init__(self, config, x_size, head_num):
        super(Attention_Encoder_no_PE, self).__init__()
        self.config = config
        self.hidden_attention = 32
        self.input = get_nn([x_size, self.hidden_attention], input_noramal=self.config.input_noramal)
        self.attention = selfAttention(head_num, self.hidden_attention)
        self.head_num = head_num
        self.output = get_nn([self.hidden_attention*head_num, self.config.hidden_width, self.config.fusion_attention_hidden_width])

    def forward(self, s, mask):
        X_dim = 6
        if s.shape[0] == 1:
            s = s.reshape(([1, -1, X_dim]))
        else:
            s = s.reshape(([-1, X_dim]))
        s = torch.tanh(self.input(s)).reshape((-1, self.config.max_nX, self.hidden_attention))
        s = torch.tanh(self.attention(s, mask))
        s = self.output(s.reshape(([-1, self.hidden_attention*self.head_num]))).reshape((-1, self.config.max_nX, self.config.fusion_attention_hidden_width))
        s = s * (1-mask.unsqueeze(-1))
        s_encoder = s.sum(1)

        s_encoder = s_encoder / (1-mask).sum(1).unsqueeze(-1).clamp(1, 10)
        return s_encoder



class Attention_Encoder(nn.Module):
    def __init__(self, config):
        super(Attention_Encoder, self).__init__()
        self.config = config
        self.history_pe_dim = 4
        self.hidden_attention = 32
        self.x_size = self.config.obs_dim+self.config.a_dim
        self.input = get_nn([self.x_size, self.hidden_attention], input_noramal=self.config.input_noramal)
        self.head_num = 3
        self.attention = selfAttention(self.head_num, self.hidden_attention + self.history_pe_dim)
        self.output = get_nn([(self.hidden_attention + self.history_pe_dim)*self.head_num, self.config.hidden_width, self.config.encoder_dim])

        self.pe_encode = self.positional_encoding(self.config.history_mask_length, self.history_pe_dim).unsqueeze(0)

    def positional_encoding(self, seq_len, d_model):
        """
        生成正弦位置编码
        Args:
            seq_len (int): 序列长度（时间步数）
            d_model (int): 每个位置的维度
        Returns:
            np.ndarray: (seq_len, d_model) 的位置编码矩阵
        """
        position = np.arange(seq_len)[:, np.newaxis]         # (seq_len, 1)
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))  # (d_model/2,)

        pe = np.zeros((seq_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)  # 偶数维
        pe[:, 1::2] = np.cos(position * div_term)  # 奇数维
        return torch.Tensor(pe)

    def forward(self, s, mask, h0, c0, output_hcn=False, return_debug_list=False):
        batch_size = s.shape[0]
        obs_now = s[:, :self.config.obs_dim]
        history = s[:, self.config.obs_dim:]

        history = history.reshape((batch_size, self.config.history_mask_length, self.config.obs_dim+ self.config.a_dim))
        his_obs, his_act = history.split([self.config.obs_dim, self.config.a_dim], 2)
        his_obs = torch.concatenate([his_obs[:, 1:], torch.zeros(batch_size, 1, self.config.obs_dim).to(s.device)], 1)
        pe_idx = mask.sum(1).int()-1
        his_obs[torch.arange(batch_size), pe_idx] = obs_now
        s = torch.concatenate([his_obs, his_act], 2)

        if batch_size != 1:
            s = s.reshape(([-1, self.x_size]))

        s = torch.tanh(self.input(s)).reshape((batch_size, self.config.history_mask_length, self.hidden_attention))
        s = torch.concatenate([s, self.pe_encode.repeat(batch_size, 1, 1).detach().to(s.device)], 2)
        s = torch.tanh(self.attention(s, mask))
        s = self.output(s.reshape(([-1, (self.hidden_attention + self.history_pe_dim)*self.head_num]))).reshape((-1, self.config.history_mask_length, self.config.encoder_dim))
        s = s * (1-mask.unsqueeze(-1))
        s_encoder = s.sum(1)

        s_encoder = s_encoder / (1-mask).sum(1).unsqueeze(-1).clamp(1, 10)
        
        
        if batch_size == 1 or output_hcn:
            return s_encoder, h0, c0
        else:
            return s_encoder
