import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
from algorithm.utils.basic_model import get_nn, selfAttention, data_preprocessing
import copy
import time
import math
from algorithm.utils.folder_process import MYLOG

class LSTM_Encoder(nn.Module):
    def __init__(self, config):
        super(LSTM_Encoder, self).__init__()
        self.config = config

        self.obs_encoder_dim = 64
        self.obs_dim = self.config.obs_dim

        if self.config.lstm_or_gru == 1:
            self.model = My_LSTM(config, self.obs_encoder_dim + self.config.a_dim, self.config.lstm_hidden_dim, self.config.lstm_layer)
        else:
            self.model = My_GRU(self.obs_encoder_dim + self.config.a_dim, self.config.lstm_hidden_dim, self.config.lstm_layer)

        self.obs_nn = get_nn([self.config.obs_dim, self.obs_encoder_dim], input_noramal=self.config.input_noramal)
        self.obs_nn1 = get_nn([self.config.obs_dim, self.obs_encoder_dim], input_noramal=self.config.input_noramal)
        # self.obs_action_nn = get_nn([self.obs_dim + self.config.a_dim, self.obs_encoder_dim], input_noramal=True)

        self.model_ouput = get_nn([self.obs_encoder_dim + self.config.lstm_hidden_dim, self.config.encoder_dim])

    def forward(self, s_raw, mask, h0, c0, output_hcn=False, return_debug_list=False):
        s_raw, mask, h0, c0 = s_raw.contiguous(), mask.contiguous(), h0.contiguous(), c0.contiguous()

        s_raw = data_preprocessing(s_raw)
        batch_size = s_raw.shape[0]
        obs_now = s_raw[:, :self.config.obs_dim]
        history = s_raw[:, self.config.obs_dim:]

        history = history.reshape((batch_size, self.config.history_mask_length, self.obs_dim+ self.config.a_dim))

        his_obs, his_act = history.split([self.obs_dim, self.config.a_dim], 2)

        if batch_size > 1:
            his_obs = self.obs_nn(his_obs.reshape((batch_size*self.config.history_mask_length, self.obs_dim))).view((batch_size, self.config.history_mask_length, self.obs_encoder_dim))
        else:
            # 导出会有问题
            his_obs_temp = torch.ones((batch_size, self.config.history_mask_length, self.obs_encoder_dim)).to(s_raw.device) * torch.nan
            idx = mask.sum(1).int().view(-1,) - 1
            his_obs_temp[:, idx] = self.obs_nn(his_obs[:, idx])
                
            his_obs = his_obs_temp

        his_act = (his_act - self.config.a_min) / (self.config.a_max - self.config.a_min)
        his_act = his_act * 2 - 1

        history = torch.concatenate([torch.tanh(his_obs), his_act], 2)

        # history = self.obs_action_nn(history.reshape((batch_size*self.config.history_mask_length, self.obs_dim+ self.config.a_dim))).view((batch_size, self.config.history_mask_length, self.obs_encoder_dim))

        encoder, h0, c0 = self.model(history, mask, h0, c0)
        encoder = torch.concatenate([encoder, self.obs_nn1(obs_now)], 1)
        encoder = torch.tanh(self.model_ouput(torch.tanh(encoder)))
        
        if batch_size == 1 or output_hcn:
            return encoder, h0, c0
        else:
            return encoder


class My_GRU(nn.Module):
    def __init__(self, input_dim, lstm_hidden_width, lstm_layer):
        super(My_GRU, self).__init__()
        self.lstm_hidden_width = lstm_hidden_width
        self.lstm_layer = lstm_layer


        self.model = nn.GRU(input_dim, self.lstm_hidden_width, self.lstm_layer, batch_first=True)
    
    def forward(self, history, mask, h0, c0, use_torch_flag=False):
        batch_size, history_mask_length = mask.shape
        with torch.no_grad():
            history = history.view((batch_size, history_mask_length, -1)).contiguous()
            mask = mask.view((batch_size, history_mask_length, -1)).contiguous()
            pe_idx = mask.sum(1).int().view(-1,)

        h0 = h0.contiguous()

        if batch_size > 1 or use_torch_flag:
            h0 = h0.view((batch_size, self.lstm_layer, self.lstm_hidden_width)).permute(1, 0, 2).contiguous()
            output, hn = self.model(history, h0)

            encoder = output[torch.arange(batch_size), pe_idx-1]
            hn = hn.permute(1, 0, 2).contiguous().view((batch_size, -1))
        else:
            h0 = h0.view((self.lstm_layer, self.lstm_hidden_width))

            hn = torch.zeros_like(h0).to(history.device)
            params = self.model.state_dict()

            encoder = history[0, pe_idx-1]
            for i in range(self.lstm_layer):

                W_ir, W_iz, W_in = torch.split(params[f'weight_ih_l{i}'], self.lstm_hidden_width)  # 分解输入权重
                W_hr, W_hz, W_hn = torch.split(params[f'weight_hh_l{i}'], self.lstm_hidden_width)  # 分解隐藏权重
                b_ir, b_iz, b_in = torch.split(params[f'bias_ih_l{i}'], self.lstm_hidden_width)  # 分解输入偏置
                b_hr, b_hz, b_hn = torch.split(params[f'bias_hh_l{i}'], self.lstm_hidden_width)  # 分解隐藏偏置

                h_t_minus_1 = h0[i]  # 假设单层 GRU，只取第 0 层的隐藏状态

                # 1. 重置门 r_t
                r_t = torch.sigmoid(encoder @ W_ir.T + b_ir + h_t_minus_1 @ W_hr.T + b_hr)

                # 2. 更新门 z_t
                z_t = torch.sigmoid(encoder @ W_iz.T + b_iz + h_t_minus_1 @ W_hz.T + b_hz)

                # 3. 候选隐藏状态 \tilde{h}_t
                h_tilde_t = torch.tanh(encoder @ W_in.T + b_in + r_t * (h_t_minus_1 @ W_hn.T + b_hn))

                # 4. 当前隐藏状态 h_t
                h_t = (1 - z_t) * h_tilde_t + z_t * h_t_minus_1

                encoder = hn[i] = h_t
            
            hn = hn.view((batch_size, -1))

        return encoder, hn, c0 * 0


class My_LSTM(nn.Module):
    def __init__(self, config, input_dim, lstm_hidden_width, lstm_layer):
        super(My_LSTM, self).__init__()
        self.lstm_hidden_width = lstm_hidden_width
        self.lstm_layer = lstm_layer
        self.config = config


        self.model = nn.LSTM(input_dim, self.lstm_hidden_width, self.lstm_layer, batch_first=True)
    
    def forward(self, history, mask, h0, c0, use_torch_flag=False):
        batch_size, history_mask_length = mask.shape
        with torch.no_grad():
            history = history.view((batch_size, history_mask_length, -1)).contiguous()
            mask = mask.view((batch_size, history_mask_length, -1)).contiguous()
            pe_idx = mask.sum(1).int().view(-1,)

        h0, c0 = h0.contiguous(), c0.contiguous()
        # history = self.input_nn(history)

        if batch_size > 1 or use_torch_flag:
            h0 = h0.view((batch_size, self.lstm_layer, self.lstm_hidden_width)).permute(1, 0, 2).contiguous()
            c0 = c0.view((batch_size, self.lstm_layer, self.lstm_hidden_width)).permute(1, 0, 2).contiguous()
            output, (hn, cn) = self.model(history, (h0, c0))

            encoder = output[torch.arange(batch_size), pe_idx-1]
            hn = hn.permute(1, 0, 2).contiguous().view((batch_size, -1))
            cn = cn.permute(1, 0, 2).contiguous().view((batch_size, -1))
        else:
            h0 = h0.view((self.lstm_layer, self.lstm_hidden_width))
            c0 = c0.view((self.lstm_layer, self.lstm_hidden_width))

            hn = torch.zeros_like(h0).to(history.device)
            cn = torch.zeros_like(c0).to(history.device)

            encoder = history[0, pe_idx-1]
            for i in range(self.lstm_layer):
                # 计算门值
                gates = (
                    F.linear(encoder, getattr(self.model, f"weight_ih_l{i}"), getattr(self.model, f"bias_ih_l{i}")) +
                    F.linear(h0[i], getattr(self.model, f"weight_hh_l{i}"), getattr(self.model, f"bias_hh_l{i}"))
                )

                # 分割 gates: [i_t, f_t, g_t, o_t]
                i_t, f_t, g_t, o_t = gates.chunk(4, dim=1)

                # 应用激活函数
                i_t = torch.sigmoid(i_t)  # 输入门
                f_t = torch.sigmoid(f_t)  # 遗忘门
                g_t = torch.tanh(g_t)     # 候选状态
                o_t = torch.sigmoid(o_t)  # 输出门

                cn[i] = f_t * c0[i] + i_t * g_t
                encoder = hn[i] = o_t * torch.tanh(cn[i])
            
            hn = hn.view((batch_size, -1))
            cn = cn.view((batch_size, -1))

        return encoder, hn, cn


def my_test(history_length):
    from algorithm.config_all import Config
    input_dim, lstm_hidden_width, lstm_layer = 32, 128, 3
    lstm = My_GRU(input_dim, lstm_hidden_width, lstm_layer)
    lstm_layer = lstm.lstm_layer

    h0, c0 = torch.zeros((1, lstm_hidden_width * lstm_layer)), torch.zeros((1, lstm_hidden_width * lstm_layer))

    def filling_with_zero(mat):
        return_mat = np.zeros(history_length * mat.shape[1])
        mat = mat.flatten()
        return_mat[:mat.shape[0]] = mat
        return torch.Tensor(return_mat)
    
    data_sampling = torch.randn((1000, input_dim))

    history_tensor = torch.zeros((data_sampling.shape[0], history_length * input_dim))
    mask_tensor = torch.zeros((data_sampling.shape[0], history_length))
    now_i = 0
    encoder_1 = torch.zeros((data_sampling.shape[0], lstm_hidden_width))

    while now_i < data_sampling.shape[0]:
        history = torch.zeros((1, input_dim))
        mask = torch.ones((1, 1))

        c0, h0 = torch.zeros((1, lstm_layer*lstm_hidden_width)), torch.zeros((1, lstm_layer*lstm_hidden_width))
        while True:
            history_tensor[now_i] = filling_with_zero(history)
            mask_tensor[now_i] = filling_with_zero(mask)

            history = torch.concatenate([history, data_sampling[now_i].unsqueeze(0)], 0)[-history_length:]
            mask = torch.concatenate([mask, torch.ones((1, 1))], 0)[-history_length:]
            encoder_1[now_i:now_i+1], h0, c0 = lstm(history_tensor[now_i].unsqueeze(0), mask_tensor[now_i].unsqueeze(0), h0, c0)

            now_i += 1

            if torch.rand(1) > 0.99 or now_i >= data_sampling.shape[0]:
                break
    

    encoder_2 = lstm(history_tensor, mask_tensor, torch.zeros((data_sampling.shape[0], lstm_layer*lstm_hidden_width)), torch.zeros((data_sampling.shape[0], lstm_layer*lstm_hidden_width)))[0]
    MYLOG(f"history_length={history_length}\tmse={(encoder_1 - encoder_2).square().mean()}")
    MYLOG()
