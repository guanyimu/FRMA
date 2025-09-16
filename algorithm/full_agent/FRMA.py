import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
import copy
import time
from algorithm.RL.RL_base import *
from algorithm.RL.PPO.agent import *
from algorithm.utils.basic_model import soft_update_para
from algorithm.full_agent.ARMA import *

from algorithm.encoder.mlp import MLP_Encoder
from algorithm.utils.folder_process import MYLOG



class Phase4_encoder(nn.Module):
    def __init__(self, config):
        # 一定只用于state的信息提取
        super(Phase4_encoder, self).__init__()
        self.config = config

        if self.config.USE_A_ENCODER:
            self.model = get_nn([self.config.encoder_dim, self.config.encoder_dim])
        else:
            self.model = MLP_Encoder(config)

        model_list = []
        # self.model = MLP_Encoder(config)
        if self.config.lstm_or_gru == 1:
            self.model_num = self.config.lstm_layer*2
        else:
            self.model_num = self.config.lstm_layer

        # for i in range(self.model_num):
        #     model_list.append(get_nn([self.config.encoder_dim, self.config.lstm_hidden_dim]))
        
        # self.output = nn.ModuleList(model_list)

        self.output = get_nn([self.config.encoder_dim, self.config.encoder_dim*self.model_num, self.config.lstm_hidden_dim*self.model_num])

    def forward(self, s):
        # s_encoder = self.model(s)
        if self.config.USE_A_ENCODER:
            output = torch.tanh(self.model(s))
        else:
            output = self.model(s)

        # output_list = []
        # for i in range(self.model_num):
        #     output_list.append(self.output[i](output))

        # return torch.concatenate(output_list, 1)
        return self.output(output)




class FRMA(ARMA):
    def __init__(self, config, RL_name):
        self.config = config

        super(FRMA, self).__init__(config, RL_name)

        self.hc_model = Phase4_encoder(config)
        self.hc_model_target = copy.deepcopy(self.hc_model)
        self.phase4_optimizer = torch.optim.AdamW([
            {'params': self.hc_model.parameters(), 'lr': 1e-3},
            {'params': self.alg_o.encoder_a.parameters(), 'lr': 1e-4}
        ])

        self.phase4_updatetime = 0

        self.hc_error_list = []
        self.hc_error_mean = 0
        self.hc_error_std = 0

    def test_lstm_loss(self, buffer):
        # 测试lstm部署与训练的差距
        MYLOG()
        MYLOG()

 
    def get_hc_before_history(self, state_before_history, with_target=False):
        with torch.no_grad():
            s_encoder = state_before_history.to(state_before_history.device)

            if self.config.USE_A_ENCODER:
                s_encoder = self.alg_s.encoder_a(s_encoder)

            if with_target:
                hc0 = self.hc_model_target(s_encoder)
            else:
                hc0 = self.hc_model(s_encoder)

            if self.config.lstm_or_gru == 0:
                hc0 = torch.concatenate([hc0, hc0*0], 1)

            hc0[hc0.isnan()] = 0
            return hc0

    def update(self, new_buffer):
        

        # self.test_lstm_loss(new_buffer)

        self.phase1(new_buffer)
        self.phase4(new_buffer)
        # self.phase2(new_buffer)
        
        self.phase3(new_buffer)

    def phase4(self, buffer):
        self.buffer_size = buffer.shape[0]

        self.phase4_updatetime = 0
        self.loss_hc_mean = 0
        MYLOG('*'*50 + "训练lstm隐藏值" + '*'*50)
        self.alg_o.actor.load_state_dict(self.alg_s.actor.state_dict())
        
        with torch.no_grad():
            self.state = torch.zeros((buffer.shape[0], self.config.s_dim)).cuda()
            self.history = torch.zeros((buffer.shape[0], self.config.history_data_length)).cuda()
            self.mask = torch.zeros((buffer.shape[0], self.config.history_mask_length)).cuda()

            if self.config.USE_A_ENCODER:
                self.state_before_history = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
            else:
                self.state_before_history = torch.zeros((buffer.shape[0], self.config.s_dim)).cuda()

            self.y = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()

            idx_list = torch.arange(buffer.shape[0])
            for i in range(0, buffer.shape[0], self.config.batch_size):
                batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                if batch_indices.shape[0] < 100:
                    batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]
                
                self.state[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['state']].cuda()
                self.history[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['history']].cuda()
                self.mask[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['mask']].cuda()

                if self.config.USE_A_ENCODER:
                    self.state_before_history[batch_indices.cuda()] = self.alg_s.encoder_a(buffer[batch_indices.unsqueeze(1), self.config.idx_list['state_before_history']].cuda())
                else:
                    self.state_before_history[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['state_before_history']].cuda()

                self.y[batch_indices.cuda()] = self.alg_s.encoder_a(buffer[batch_indices.unsqueeze(1), self.config.idx_list['state']].cuda())

        self.hc_model.train()
        self.hc_model.cuda()
        self.hc_model_target.cuda()
        self.alg_o.encoder_a.train()
        self.phase4_training(torch.arange(buffer.shape[0]).cuda(), config=self.config, string="开始训练phase2")
        self.hc_model.eval()
        self.alg_o.encoder_a.eval()

        self.state, self.history, self.mask, self.hc, self.y = None, None, None, None, None
        
    def temp_training(self, buffer_idx):
        with torch.no_grad():
            hc0 = self.hc_model_target(self.state_before_history[buffer_idx])
            hc0[hc0.isnan()] = 0

            # hc0 = hc0 + 0.2 * torch.randn_like(hc0).to(hc0.device)
            if self.config.lstm_or_gru == 1:
                h0, c0 = torch.split(hc0, [self.config.hc_length, self.config.hc_length], dim=1)
            else:
                h0, c0 = hc0, hc0 * 0
        
        _, hn, cn = self.alg_o.encoder_a(self.history[buffer_idx], self.mask[buffer_idx], h0, c0, output_hcn=True)
        hc = torch.concatenate([hn, cn], 1)

        
        if self.config.USE_A_ENCODER:
            hc_pre = self.hc_model(self.y[buffer_idx])
        else:
            hc_pre = self.hc_model(self.state[buffer_idx])

        self.phase4_updatetime += 1    
        # if self.phase4_updatetime % 7 != 0:
        #     # 更大概率更新hc_model
        #     hc = hc.detach()
        # else:
        #     # 更小概率更新self.alg_o
        #     hc_pre = hc_pre.detach()

        hc = hc.detach()
        
        
        # self.hc_model_target = soft_update_para(self.hc_model, self.hc_model_target, 0.01)
        self.hc_model_target = soft_update_para(self.hc_model, self.hc_model_target, 1)


        is_full_history = self.mask[buffer_idx].all(1)

        if self.config.lstm_or_gru == 1:
            loss_hc = (hc_pre - hc).square()
        else:
            loss_hc = (hc_pre - hn).square()

        # loss_hc[~is_full_history] = (0 * loss_hc[~is_full_history]).detach()
        # loss_hc = loss_hc[~is_full_history]
        loss_hc = loss_hc.mean()
        self.phase4_optimizer.zero_grad()
        loss_hc.backward(retain_graph=True)
        self.phase4_optimizer.step()

        self.loss_hc_mean = loss_hc.mean()

        self.hc_error_list.append(loss_hc.detach())


    @training
    def phase4_training(self, buffer_idx):
        for i in range(self.config.frma_epoch):
            index_rand = torch.randperm(self.buffer_size)
            index = index_rand[: self.config.batch_size]
            # MYLOG(index)
            self.temp_training(index)
        


        with torch.no_grad():
            hc0 = self.hc_model_target(self.state_before_history[buffer_idx])
            hc0[hc0.isnan()] = 0

            # hc0 = hc0 + 0.2 * torch.randn_like(hc0).to(hc0.device)
            if self.config.lstm_or_gru == 1:
                h0, c0 = torch.split(hc0, [self.config.hc_length, self.config.hc_length], dim=1)
            else:
                h0, c0 = hc0, hc0 * 0

        y_pre, hn, cn = self.alg_o.encoder_a(self.history[buffer_idx], self.mask[buffer_idx], h0, c0, output_hcn=True)

        y_diff2 = torch.square(y_pre - self.y[buffer_idx])
        loss_lstm = y_diff2.mean()

        self.phase2_optimizer.zero_grad()
        loss_lstm.backward(retain_graph=True)
        self.phase2_optimizer.step()


        # self.hc_model_target = soft_update_para(self.hc_model, self.hc_model_target, 0.01)

        if self.config.env_name.startswith('fusion-'):
            l, c, a = torch.split(y_diff2, [self.config.hidden_width, self.config.fusion_cnn_hidden_width, self.config.fusion_attention_hidden_width], 1)
            return f"向量损失值:{l.mean():.9f}\t图像损失值:{c.mean():.9f}\tX点损失值:{a.mean():.9f}\thc损失值:{self.loss_hc_mean:.9f}"
        else:
            return f"encoder损失值:{loss_lstm.mean():.9f}\thc损失值:{self.loss_hc_mean:.9f}"

    def get_important_data(self):
        key_list, value_list = self.alg_o.get_important_data()

        key_list = key_list + ['log_p']
        value_list = value_list + [self.log_p_mean, self.log_p_std]
        key_list = key_list + ['std']
        value_list = value_list + [self.std_mean, self.std_std]
        key_list = key_list + ['hc_error']
        value_list = value_list + [torch.Tensor(self.hc_error_list).mean().item(), torch.Tensor(self.hc_error_list).std().item()]
        return key_list, value_list