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
from algorithm.RL.SAC.agent import *
from algorithm.RL.TD3.agent import *
from algorithm.RL.DSAC_T.agent import *
from algorithm.utils.basic_model import soft_update_para
from algorithm.utils.folder_process import MYLOG


class FullState(nn.Module):
    def __init__(self, config, RL_name):
        self.config = config

        super(FullState, self).__init__()

        if RL_name == 'PPO':
            self.alg_s = PPO(config, 'mlp', 's')
        elif RL_name == 'SAC':
            self.alg_s = SAC(config, 'mlp', 's')
        elif RL_name == 'DSACT':
            self.alg_s = DSACT(config, 'mlp', 's')
        elif RL_name == 'TD3':
            self.alg_s = TD3(config, 'mlp', 's')

        self.RL_name = RL_name
        self.log_p_mean = 0
        self.log_p_std = 0
        self.std_mean = 0
        self.std_std = 0

    def get_hc_before_history(self, buffer):
        with torch.no_grad():
            hc0 = torch.zeros((buffer.shape[0], 2 * self.config.hc_length)).to(buffer.device)
            return hc0

    def forward(self, data):
        s, noise, history, mask, h0, c0 = torch.split(data, [self.config.s_dim, self.config.a_dim, self.config.history_data_length, self.config.history_mask_length, self.config.hc_length, self.config.hc_length], dim=1)

        encoder = self.alg_s.encoder_a(s)
        
        if self.RL_name == 'TD3':
            action = self.alg_s.actor.get_a_no_noise(encoder)
            action = (action + (noise*self.alg_s.action_noise_std).clamp(-self.alg_s.action_noise_thre, self.alg_s.action_noise_thre)).clamp(self.config.a_min, self.config.a_max)
        else:
            action = self.alg_s.actor.sample_action(encoder, noise)

        hn = cn = torch.zeros(self.config.hc_length)
        return torch.concatenate([action.squeeze(0), hn, cn])

    def get_q(self, buffer):
        self.alg_s.buffer_cpu = buffer
        idx_list = torch.arange(buffer.shape[0])
        self.loss_q = torch.zeros((buffer.shape[0], 1)).cuda()
        for i in range(0, buffer.shape[0], self.config.batch_size):
            batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

            if batch_indices.shape[0] < 100:
                batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]
            target_Q_critic, current_Q1, current_Q2 = self.alg_s.get_target_q(batch_indices.cuda())
            self.loss_q[batch_indices] = torch.square(target_Q_critic - current_Q1) + torch.square(target_Q_critic - current_Q2)

        self.alg_s.buffer_cpu = None

        return self.loss_q

    def get_log_p(self, buffer):
        with torch.no_grad():
            encoder_s = self.alg_s.encoder_a(buffer[:, self.config.idx_list['state']].cuda())
            log_p = self.alg_s.actor.get_dist(encoder_s).log_prob(buffer[:, self.config.idx_list['action']].cuda())
            
            std = self.alg_s.actor.get_mean_and_std(encoder_s)[1]
            self.std_list.append(std)
            self.log_p_list.append(log_p)

            return log_p
    
    def get_log_p_for_ppo(self, buffer):
        with torch.no_grad():
            idx_list = torch.arange(buffer.shape[0])
            self.log_p_list = []
            self.std_list = []
            for i in range(0, buffer.shape[0], self.config.batch_size):
                batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                if batch_indices.shape[0] < 100:
                    batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]
                buffer[batch_indices.unsqueeze(1), self.config.idx_list['log_p']] = self.get_log_p(buffer[batch_indices]).cpu()

            MYLOG(f"{buffer.shape[0]}个数据统计log_p与std")
            self.log_p_mean = torch.concatenate(self.log_p_list).clamp(-10, 10).mean().cpu().detach().item()
            self.log_p_std = torch.concatenate(self.log_p_list).clamp(-10, 10).std().cpu().detach().item()
            self.std_mean = torch.concatenate(self.std_list).clamp(-10, 10).mean().cpu().detach().item()
            self.std_std = torch.concatenate(self.std_list).clamp(-10, 10).std().cpu().detach().item()

    def update(self, new_buffer):
        self.alg_s.update(new_buffer)

    def get_important_data(self):
        key_list, value_list = self.alg_s.get_important_data()

        key_list = key_list + ['log_p']
        value_list = value_list + [self.log_p_mean, self.log_p_std]
        key_list = key_list + ['std']
        value_list = value_list + [self.std_mean, self.std_std]
        return key_list, value_list
        