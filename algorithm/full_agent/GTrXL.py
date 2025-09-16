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
from algorithm.RL.TD3.agent import *
from algorithm.utils.basic_model import soft_update_para
from algorithm.full_agent.full_state import *


class GTrXL(FullState):
    def __init__(self, config, RL_name):
        self.config = config

        super(GTrXL, self).__init__(config, RL_name)
        self.alg_s = None
        if RL_name == 'PPO':
            self.alg_o = PPO(config, 'attention', 'o')
        elif RL_name == 'SAC':
            self.alg_o = SAC(config, 'attention', 'o')
        elif RL_name == 'DSACT':
            self.alg_o = DSACT(config, 'attention', 'o')
        elif RL_name == 'TD3':
            self.alg_o = TD3(config, 'attention', 'o')

    def forward(self, data):
        s, noise, history, mask, h0, c0 = torch.split(data, [self.config.s_dim, self.config.a_dim, self.config.history_data_length, self.config.history_mask_length, self.config.hc_length, self.config.hc_length], dim=1)
        
        encoder, hn, cn = self.alg_o.encoder_a(history, mask, h0, c0)
        action = self.alg_o.actor.sample_action(encoder, noise)
        
        return torch.concatenate([action.squeeze(0), hn.squeeze(0), cn.squeeze(0)])


    def get_log_p(self, buffer):
        with torch.no_grad():
            hc0 = self.get_hc_before_history(buffer[:, self.config.idx_list['state_before_history']].cuda())
            h0, c0 = torch.split(hc0, [self.config.hc_length, self.config.hc_length], dim=1)
        
            encoder_o = self.alg_o.encoder_a(buffer[:, self.config.idx_list['history']].cuda(), buffer[:, self.config.idx_list['mask']].cuda(), h0, c0)
            log_p = self.alg_o.actor.get_dist(encoder_o).log_prob(buffer[:, self.config.idx_list['action']].cuda())


            std = self.alg_o.actor.get_mean_and_std(encoder_o)[1]
            self.std_list.append(std)
            self.log_p_list.append(log_p)
            return log_p
    
    def update(self, new_buffer):
        self.alg_o.update(new_buffer)

    def get_important_data(self):
        key_list, value_list = self.alg_o.get_important_data()

        key_list = key_list + ['log_p']
        value_list = value_list + [self.log_p_mean, self.log_p_std]
        key_list = key_list + ['std']
        value_list = value_list + [self.std_mean, self.std_std]
        return key_list, value_list


        