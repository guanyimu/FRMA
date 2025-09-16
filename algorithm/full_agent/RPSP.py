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
from algorithm.full_agent.RL_LSTM import *
from algorithm.utils.folder_process import MYLOG

class RPSP(RLLSTM):
    def __init__(self, config, RL_name):
        self.config = config

        super(RPSP, self).__init__(config, RL_name)

        if RL_name == 'PPO':
            self.alg_o = PPO(config, 'lstm', 'o')
        elif RL_name == 'SAC':
            self.alg_o = SAC(config, 'lstm', 'o')
        elif RL_name == 'DSACT':
            self.alg_o = DSACT(config, 'lstm', 'o')
        elif RL_name == 'TD3':
            self.alg_o = TD3(config, 'lstm', 'o')

        self.obs_model = get_nn([self.config.encoder_dim+self.config.a_dim, self.config.obs_dim])
        self.phase2_optimizer = torch.optim.AdamW([
            {'params': self.obs_model.parameters(), 'lr': 5e-4},
            {'params': self.alg_o.encoder_a.parameters(), 'lr': 5e-4}
        ])


    def update(self, new_buffer):
        self.alg_o.buffer_cpu = new_buffer.cpu().clone()
        self.alg_o.before_train()

        self.alg_o.actor.train()
        self.alg_o.critic.train()
        self.alg_o.encoder_a.train()
        self.alg_o.encoder_c.train()

        self.phase2(new_buffer)

        self.alg_o.actor.eval()
        self.alg_o.critic.eval()
        self.alg_o.encoder_a.eval()
        self.alg_o.encoder_c.eval()
        self.alg_o.end_train()
        self.alg_o.buffer_cpu = None

    def phase2(self, buffer):
        MYLOG('*'*50 + "训练监督学习" + '*'*50)
        
        with torch.no_grad():
            self.history = torch.zeros((buffer.shape[0], self.config.history_data_length)).cuda()
            self.mask = torch.zeros((buffer.shape[0], self.config.history_mask_length)).cuda()
            self.hc = torch.zeros((buffer.shape[0], 2*self.config.hc_length)).cuda()

            self.obs_next = torch.zeros((buffer.shape[0], self.config.obs_dim)).cuda()
            self.act_now = torch.zeros((buffer.shape[0], self.config.a_dim)).cuda()

            idx_list = torch.arange(buffer.shape[0])
            for i in range(0, buffer.shape[0], self.config.batch_size):
                batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                if batch_indices.shape[0] < 100:
                    batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]
                
                self.history[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['history']].cuda()
                self.mask[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['mask']].cuda()
                self.hc[batch_indices.cuda()] = self.get_hc_before_history(buffer[batch_indices.unsqueeze(1), self.config.idx_list['state_before_history']].cuda())

                self.obs_next[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['obs_next']].cuda()
                self.act_now[batch_indices.cuda()] = buffer[batch_indices.unsqueeze(1), self.config.idx_list['action']].cuda()

        self.alg_o.encoder_a.train()
        self.phase2_training(torch.arange(buffer.shape[0]).cuda(), config=self.config, string="开始训练phase2")
        self.alg_o.encoder_a.eval()
        
        self.y, self.history, self.mask, self.hc = None, None, None, None
        
    
    @training
    def phase2_training(self, buffer_idx):
        x = self.history[buffer_idx]
        mask = self.mask[buffer_idx]

        h0, c0 = torch.split(self.hc[buffer_idx], [self.config.hc_length, self.config.hc_length], dim=1)

        y_pre = self.alg_o.encoder_a(x, mask, h0, c0)

        loss = F.mse_loss(self.obs_model(torch.concatenate([y_pre, self.act_now[buffer_idx]], 1)), self.obs_next[buffer_idx])

        self.phase2_optimizer.zero_grad()
        loss.backward(retain_graph=True)
        self.phase2_optimizer.step()

        str_ppo = self.alg_o.update_agent_single(buffer_idx)

        return f"encoder损失值:{loss.mean():.9f}\t" + str_ppo

        