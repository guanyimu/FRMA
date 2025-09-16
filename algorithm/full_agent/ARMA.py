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
from algorithm.full_agent.RMA import *
from algorithm.utils.folder_process import MYLOG


class ARMA(RMA):
    def __init__(self, config, RL_name):
        self.config = config

        super(ARMA, self).__init__(config, RL_name)


    def update(self, new_buffer):
        self.phase1(new_buffer)
        self.phase2(new_buffer)
        self.phase3(new_buffer)

    def phase3(self, buffer):
        MYLOG('*'*50 + "训练环境编码不失配" + '*'*50)
        self.alg_o.critic.load_state_dict(self.alg_s.critic.state_dict())


        with torch.no_grad():
            self.alg_s.buffer_cpu = buffer

            try:
                self.alg_o.encoder_a_target_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
                self.alg_o.encoder_a_target_next_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
                idx_list = torch.arange(buffer.shape[0]).cuda()
                self.alg_o.actor_target.load_state_dict(self.alg_s.actor_target.state_dict())
                for i in range(0, buffer.shape[0], self.config.batch_size):
                    batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                    if batch_indices.shape[0] < 100:
                        batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]

                    self.alg_o.encoder_a_target_tensor[batch_indices] = self.alg_s.get_encoder('a', True, 'now', batch_indices)
                    self.alg_o.encoder_a_target_next_tensor[batch_indices] = self.alg_s.get_encoder('a', True, 'next', batch_indices)
            except AttributeError:
                MYLOG('没有actor_target')

            try:
                self.alg_o.encoder_c_target_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
                self.alg_o.encoder_c_target_next_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
                idx_list = torch.arange(buffer.shape[0]).cuda()
                self.alg_o.critic_target.load_state_dict(self.alg_s.critic_target.state_dict())
                for i in range(0, buffer.shape[0], self.config.batch_size):
                    batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                    if batch_indices.shape[0] < 100:
                        batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]

                    self.alg_o.encoder_c_target_tensor[batch_indices] = self.alg_s.get_encoder('c', True, 'now', batch_indices)
                    self.alg_o.encoder_c_target_next_tensor[batch_indices] = self.alg_s.get_encoder('c', True, 'next', batch_indices)
            except AttributeError:
                MYLOG('没有critic_target')

            try:
                self.alg_o.log_alpha.data = self.alg_s.log_alpha.data
            except AttributeError:
                MYLOG('没有log_alpha')


            self.alg_o.encoder_a_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
            self.alg_o.encoder_a_next_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()

            self.alg_o.encoder_c_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()
            self.alg_o.encoder_c_next_tensor = torch.zeros((buffer.shape[0], self.config.encoder_dim)).cuda()

            idx_list = torch.arange(buffer.shape[0])
            for i in range(0, buffer.shape[0], self.config.batch_size):
                batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                if batch_indices.shape[0] < 100:
                    batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]

                hc = self.get_hc_before_history(self.alg_s.buffer_cpu[batch_indices.unsqueeze(1), self.config.idx_list['state_before_history']].cuda())
                hc_next = self.get_hc_before_history(self.alg_s.buffer_cpu[batch_indices.unsqueeze(1), self.config.idx_list['state_before_history_next']].cuda())
                # 动作是要部署的,用自己的
                self.alg_o.encoder_a_tensor[batch_indices] = self.alg_o.encoder_a(
                    self.alg_s.get_buffer_data('history', batch_indices), 
                    self.alg_s.get_buffer_data('mask', batch_indices),
                    hc[:, :self.config.hc_length],
                    hc[:, self.config.hc_length:],
                    )
                self.alg_o.encoder_a_next_tensor[batch_indices] = self.alg_o.encoder_a(
                    self.alg_s.get_buffer_data('history_next', batch_indices), 
                    self.alg_s.get_buffer_data('mask_next', batch_indices),
                    hc_next[:, :self.config.hc_length],
                    hc_next[:, self.config.hc_length:]
                    )
                
                # critic不用部署
                self.alg_o.encoder_c_tensor[batch_indices] = self.alg_s.get_encoder('c', False, 'now', batch_indices)
                self.alg_o.encoder_c_next_tensor[batch_indices] = self.alg_s.get_encoder('c', False, 'next', batch_indices)

            self.alg_s.buffer_cpu = None

        # 在这里才能调过来,否则前面计算self.alg_o.encoder_a_tensor不对
        self.alg_o.with_encoder = False
        
        # 不知道这里是干嘛的
        
        # self.alg_o.buffer_cuda = buffer.cuda()
        # self.alg_o.before_train()

        # self.alg_s.buffer_cuda = buffer.cuda()
        # self.alg_s.before_train()

        self.alg_o.update(buffer)

        self.alg_o.encoder_a_tensor = None
        self.alg_o.encoder_c_tensor = None
        self.alg_o.encoder_a_next_tensor = None
        self.alg_o.encoder_c_next_tensor = None
            