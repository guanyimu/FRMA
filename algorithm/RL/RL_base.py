import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
import copy
import time
from algorithm.encoder.attention import *
from algorithm.encoder.lstm import *
from algorithm.encoder.mlp import *
from algorithm.utils.basic_model import soft_update_para


class RL_base(nn.Module):
    def __init__(self, config, encoder_name):
        super(RL_base, self).__init__()

        self.encoder_name = encoder_name

        if encoder_name == 'mlp':
            self.encoder_fun = MLP_Encoder
        elif encoder_name == 'lstm':
            self.encoder_fun = LSTM_Encoder
        elif encoder_name == 'attention':
            self.encoder_fun = Attention_Encoder
        else:
            assert False
            
        self.config = config

        self.init_encoder()

        self.MSELoss = torch.nn.MSELoss()

        self.buffer_cpu = torch.empty((0, self.config.all_dim)).cpu()

    def init_encoder(self):
        self.critic = self.critic_fun(self.config)
        self.actor = self.actor_fun(self.config, self.std_type)
        self.encoder_a = self.encoder_fun(self.config)
        self.encoder_c = self.encoder_fun(self.config)

    def update(self, new_buffer, max_action_var=None):
        # 保存若干个整episode
        self.buffer_cpu = new_buffer.cpu().clone()
        self.before_train()

        self.actor.train()
        self.critic.train()
        self.encoder_a.train()
        self.encoder_c.train()
        self.update_agent(torch.arange(self.buffer_cpu.shape[0]).cuda(), config=self.config, string="开始训练agent")
        self.actor.eval()
        self.critic.eval()
        self.encoder_a.eval()
        self.encoder_c.eval()

        self.end_train()
        self.buffer_cpu = None

    def end_train(self):
        pass
    
    def before_train(self):
        pass

    def get_buffer_data(self, string, idx):
        return self.buffer_cpu[idx.unsqueeze(1).cpu(), self.config.idx_list[string]].cuda().detach()

    def get_encoder(self, ac, is_target, now_next, idx):
        if self.with_encoder:
            # 除了输入的参数,还需要考虑self.input_type
            if self.input_type == 's':
                # mlp
                if now_next == 'now':
                    x = self.get_buffer_data('state', idx)
                elif now_next == 'next':
                    x = self.get_buffer_data('state_next', idx)

                if ac == 'a':
                    if is_target:
                        encoder_need = self.encoder_a_target(x)
                    else:
                        encoder_need = self.encoder_a(x)
                elif ac == 'c':
                    if is_target:
                        encoder_need = self.encoder_c_target(x)
                    else:
                        encoder_need = self.encoder_c(x)
            else:
                # lstm
                if now_next == 'now':
                    x = self.get_buffer_data('history', idx)
                    mask = self.get_buffer_data('mask', idx)
                elif now_next == 'next':
                    x = self.get_buffer_data('history_next', idx)
                    mask = self.get_buffer_data('mask_next', idx)

                # assert 'RLLSTM' in self.config.agent_name
                h0 = c0 = torch.zeros((x.shape[0], self.config.hc_length)).cuda()
                if ac == 'a':
                    if is_target:
                        encoder_need = self.encoder_a_target(x, mask, h0, c0)
                    else:
                        encoder_need = self.encoder_a(x, mask, h0, c0)
                elif ac == 'c':
                    if is_target:
                        encoder_need = self.encoder_c_target(x, mask, h0, c0)
                    else:
                        encoder_need = self.encoder_c(x, mask, h0, c0)
        else:
            # 这个是用来训练ARMA第三阶段的,这时候就没有target的区分了
            if now_next == 'now':
                if ac == 'a':
                    if is_target:
                        encoder_need = self.encoder_a_target_tensor[idx]
                        # encoder_need = self.encoder_a_tensor[idx]
                    else:
                        encoder_need = self.encoder_a_tensor[idx]
                elif ac == 'c':
                    if is_target:
                        encoder_need = self.encoder_c_target_tensor[idx]
                        # encoder_need = self.encoder_c_tensor[idx]
                    else:
                        encoder_need = self.encoder_c_tensor[idx]
            elif now_next == 'next':
                if ac == 'a':
                    if is_target:
                        encoder_need = self.encoder_a_target_next_tensor[idx]
                        # encoder_need = self.encoder_a_next_tensor[idx]
                    else:
                        encoder_need = self.encoder_a_next_tensor[idx]
                elif ac == 'c':
                    if is_target:
                        encoder_need = self.encoder_c_target_next_tensor[idx]
                        # encoder_need = self.encoder_c_next_tensor[idx]
                    else:
                        encoder_need = self.encoder_c_next_tensor[idx]
        return encoder_need
