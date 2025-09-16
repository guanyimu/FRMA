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
from algorithm.network.critic import *
from algorithm.network.actor import *
from algorithm.utils.basic_model import *


class TD3(RL_base):
    def __init__(self, config, encoder_name, input_type):
        
        self.input_type = input_type
        assert input_type in ['s', 'o']

        self.encoder_name = encoder_name
        
        self.std_type = 2

        self.config = config
        self.lr_a = 2e-4
        self.lr_c = 1e-3
        self.gamma = 0.99
        self.lamda = 0.95
        self.epsilon = 0.2
        self.entropy_coe = 0.01

        self.action_noise_std = 0.1*(self.config.a_max - self.config.a_min) * 0.5
        self.action_noise_thre = 0.5*(self.config.a_max - self.config.a_min) * 0.5

        self.train_step = 0
        self.actor_loss = 0
        self.critic_fun = Critic_2Q
        self.actor_fun = Actor
        
        super(TD3, self).__init__(config, encoder_name)

        self.with_encoder = True


        self.critic_optimizer = torch.optim.Adam([
            {'params': self.critic.parameters(), 'lr': self.lr_c},
            {'params': self.encoder_c.parameters(), 'lr': self.lr_c}
        ])

        self.actor_optimizer = torch.optim.Adam([
            {'params': self.actor.parameters(), 'lr': self.lr_a},
            {'params': self.encoder_a.parameters(), 'lr': self.lr_a}
        ])

        self.critic_target = copy.deepcopy(self.critic)
        self.encoder_c_target = copy.deepcopy(self.encoder_c)

        self.actor.log_std.requires_grad = False
        self.actor.log_std.data = torch.min(self.actor.log_std.data, torch.log(torch.tensor([1])))
        self.actor.log_std_max.data = torch.min(self.actor.log_std_max.data, torch.log(torch.tensor([1])))
        self.actor_target = copy.deepcopy(self.actor)
        self.encoder_a_target = copy.deepcopy(self.encoder_a)


    def end_train(self):
        if self.with_encoder:
            self.actor.log_std_max.data = self.actor.log_std_max.data - 0.01

    def get_important_data(self):
        return [], []

    def get_a_noise(self, data):
        return torch.randn((data.shape[0], self.config.a_dim)).to(data.device)

    @training
    def update_agent(self, buffer_idx):

        with torch.no_grad():
            # a_next = self.actor_target.get_a_and_log_td3(self.get_encoder('a', True, 'next', buffer_idx), self.get_a_noise(buffer_idx), 0.2)
            # a_next = self.actor_target.get_a_and_log(self.get_encoder('a', True, 'next', buffer_idx), self.get_a_noise(buffer_idx))[0]

            a_next = self.actor_target.get_a_no_noise(self.get_encoder('a', True, 'next', buffer_idx))
            a_next = (a_next + (torch.randn(a_next.shape).cuda()*self.action_noise_std).clamp(-self.action_noise_thre, self.action_noise_thre)).clamp(self.config.a_min, self.config.a_max)

            Q_next = self.critic_target.get_q(self.get_encoder('c', True, 'next', buffer_idx), a_next)
            target_Q_critic = self.get_buffer_data('reward', buffer_idx) * 0.1 + self.gamma * (1 - self.get_buffer_data('done', buffer_idx)) * Q_next

        # Compute current Q
        current_Q1, current_Q2 = self.critic.get_2_q(self.get_encoder('c', False, 'now', buffer_idx), self.get_buffer_data('action', buffer_idx))
        critic_loss = F.mse_loss(current_Q1, target_Q_critic.detach()) + F.mse_loss(current_Q2, target_Q_critic.detach())

        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        self.critic_optimizer.step()


        if self.train_step % 3 == 0:
            # a_noise = self.get_a_noise(buffer_idx)
            # Compute actor loss
            # a = self.actor.get_a_and_log_td3(self.get_encoder('a', False, 'now', buffer_idx), a_noise, 1e-5)
            # a = self.actor.get_a_and_log(self.get_encoder('a', False, 'now', buffer_idx), a_noise)[0]

            a = self.actor.get_a_no_noise(self.get_encoder('a', False, 'now', buffer_idx))
            Q1, Q2 = self.critic.get_2_q(self.get_encoder('c', False, 'now', buffer_idx).detach(), a)

            # actor_loss = -torch.min(Q1, Q2).mean()
            actor_loss = -Q1.mean()

            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward(retain_graph=True)
            self.actor_optimizer.step()

            self.actor_loss = actor_loss.mean().item()
            
            self.critic_target = soft_update_para(self.critic, self.critic_target, 0.005)
            self.encoder_c_target = soft_update_para(self.encoder_c, self.encoder_c_target, 0.005)
            self.actor_target = soft_update_para(self.actor, self.actor_target, 0.005)
            self.encoder_a_target = soft_update_para(self.encoder_a, self.encoder_a_target, 0.005)

        self.train_step += 1


        return f"critic损失值:{critic_loss.mean():.3f}\tactor损失值:{self.actor_loss:.3f}"
