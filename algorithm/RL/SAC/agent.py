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


class SAC(RL_base):
    def __init__(self, config, encoder_name, input_type):
        
        self.input_type = input_type
        assert input_type in ['s', 'o']

        self.encoder_name = encoder_name
        

        if self.__class__ is SAC:
            # 如果是SAC那就执行，如果是子类那就不执行
            self.critic_fun = Critic_2Q
            self.actor_fun = Actor
            self.adaptive_alpha = True
        
        self.std_type = 1

        self.config = config
        self.lr_a = self.lr_c = 1e-4
        self.lr_alpha = 3e-4
        self.gamma = 0.99

        self.train_step = 0
        self.actor_loss = 0
        super(SAC, self).__init__(config, encoder_name)

        self.with_encoder = True

        # MYLOG("init my sac")

        if self.adaptive_alpha:
            # self.target_entropy = -self.config.a_dim * 0
            self.target_entropy = 0
            self.log_alpha = nn.Parameter(0*torch.ones(1))
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.lr_alpha)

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

    def get_alpha(self):
        if self.adaptive_alpha:
            return self.log_alpha.exp().detach().item()
        else:
            return 0.2 

    def end_train(self):
        if self.with_encoder:
            self.actor.log_std_max.data = self.actor.log_std_max.data - 0.01

    def before_train(self):
        with torch.no_grad():
            if self.adaptive_alpha:
                MYLOG(f"alpha置{self.get_alpha()}")

            # self.critic_target = copy.deepcopy(self.critic)
            # self.encoder_c_target = copy.deepcopy(self.encoder_c)
            # try:
            #     self.actor_target = copy.deepcopy(self.actor)
            #     self.encoder_a_target = copy.deepcopy(self.encoder_a)
            # except:
            #     MYLOG("没有actor_target")

    def get_important_data(self):
        key_list, value_list = [], []
        key_list = key_list + ['alpha'] + ['log_alpha']
        value_list = value_list + [self.get_alpha(), 0] + [np.log(self.get_alpha()), 0]
        return key_list, value_list

    def get_a_noise(self, data):
        return torch.randn((data.shape[0], self.config.a_dim)).to(data.device)

    def get_target_q(self, buffer_idx):
        with torch.no_grad():
            a_next, a_log_next = self.actor.get_a_and_log(self.get_encoder('a', False, 'next', buffer_idx), self.get_a_noise(buffer_idx))
            Q_next = self.critic_target.get_q(self.get_encoder('c', True, 'next', buffer_idx), a_next) - self.get_alpha() * a_log_next
            target_Q_critic = self.get_buffer_data('reward', buffer_idx) * 0.05 + self.gamma * (1 - self.get_buffer_data('done', buffer_idx)) * Q_next

        current_Q1, current_Q2 = self.critic.get_2_q(self.get_encoder('c', False, 'now', buffer_idx), self.get_buffer_data('action', buffer_idx))
        return target_Q_critic, current_Q1, current_Q2

    @training
    def update_agent(self, buffer_idx):
        # buffer_idx = torch.multinomial(self.get_buffer_data('loss_q_for_per', torch.arange(self.buffer_cpu.shape[0]).cuda()).reshape(-1), buffer_idx.shape[0], replacement=False)

        target_Q_critic, current_Q1, current_Q2 = self.get_target_q(buffer_idx)
        critic_loss = F.mse_loss(current_Q1, target_Q_critic.detach()) + F.mse_loss(current_Q2, target_Q_critic.detach())

        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        if check_gradients(self.critic) or check_gradients(self.encoder_c):
            MYLOG("SAC NAN")
        # torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        # torch.nn.utils.clip_grad_norm_(self.encoder_c.parameters(), 0.5)
        self.critic_optimizer.step()


        # if self.train_step % 3 == 0:
        a_noise = self.get_a_noise(buffer_idx)
        # Compute actor loss
        a, log_pi = self.actor.get_a_and_log(self.get_encoder('a', False, 'now', buffer_idx), a_noise)
        Q1, Q2 = self.critic.get_2_q(self.get_encoder('c', False, 'now', buffer_idx).detach(), a)
        Q = torch.min(Q1, Q2)

        Q = self.get_alpha() * log_pi - Q

        actor_loss = Q.mean()

        # Optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        # torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        # torch.nn.utils.clip_grad_norm_(self.encoder_a.parameters(), 0.5)

        if check_gradients(self.actor) or check_gradients(self.encoder_a):
            MYLOG("SAC NAN")
        else:
            self.actor_optimizer.step()

        if self.adaptive_alpha:
            alpha_loss = -(self.log_alpha.exp() * (log_pi+self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            # torch.nn.utils.clip_grad_norm_(self.log_alpha, 0.5)
            self.alpha_optimizer.step()

        self.actor_loss = actor_loss.mean().item()

        self.train_step += 1

        self.critic_target = soft_update_para(self.critic, self.critic_target)
        self.encoder_c_target = soft_update_para(self.encoder_c, self.encoder_c_target)

        return f"critic损失值:{critic_loss.mean():.3f}\tactor损失值:{self.actor_loss:.3f}"
