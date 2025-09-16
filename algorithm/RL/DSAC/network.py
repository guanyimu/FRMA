import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
from algorithm.utils.basic_model import get_nn
import copy
import time
from algorithm.distribution.my_distribution import *


class Actor(nn.Module):
    def __init__(self, config, encoder_name):
        super(Actor, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        if encoder_name == 'none':
            self.model = get_nn(config.actor_none_layer_sizes, activation=torch.nn.Tanh)
        else:
            self.model = get_nn(config.actor_layer_sizes, activation=torch.nn.Tanh)

        self.mean_layer = nn.Linear(config.hidden_width, config.a_dim)
        
        torch.nn.init.xavier_uniform_(self.mean_layer.weight)
        torch.nn.init.constant_(self.mean_layer.bias, 0.1)

        self.log_std_layer = nn.Linear(config.hidden_width, config.a_dim)
        torch.nn.init.xavier_uniform_(self.log_std_layer.weight)
        torch.nn.init.constant_(self.log_std_layer.bias, 0.1)

    def get_mean_and_std(self, s_raw):
        s = torch.tanh(s_raw)

        s = self.model(s)
        mean_ = self.mean_layer(s)

        log_std = self.log_std_layer(s)
        # log_std = self.log_std.expand_as(mean_)
        log_std = torch.clamp(log_std, -20, 0)
        std = torch.exp(log_std)
        return mean_, std

    def forward(self, s_noise):
        s = s_noise[:, :self.config.s_dim]
        noise = s_noise[:, self.config.s_dim:]
        action, _ = self.sample_action(s, noise)
        return action
    
    def sample_action(self, s, noise=None):
        s = s.reshape((s.shape[0], -1))
        action_mean, std = self.get_mean_and_std(s)

        if noise is None:
            noise = torch.rand_like(action_mean)
        dist = TanhGaussDistribution(action_mean, std, self.max_action, self.min_action)
        action, log_p = dist.rsample(noise)
        return action, log_p

class core_critic(nn.Module):
    def __init__(self, config, encoder_name):
        super(core_critic, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        if encoder_name == 'none':
            # self.value = get_nn(config.critic_value_none_layer_sizes)
            # self.adv = get_nn(config.critic_adv_none_layer_sizes)
            self.adv = get_nn(config.critic_adv_none_layer_sizes[:-1])
        else:
            self.model = get_nn(config.critic_layer_sizes)

        self.mean_layer = nn.Linear(config.hidden_width, 1)
        self.log_std_layer = nn.Linear(config.hidden_width, 1)


    def forward(self, s, a_raw):
        s = torch.tanh(s)
        a = (a_raw - self.config.a_min) / (self.config.a_max - self.config.a_min)
        a = a * 2 - 1
        s_a = torch.cat([s, a], 1)

        output = self.adv(s_a)

        mean = self.mean_layer(output)
        # log_std = self.log_std_layer(output).clamp(-20, 10)
        # std = torch.exp(log_std)

        log_std = self.log_std_layer(output)
        std = torch.nn.functional.softplus(log_std)

        return mean, std
    
    
class Critic(nn.Module):  # According to (s,a), directly calculate Q(s,a)
    def __init__(self, config, encoder_name):
        super(Critic, self).__init__()
        self.config = config
        self.nn1 = core_critic(config, encoder_name)
        self.nn2 = core_critic(config, encoder_name)

    def get_2_q(self, s, a):
        mean1, std1 = self.nn1(s, a)
        mean2, std2 = self.nn2(s, a)

        return mean1, std1, mean2, std2

