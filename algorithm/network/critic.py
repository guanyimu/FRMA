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


class Critic_2v(nn.Module):
    def __init__(self, config):
        super(Critic_2v, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        self.model1 = get_nn([self.config.encoder_dim, self.config.hidden_width, self.config.hidden_width, 1])
        
        self.model2 = get_nn([self.config.encoder_dim, self.config.hidden_width, self.config.hidden_width, 1])


    def get_2V(self, s):
        v1 = self.model1(s)
        v2 = self.model2(s)

        return v1, v2

    def forward(self, s):
        v1, v2 = self.get_2V(s)

        return torch.min(v1, v2)


class Critic_v(nn.Module):
    def __init__(self, config):
        super(Critic_v, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        self.model1 = get_nn([self.config.encoder_dim, self.config.hidden_width, self.config.hidden_width])

        self.output = nn.Linear(config.hidden_width, 1)


    def forward(self, s):
        v1 = self.output(torch.tanh(self.model1(s)))

        return v1



class critic_q(nn.Module):
    def __init__(self, config):
        super(critic_q, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        self.model = get_nn([self.config.hidden_width + self.config.a_dim, self.config.hidden_width, 1])

    def forward(self, s, a_raw):
        a = (a_raw - self.config.a_min) / (self.config.a_max - self.config.a_min)
        a = a * 2 - 1
        s_a = torch.cat([s, a], 1)

        q = self.model(s_a)

        return q
    
    
class Critic_2Q(nn.Module):  # According to (s,a), directly calculate Q(s,a)
    def __init__(self, config):
        super(Critic_2Q, self).__init__()
        self.config = config
        self.nn1 = critic_q(config)
        self.nn2 = critic_q(config)

    def get_2_q(self, s, a):
        q1 = self.nn1(s, a)
        q2 = self.nn2(s, a)

        return q1, q2
    
    def get_q(self, s, a, norm_layer=None):
        q1, q2 = self.get_2_q(s, a)
        return torch.min(q1, q2)


class critic_q_with_std(nn.Module):
    def __init__(self, config):
        super(critic_q_with_std, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        self.model = get_nn([self.config.encoder_dim + self.config.a_dim, self.config.hidden_width, self.config.hidden_width])

        self.mean_layer = nn.Linear(config.hidden_width, 1)
        self.log_std_layer = nn.Linear(config.hidden_width, 1)

        self.running_std = nn.Parameter(-torch.ones(1), requires_grad=False)


    def forward(self, s, a_raw):
        a = (a_raw - self.config.a_min) / (self.config.a_max - self.config.a_min)
        a = a * 2 - 1
        s_a = torch.cat([s, a], 1)
        output = torch.tanh(self.model(s_a))

        mean = self.mean_layer(output)
        log_std = self.log_std_layer(output)
        std = torch.nn.functional.softplus(log_std)

        return mean, std

    def update_running_std(self, q_std):
        tau = 0.01
        if self.running_std.data.item() < 0:
            self.running_std.data = torch.mean(q_std.detach())
        else:
            self.running_std.data = (1 - tau) * self.running_std + tau * torch.mean(q_std.detach())
    
    
class Critic_2q_with_std(nn.Module):  # According to (s,a), directly calculate Q(s,a)
    def __init__(self, config):
        super(Critic_2q_with_std, self).__init__()
        self.config = config
        self.nn1 = critic_q_with_std(config)
        self.nn2 = critic_q_with_std(config)
        
        self.mean_std1= nn.Parameter(-torch.zeros(1), requires_grad=False)
        self.mean_std2= nn.Parameter(-torch.zeros(1), requires_grad=False)

    def get_2_q(self, s, a):
        mean1, std1 = self.nn1(s, a)
        mean2, std2 = self.nn2(s, a)

        return mean1, std1, mean2, std2
