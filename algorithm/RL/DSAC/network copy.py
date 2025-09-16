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


class CustomBatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=5e-4, affine=True):
        super(CustomBatchNorm1d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

        # 运行时保存均值和方差
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)

    def forward(self, x):
        if self.training:
            # 当前 batch 的均值和方差
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)

            # 更新运行时的均值和方差
            self.running_mean.data = (1 - self.momentum) * self.running_mean.data + self.momentum * batch_mean
            self.running_var.data = (1 - self.momentum) * self.running_var.data + self.momentum * batch_var

        x_normalized = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        return x_normalized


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
        
        self.my_norm = nn.BatchNorm1d(config.s_dim, affine=False, momentum=1e-3)

    def get_mean_and_std(self, s_raw):
        s = torch.tanh(s_raw)

        s = self.model(s)
        mean_ = self.mean_layer(s)

        log_std = self.log_std_layer(s)
        # log_std = self.log_std.expand_as(mean_)
        log_std = torch.clamp(log_std, -20, 0)
        std = torch.exp(log_std)
        return mean_, std
    
    def get_mean_with_std(self, a_raw):
        a_raw = torch.tanh(a_raw)
        mean_ = (a_raw + 1) / 2
        action_mean = mean_ * (self.max_action - self.min_action) + self.min_action
        return action_mean

    def forward(self, s_noise):
        s = s_noise[:, :self.config.s_dim]
        noise = s_noise[:, self.config.s_dim:]

        action_mean, std = self.get_mean_and_std(s)
        action_mean = action_mean + std * noise

        action = self.get_mean_with_std(action_mean)
        return action

    def get_dist(self, s):
        action_mean, std = self.get_mean_and_std(s)
        dist = Normal(action_mean, std)  # Get the Gaussian distribution
        return dist
    
    def sample_action(self, s):
        s = s.reshape((s.shape[0], -1))

        dist = self.get_dist(s)
        a_raw = dist.rsample()
        log_pi0 = dist.log_prob(a_raw).sum(dim=1, keepdim=True)
        log_pi = log_pi0 - (2 * (np.log(2) - a_raw - F.softplus(-2 * a_raw))).sum(dim=1, keepdim=True)
        
        action = self.get_mean_with_std(a_raw)
        return action, (log_pi0, log_pi)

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
        log_std = self.log_std_layer(output).clamp(-20, 2)
        std = torch.exp(log_std)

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

