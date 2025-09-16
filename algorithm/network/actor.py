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
    def __init__(self, config, std_type):
        super(Actor, self).__init__()
        self.config = config
        self.max_action = config.a_max
        self.min_action = config.a_min

        self.model = get_nn([self.config.encoder_dim, self.config.hidden_width])

        self.mean_layer = nn.Linear(config.hidden_width, config.a_dim)
        
        torch.nn.init.xavier_uniform_(self.mean_layer.weight)
        torch.nn.init.constant_(self.mean_layer.bias, 0.1)
        self.std_type = std_type
        # self.std_type = 1

        
        self.log_std_max = nn.Parameter(torch.ones(1, 1) * np.log(1), requires_grad=False)

        if self.std_type == 1:
            # 对于每一个s有不同的std
            # self.log_std = get_nn([self.config.encoder_dim+self.config.a_dim, self.config.hidden_width, self.config.a_dim])
            # self.log_std = get_nn([self.config.encoder_dim, self.config.hidden_width, self.config.a_dim])
            self.log_std = get_nn([self.config.encoder_dim, self.config.a_dim])
        elif self.std_type == 2:
            # 对于每个维度的std都一样
            self.log_std = nn.Parameter(torch.ones(1, config.a_dim) * np.log(0.25), requires_grad=True)
            # self.log_std = nn.Parameter(torch.ones(1, config.a_dim) * np.log(1), requires_grad=False)
        else:
            assert False


    def get_mean_and_std(self, s_encoder):
        s = torch.tanh(self.model(s_encoder))
        mean_ = self.mean_layer(s)

        if self.std_type == 1:
            # log_std = self.log_std(torch.concatenate([s_encoder, torch.tanh(mean_).detach()], 1))
            # log_std = self.log_std(s_encoder)
            # log_std = self.log_std(s)
            # std = torch.sigmoid(log_std)
            # log_std = -torch.sigmoid(log_std) * 5

            # log_std = torch.clamp(log_std, -20, 0.5)
            # log_std = -20 * torch.sigmoid(self.log_std(s_encoder)) + 0.5
            # log_std = torch.clamp(log_std, -5, 0)
            std = torch.sigmoid(self.log_std(s_encoder)) * 0.45 + 0.05
        elif self.std_type == 2:
            log_std = self.log_std.expand_as(mean_)
            # log_std = torch.clamp(log_std, -20, np.log(0.5))
            
            std = torch.exp(log_std)

        return mean_, std
    
    def sample_action(self, s, noise):
        dist = self.get_dist(s)
        action, _ = dist.rsample(noise)

        # action = self.get_mean_and_std(s.reshape((s.shape[0], -1)))[0].squeeze(0)
        return action

    def get_dist(self, s, std_outter_None=None):
        s = s.reshape((s.shape[0], -1))
        action_mean, std = self.get_mean_and_std(s)

        if std_outter_None is not None:
            # 为了td3 允许外面输入方差
            std = std_outter_None

        # dist = TanhGaussDistribution(action_mean, std, self.max_action, self.min_action)
        # dist = ClampNormal(action_mean, std, self.max_action, self.min_action)
        dist = TruncatedNormal(action_mean, std, self.max_action, self.min_action)
        return dist

    def get_a_and_log(self, s, noise):
        dist = self.get_dist(s)
        action, log_p = dist.rsample(noise)

        # log_p = dist.log_prob(action)
        log_p = log_p.mean(dim=1, keepdim=True)

        # return action, log_p.clamp(-10, 10)
        # return action, log_p.clamp(-5, 2)
        # return action, log_p.clamp(-20, 2)
        return action, log_p

    def get_a_no_noise(self, s):
        dist = self.get_dist(s)
        action = dist.get_action()

        return action
