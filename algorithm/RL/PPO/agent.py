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
from algorithm.network.actor import *
from algorithm.network.critic import *
from algorithm.utils.basic_model import soft_update_para


class PPO(RL_base):
    def __init__(self, config, encoder_name, input_type):
        set_seed(0)
        
        self.config = config
        self.lr_a = 1e-4
        self.lr_c = 1e-4
        self.gamma = 0.99
        self.epsilon = 0.2

        self.std_type = 1

        self.input_type = input_type
        assert input_type in ['s', 'o']
        
        self.critic_fun = Critic_v
        self.actor_fun = Actor
        
        self.adv_tensor = None
        self.v_target_tensor = None

        self.with_encoder = True

        self.encoder_name = encoder_name
        
        super(PPO, self).__init__(config, encoder_name)

        self.critic_optimizer = torch.optim.Adam([
            {'params': self.critic.parameters(), 'lr': self.lr_c},
            {'params': self.encoder_c.parameters(), 'lr': self.lr_c}
        ])

        # self.actor_optimizer = torch.optim.Adam([
        #     {'params': self.actor.model.parameters(), 'lr': self.lr_a},
        #     {'params': self.actor.mean_layer.parameters(), 'lr': self.lr_a},
        #     {'params': self.actor.log_std, 'lr': 1e-3},
        #     {'params': self.encoder_a.parameters(), 'lr': self.lr_a}
        # ])

        self.actor_optimizer = torch.optim.Adam([
            {'params': self.actor.parameters(), 'lr': self.lr_a},
            {'params': self.encoder_a.parameters(), 'lr': self.lr_a}
        ])

    def end_train(self):
        self.v_target_tensor = None
        self.adv_tensor = None

        # if self.with_encoder:
        #     self.actor.log_std_max.data = self.actor.log_std_max.data - 0.01

    @timing_decorator
    def before_train(self):
        with torch.no_grad():
            idx = torch.arange(self.buffer_cpu.shape[0]).cuda()

            adv = []
            gae = 0

            vs = torch.zeros((self.buffer_cpu.shape[0], 1)).cuda()
            vs_ = torch.zeros((self.buffer_cpu.shape[0], 1)).cuda()

            idx_list = torch.arange(self.buffer_cpu.shape[0]).cuda()
            for i in range(0, self.buffer_cpu.shape[0], self.config.batch_size):
                batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                if batch_indices.shape[0] < 100:
                    batch_indices = idx_list[self.buffer_cpu.shape[0] - self.config.batch_size:self.buffer_cpu.shape[0]]

                vs[batch_indices] = self.critic(self.get_encoder('c', False, 'now', batch_indices))
                vs_[batch_indices] = self.critic(self.get_encoder('c', False, 'next', batch_indices))

            # vs = self.critic(self.get_encoder('c', False, 'now', torch.arange(self.buffer_cpu.shape[0]).cuda()))
            # vs_ = self.critic(self.get_encoder('c', False, 'next', torch.arange(self.buffer_cpu.shape[0]).cuda()))


            deltas = self.get_buffer_data('reward', idx) * 0.1 + self.gamma * (1.0 - self.get_buffer_data('done', idx)) * vs_ - vs
            for delta, d in zip(reversed(deltas.cpu().flatten().numpy()), reversed(self.get_buffer_data('end_sampling', idx).cpu().flatten().numpy())):
                gae = delta + self.gamma * 0.95 * gae * (1.0 - d)
                adv.insert(0, gae)

            self.adv_tensor = torch.tensor(adv, dtype=torch.float).view(-1, 1).cuda()
            self.v_target_tensor = self.adv_tensor + vs
            # self.v_target_tensor = None
            self.adv_tensor = ((self.adv_tensor - self.adv_tensor.mean()) / (self.adv_tensor.std() + 1e-5))

    def get_important_data(self):
        return [], []

    @training
    def update_agent(self, buffer_idx):
        return self.update_agent_single(buffer_idx)


    def update_agent_single(self, buffer_idx):
        a_logprob = self.get_buffer_data('log_p', buffer_idx)
        adv = self.adv_tensor[buffer_idx]
        v_target = self.v_target_tensor[buffer_idx]

        dist_now = self.actor.get_dist(self.get_encoder('a', False, 'now', buffer_idx))
        dist_entropy = dist_now.entropy().sum(1, keepdim=True)
        
        log_lim = 5
        a_logprob_now = dist_now.log_prob(self.get_buffer_data('action', buffer_idx))
        ratios = torch.exp(a_logprob_now.mean(1, keepdim=True).clamp(-log_lim, log_lim) - a_logprob.mean(1, keepdim=True).clamp(-log_lim, log_lim))
        # ratios = torch.exp(a_logprob_now.mean(1, keepdim=True) - a_logprob.mean(1, keepdim=True))
        ratios = torch.clamp(ratios, min=0.1, max=10)

        surr1 = ratios * adv
        surr2 = torch.clamp(ratios, 1 - self.epsilon, 1 + self.epsilon) * adv
        actor_loss = -torch.min(surr1, surr2) - 0.01 * dist_entropy

        
        self.actor_optimizer.zero_grad()
        actor_loss.mean().backward(retain_graph=True)
        # if check_gradients(self.actor) or check_gradients(self.encoder_a):
        #     MYLOG()
        #     MYLOG()
        # MYLOG(self.actor.log_std.grad)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        # v1, v2 = self.critic.get_2V(self.get_encoder('c', False, 'now', buffer_idx))
        # critic_loss = torch.nn.functional.mse_loss(v_target, v1) + torch.nn.functional.mse_loss(v_target, v2)

        v1 = self.critic(self.get_encoder('c', False, 'now', buffer_idx))
        critic_loss = torch.nn.functional.mse_loss(v_target, v1)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()


        # if self.std_type == 2:
        #     self.actor.log_std.data = torch.clamp(self.actor.log_std, -5, self.actor.log_std_max.item())

        # self.actor.log_std.data = torch.clamp(self.actor.log_std, -5, np.log(0.5))

        return f"actor损失值:{actor_loss.mean():.3f}\tcritic损失值:{critic_loss.mean():.3f}"
  