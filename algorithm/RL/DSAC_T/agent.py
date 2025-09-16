import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Beta, Normal
from torch.distributions import MultivariateNormal
from algorithm.utils.sampler import timing_decorator, training
import copy
import time
from algorithm.RL.SAC.agent import *
from algorithm.network.critic import *
from algorithm.network.actor import *
from algorithm.utils.basic_model import soft_update_para


class DSACT(SAC):
    def __init__(self, config, encoder_name, input_type):

        self.critic_fun = Critic_2q_with_std
        self.actor_fun = Actor

        self.adaptive_alpha = True

        self.std_type = 1
        self.tau = 0.005

        self.train_step = 0
        super(DSACT, self).__init__(config, encoder_name, input_type)


        self.actor_loss = 0

        self.actor_target = copy.deepcopy(self.actor)
        self.encoder_a_target = copy.deepcopy(self.encoder_a)

    @training
    def update_agent(self, buffer_idx):
        critic_loss = self.__compute_loss_q(buffer_idx)

        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()

        if self.train_step % 1 == 0:
            self.actor_optimizer.zero_grad()
            actor_loss, new_log_prob = self.__compute_loss_policy(buffer_idx)
            actor_loss.backward()
            self.actor_optimizer.step()

            if self.adaptive_alpha:
                self.alpha_optimizer.zero_grad()
                # loss_alpha = -(self.log_alpha.exp() * (new_log_prob.detach() + self.target_entropy).detach()).mean()
                loss_alpha = -(self.log_alpha.exp() * (new_log_prob.detach() - 0).detach()).mean()
                loss_alpha.backward()
                self.alpha_optimizer.step()

            self.actor_loss = actor_loss.mean().item()

            self.critic_target = soft_update_para(self.critic, self.critic_target)
            self.actor_target = soft_update_para(self.actor, self.actor_target)

            self.encoder_a_target = soft_update_para(self.encoder_a, self.encoder_a_target)
            self.encoder_c_target = soft_update_para(self.encoder_c, self.encoder_c_target)

        
        self.train_step += 1

        return f"critic损失值:{critic_loss.mean():.3f}\tactor损失值:{self.actor_loss:.3f}"

    def __compute_loss_q(self, buffer_idx):
        a_next, a_log_next = self.actor_target.get_a_and_log(self.get_encoder('a', True, 'next', buffer_idx), self.get_a_noise(buffer_idx))

        q1, q1_std, q2, q2_std = self.critic.get_2_q(self.get_encoder('c', False, 'now', buffer_idx), self.get_buffer_data('action', buffer_idx))

        if self.critic.mean_std1.data.item() < 0:
            self.critic.mean_std1.data = torch.mean(q1_std.detach())
        else:
            self.critic.mean_std1.data = (1 - self.tau) * self.critic.mean_std1 + self.tau * torch.mean(q1_std.detach())

        if self.critic.mean_std2.data.item() < 0:
            self.critic.mean_std2.data = torch.mean(q2_std.detach())
        else:
            self.critic.mean_std2.data = (1 - self.tau) * self.critic.mean_std2 + self.tau * torch.mean(q2_std.detach())

        
        def get_q_value(mean, std):
            normal = Normal(torch.zeros_like(mean), torch.ones_like(std))
            z = normal.sample()
            z = torch.clamp(z, -3, 3)
            q_value = mean + torch.mul(z, std)
            return q_value

        q1_next, q1_next_std, q2_next, q2_next_std = self.critic_target.get_2_q(self.get_encoder('c', True, 'next', buffer_idx), a_next)
        q1_next_sample = get_q_value(q1_next, q1_next_std)
        q2_next_sample = get_q_value(q2_next, q2_next_std)


        q_next = torch.min(q1_next, q2_next)
        q_next_sample = torch.where(q1_next < q2_next, q1_next_sample, q2_next_sample)

        def __compute_target_q(buffer_idx, q, q_std, q_next, q_next_sample, log_prob_a_next):
            r = self.get_buffer_data('reward', buffer_idx) * 0.1
            done = self.get_buffer_data('done', buffer_idx)

            target_q = r + (1 - done) * self.gamma * (
                q_next - self.get_alpha() * log_prob_a_next
            )
            target_q_sample = r + (1 - done) * self.gamma * (
                q_next_sample - self.get_alpha() * log_prob_a_next
            )
            td_bound = 3 * q_std
            difference = torch.clamp(target_q_sample - q, -td_bound, td_bound)
            target_q_bound = q + difference
            return target_q.detach(), target_q_bound.detach()

        target_q1, target_q1_bound = __compute_target_q(
            buffer_idx,
            q1.detach(),
            self.critic.mean_std1.detach(),
            q_next.detach(),
            q_next_sample.detach(),
            a_log_next.detach(),
        )
        
        target_q2, target_q2_bound = __compute_target_q(
            buffer_idx,
            q2.detach(),
            self.critic.mean_std2.detach(),
            q_next.detach(),
            q_next_sample.detach(),
            a_log_next.detach(),
        )

        q1_std_detach = torch.clamp(q1_std, min=0.).detach()
        q2_std_detach = torch.clamp(q2_std, min=0.).detach()
        bias = 0.1

        q1_loss = (torch.pow(self.critic.mean_std1, 2) + bias) * torch.mean(
            -(target_q1 - q1).detach() / ( torch.pow(q1_std_detach, 2)+ bias)*q1
            -((torch.pow(q1.detach() - target_q1_bound, 2)- q1_std_detach.pow(2) )/ (torch.pow(q1_std_detach, 3) +bias)
            )*q1_std
        )

        q2_loss = (torch.pow(self.critic.mean_std2, 2) + bias)*torch.mean(
            -(target_q2 - q2).detach() / ( torch.pow(q2_std_detach, 2)+ bias)*q2
            -((torch.pow(q2.detach() - target_q2_bound, 2)- q2_std_detach.pow(2) )/ (torch.pow(q2_std_detach, 3) +bias)
            )*q2_std
        )
        return q1_loss + q2_loss

    def __compute_loss_policy(self, buffer_idx):
        new_act, new_log_prob = self.actor.get_a_and_log(self.get_encoder('a', False, 'now', buffer_idx), self.get_a_noise(buffer_idx))
        q1, _, q2, _ = self.critic.get_2_q(self.get_encoder('c', False, 'now', buffer_idx), new_act)
        loss_policy = (self.get_alpha() * new_log_prob - torch.min(q1,q2)).mean()
        return loss_policy, new_log_prob


