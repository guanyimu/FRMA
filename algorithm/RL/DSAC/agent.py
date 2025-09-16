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
from algorithm.RL.DSAC.network import *
from algorithm.utils.basic_model import soft_update_para
from algorithm.utils.folder_process import MYLOG

class DSAC(RL_base):
    def __init__(self, config, encoder_name):

        self.encoder_name = encoder_name
        
        self.critic_fun = Critic
        self.actor_fun = Actor

        self.config = config
        self.lr_a = 3e-4
        self.lr_c = 3e-4
        self.gamma = 0.99
        self.lamda = 0.95
        self.epsilon = 0.2
        self.entropy_coe = 0.01
        self.tau = 0.01


        self.train_step = 0
        super(DSAC, self).__init__(config, encoder_name)

        self.mean_std1= nn.Parameter(-torch.zeros(1), requires_grad=False)
        self.mean_std2= nn.Parameter(-torch.zeros(1), requires_grad=False)

        self.adaptive_alpha = False

        if self.adaptive_alpha:
            # create entropy coefficient
            self.log_alpha = nn.Parameter(torch.tensor(0, dtype=torch.float32))
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.lr_a)
        
    def get_important_data(self):
        self.important_data_list = []
        return_list = []

        self.important_data_list.append("alpha")
        return_list = return_list + [self.__get_alpha(), 0]
        return return_list

    def end_train(self):
        # self.actor.log_std.data = self.actor.log_std.data - 0.05
        # self.critic_target = copy.deepcopy(self.critic)
        # self.actor_target = copy.deepcopy(self.actor)
        self.actor.eval()
        self.critic.eval()
        self.actor_target.eval()
        self.critic_target.eval()

        if self.encoder_name != 'none':
            self.encoder_target = copy.deepcopy(self.encoder)
            self.encoder.eval()
            self.encoder_target.eval()

    def before_train(self):

        self.train_step = 0
        self.actor.train()
        self.critic.train()
        self.actor_target.eval()
        self.critic_target.eval()

        if self.adaptive_alpha:
            self.alpha = self.log_alpha.data.exp().cuda()
            MYLOG(f"alpha置{self.alpha}")

        
    @training
    def update_agent(self, buffer_idx):
        history_now, a_critic, history_next, mask_now, mask_next, s_now, s_next, r_now, d_now = self.get_train_need_data(buffer_idx)

        if self.encoder_name == 'none':
            encoder = s_now
            encoder_next = s_next
        else:
            encoder = self.encoder(history_now, mask_now)
            encoder_next = self.encoder_target(history_next, mask_next)

        critic_loss = self.__compute_loss_q(encoder, a_critic, r_now, encoder_next, d_now)

        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()

        

        self.critic_target = soft_update_para(self.critic, self.critic_target)

        self.train_step += 1
        if self.train_step % 5 ==0:
            for p in self.critic.parameters():
                p.requires_grad = False

            self.actor_optimizer.zero_grad()
            actor_loss, new_log_prob = self.__compute_loss_policy(encoder)
            actor_loss.backward()
            self.actor_optimizer.step()

            for p in self.critic.parameters():
                p.requires_grad = True
            self.actor_target = soft_update_para(self.actor, self.actor_target)

            if self.adaptive_alpha:
                self.alpha_optimizer.zero_grad()
                loss_alpha = self.__compute_loss_alpha(new_log_prob)
                loss_alpha.backward()
                self.alpha_optimizer.step()

        return f"critic损失值:{critic_loss.mean():.3f}"



    def __get_alpha(self, requires_grad=False):
        if self.adaptive_alpha:
            alpha = self.log_alpha.exp()
            if requires_grad:
                return alpha
            else:
                return alpha.item()
        else:
            return 0.2

    def __compute_loss_alpha(self, new_log_prob):
        loss_alpha = (-self.log_alpha * (new_log_prob.detach() - self.config.a_dim).mean())
        return loss_alpha


    def __compute_loss_q(self, obs, act, rew, obs2, done):
        act2, log_prob_act2 = self.actor_target.sample_action(obs2)
        # act2, (_, log_prob_act2) = self.actor_target.sample_action(obs2)

        q1, q1_std, q2, q2_std = self.critic.get_2_q(obs, act)

        def get_q_value(mean, std):
            normal = Normal(torch.zeros_like(mean), torch.ones_like(std))
            z = normal.sample()
            z = torch.clamp(z, -3, 3)
            q_value = mean + torch.mul(z, std)
            return q_value

        q1_next, q1_next_std, q2_next, q2_next_std = self.critic_target.get_2_q(obs2, act2)
        q1_next_sample = get_q_value(q1_next, q1_next_std)
        q2_next_sample = get_q_value(q2_next, q2_next_std)


        q_next = torch.min(q1_next, q2_next)
        q_next_sample = torch.where(q1_next < q2_next, q1_next_sample, q2_next_sample)

        target_q1, target_q1_bound = self.__compute_target_q(
            rew,
            done,
            q1.detach(),
            self.mean_std1.detach(),
            q_next.detach(),
            q_next_sample.detach(),
            log_prob_act2.detach(),
        )
        
        target_q2, target_q2_bound = self.__compute_target_q(
            rew,
            done,
            q2.detach(),
            self.mean_std2.detach(),
            q_next.detach(),
            q_next_sample.detach(),
            log_prob_act2.detach(),
        )

        q1_std_detach = torch.clamp(q1_std, min=0.).detach()
        q2_std_detach = torch.clamp(q2_std, min=0.).detach()
        bias = 0.1

        q1_loss = torch.mean(-(target_q1 - q1).detach() / ( torch.pow(q1_std_detach, 2)+ bias)*q1
            -((torch.pow(q1.detach() - target_q1_bound, 2)- q1_std_detach.pow(2) )/ (torch.pow(q1_std_detach, 3) +bias)
            )*q1_std
        )

        q2_loss = torch.mean(-(target_q2 - q2).detach() / ( torch.pow(q2_std_detach, 2)+ bias)*q2
            -((torch.pow(q2.detach() - target_q2_bound, 2)- q2_std_detach.pow(2) )/ (torch.pow(q2_std_detach, 3) +bias)
            )*q2_std
        )


        return q1_loss + q2_loss

    def __compute_target_q(self, r, done, q,q_std, q_next, q_next_sample, log_prob_a_next):
        target_q = r + (1 - done) * self.gamma * (
            q_next - self.__get_alpha() * log_prob_a_next
        )
        td_bound = 3 * q_std
        difference = torch.clamp(target_q - q, -td_bound, td_bound)
        target_q_bound = q + difference
        return target_q.detach(), target_q_bound.detach()

    def __compute_loss_policy(self, obs):
        new_act, new_log_prob = self.actor.sample_action(obs)
        # new_act, (_, new_log_prob) = self.actor.sample_action(obs)
        q1, _, q2, _ = self.critic.get_2_q(obs, new_act)
        loss_policy = (self.__get_alpha() * new_log_prob - torch.min(q1,q2)).mean()
        entropy = -new_log_prob.detach().mean()
        return loss_policy, new_log_prob


