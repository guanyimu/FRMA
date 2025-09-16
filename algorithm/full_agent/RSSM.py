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
from algorithm.RL.PPO.agent import *
from algorithm.RL.TD3.agent import *
from algorithm.utils.basic_model import soft_update_para
from algorithm.full_agent.full_state import *


class RSSM(FullState):
    def __init__(self, config, RL_name):
        self.config = config

        
        self.rssm_state_dim = 128

        super(RSSM, self).__init__(config, RL_name)
        self.alg_s = None
        if RL_name == 'PPO':
            self.alg_s = PPO(config, 'lstm', 'o')
        elif RL_name == 'SAC':
            self.alg_s = SAC(config, 'lstm', 'o')
        elif RL_name == 'DSACT':
            self.alg_s = DSACT(config, 'lstm', 'o')
        elif RL_name == 'TD3':
            self.alg_s = TD3(config, 'lstm', 'o')
        
        self.prior = get_nn([self.config.hc_length*2, self.rssm_state_dim*2])
        self.post = get_nn([self.config.hc_length*2+ self.config.obs_dim, self.rssm_state_dim*2])
        self.Decoder = get_nn([self.rssm_state_dim, self.config.obs_dim])
        self.RewardHead = get_nn([self.rssm_state_dim, 1])
        self.lstm_model = nn.LSTM(self.rssm_state_dim + self.config.a_dim,  self.config.lstm_hidden_dim, self.config.lstm_layer, batch_first=True)

        self.phase2_optimizer = torch.optim.AdamW([
            {'params': self.prior.parameters(), 'lr': 5e-4},
            {'params': self.post.parameters(), 'lr': 5e-4},
            {'params': self.Decoder.parameters(), 'lr': 5e-4},
            {'params': self.RewardHead.parameters(), 'lr': 5e-4},
            {'params': self.lstm_model.parameters(), 'lr': 5e-4},
        ])

    def forward(self, data):
        s, noise, history, mask, h0, c0 = torch.split(data, [self.config.s_dim, self.config.a_dim, self.config.history_data_length, self.config.history_mask_length, self.config.hc_length, self.config.hc_length], dim=1)
        

        batch_size = history.size(0)
        obs_now = history[:, :self.config.obs_dim]
        history_last = history[:, self.config.obs_dim:]
        history_last = history_last.reshape((batch_size, self.config.history_mask_length, self.config.obs_dim+ self.config.a_dim))
        his_obs, his_act = history_last.split([self.config.obs_dim, self.config.a_dim], 2)
        pe_idx = mask.sum(1).int().view(-1,)-1
        obs_last = his_obs[0, pe_idx]
        act_last = his_act[0, pe_idx]
        
        
        mu, sigma = torch.split(self.post(torch.concatenate([obs_last, h0, c0], 1)), [self.rssm_state_dim,self.rssm_state_dim], dim=1)
        mu = torch.tanh(mu)
        sigma = F.softplus(sigma) + 1e-4
        rssm_state = mu + noise * sigma

        # encoder, hn, cn = self.alg_s.encoder_a(history_new, mask, h0, c0)
        h0 = h0.view((self.config.lstm_layer, self.config.lstm_hidden_dim))
        c0 = c0.view((self.config.lstm_layer, self.config.lstm_hidden_dim))
        encoder, (hn, cn) = self.lstm_model(torch.concatenate([rssm_state, act_last], 1), (h0, c0))
        hn = hn.view((1, -1))
        cn = cn.view((1, -1))
        mu_, sigma_ = torch.split(self.post(torch.concatenate([obs_now, hn, cn], 1)), [self.rssm_state_dim,self.rssm_state_dim], dim=1)
        mu_ = torch.tanh(mu_)
        sigma_ = F.softplus(sigma_) + 1e-4
        rssm_state_ = mu_ + noise * sigma_
        action = self.alg_s.actor.sample_action(rssm_state_, noise)
        
        return torch.concatenate([action.squeeze(0), hn.squeeze(0), cn.squeeze(0)])

    def get_rssm_state(self, buffer, next=False, with_prior=False, out_mu_sigma=False):
        hc0 = self.get_hc_before_history(buffer[:, self.config.idx_list['state_before_history']].cuda())
        h0, c0 = torch.split(hc0, [self.config.hc_length, self.config.hc_length], dim=1)

        if next:
            history = buffer[:, self.config.idx_list['history_next']].cuda()
            mask = buffer[:, self.config.idx_list['mask_next']].cuda()
        else:
            history = buffer[:, self.config.idx_list['history']].cuda()
            mask = buffer[:, self.config.idx_list['mask']].cuda()

        batch_size = history.size(0)
        obs_now = history[:, :self.config.obs_dim]
        history_last = history[:, self.config.obs_dim:]
        history_last = history_last.reshape((batch_size, self.config.history_mask_length, self.config.obs_dim+ self.config.a_dim))
        his_obs, his_act = history_last.split([self.config.obs_dim, self.config.a_dim], 2)
        pe_idx = mask.sum(1).int().view(-1,)-1

        
        h0 = h0.view((batch_size, self.config.lstm_layer, self.config.lstm_hidden_dim)).permute(1, 0, 2).contiguous()
        c0 = c0.view((batch_size, self.config.lstm_layer, self.config.lstm_hidden_dim)).permute(1, 0, 2).contiguous()
        
        for i in range(self.config.history_mask_length):
            need_refresh_mask = (pe_idx>=i)
            now_size = need_refresh_mask.sum().item()
            if now_size == 0:
                break
            obs_last = his_obs[need_refresh_mask, i]
            act_last = his_act[need_refresh_mask, i]

            if with_prior:
                mu, sigma = torch.split(self.prior(torch.concatenate([h0.permute(1, 0, 2).contiguous()[need_refresh_mask].view((now_size, -1)), 
                                                                c0.permute(1, 0, 2).contiguous()[need_refresh_mask].view((now_size, -1))], 1)), 
                                                                [self.rssm_state_dim,self.rssm_state_dim], dim=1)
            else:
                mu, sigma = torch.split(self.post(torch.concatenate([obs_last, 
                                                                    h0.permute(1, 0, 2).contiguous()[need_refresh_mask].view((now_size, -1)), 
                                                                    c0.permute(1, 0, 2).contiguous()[need_refresh_mask].view((now_size, -1))], 1)), 
                                                                    [self.rssm_state_dim,self.rssm_state_dim], dim=1)
            mu = torch.tanh(mu)
            sigma = F.softplus(sigma) + 1e-4
            rssm_state = mu + torch.randn(sigma.size()).cuda() * sigma
            _, (h0[:, need_refresh_mask], h0[:, need_refresh_mask]) = self.lstm_model(torch.concatenate([rssm_state, act_last], 1).unsqueeze(1).contiguous(), (h0[:, need_refresh_mask], c0[:, need_refresh_mask]))
        h0 = h0.permute(1, 0, 2).contiguous().view((batch_size, -1))
        c0 = c0.permute(1, 0, 2).contiguous().view((batch_size, -1))

        if with_prior:
            mu_, sigma_ = torch.split(self.prior(torch.concatenate([h0, c0], 1)), [self.rssm_state_dim,self.rssm_state_dim], dim=1)
        else:
            mu_, sigma_ = torch.split(self.post(torch.concatenate([obs_now, h0, c0], 1)), [self.rssm_state_dim,self.rssm_state_dim], dim=1)
        mu_ = torch.tanh(mu_)
        sigma_ = F.softplus(sigma_) + 1e-4
        rssm_state_ = mu_ + torch.randn(sigma_.size()).cuda() * sigma_

        # if with_prior:
        #     mu_1, sigma_1 = torch.split(self.prior(torch.concatenate([h0, c0], 1)), [self.rssm_state_dim,self.rssm_state_dim], dim=1)
        #     sigma_1 = F.softplus(sigma_1) + 1e-4
        #     # kl = torch.log(sigma_2/sigma_1) + (sigma_1*sigma_1+torch.square(mu_1-mu_2))/(2*torch.square(sigma_2)) - 0.5
        #     kl = torch.log(sigma_1 / sigma_2) + (sigma_2**2 + (mu_2 - mu_1)**2) / (2*sigma_1**2) - 0.5
        #     kl = kl.clamp(-10, 10).mean(1)

        #     return rssm_state_2, kl
        # else:
        #     return rssm_state_2
        
        if out_mu_sigma:
            return mu_, sigma_, rssm_state_
        else:
            return rssm_state_

    def get_log_p(self, buffer):
        with torch.no_grad():
            rssm_state_ = self.get_rssm_state(buffer)

            log_p = self.alg_s.actor.get_dist(rssm_state_).log_prob(buffer[:, self.config.idx_list['action']].cuda())

            std = self.alg_s.actor.get_mean_and_std(rssm_state_)[1]
            self.std_list.append(std)
            self.log_p_list.append(log_p)
            return log_p
    
    def update(self, buffer):
        self.now_buffer = buffer.cuda()
        self.train()
        self.update_rssm(torch.arange(buffer.shape[0]).cuda(), config=self.config, string="开始训练RSSM")
        self.train_ppo(buffer)
        self.eval()
        self.now_buffer = None

    @training
    def update_rssm(self, buffer_idx):
        mu_1, sigma_1, rssm_state_post = self.get_rssm_state(self.now_buffer[buffer_idx.cuda()], with_prior=False, out_mu_sigma=True)
        mu_2, sigma_2, _ = self.get_rssm_state(self.now_buffer[buffer_idx.cuda()], with_prior=True, out_mu_sigma=True)

        loss = F.mse_loss(self.now_buffer[buffer_idx.cuda().unsqueeze(1), self.config.idx_list['reward']], self.RewardHead(rssm_state_post))
        loss += F.mse_loss(self.now_buffer[buffer_idx.cuda().unsqueeze(1), self.config.idx_list['obs']], self.Decoder(rssm_state_post))
        kl = torch.log(sigma_1 / sigma_2) + (sigma_2**2 + (mu_2 - mu_1)**2) / (2*sigma_1**2) - 0.5
        kl = kl.clamp(-10, 10).mean()
        loss += 0.5 * kl

        self.phase2_optimizer.zero_grad()
        loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)
        self.phase2_optimizer.step()


        return f"encoder损失值:{loss.item():.9f}"

    def get_important_data(self):
        key_list, value_list = self.alg_s.get_important_data()

        key_list = key_list + ['log_p']
        value_list = value_list + [self.log_p_mean, self.log_p_std]
        key_list = key_list + ['std']
        value_list = value_list + [self.std_mean, self.std_std]
        return key_list, value_list

    def train_ppo(self, buffer):
        MYLOG('*'*50 + "训练RSSM的PPO" + '*'*50)

        with torch.no_grad():

            self.alg_s.encoder_a_tensor = torch.zeros((buffer.shape[0], self.rssm_state_dim)).cuda()
            self.alg_s.encoder_a_next_tensor = torch.zeros((buffer.shape[0], self.rssm_state_dim)).cuda()
            self.alg_s.encoder_c_tensor = torch.zeros((buffer.shape[0], self.rssm_state_dim)).cuda()
            self.alg_s.encoder_c_next_tensor = torch.zeros((buffer.shape[0], self.rssm_state_dim)).cuda()

            idx_list = torch.arange(buffer.shape[0])
            for i in range(0, buffer.shape[0], self.config.batch_size):
                batch_indices = idx_list[i:i + self.config.batch_size]  # 获取当前批次的索引

                if batch_indices.shape[0] < 100:
                    batch_indices = idx_list[buffer.shape[0] - self.config.batch_size:buffer.shape[0]]

                # 动作是要部署的,用自己的
                self.alg_s.encoder_a_tensor[batch_indices] = self.get_rssm_state(buffer[batch_indices])
                self.alg_s.encoder_a_next_tensor[batch_indices] = self.get_rssm_state(buffer[batch_indices], True)
                
                # critic不用部署
                self.alg_s.encoder_c_tensor[batch_indices] = self.alg_s.encoder_a_tensor[batch_indices]
                self.alg_s.encoder_c_next_tensor[batch_indices] = self.alg_s.encoder_a_next_tensor[batch_indices]

        self.alg_s.with_encoder = False

        self.alg_s.update(buffer)

        self.alg_s.encoder_a_tensor = None
        self.alg_s.encoder_c_tensor = None
        self.alg_s.encoder_a_next_tensor = None
        self.alg_s.encoder_c_next_tensor = None

        