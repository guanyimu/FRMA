import torch
from torch.distributions import Normal, Beta
import numpy as np
import matplotlib.pyplot as plt
import os
EPS = 1e-6
true_log = False

class TanhGaussDistribution:
    def __init__(self, mean, std, act_high_lim, act_low_lim):
        self.mean, self.std = mean.clamp(-10, 10), std
        self.act_high_lim, self.act_low_lim = act_high_lim, act_low_lim

        self.normal = GaussDistribution(self.mean, self.std, act_high_lim, act_low_lim)

        # self.gamma = 1-1e-5
        # self.gamma = 0.2
        self.gamma = 1

    def rsample(self, noise):
        action, log_prob = self.normal.rsample(noise)
        action = action.clamp(-2, 2)
        action_limited = (self.act_high_lim - self.act_low_lim) * (torch.tanh(action) + 1) * 0.5 + self.act_low_lim

        log_prob = log_prob + 2 * np.log((self.act_high_lim-self.act_low_lim) * 0.5) - torch.log(action_limited - self.act_low_lim) - torch.log(self.act_high_lim - action_limited)
        if true_log:
            log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)

        return action_limited, log_prob

    def get_action(self):
        action_limited = (self.act_high_lim - self.act_low_lim) * (torch.tanh(self.mean) + 1) * 0.5 + self.act_low_lim
        return action_limited

    def log_prob(self, action_limited):
        action_01 = (action_limited - self.act_low_lim) / (self.act_high_lim - self.act_low_lim)

        action_ = action_01 * 2 - 1

        # 为了防止nan,处理一下
        # action_ = action_.clamp(-1+EPS, 1-EPS)
        action = torch.atanh(action_)
        action = action.clamp(-2, 2)

        log_prob = self.normal.log_prob(action)

        log_prob = log_prob + 2 * np.log((self.act_high_lim-self.act_low_lim) * 0.5) - torch.log(action_limited - self.act_low_lim) - torch.log(self.act_high_lim - action_limited)
        if true_log:
            log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)
        return log_prob
    
    def entropy(self):
        return self.normal.entropy()


class GaussDistribution:
    def __init__(self, mean, std, act_high_lim, act_low_lim):
        self.mean, self.std = mean, std
        self.act_high_lim, self.act_low_lim = act_high_lim, act_low_lim

    def rsample(self, noise):
        data_raw = self.mean + noise * self.std
        log_prob = -0.5 * np.log(2 * np.pi) - torch.log(self.std) - 0.5 * ((data_raw - self.mean) ** 2) / (self.std ** 2)

        # data = torch.tanh(data_raw)
        # data = (data + 1) / 2
        # data = data * (self.act_high_lim - self.act_low_lim) + self.act_low_lim
        return data_raw, log_prob
    
    def log_prob(self, data):
        # data = (data - self.act_low_lim) / (self.act_high_lim - self.act_low_lim)
        # data = data * 2 - 1
        # data = torch.atanh(data)
        log_prob = -0.5 * np.log(2 * np.pi) - torch.log(self.std) - 0.5 * ((data - self.mean) ** 2) / (self.std ** 2)
        return log_prob
    
    def entropy(self):
        return Normal(self.mean, self.std).entropy()


class ClampNormal:
    def __init__(self, mean, std, act_high_lim, act_low_lim):
        self.mean, self.std = torch.tanh(mean), std
        # self.mean, self.std = torch.clip(mean, -1, 1), std
        self.act_high_lim, self.act_low_lim = act_high_lim, act_low_lim

        self.normal = GaussDistribution(self.mean, self.std, act_high_lim, act_low_lim)

        with torch.no_grad():
            self.batch_size = self.mean.shape[0]

    def rsample(self, noise):
        action, log_prob = self.normal.rsample(noise)
        action_limited = (self.act_high_lim - self.act_low_lim) * (action.clamp(-1, 1) + 1) * 0.5 + self.act_low_lim

        if true_log:
            log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)

        return action_limited, log_prob

    def log_prob(self, action_limited):
        action_01 = (action_limited - self.act_low_lim) / (self.act_high_lim - self.act_low_lim)
        action = action_01 * 2 - 1
        log_prob = self.normal.log_prob(action)

        if true_log:
            log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)
        return log_prob
    
    def entropy(self):
        return Normal(self.mean, self.std).entropy()


# class TruncatedNormal:
#     def __init__(self, mean, std, act_high_lim, act_low_lim, epsilon=0.005):
#         self.mean, self.std = torch.tanh(mean), std
#         # self.mean, self.std = torch.clip(mean, -1, 1), std
#         self.act_high_lim, self.act_low_lim = act_high_lim, act_low_lim
#         self.epsilon = epsilon
#         with torch.no_grad():
#             self.batch_size = self.mean.shape[0]
#         self.truncated_min = -1
#         self.truncated_max = 1
#         if self.batch_size == 1 and False:
#             self.bins = 2000
#             self.a_dim = self.mean.shape[1]
#             self.bin_dis = (self.truncated_max - self.truncated_min) / self.bins
#             self.values = torch.arange(self.truncated_min, self.truncated_max, self.bin_dis).unsqueeze(1).repeat(1, self.a_dim).to(mean.device)
#             self.values = torch.concatenate([self.values, torch.ones((1, self.a_dim)).to(mean.device)], 0)
#             self.probs_rho = torch.exp(-torch.square(self.values - self.mean)/(2*torch.square(self.std))).to(mean.device)
#             self.probs = self.probs_rho[1:] + self.probs_rho[:-1]
#             self.probs = self.probs / self.probs.sum(0)
#             self.probs = self.probs * (1-self.epsilon) + self.epsilon / self.bins
#             self.cum_probs = torch.cumsum(self.probs, dim=0)
#             self.cum_probs = torch.concatenate([torch.zeros((1, self.a_dim)), self.cum_probs], 0)
#             # self.cum_probs = self.cum_probs[1:].contiguous()
#             # EPS = 0.001
#             # self.cum_probs[-1] = self.cum_probs[-1] + EPS
#             # self.cum_probs[0] = self.cum_probs[0] - EPS
#             self.normal = None
#     def rsample(self, noise):
#         # 正态分布转均匀分布
#         noise = 0.5 * (1 + torch.erf(noise / np.sqrt(2))).contiguous()
#         noise = noise.clamp(1e-6, 1-1e-6)
#         if noise.shape[0] == 1 and False:
#             distence = noise - self.cum_probs
#             idx_right = torch.sign(distence).clamp(0, 1).sum(0).clamp(1, self.bins).int()
#             idx_left = idx_right - 1
#             left_dis = noise - self.cum_probs[idx_left, torch.arange((self.a_dim)).to(noise.device)]
#             right_dis = self.cum_probs[idx_right, torch.arange((self.a_dim)).to(noise.device)] - noise
#             left_rate = (right_dis.abs() + EPS*0.5) / (left_dis.abs() + right_dis.abs() + EPS)
#             right_rate = 1 - left_rate
#             left_action = self.values[idx_left, torch.arange(self.a_dim).to(noise.device)]
#             right_action = self.values[idx_right, torch.arange(self.a_dim).to(noise.device)]
#             action = left_action * left_rate + right_action * right_rate
#             # action = left_action * left_rate * 0 + right_action * (right_rate * 0 + 1)
#             # action = self.cum_probs[-1:]
#         else:
#             self.normal = Normal(self.mean, self.std)
#             # -1左边的面积大小
#             self.left_S = self.normal.cdf(-torch.ones_like(self.mean))
#             # [-1,1]之间的面积大小
#             self.V = self.normal.cdf(torch.ones_like(self.mean)) - self.left_S
#             # use_epsilon = (noise > 1-self.epsilon)
#             # epsilon_noise = (noise - (1-self.epsilon)) / self.epsilon
#             # greedy_noise = noise / (1-self.epsilon)
#             # temp = greedy_noise * self.V + self.left_S
#             # greedy_action = self.normal.icdf(temp.clamp(EPS, 1-EPS))
#             # epsilon_action = epsilon_noise * (self.truncated_max - self.truncated_min) + self.truncated_min
#             # action = torch.zeros_like(greedy_action).to(noise.device)
#             # action[use_epsilon] = epsilon_action[use_epsilon]
#             # action[~use_epsilon] = greedy_action[~use_epsilon]
#             # action = self.normal.icdf((noise * self.V + self.left_S).clamp(EPS, 1-EPS))
#             action = self.normal.icdf(noise * self.V + self.left_S)
#         action = (action + 1) * 0.5 * (self.act_high_lim - self.act_low_lim) + self.act_low_lim
#         return action, None
#     def log_prob(self, action_limited):
#         self.normal = Normal(self.mean, self.std)
#         # -1左边的面积大小
#         self.left_S = self.normal.cdf(-torch.ones_like(self.mean))
#         # [-1,1]之间的面积大小
#         self.V = self.normal.cdf(torch.ones_like(self.mean)) - self.left_S
#         action_01 = (action_limited - self.act_low_lim) / (self.act_high_lim - self.act_low_lim)
#         action_ = action_01 * 2 - 1
#         log_prob = self.normal.log_prob(action_)
#         log_prob = log_prob - torch.log(self.V)
#         # log_prob_new = torch.log(log_prob.exp() * (1-self.epsilon) + self.epsilon / (self.truncated_max - self.truncated_min))
#         if true_log:
#             log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)
#         return log_prob
#     def entropy(self):
#         return Normal(self.mean, self.std).entropy()
# class TruncatedNormal:
#     def __init__(self, mean, std, act_high_lim, act_low_lim, epsilon=0.005):
#         self.mean, self.std = torch.tanh(mean), std
#         self.act_high_lim, self.act_low_lim = act_high_lim, act_low_lim
#         self.epsilon = epsilon

#         self.truncated_min = -1
#         self.truncated_max = 1

#         with torch.no_grad():
#             self.batch_size = self.mean.shape[0]

#         if self.batch_size == 1 and False:
#             self.bins = 2000
#             self.a_dim = self.mean.shape[1]

#             self.bin_dis = (self.truncated_max - self.truncated_min) / self.bins

#             self.values = torch.arange(self.truncated_min, self.truncated_max, self.bin_dis).unsqueeze(1).repeat(1, self.a_dim).to(mean.device)
#             self.values = torch.concatenate([self.values, torch.ones((1, self.a_dim)).to(mean.device)], 0)
#             self.probs_rho = torch.exp(-torch.square(self.values - self.mean)/(2*torch.square(self.std))).to(mean.device)

#             self.probs = self.probs_rho[1:] + self.probs_rho[:-1]
#             self.probs = self.probs / self.probs.sum(0)
#             self.probs = self.probs * (1-self.epsilon) + self.epsilon / self.bins

#             self.cum_probs = torch.cumsum(self.probs, dim=0)
#             self.cum_probs = torch.concatenate([torch.zeros((1, self.a_dim)), self.cum_probs], 0)
#             # self.cum_probs = self.cum_probs[1:].contiguous()

#             # EPS = 0.001
#             # self.cum_probs[-1] = self.cum_probs[-1] + EPS
#             # self.cum_probs[0] = self.cum_probs[0] - EPS

#             self.normal = None

#     def rsample(self, noise):
#         # 正态分布转均匀分布
#         noise = 0.5 * (1 + torch.erf(noise / np.sqrt(2))).contiguous()
#         noise = noise.clamp(1e-6, 1-1e-6)

#         if noise.shape[0] == 1 and False:
#             distence = noise - self.cum_probs
#             idx_right = torch.sign(distence).clamp(0, 1).sum(0).clamp(1, self.bins).int()

#             idx_left = idx_right - 1
#             left_dis = noise - self.cum_probs[idx_left, torch.arange((self.a_dim)).to(noise.device)]
#             right_dis = self.cum_probs[idx_right, torch.arange((self.a_dim)).to(noise.device)] - noise

#             left_rate = (right_dis.abs() + EPS*0.5) / (left_dis.abs() + right_dis.abs() + EPS)
#             right_rate = 1 - left_rate
#             left_action = self.values[idx_left, torch.arange(self.a_dim).to(noise.device)]
#             right_action = self.values[idx_right, torch.arange(self.a_dim).to(noise.device)]

#             action = left_action * left_rate + right_action * right_rate

#             # action = left_action * left_rate * 0 + right_action * (right_rate * 0 + 1)

#             # action = self.cum_probs[-1:]

#         else:
#             self.normal = Normal(self.mean, self.std)

#             # -1左边的面积大小
#             self.left_S = self.normal.cdf(-torch.ones_like(self.mean))

#             # [-1,1]之间的面积大小
#             self.V = self.normal.cdf(torch.ones_like(self.mean)) - self.left_S

#             action = self.normal.icdf(noise * self.V + self.left_S)

#             log_prob = self.normal.log_prob(action)

#             log_prob = log_prob - torch.log(self.V)


#             if true_log:
#                 log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)

#         action = (action + 1) * 0.5 * (self.act_high_lim - self.act_low_lim) + self.act_low_lim

#         return action, log_prob

#     def log_prob(self, action_limited):
#         self.normal = Normal(self.mean, self.std)

#         # -1左边的面积大小
#         self.left_S = self.normal.cdf(-torch.ones_like(self.mean))

#         # [-1,1]之间的面积大小
#         self.V = self.normal.cdf(torch.ones_like(self.mean)) - self.left_S

#         action_01 = (action_limited - self.act_low_lim) / (self.act_high_lim - self.act_low_lim)

#         action_ = action_01 * 2 - 1

#         log_prob = self.normal.log_prob(action_)

#         log_prob = log_prob - torch.log(self.V)


#         if true_log:
#             log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)
#         return log_prob
    
#     def entropy(self):
#         return Normal(self.mean, self.std).entropy()

class TruncatedNormal:
    def __init__(self, mean, std, act_high_lim, act_low_lim, epsilon=0.005):
        self.mean, self.std = torch.tanh(mean), std
        self.act_high_lim, self.act_low_lim = act_high_lim, act_low_lim
        self.epsilon = epsilon

        self.truncated_min = -1
        self.truncated_max = 1

        with torch.no_grad():
            self.batch_size = self.mean.shape[0]

        if self.batch_size == 1:
            self.bins = 2000
            self.a_dim = self.mean.shape[1]

            self.bin_dis = (self.truncated_max - self.truncated_min) / self.bins

            self.values = torch.arange(self.truncated_min, self.truncated_max, self.bin_dis).unsqueeze(1).repeat(1, self.a_dim).to(mean.device)
            self.values = torch.concatenate([self.values, torch.ones((1, self.a_dim)).to(mean.device)], 0)
            self.probs_rho = torch.exp(-torch.square(self.values - self.mean)/(2*torch.square(self.std))).to(mean.device)

            self.probs = self.probs_rho[1:] + self.probs_rho[:-1]
            self.probs = self.probs / self.probs.sum(0)
            self.probs = self.probs * (1-self.epsilon) + self.epsilon / self.bins

            self.cum_probs = torch.cumsum(self.probs, dim=0)
            self.cum_probs = torch.concatenate([torch.zeros((1, self.a_dim)), self.cum_probs], 0)
            # self.cum_probs = self.cum_probs[1:].contiguous()

            # EPS = 0.001
            # self.cum_probs[-1] = self.cum_probs[-1] + EPS
            # self.cum_probs[0] = self.cum_probs[0] - EPS

            self.normal = None

    def rsample(self, noise):
        # 正态分布转均匀分布
        noise = 0.5 * (1 + torch.erf(noise / np.sqrt(2))).contiguous()
        noise = noise.clamp(1e-6, 1-1e-6)

        if noise.shape[0] == 1:
            distence = noise - self.cum_probs
            idx_right = torch.sign(distence).clamp(0, 1).sum(0).clamp(1, self.bins).int()

            idx_left = idx_right - 1
            left_dis = noise - self.cum_probs[idx_left, torch.arange((self.a_dim)).to(noise.device)]
            right_dis = self.cum_probs[idx_right, torch.arange((self.a_dim)).to(noise.device)] - noise

            left_rate = (right_dis.abs() + EPS*0.5) / (left_dis.abs() + right_dis.abs() + EPS)
            right_rate = 1 - left_rate
            left_action = self.values[idx_left, torch.arange(self.a_dim).to(noise.device)]
            right_action = self.values[idx_right, torch.arange(self.a_dim).to(noise.device)]

            action = left_action * left_rate + right_action * right_rate

            # action = left_action * left_rate * 0 + right_action * (right_rate * 0 + 1)

            # action = self.cum_probs[-1:]
            log_prob = None

        else:
            self.normal = Normal(self.mean, self.std)

            # -1左边的面积大小
            self.left_S = self.normal.cdf(-torch.ones_like(self.mean))

            # [-1,1]之间的面积大小
            self.V = self.normal.cdf(torch.ones_like(self.mean)) - self.left_S

            action = self.normal.icdf(noise * self.V + self.left_S)

            log_prob = self.normal.log_prob(action)

            log_prob = log_prob - torch.log(self.V)


            if true_log:
                log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)

        action = (action + 1) * 0.5 * (self.act_high_lim - self.act_low_lim) + self.act_low_lim

        return action, log_prob

    def log_prob(self, action_limited):
        self.normal = Normal(self.mean, self.std)

        # -1左边的面积大小
        self.left_S = self.normal.cdf(-torch.ones_like(self.mean))

        # [-1,1]之间的面积大小
        self.V = self.normal.cdf(torch.ones_like(self.mean)) - self.left_S

        action_01 = (action_limited - self.act_low_lim) / (self.act_high_lim - self.act_low_lim)

        action_ = action_01 * 2 - 1

        log_prob = self.normal.log_prob(action_)

        log_prob = log_prob - torch.log(self.V)


        if true_log:
            log_prob = log_prob - np.log((self.act_high_lim-self.act_low_lim) * 0.5)
        return log_prob
    
    def entropy(self):
        return Normal(self.mean, self.std).entropy()



def test_plot():
    thre = 1
    batch_size = 1
    dim_size = 5

    mean = torch.randn((batch_size, dim_size))
    std = torch.rand((batch_size, dim_size))

    # mean = torch.zeros((batch_size, dim_size))
    # std = torch.Tensor([[10, 3, 1, 0.3, 0.1]])

    # 定义分布，这里使用标准正态分布
    dist = TruncatedNormal(mean, std, thre, -thre)

    samples = dist.rsample(torch.randn(batch_size, dim_size))[0]
    
    samples = torch.empty((0, dim_size))
    for _ in range(100000):
        # 生成10000个样本
        samples = torch.concatenate([dist.rsample(torch.randn(1, dim_size))[0], samples], 0)

    # samples, log_p = dist.rsample(torch.randn(1000000, dim_size))


    x = torch.arange(-thre, thre, 0.01).unsqueeze(0).repeat((5, 1)).T

    # 计算每个样本的log_p
    log_p = dist.log_prob(x)

    # 绘制样本的直方图
    plt.figure(figsize=(12, 6))

    for i in range(dim_size):
        plt.subplot(1, dim_size, i+1)
        plt.hist(samples[:, i].numpy(), bins=200, density=True, alpha=0.6, color='g')
        plt.plot(x[:, i], log_p[:, i].exp().numpy())
        # x, idx = samples[:, i].sort()

        # plt.plot(x, log_p[idx, i].exp().numpy())

        plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.png"), dpi=300)


if __name__ == "__main__":
    # TruncatedNormal(torch.Tensor([[1, 2, 3.1, -0.7]]), torch.Tensor([[1, 0.5, 3.1, 1.7]]), 10, -10)
    test_plot()