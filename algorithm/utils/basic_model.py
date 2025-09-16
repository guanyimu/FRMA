import torch
import numpy as np
import torch.nn as nn
import math
import torch.nn.functional as F
import random
from algorithm.utils.folder_process import MYLOG


class Clamp(nn.Module):
    def __init__(self):
        super(Clamp, self).__init__()

    def forward(self, x):
        max_val = 3
        return torch.clamp(x, min=-max_val, max=max_val)


def set_seed(seed=42):
    random.seed(seed)  # Python 内置的随机数
    np.random.seed(seed)  # NumPy 随机数
    torch.manual_seed(seed)  # PyTorch CPU 随机数
    torch.cuda.manual_seed(seed)  # PyTorch GPU 随机数（单个 GPU）
    torch.cuda.manual_seed_all(seed)  # PyTorch GPU 随机数（所有 GPU）
    
    # 让 cuDNN 计算确定性
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  


class My_noramal(nn.Module):  # 以 BatchNorm2d 为例
    def __init__(self, input_size):
        super(My_noramal, self).__init__()

        self.input_size = input_size
        self.running_mean = nn.Parameter(torch.zeros(1, input_size), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(1, input_size), requires_grad=False)

        # 二阶原点矩
        self.running_second_order_moment = nn.Parameter(torch.ones(1, input_size), requires_grad=False)

        self.is_init = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.momentum = 0.00001
        self.eps = nn.Parameter(torch.ones(1) * 1e-5, requires_grad=False)

    def forward(self, x):
    
        if x.shape[0] > 1:
            is_data = (x.abs().sum(1) > 1e-7)
            if self.training:
                with torch.no_grad():
                    temp_x = x[is_data]

                    if temp_x.shape[0] > 10:
                        # now_mean = temp_x.nanmean(0).reshape(1, self.input_size)
                        # now_var = temp_x.nanvar(0).reshape(1, self.input_size)

                        now_second_order_moment = torch.nanmean(temp_x ** 2, 0).reshape(1, self.input_size)
                        
                        if self.is_init.item() > 1e-2:
                            # self.running_mean.data = (1 - self.momentum) * self.running_mean + self.momentum * now_mean
                            # self.running_var.data = (1 - self.momentum) * self.running_var + self.momentum * now_var
                            self.running_second_order_moment.data = (1 - self.momentum) * self.running_second_order_moment + self.momentum * now_second_order_moment
                        else:
                            # self.running_mean.data = now_mean
                            # self.running_var.data = now_var
                            self.running_second_order_moment.data = now_second_order_moment

                            self.is_init.data = torch.ones(1).to(x.device) * 100
                            MYLOG("init batchnoraml")
            
            # x[is_data] = (x[is_data] - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            x[is_data] = x[is_data] / torch.sqrt(self.running_second_order_moment + self.eps)
        else:
            # return (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            x = x / torch.sqrt(self.running_second_order_moment + self.eps)
    
        x_new = torch.log(x.abs() + 1) * x.sign()

        return x_new.detach()

def get_nn(sizes, input_noramal=False):
    layers = []
    momentum_ = 0.005

    if input_noramal:
        layers += [My_noramal(sizes[0]), Clamp()]
        # layers += [Clamp()]

    for i in range(len(sizes)-1):
        temp_fc = torch.nn.Linear(sizes[i], sizes[i+1])
        torch.nn.init.xavier_normal_(temp_fc.weight)
        torch.nn.init.constant_(temp_fc.bias, 0.1)

        layers += [temp_fc]
        # layers += [nn.BatchNorm1d(sizes[i+1], affine=False, momentum=0.05), Clamp()]
        layers += [nn.Tanh()]

    layers = layers[:-1]

    return torch.nn.Sequential(*layers)

class selfAttention(nn.Module) :
    def __init__(self, num_attention_heads, io_size):
        super(selfAttention, self).__init__()
        self.num_attention_heads = num_attention_heads
        self.io_size = io_size
        hidden_size = io_size * num_attention_heads

        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = hidden_size

        self.kqv_layer = nn.Linear(io_size, 3*hidden_size)
        torch.nn.init.xavier_uniform_(self.kqv_layer.weight)
        torch.nn.init.constant_(self.kqv_layer.bias, 0.1) 

        self.softmax = nn.Softmax(dim=-1)

    def trans_to_multiple_heads(self, x):
        new_size = x.size()[ : -1] + (self.num_attention_heads, self.attention_head_size*3)
        x = x.view(new_size).permute(0, 2, 1, 3)

        k, q, v = torch.split(x, [self.attention_head_size, self.attention_head_size, self.attention_head_size], dim=3)
        
        return k, q, v
    
    def forward(self, x, mask):
        # input: (batch_size,seq_length,input_dim)
        # output: (batch_size,seq_length,output_dim*num_attention_heads)
        # mask代表哪个batch有没开始的步数 (batch_size,seq_length), 也就是有意义的是0， 没意义的是1

        batch_size, seq_length, input_dim = x.shape

        kqv = self.kqv_layer(x)
        k, q, v = self.trans_to_multiple_heads(kqv)

        u = q @ k.permute(0, 1, 3, 2)
        u = u / math.sqrt(self.attention_head_size)

        mask_bool = mask.detach()
        mask_bool_u = mask_bool.unsqueeze(1).unsqueeze(1).repeat((1, self.num_attention_heads, seq_length, 1))
        mask_bool_output = mask_bool.unsqueeze(1).unsqueeze(-1).repeat((1, self.num_attention_heads, 1, self.io_size))

        # u_1 = u.masked_fill(mask_bool_u.bool(), -1e30) # 3.Maske

        u = u * (1-mask_bool_u) + (torch.ones_like(u).to(u.device) * (-1e30) * mask_bool_u).detach()
        attn = self.softmax(u)
        output = attn @ v
        output = output + x.unsqueeze(1).repeat((1, self.num_attention_heads, 1, 1))

        # output_1 = output.masked_fill(mask_bool_output.bool(), 0)

        output = output * (1-mask_bool_output.float())

        output = output.permute((0,2,1,3)).reshape((batch_size, seq_length, -1))
        return output


def data_preprocessing(s_raw):
    # s_raw = s_raw.clamp(-1e30, 1e30)

    # s_ = torch.log(s_raw.abs() + 1)

    # s_new = s_ * s_raw.sign()
    # return s_new

    return s_raw


def soft_update_para(nn, target_nn, tau=0.01):
    for param, target_param in zip(nn.parameters(), target_nn.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    for buffer, target_buffer in zip(nn.buffers(), target_nn.buffers()):
        target_buffer.copy_(buffer)

    target_nn.eval()
    return target_nn

def check_gradients(model, cheak_grad=True):
    """
    检查模型参数的梯度中是否存在 NaN。
    :param model: 要检查的模型
    :return: True 如果有 NaN,False 如果没有 NaN
    """
    for name, param in model.named_parameters():
        if cheak_grad:
            temp = param.grad
        else:
            temp = param

        if temp is not None:  # 确保梯度已被计算
            if torch.isnan(temp).any():
                return True
    return False

if __name__ == "__main__":
    batch_size = 1024
    features = torch.rand((batch_size, 10, 64))
    attention = selfAttention(5, 64)

    X_point_mask = torch.ones((batch_size, 10))
    now_nX_list = []
    for i in range(batch_size):
        now_nX = ((torch.rand((1))*11).clamp(0, 10).int()).item()
        now_nX_list.append(now_nX)


    
    # 证明占位符不影响结果
    result_list = torch.empty((0, 1024, 10, 320))
    for j in range(10):
        for i, now_nX in enumerate(now_nX_list):
            X_point_mask[i, :now_nX] = 0
            features[i, now_nX:] = torch.rand((1)) * 10000

        result = attention.forward(features, X_point_mask)
        result_list = torch.concatenate([result.unsqueeze(0), result_list], 0)

    MYLOG(result_list.std(0))
    MYLOG(result_list.std(0).abs().max())
    