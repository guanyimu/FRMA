import torch
import numpy as np
import torch.nn as nn
import math
import torch.nn.functional as F
from algorithm.utils.basic_model import *

def my_test():
    batch_size = 1024
    seq_size = 50
    x_size = 6
    y_times = 10
    y_size = y_times * x_size

    X = torch.randn((batch_size, seq_size, x_size))
    mask = torch.ones((batch_size, seq_size))
    Y = torch.zeros(batch_size, y_size)
    temp_mask = (torch.rand(batch_size) * seq_size).clamp(1,50).int()

    for i in range(batch_size):
        now_seq_length = temp_mask[i]
        mask[i, :now_seq_length] = 0
        X[i, now_seq_length:] = 0
        

    for i in range(y_times):
        Y[:, i*x_size: (i+1)*x_size] = torch.pow(X, i+1).nanmean(1)

    Y = torch.tanh(Y)


    head_num = 2
    hidden_size = 128
    model = get_nn([('nn', x_size, hidden_size)] + 3*[('att', head_num, hidden_size), ('nn', hidden_size*head_num, hidden_size)] + [('nn', hidden_size, y_size)])


    MYLOG("开始训练")
    model = model.cuda()
    X = X.cuda()
    Y = Y.cuda()
    mask = mask.cuda()

    optimizer = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': 1e-3}
    ])

    for steps in range(10000):
        y_pre = X.clone()

        for layer in model:
            if isinstance(layer, selfAttention):
                y_pre = layer.forward(y_pre, mask.clone())
            else:
                y_pre = layer(y_pre)

        y_pre = y_pre.nanmean(1)

        loss = F.mse_loss(y_pre, Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        MYLOG(f"训练{steps}步,mse损失值{loss:.7f}")