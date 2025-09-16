import csv
import os
import matplotlib.pyplot as plt
import torch
import pandas as pd
# from algorithm.RL.TD3.agent import *
# from algorithm.RL.SAC.agent import *
# from algorithm.RL.PPO.agent import *
# from algorithm.RL.DSAC_T.agent import *
# from algorithm.RL.DSAC.agent import *
from algorithm.full_agent.full_state import *
from algorithm.full_agent.RL_LSTM import *
from algorithm.full_agent.RMA import *
from algorithm.full_agent.ARMA import *
from algorithm.full_agent.FRMA import *
from algorithm.utils.sampler import sampler
from algorithm.utils.sampler import timing_decorator
import copy
from algorithm.nuclear_code.fusion_env import Fusion_Env


class ExperienceReplay:
    def __init__(self, config, dir_path):
        self.dir_path = dir_path
        self.config = config

    def update_buffer(self, new_buffer, q_function):
        new_buffer = self.set_state_before_history(new_buffer)
        new_data = new_buffer.shape[0]

        # if 'PPO' not in self.config.agent_name:
        #     # new_buffer = self.save_buffer(new_buffer)
        #     new_buffer = self.PER(new_buffer, q_function)

        return new_buffer, new_data


    def set_state_before_history(self, new_buffer):
        init_step_idx = (new_buffer[:, self.config.idx_list['done']] < 0).reshape(-1,)
        init_state = new_buffer[0, self.config.idx_list['state']]

        new_buffer = new_buffer[~init_step_idx]
        mask_now = new_buffer[:, self.config.idx_list['mask']].sum(1)
        
        # 找到有太久远历史的那些维度
        # 去除掉占位的那个
        have_befor_history = torch.where(mask_now == self.config.history_mask_length)[0]
        end_sampling_tensor = torch.where(new_buffer[:, self.config.idx_list['end_sampling']])[0]
        end_sampling_tensor = torch.concatenate([end_sampling_tensor, torch.Tensor([-1])]) + self.config.history_mask_length

        need_idx = torch.Tensor(list(set(have_befor_history.tolist()) - set(end_sampling_tensor.tolist()))).sort()[0].int()
        # new_buffer[:, self.config.idx_list['state_before_history']] = new_buffer[0, self.config.idx_list['state']] * torch.nan
        new_buffer[:, self.config.idx_list['state_before_history']] = new_buffer[0, self.config.idx_list['state']]
        new_buffer[need_idx.unsqueeze(1), self.config.idx_list['state_before_history']] = new_buffer[need_idx.unsqueeze(1)-self.config.history_mask_length, self.config.idx_list['state']]


        # new_buffer[:, self.config.idx_list['state_before_history_next']] = new_buffer[0, self.config.idx_list['state']] * torch.nan
        new_buffer[:, self.config.idx_list['state_before_history_next']] = new_buffer[0, self.config.idx_list['state']]
        new_buffer[have_befor_history.unsqueeze(1), self.config.idx_list['state_before_history_next']] = new_buffer[have_befor_history.unsqueeze(1)-self.config.history_mask_length+1, self.config.idx_list['state']]

        new_buffer = new_buffer[~new_buffer[:, self.config.idx_list['sample_with_pretianed_model']].bool().view(-1)]
        
        return new_buffer

    def save_buffer(self, new_buffer):
        buffer_save_path = os.path.join(self.dir_path, 'save_buffer', 'buffer_.pt')

        if os.path.exists(buffer_save_path):
            buffer_dict = torch.load(buffer_save_path)
        else:
            buffer_dict = []

        buffer_dict.append(new_buffer)
        buffer_dict = buffer_dict[-5:]
        
        torch.save(buffer_dict, buffer_save_path)
        merged_buffer = torch.concatenate(buffer_dict, 0)
        
        return merged_buffer
    
    def PER(self, new_buffer, q_function):
        buffer_save_path = os.path.join(self.dir_path, 'save_buffer', 'buffer_PER.pt')

        if os.path.exists(buffer_save_path):
            buffer_dict = torch.load(buffer_save_path)
            need_num = 500000
            if buffer_dict.shape[0] < need_num:
                buffer_dict = torch.concatenate([buffer_dict, new_buffer], 0)
                torch.save(buffer_dict, buffer_save_path)
                return buffer_dict
            else:
                # loss_q = q_function(buffer_dict)
                # loss_q = loss_q / loss_q.sum()
                # loss_q = loss_q.cpu().view(-1)
                loss_q = torch.ones(buffer_dict.shape[0]) / buffer_dict.shape[0]
                indices = torch.multinomial(loss_q, need_num, replacement=False)
                buffer_dict = torch.concatenate([buffer_dict[indices], new_buffer], 0)
                torch.save(buffer_dict, buffer_save_path)
                return buffer_dict
        else:
            torch.save(new_buffer, buffer_save_path)
            return new_buffer