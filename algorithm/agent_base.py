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
from algorithm.full_agent.RSSM import *
from algorithm.full_agent.RPSP import *
from algorithm.full_agent.GTrXL import *
from algorithm.utils.sampler import sampler
from algorithm.utils.sampler import timing_decorator
import copy
from algorithm.nuclear_code.fusion_env import Fusion_Env
from algorithm.data_sampling.ER_base import ExperienceReplay
from algorithm.utils.folder_process import MYLOG

class Agent:
    def __init__(self, config, RL_name, dir_path, continue_training=False):
        set_seed()
        
        self.config = config
        self.RL_name = RL_name
        self.agent_name = f"{self.RL_name}"
        
        self.dir_path = dir_path
        self.max_reward = -float('inf')

        self.epoch = 0

        self.epoch_in_this_time = 0 

        self.agent_gpu = globals().get(self.RL_name)(config, "PPO").to('cuda:0')
        self.agent_cpu = copy.deepcopy(self.agent_gpu).to('cpu')

        if continue_training:
            self.continue_training()

        if self.config.env_name.startswith('fusion-'):
            self.fusion_env = Fusion_Env(config)
        else:
            self.fusion_env = None

        self.ER = ExperienceReplay(config, dir_path)

    def continue_training(self):
        """
        接着上一次的开始训练
        """
        self.max_reward = -float('inf')
        idx_list = []
        for folder_name in os.listdir(os.path.join(self.dir_path, 'para')):
            if folder_name.split('.')[0] == 'buffer' or folder_name.split('.')[0] == 'time_step_length':
                continue

            if folder_name == 'best.pth':
                continue
            idx = int(folder_name.split('.')[0])
            idx_list.append(idx)

        self.epoch = max(idx_list)
        MYLOG(f'读取epoch={self.epoch}结果')
        self.load_para(os.path.join(self.dir_path, 'para', f"{self.epoch}.pth"))

        for file_name in ["reward.csv", "reward_raw.csv"]:
            with open(os.path.join(self.dir_path, file_name), 'r', newline='') as file:
                reader = csv.reader(file)
                rows = [row for row in reader]

            rows_to_save = rows[: self.epoch]

            with open(os.path.join(self.dir_path, file_name), 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(rows_to_save)

    def update(self):
        # self.fusion_env.save_onnx(self)
        # assert False
        
        self.agent_gpu.eval()
        self.agent_cpu.eval()

        if self.config.env_name.startswith('fusion-'):
            new_buffer = self.fusion_env.sample(self)
        else:
            new_buffer = sampler(self.config, self)
        
        if new_buffer.shape[0] > 0:
            new_buffer, new_data = self.ER.update_buffer(new_buffer, self.agent_gpu.get_q)
            self.print_save(new_buffer[-new_data:])
            self.agent_gpu.get_log_p_for_ppo(new_buffer[-new_data:])

            # loss_q = self.agent_gpu.get_q(new_buffer).cpu().detach()
            # new_buffer[:, self.config.idx_list["loss_q_for_per"]] = loss_q / loss_q.sum()
                
            MYLOG(f"{'-' * 20}开始更新网络{'-' * 20}")

            self.agent_gpu.update(new_buffer)
            self.agent_cpu.load_state_dict(self.agent_gpu.state_dict())

        self.agent_gpu.eval()
        self.agent_cpu.eval()
        
        self.epoch += 1
        self.agent_gpu.eopch = self.epoch
        self.epoch_in_this_time += 1 
        
        # if self.fusion_env is not None:
        #     self.fusion_env.save_onnx(self)

        if self.epoch_in_this_time >= self.config.all_lun:
            self.save_para(self.epoch)

        if new_buffer.shape[0] > 0:
            self.draw_plot()

        MYLOG('\n'*5)

    def save_para(self, string):
        """保存模型参数"""
        directory = os.path.join(self.dir_path, 'para')

        # 列出目录下所有文件
        files = os.listdir(directory)

        # 仅保留以数字命名的文件
        numeric_files = [file for file in files if file[:-4].isdigit() and file[-4:] == '.pth']

        # 根据数字部分排序文件
        numeric_files.sort(key=lambda x: int(x[:-4]))

        # save_dir_name = list(range(0, 1000, 20))
        save_dir_name = []
    
        # 删除数字最小的文件，直到只保留最大的2个
        for file_name in numeric_files:
            if int(file_name[:-4]) not in save_dir_name:
                if int(file_name[:-4]) < int(numeric_files[-1][:-4]) - 1:
                    os.remove(os.path.join(directory, file_name))

        para_path = os.path.join(directory, f'{string}.pth')
        torch.save(self.agent_gpu.state_dict(), para_path)

    def load_para(self, para_path):
        """读取模型参数"""
        directory = os.path.join(self.dir_path, 'para')

        # 列出目录下所有文件
        files = os.listdir(directory)

        # 仅保留以数字命名的文件
        numeric_files = [file for file in files if file[:-4].isdigit() and file[-4:] == '.pth']

        # 根据数字部分排序文件
        numeric_files.sort(key=lambda x: int(x[:-4]))

        # save_dir_name = list(range(0, 1000, 20))
        save_dir_name = []
    
        # 删除数字最小的文件，直到只保留最大的2个
        for file_name in numeric_files:
            if int(file_name[:-4]) not in save_dir_name:
                if int(file_name[:-4]) < int(numeric_files[-1][:-4]):
                    print("remove " + os.path.join(directory, file_name))
                    os.remove(os.path.join(directory, file_name))

        self.agent_gpu.load_state_dict(torch.load(para_path))
        
        self.agent_cpu.load_state_dict(self.agent_gpu.state_dict())

    def print_save(self, new_buffer):
        final_r = new_buffer[(new_buffer[:, self.config.idx_list['end_sampling']] > 0.5).reshape(-1,), self.config.idx_list['final_reward']]

        # 打印并保存本轮收集的数据
        MYLOG(f"第{self.epoch}轮训练")
        MYLOG(f"共收集{len(final_r)}幕数据")
        MYLOG(f"回报范围[{final_r.min().item():.7f}, {final_r.max().item():.7f}]")
        MYLOG(f"平均回报{final_r.mean().item():.3f}")
        MYLOG(f"回报方差{final_r.std().item():.3f}")

        # 保存在csv中
        data_to_append = final_r.tolist()
        with open(os.path.join(self.dir_path, 'reward_raw.csv'), 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(data_to_append)

        self.mean_reward = final_r.mean().item()
        self.std_reward = final_r.std().item()
        

        
        # 如果这一轮的回报最大,那就保留最高值
        if final_r.mean().item() > self.max_reward:
            self.max_reward = final_r.mean().item()
            self.save_para('best')
        # else:
        #     directory = os.path.join(self.dir_path, 'para')
        #     para_path = os.path.join(directory, f'best.pth')
        #     self.load_para(para_path)
    
    def draw_plot(self):
        key_list, value_list = self.agent_gpu.get_important_data()
        data_to_append = [self.mean_reward, self.std_reward] + value_list
        with open(os.path.join(self.dir_path, 'reward.csv'), 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(data_to_append)
        
        # 画图
        data = pd.read_csv(os.path.join(self.dir_path, 'reward.csv'), header=None)
        data_length = data.shape[0]
        if data_length > 2:
            for i, title in enumerate(['reward'] + key_list):
                mean = data.iloc[:, i * 2]
                std = data.iloc[:, i * 2 + 1] * 0.1

                # 绘制动作方差图
                plt.title(self.agent_name)
                plt.plot(mean, color='blue')
                plt.fill_between(range(data_length), mean - std, mean + std, color='blue', alpha=0.2)
                plt.xlabel('epoch')
                plt.ylabel(title)
                plt.savefig(os.path.join(self.dir_path, f'{title}.pdf'), dpi=300)
                plt.close()

        
        
