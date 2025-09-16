import os

import ray

from algorithm.config_all import Config
from algorithm.agent_base import Agent
from algorithm.utils.folder_process import *
from algorithm.utils.sampler import sampler
import shutil
import json
from algorithm.utils.folder_process import MYLOG

def sample(env_name, RL_name, train_time, his_length, shot):

    if not env_name.startswith('fusion-'):
        assert False
        
    config = Config(env_name, RL_name, his_length)
    agent_name = f"{RL_name}"

    dir_path, new_dir = find_folder(config.env_name, agent_name, his_length, train_time)

    if len(os.listdir(os.path.join(dir_path, 'para'))) == 0:
        assert False

    agent = Agent(config, RL_name, dir_path, not new_dir)

    agent.agent_gpu.eval()
    agent.agent_cpu.eval()

    agent.fusion_env.sample(agent, shot, 1)
    new_buffer = agent.fusion_env.sample(agent, shot)
    final_r = new_buffer[(new_buffer[:, agent.config.idx_list['end_sampling']] > 0.5).reshape(-1,), agent.config.idx_list['final_reward']]

    return final_r

def sample_noise(env_name, RL_name, train_time, his_length, noise_para):
    config = Config(env_name, RL_name, his_length)
    config.noise_para = noise_para
    agent_name = f"{RL_name}"

    dir_path, new_dir = find_folder(config.env_name, agent_name, his_length, train_time)

    if len(os.listdir(os.path.join(dir_path, 'para'))) == 0:
        assert False

    agent = Agent(config, RL_name, dir_path, not new_dir)

    agent.agent_gpu.eval()
    agent.agent_cpu.eval()

    new_buffer = sampler(config, agent)
    final_r = new_buffer[(new_buffer[:, agent.config.idx_list['end_sampling']] > 0.5).reshape(-1,), agent.config.idx_list['final_reward']]

    return final_r

def append_tensor_to_dict(
    dict_name: str,
    key: str,
    tensor: torch.Tensor
):
    # 1. 读取或新建字典
    if os.path.isfile(dict_name):
        data = torch.load(dict_name)
    else:
        data = {}

    # 2. 追加 / 创建条目
    if key in data:
        data[key] = torch.cat([data[key].reshape(-1,), tensor.cpu().reshape(-1,)])
    else:
        data[key] = tensor.cpu().reshape(-1,).clone()

    # print(data)c

    # 3. 覆盖保存
    torch.save(data, dict_name)