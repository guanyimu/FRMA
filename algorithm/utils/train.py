import os

import ray

from algorithm.config_all import Config
from algorithm.agent_base import Agent
from algorithm.utils.folder_process import *
from algorithm.utils.sampler import sampler
import shutil
import json
from algorithm.utils.folder_process import MYLOG

def start_train(env_name, RL_name, train_time, max_epoch, his_length):

    if not env_name.startswith('fusion-'):
        if not ray.is_initialized():
            ray.init()
        
    config = Config(env_name, RL_name, his_length)
    agent_name = f"{RL_name}"

    dir_path, new_dir = find_folder(config.env_name, agent_name, his_length, train_time)

    if len(os.listdir(os.path.join(dir_path, 'para'))) == 0:
        print()
        print(f"{dir_path} not exist")
        print()
        new_dir = True
        shutil.rmtree(dir_path)
        dir_path, new_dir = find_folder(config.env_name, agent_name, his_length, train_time)

    agent = Agent(config, RL_name, dir_path, not new_dir)

    config_dict = dict(vars(config))
    with open(os.path.join(dir_path, 'config.txt'), 'w') as file:
        for key, value in config_dict.items():
            file.write(f"{key}: {value}\n")

    if agent.epoch <= max_epoch:
        MYLOG(f"{'-' * 50}开始第{agent.epoch}轮训练{'-' * 50}")
        agent.update()
        shutil.copy(os.path.join(get_installed_location(), 'myout.txt'), dir_path)
        return False
    else:
        return True