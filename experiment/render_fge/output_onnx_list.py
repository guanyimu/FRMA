import os

import ray

from algorithm.config_all import Config
from algorithm.agent_base import Agent
from algorithm.utils.folder_process import *
from algorithm.utils.sampler import sampler
import shutil
import json
import os



def main():
    # 获取当前文件所在目录
    current_dir = os.path.join(get_installed_location(), 'experiment_result', "render_fge")

    # 需要创建的文件夹列表
    folders = ['save_avi', 'onnx_dir', 'save_data']

    # 遍历文件夹列表，检查并创建文件夹
    for folder in folders:
        folder_path = os.path.join(current_dir, folder)
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        
        os.makedirs(folder_path)
        MYLOG(f"Created folder: {folder_path}")

    
    need_render_dir_name = 'fusion-v1-PPO_FRMA-3'

    dir_path = os.path.join(get_installed_location(), 'run', need_render_dir_name)
    RL_name = need_render_dir_name.split('-')[2]
    encoder_name = 'none'

    with open(os.path.join(dir_path, 'config.txt'), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key_t, value_t = line.split(": ", 1)
            if key_t == "history_mask_length":
                his_length = int(value_t)
                break

    config = Config('fusion-v1', RL_name, his_length)
    agent = Agent(config, RL_name, dir_path)

    for i in range(500):
        try:
            agent.load_para(os.path.join(dir_path, 'para', f"{i+1}.pth"))
            agent.fusion_env.save_onnx(agent)
            shutil.copy(os.path.join(get_installed_location(), 'nuclear_env', 'actor_net.onnx'), os.path.join(get_installed_location(), 'experiment_result', "render_fge", 'onnx_dir', f'{i+1}.onnx'))
            shutil.copy(os.path.join(get_installed_location(), 'nuclear_env', 'FRMA_hc.mat'), os.path.join(get_installed_location(), 'experiment_result', "render_fge", 'onnx_dir', f'{i+1}_init_hc.mat'))
            MYLOG(f"保存{i+1}的onnx")
        except:
            pass