import torch
import matplotlib.pyplot as plt
import os
import numpy as np
import torch.nn as nn
import pickle
from algorithm.utils.folder_process import get_installed_location
from experiment.test_fusion_noise_and_robustness.sample import *


def test_robustness():
    env_dict = {
        "fusion-v1": 50,
        "fusion-v2": 50,
        "fusion-v4": 50,
    }
    install_dir = get_installed_location()
    combined_out_path = os.path.join(os.path.join(install_dir, 'experiment', 'test_fusion_noise_and_robustness'), 'buffer_dict.pt')

    for train_time in range(5):
        for env_name, max_epoch_times in env_dict.items():
            for shot in [1, 2, 4]:
                for alg_name in ["FullState", "RLLSTM", "RMA", "ARMA", "FRMA"]:
                    key = f"{env_name}_{alg_name}_{shot}_{train_time}"

                    if os.path.isfile(combined_out_path):
                        feat_dict = torch.load(combined_out_path)
                        if key in feat_dict:
                            need_run = False
                        else:
                            need_run = True
                    else:
                        need_run = True

                    while need_run:
                        try:
                            final_r = sample(env_name, f"{alg_name}", train_time+1, 5, shot)
                            append_tensor_to_dict(combined_out_path, key, final_r)
                            break
                        except:
                            pass


    if os.path.isfile(combined_out_path):
        feat_dict = torch.load(combined_out_path)
        
    stat_dict = {}

    for env_name, max_epoch_times in env_dict.items():
        for shot in [1, 2, 4]:
            for alg_name in ["FullState", "RLLSTM", "RMA", "ARMA", "FRMA"]:
                torch_data = None
                for train_time in range(5):
                    key = f"{env_name}_{alg_name}_{shot}_{train_time}"
                    if torch_data is None:
                        torch_data = feat_dict[key].mean().reshape(1,)
                    else:
                        torch_data = torch.concatenate([feat_dict[key].mean().reshape(1,), torch_data])
                
                print(torch_data)
                mean = torch_data.mean().item()
                std = torch_data.std().item()  # 若你希望是样本标准差就设 unbiased=True
                stat_dict[f"{env_name}_{alg_name}_{shot}"] = {'mean': mean, 'std': std}

    for k, v in stat_dict.items():
        print(f"{k}")
        print(f"Mean: {v['mean']}")
        print(f"Std:  {v['std']}\n")

    # 6. 保存为二进制文件（.pkl）
    with open("stats.pkl", "wb") as f:
        pickle.dump(stat_dict, f)