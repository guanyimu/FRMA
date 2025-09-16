import torch
import matplotlib.pyplot as plt
import os
import numpy as np
import torch.nn as nn
import pickle
from algorithm.utils.folder_process import get_installed_location
from experiment.test_fusion_noise_and_robustness.sample import *
from collections import defaultdict

def test_noise():
    env_dict = {
        "InvertedPendulum-v4": 25,
        "Hopper-v4": 200,
        "HalfCheetah-v4": 200,
        "Walker2d-v4": 200,
        "InvertedDoublePendulum-v4" : 200,
        "Humanoid-v4": 200,
    }
    install_dir = get_installed_location()
    buffer_dict_out_path = os.path.join(os.path.join(install_dir, 'experiment', 'test_fusion_noise_and_robustness'), 'buffer_dict.pt')

    if os.path.isfile(buffer_dict_out_path):
        feat_dict = torch.load(buffer_dict_out_path)
        
    stat_dict = {}
    noise_num = 100
    mat_train_time = 5
    idx = 0
    for train_time in range(mat_train_time):
        for env_name, max_epoch_times in env_dict.items():
            for noise in range(noise_num):
                for alg_name in ["FullState", "FRMA", "ARMA", "RMA", "RLLSTM", "RPSP", "GTrXL"]:
                    key = f"{env_name}_{alg_name}_{noise}_{train_time}"
                    print(f"{key}:\t {idx}/{noise_num*mat_train_time*6*7}")
                    idx += 1

                    if os.path.isfile(buffer_dict_out_path):
                        feat_dict = torch.load(buffer_dict_out_path)
                        if key in feat_dict:
                            need_run = False
                        else:
                            need_run = True
                    else:
                        need_run = True

                    while need_run:
                        try:
                            final_r = sample_noise(env_name, f"{alg_name}", train_time+1, 5, noise*0.003)
                            print(f"{key}:\t {final_r.mean().item()}")
                            append_tensor_to_dict(buffer_dict_out_path, key, final_r)
                            break
                        except:
                            pass

    label_dic={"FullState": "PPO(baseline)",
    "FRMA" : "FRMA(ours)",
    "ARMA": "ARMA",
    "RMA": "RMA",
    "RLLSTM": "ADRQN",
    "RPSP": "RPSP",
    "GTrXL": "TrXL",}

    # 设置画布
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    axes = axes.flatten()  # 展平成一维数组，方便遍历
    idx = 0
    for env_name, max_epoch_times in env_dict.items():
        ax = axes[idx]
        idx += 1
        for alg_name in ["FullState", "FRMA", "ARMA", "RMA", "RLLSTM", "RPSP", "GTrXL"]:

            stds = np.zeros(noise_num) 
            means = np.zeros(noise_num) 
            noises = np.zeros(noise_num) 
            for i in range(noise_num):
                torch_data = None
                for train_time in range(mat_train_time):
                    key = f"{env_name}_{alg_name}_{i}_{train_time}"
                    if torch_data is None:
                        torch_data = feat_dict[key].mean().reshape(1,)
                    else:
                        torch_data = torch.concatenate([feat_dict[key].mean().reshape(1,), torch_data])
                
                print(torch_data)
                mean = torch_data.mean().item()
                std = torch_data.std().item()  # 若你希望是样本标准差就设 unbiased=True
                stat_dict[f"{env_name}_{alg_name}_{i}"] = {'mean': mean, 'std': std}
                stds[i] = std
                means[i] = mean
                noises[i] = i*0.003
            
            ax.plot(noises, means, label=label_dic[alg_name])
            ax.fill_between(noises, means - stds, means + stds, alpha=0.2)
        ax.set_title(env_name, fontsize=14)
        ax.set_xlabel("noise", fontsize=12)
        ax.set_ylabel("reward", fontsize=12)
        ax.legend(fontsize=10)

    plt.tight_layout()
    plt.title("Observation Noise Robustness in POMDP")

    # 保存为 PDF
    install_dir = get_installed_location()
    combined_out_path = os.path.join(os.path.join(install_dir, 'experiment', 'draw_many_plot', 'concat_pdf'), 'algorithm_comparison.pdf')
    plt.savefig(combined_out_path, format="pdf", bbox_inches="tight")
    plt.close()

    for k, v in stat_dict.items():
        print(f"{k}")
        print(f"Mean: {v['mean']}")
        print(f"Std:  {v['std']}\n")


    # 6. 保存为二进制文件（.pkl）
    with open("stats.pkl", "wb") as f:
        pickle.dump(stat_dict, f)