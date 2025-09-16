import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.signal
from algorithm.utils.folder_process import get_installed_location
import torch
from algorithm.utils.folder_process import MYLOG

# alg_list = ["FullState", "FRMA", "RLLSTM", "RMA", "ARMA"]

alg_dict = {
    "FullState": "PPO(baseline)",
    "FRMA" : "FRMA(ours)",
    "ARMA": "ARMA",
    "RMA": "RMA",
    "RLLSTM": "ADRQN",
    "RSSM": "RSSM",
    "RPSP": "RPSP",
    "GTrXL": "TrXL",
}
color_list = plt.rcParams['axes.prop_cycle'].by_key()['color']

max_steps = 1000

def read_file(dir_path, env_name):
    if os.path.exists(dir_path):
        subfolders = [int(f) for f in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, f))]
        subfolders.sort()

        if len(subfolders) > 0:
            data_list = np.ones((len(subfolders), max_steps)) * np.nan

            for i, j in enumerate(subfolders):
                csv_path = os.path.join(dir_path, f"{j}", 'reward.csv')
                # print(csv_path)
                try:
                    data = np.array(pd.read_csv(csv_path, header=None))[:, 0]
                except FileNotFoundError:
                    continue

                
                try:
                    data = scipy.signal.savgol_filter(data, 10, 3)
                except Exception:
                    pass

                # 截断至环境最大步数
                
                data_length = min(data.shape[0], max_steps)
                data_list[i, :data_length] = data[:data_length]
                
            return data_list

    return None

def draw_plot():
    plot1()
    plot2()
    plot3()


def plot1():
    install_dir = get_installed_location()
    run_dir = os.path.join(install_dir, 'run')
    save_dir = os.path.join(install_dir, 'experiment', 'draw_many_plot', 'img')
    os.makedirs(save_dir, exist_ok=True)

    dpi = 300
    env_name_list = sorted(os.listdir(run_dir))

    n_envs = 0
    for name in env_name_list:
        if not name.startswith('fusion-'):
            n_envs += 1

    # 拼图布局设置
    n_cols = 3
    n_rows = np.ceil(n_envs / n_cols)
    fig, axes = plt.subplots(int(n_rows), n_cols, figsize=(6 * n_cols, 4 * n_rows), dpi=dpi)
    axes = axes.flatten()  # 将 axes 展平成一维数组，方便索引

    subplot_idx = 0
    for env_name in env_name_list:
        if env_name.startswith('fusion-'):
            continue

        ax = axes[subplot_idx]
        subplot_idx += 1

        plt.figure()  # 用于单独保存该 env 的图
        for alg_name in alg_dict.keys():
            data = read_file(os.path.join(run_dir, env_name, alg_name, "5"), env_name)
            if data is not None:
                mean = torch.Tensor(data).nanmean(0).numpy()
                std = data.std(0)
                x = np.arange(max_steps) * 98000
                
                # --- 单独图 ---
                plt.plot(x, mean, label=alg_dict[alg_name])
                plt.fill_between(x, mean - std, mean + std, alpha=0.2)
                plt.xlabel("trainstep")
                plt.ylabel("reward")
                
                # --- 拼接大图 ---
                ax.plot(x, mean, label=alg_dict[alg_name])
                ax.fill_between(x, mean - std, mean + std, alpha=0.2)
                ax.set_xlabel("trainstep")
                ax.set_ylabel("reward")
                

        # 单独图保存
        plt.title(env_name)
        plt.legend()
        single_out_path = os.path.join(save_dir, f'{env_name}.pdf')
        plt.savefig(single_out_path, dpi=dpi)
        plt.close()
        MYLOG(f'生成单图：{single_out_path}')

        # 设置子图标题和图例
        ax.set_title(env_name)
        ax.legend()

        

    # 删除多余的 subplot（如果子图数量不足）
    for j in range(n_envs, len(axes)):
        fig.delaxes(axes[j])

    # 保存拼接大图
    fig.tight_layout()
    combined_out_path = os.path.join(os.path.join(install_dir, 'experiment', 'draw_many_plot', 'concat_pdf'), 'all_envs_combined.pdf')
    fig.savefig(combined_out_path)
    plt.close(fig)
    MYLOG(f'生成拼图：{combined_out_path}')
    

def plot2():
    install_dir = get_installed_location()
    run_dir = os.path.join(install_dir, 'run')
    save_dir = os.path.join(install_dir, 'experiment', 'draw_many_plot', 'img')
    os.makedirs(save_dir, exist_ok=True)
    
    dpi = 300
    env_name_list = sorted(os.listdir(run_dir))

    n_envs = 0
    for name in env_name_list:
        if not name.startswith('fusion-'):
            n_envs += 1

    # 拼图布局设置
    n_cols = 3
    n_rows = np.ceil(n_envs / n_cols)
    fig, axes = plt.subplots(int(n_rows), n_cols, figsize=(6 * n_cols, 4 * n_rows), dpi=dpi)
    axes = axes.flatten()  # 将 axes 展平成一维数组，方便索引
    fig, axes = plt.subplots(int(n_rows), n_cols, figsize=(6 * n_cols, 4 * n_rows), dpi=dpi)
    axes = axes.flatten()  # 将 axes 展平成一维数组，方便索引

    subplot_idx = 0
    for env_name in env_name_list:
        if env_name.startswith('fusion-'):
            continue

        ax = axes[subplot_idx]
        subplot_idx += 1

        plt.figure()  # 用于单独保存该 env 的图
        for alg_name in ['FRMA', 'ARMA']:
            if os.path.exists(os.path.join(run_dir, env_name, alg_name)):
                his_dir = os.listdir(os.path.join(run_dir, env_name, alg_name))
                his_dir.sort()
                for history_idx, history_length in enumerate(his_dir):
                    data = read_file(os.path.join(run_dir, env_name, alg_name, history_length), env_name)
                    if data is not None:
                        mean = torch.Tensor(data).nanmean(0).numpy()
                        std = data.std(0)
                        x = np.arange(max_steps) * 98000
                        
                        # --- 单独图 ---
                        linestyle = '--' if alg_name == 'ARMA' else '-'

                        plt.plot(x, mean, label=f"T={history_length}", linestyle=linestyle)
                        plt.fill_between(x, mean - std, mean + std, alpha=0.2)
                        plt.xlabel("trainstep")
                        plt.ylabel("reward")
                        
                        # --- 拼接大图 ---
                        ax.plot(x, mean, label=f"T={history_length}", linestyle=linestyle, color=color_list[history_idx])
                        ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color_list[history_idx])
                        ax.set_xlabel("trainstep")
                        ax.set_ylabel("reward")
                

        # 单独图保存
        plt.title(env_name)
        plt.legend()
        single_out_path = os.path.join(save_dir, f'{env_name}_history_length.pdf')
        plt.savefig(single_out_path, dpi=dpi)
        plt.close()
        MYLOG(f'生成单图：{single_out_path}')

        # 设置子图标题和图例
        ax.set_title(env_name)
        ax.legend()

        

    # 删除多余的 subplot（如果子图数量不足）
    for j in range(n_envs, len(axes)):
        fig.delaxes(axes[j])

    # 保存拼接大图
    fig.tight_layout()
    combined_out_path = os.path.join(os.path.join(install_dir, 'experiment', 'draw_many_plot', 'concat_pdf'), 'all_history_length.pdf')

    fig.savefig(combined_out_path)

    plt.close(fig)
    MYLOG(f'生成拼图：{combined_out_path}')
    


def plot3():
    install_dir = get_installed_location()
    run_dir = os.path.join(install_dir, 'run')
    save_dir = os.path.join(install_dir, 'experiment', 'draw_many_plot', 'img')
    os.makedirs(save_dir, exist_ok=True)

    dpi = 300
    env_name_list = sorted(os.listdir(run_dir))

    n_envs = 0
    for name in env_name_list:
        if name.startswith('fusion-'):
            n_envs += 1

    # 拼图布局设置
    n_cols = n_envs
    n_rows = 2
    fig, axes = plt.subplots(int(n_rows), n_cols, figsize=(6 * n_cols, 4 * n_rows), dpi=dpi)
    axes = axes.flatten()  # 将 axes 展平成一维数组，方便索引

    subplot_idx = 0
    for env_name in env_name_list:
        if not env_name.startswith('fusion-'):
            continue

        ax1 = axes[subplot_idx]
        ax2 = axes[subplot_idx+n_envs]
        subplot_idx += 1

        plt.figure()  # 用于单独保存该 env 的图
        for alg_name in alg_dict.keys():
            data = read_file(os.path.join(run_dir, env_name, alg_name, "5"), env_name)
            if data is not None:
                mean = torch.Tensor(data).nanmean(0).numpy()
                std = data.std(0)
                x = np.arange(max_steps)
                
                # --- 单独图 ---
                plt.plot(x, mean, label=alg_dict[alg_name])
                plt.fill_between(x, mean - std, mean + std, alpha=0.2)
                plt.xlabel("trainstep")
                plt.ylabel("reward")
                
                # --- 拼接大图 ---
                ax1.plot(x, mean, label=alg_dict[alg_name])
                ax1.fill_between(x, mean - std, mean + std, alpha=0.2)
                ax1.set_xlabel("trainstep")
                ax1.set_ylabel("reward")
                

        # 单独图保存
        plt.title(env_name)
        plt.legend()
        single_out_path = os.path.join(save_dir, f'{env_name}.pdf')
        plt.savefig(single_out_path, dpi=dpi)
        plt.close()
        MYLOG(f'生成单图：{single_out_path}')

        # 设置子图标题和图例
        ax1.set_title(env_name)
        ax1.legend()

        plt.figure()  # 用于单独保存该 env 的图
        for alg_name in ['FRMA', 'ARMA']:
            if os.path.exists(os.path.join(run_dir, env_name, alg_name)):
                his_dir = os.listdir(os.path.join(run_dir, env_name, alg_name))
                his_dir.sort()
                for history_idx, history_length in enumerate(his_dir):
                    data = read_file(os.path.join(run_dir, env_name, alg_name, history_length), env_name)
                    if data is not None:
                        mean = torch.Tensor(data).nanmean(0).numpy()
                        std = data.std(0)
                        x = np.arange(max_steps)
                        
                        # --- 单独图 ---
                        linestyle = '--' if alg_name == 'ARMA' else '-'

                        plt.plot(x, mean, label=f"T={history_length}", linestyle=linestyle)
                        plt.fill_between(x, mean - std, mean + std, alpha=0.2)
                        plt.xlabel("trainstep")
                        plt.ylabel("reward")
                        
                        # --- 拼接大图 ---
                        ax2.plot(x, mean, label=f"T={history_length}", linestyle=linestyle, color=color_list[history_idx])
                        ax2.fill_between(x, mean - std, mean + std, alpha=0.2, color=color_list[history_idx])
                        ax2.set_xlabel("trainstep")
                        ax2.set_ylabel("reward")
                

        # 单独图保存
        plt.title(env_name)
        plt.legend()
        single_out_path = os.path.join(save_dir, f'{env_name}_history_length.pdf')
        plt.savefig(single_out_path, dpi=dpi)
        plt.close()
        MYLOG(f'生成单图：{single_out_path}')

        # 设置子图标题和图例
        ax2.set_title(env_name)
        ax2.legend()

        

    # 保存拼接大图
    fig.tight_layout()
    combined_out_path = os.path.join(os.path.join(install_dir, 'experiment', 'draw_many_plot', 'concat_pdf'), 'fusion_plot.pdf')
    fig.savefig(combined_out_path)
    plt.close(fig)
    MYLOG(f'生成拼图：{combined_out_path}')
   

if __name__ == '__main__':
    draw_plot()
