import os
import matplotlib.pyplot as plt
import pandas as pd
import scipy
import numpy as np


def rollout_step_plot(path_dir, filter1, filter2, xlabel='trainstep', ylabel='reward'):
    colors = ['red', 'green', 'blue', 'orange', 'purple', 'cyan', 'magenta', 'brown', 'gray']

    for temp in os.listdir(path_dir):
        i = 0
        dir_name = os.path.join(path_dir, temp)
        if not os.path.isdir(dir_name):
            continue

        for file in sorted(os.listdir(dir_name)):
            if file.endswith('csv'): 
                data = pd.read_csv(os.path.join(dir_name, file), header=None)
                data_length = data.shape[0]

                mean = data.iloc[:data_length, 0]
                std = data.iloc[:data_length, 1] * 0.2

                my_label = os.path.splitext(file)[0]

                try:
                    mean_ = scipy.signal.savgol_filter(mean, filter1, filter2)
                except:
                    mean_ = mean

                mean_ = mean_.clip(mean.min(), mean.max())
                x = np.arange(data_length)
                if xlabel == 'trainstep':
                    x = x * 10000
                else:
                    x = x * 100
                plt.plot(x, mean_, color=colors[i], alpha=0.8, label=my_label)
                plt.fill_between(x, mean_ - std, mean_ + std, color=colors[i], alpha=0.2)

                i += 1
        

        plt.legend()
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(temp)
        plt.savefig(os.path.join(dir_name, f'result_{filter1}_{filter2}.png'), dpi=300)
        plt.close()


def unit_plot(ax, title_name, dir_name, filter1, filter2, xlabel, ylabel):
    i = 0
    colors = ['red', 'green', 'blue', 'orange', 'purple', 'cyan', 'magenta', 'brown', 'gray']

    for file in sorted(os.listdir(dir_name)):
        if file.endswith('csv'): 
            data = pd.read_csv(os.path.join(dir_name, file), header=None)
            data_length = data.shape[0]
            if xlabel != 'trainstep':
                data_length = 50

            mean = data.iloc[:data_length, 0]
            std = data.iloc[:data_length, 1] * 0.2

            my_label = os.path.splitext(file)[0]

            try:
                mean_ = scipy.signal.savgol_filter(mean, filter1, filter2)
            except:
                mean_ = mean

            mean_ = mean_.clip(mean.min(), mean.max())
            x = np.arange(data_length)
            if xlabel == 'trainstep':
                x = x * 10000
            else:
                x = x / x.max()
                
            ax.plot(x, mean_, color=colors[i], alpha=0.8, label=my_label)
            ax.fill_between(x, mean_ - std, mean_ + std, color=colors[i], alpha=0.2)

            i += 1
    

    ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title_name)

    return ax