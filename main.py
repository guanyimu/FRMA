# -*- coding: utf-8 -*-

import os
import sys

from algorithm.utils.train import * 
from experiment.draw_many_plot.draw import *
from algorithm.utils.basic_model import set_seed
from algorithm.utils.folder_process import MYLOG

os.environ['CUDA_LAUNCH_BLOCKING'] = '1' # 下面老是报错 shape 不一致
pid = os.getpid()


if len(sys.argv) > 1:
    bash_pid = sys.argv[1]
    print(f"Bash 脚本的 PID 是：{bash_pid}")
else:
    bash_pid = -1
    print("未传入 Bash 脚本的 PID")

    

MYLOG(f"Bash 脚本的 PID 是：{bash_pid} Process ID = {pid}", renew=True)

env_list = ["Reacher-v4",
            "Pusher-v4",
            "InvertedPendulum-v4",
            "InvertedDoublePendulum-v4",
            "HalfCheetah-v4",
            "Hopper-v4",
            "Swimmer-v4",
            "Walker2d-v4",
            "Ant-v4",
            "HumanoidStandup-v4",
            "Humanoid-v4"]

 
env_dict = {
    "InvertedPendulum-v4": 25,
    "Hopper-v4": 200,
    "HalfCheetah-v4": 200,
    "Walker2d-v4": 200,
    "InvertedDoublePendulum-v4" : 200,
    "Humanoid-v4": 200,
}

alg_list = ["FRMA"]



for train_time in range(5):
    for env_name, max_epoch_times in env_dict.items():
        for history_length in [5]:

            finish_dic = {}
            for alg_name in alg_list:
                finish_dic[alg_name] = False

            for epoch in range(max_epoch_times+1):
                all_finish = True
                for alg_name in alg_list:
                    all_finish = all_finish and finish_dic[alg_name]

                if all_finish:
                    break

                for RL_name in ['PPO']:
                    for alg_name in alg_list:
                        # set_seed(42)
                        finish_dic[alg_name] = start_train(env_name, f"{alg_name}", train_time+1, max_epoch_times, history_length)
                    
                    if epoch%5==0:
                        try:
                            draw_plot()
                        except:
                            pass

            MYLOG(f"Bash 脚本的 PID 是：{bash_pid} Process ID = {pid}", renew=True)


# alg_list2 = ["ARMA", "FRMA"]
# for train_time in range(5):
#     for env_name, max_epoch_times in env_dict.items():
#         for history_length in [1, 3, 5]:

#             finish_dic = {}
#             for alg_name in alg_list2:
#                 finish_dic[alg_name] = False

#             for epoch in range(max_epoch_times+1):
#                 all_finish = True
#                 for alg_name in alg_list2:
#                     all_finish = all_finish and finish_dic[alg_name]

#                 if all_finish:
#                     break

#                 for RL_name in ['PPO']:
#                     for alg_name in alg_list2:
#                         # set_seed(42)
#                         finish_dic[alg_name] = start_train(env_name, f"{alg_name}", train_time+1, max_epoch_times, history_length)
#                     try:
#                         draw_plot()
#                     except:
#                         pass

#             MYLOG(f"Bash 脚本的 PID 是：{bash_pid} Process ID = {pid}", renew=True)

draw_plot()